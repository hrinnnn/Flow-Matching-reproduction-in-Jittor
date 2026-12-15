"""CIFAR-10 test likelihood with Jittor VJPs and torchdiffeq Dopri5.

A work item is a consecutive sub-batch of test indices for one dequantization
draw. Per-example draws are invariant to GPU count. The same Rademacher
probe is used along a whole trajectory. Keep the batch partition for replay.
"""
import argparse
import hashlib
import json
import math
import pickle
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TEST_SHA = "f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831"
DIM = 3072
SEED = 67231
from scripts.paired_shards import WEIGHTS as PAIRED_SHA

WEIGHTS = {**PAIRED_SHA,
           "fm_dif_391k": "aaf9700aaea8fd9c85a460d7227941c800902d1992df4791b0919716f5633d29"}


def updates(method):
    return 391000 if method == "fm_dif_391k" else 30000


def checkpoint_name(method):
    return f"{method.split('_391k')[0]}-ema-step-{updates(method):06d}.pkl"


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def get_test(path):
    if sha(path) != TEST_SHA:
        raise ValueError("Expected CIFAR-10 Python test_batch")
    with path.open("rb") as f:
        x = pickle.load(f, encoding="bytes")[b"data"]
    assert x.dtype == np.uint8 and x.shape == (10000, DIM)
    return x.reshape(-1, 3, 32, 32)


def draw_batch(pixels, first, draw):
    u = np.empty(pixels.shape, np.float32)
    z = np.empty_like(u)
    for i in range(len(pixels)):
        gen = np.random.default_rng([SEED, first + i, draw])
        u[i] = gen.random((3, 32, 32), dtype=np.float32)
        z[i] = gen.integers(0, 2, size=(3, 32, 32), dtype=np.int32) * 2 - 1
    return (pixels.astype(np.float32) + u) / 128.0 - 1.0, z


def integrate(field, x1, probe):
    import jittor as jt
    import torch
    from torchdiffeq import odeint
    from jittor_ode.hutchinson import hutchinson_divergence
    device = torch.device("cuda" if jt.flags.use_cuda else "cpu")
    z = jt.array(probe).stop_grad()
    x1 = torch.from_numpy(x1).to(device)
    tspan = torch.tensor([1., 0.], device=device, dtype=torch.float64)
    nfe = 0

    def rhs(t, inputs):
        nonlocal nfe
        nfe += 1
        state, _ = inputs
        with jt.flag_scope(no_grad=0):
            x = jt.array(state.detach().cpu().contiguous().numpy()).start_grad()
            v = field(x=x, t=jt.array([float(t)], dtype=x.dtype))
            div, _ = hutchinson_divergence(v, x, z)
            # Bound the Jittor graph and copy both outputs before the next RHS call.
            v, div = v.stop_grad(), div.stop_grad()
            jt.sync([v, div])
            return tuple(torch.from_numpy(q.numpy().copy()).to(device) for q in (v, div))

    with torch.no_grad():
        xs, corrections = odeint(rhs, (x1, torch.zeros(len(x1), device=device)),
                                 tspan, method="dopri5", rtol=1e-5, atol=1e-5)
    # log p1 = log p0 + integral from 1 to 0 of div(v) dt
    x0 = xs[-1].cpu().numpy().astype(np.float64).reshape(len(x1), -1)
    base = -0.5 * (np.sum(x0**2, axis=1) + x0.shape[1] * math.log(2 * math.pi))
    return base + corrections[-1].cpu().numpy().astype(np.float64), nfe


def self_test():
    x = np.linspace(-1, 1, 32, dtype=np.float32).reshape(4, 8)
    logp, calls = integrate(lambda x, t: 0.4 * x, x, np.ones_like(x))
    expected = -.5 * np.sum(x.astype(float)**2 * np.exp(-.8), axis=1)
    expected -= 8 * (.5 * np.log(2 * np.pi) + .4)
    np.testing.assert_allclose(logp, expected, atol=2e-4, rtol=0.)
    print("analytic check", calls, "max abs error", np.abs(expected-logp).max(), flush=True)


def to_bpd(logps):
    logps = np.asarray(logps, dtype=np.float64)
    if logps.ndim != 2 or not len(logps) or not np.all(np.isfinite(logps)):
        raise ValueError("Need a finite [draws, images] log density array")
    iw = np.logaddexp.reduce(logps, axis=0) - np.log(len(logps))
    return 7.0 - iw / (DIM * math.log(2.0))


def load_field(model_path, method):
    from jfm.models.unet import UNetModel
    from jfm.models.ema import EMA
    from jfm.utils.model_wrapper import ModelWrapper
    if sha(model_path) != WEIGHTS[method]:
        raise ValueError("Unexpected EMA hash")
    model = UNetModel.from_preset("cifar10_paper", num_classes=None,
                                 center_time_embedding=method == "fm_dif_391k")
    ema = EMA(model, decay=0.9999)
    ema.load(str(model_path))
    assert int(ema.num_updates.item()) == updates(method)
    ema.copy_to_model()
    for param in model.parameters():
        param.stop_grad()
    model.eval()
    return ModelWrapper(model)


def evaluate(options):
    import jittor as jt
    import torch
    import torchdiffeq
    jt.flags.use_cuda = 1
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torchdiffeq.__version__ == "0.2.5" and torch.cuda.is_available()
    self_test()
    images = get_test(options.test)
    field = load_field(options.weights / checkpoint_name(options.method), options.method)
    directory = options.out / options.method
    directory.mkdir(parents=True, exist_ok=True)
    for i, (k, start, end) in enumerate(blocks(options)):
        if i % options.workers != options.worker:
            continue
        path = directory / f"{k:03d}-{start:05d}-{end:05d}.json"
        if path.exists():
            validate(json.loads(path.read_text()), options.method, k, start, end)
            continue
        x, z = draw_batch(images[start:end], start, k)
        tick = time.perf_counter()
        field.reset_nfe_counter()
        values, calls = integrate(field, x, z)
        elapsed = time.perf_counter() - tick
        if calls != field.get_nfe() or not np.all(np.isfinite(values)):
            raise ValueError("Invalid solve")
        row = dict(method=options.method, step=updates(options.method), sha256=WEIGHTS[options.method],
                   test_sha256=TEST_SHA, start=start, end=end, draw=k, seed=SEED,
                   noise_sha256=hashlib.sha256(x.tobytes()+z.tobytes()).hexdigest(),
                   solver="dopri5", time=[1.,0.], atol=1e-5, rtol=1e-5, nfe=calls,
                   torchdiffeq=torchdiffeq.__version__, logp=values.tolist(), seconds=elapsed)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(row, allow_nan=False)+"\n", encoding="utf8")
        tmp.replace(path)
        print(options.method, k, start, end, "single draw BPD", round(to_bpd([values]).mean(),5),
              calls, "NFE", round(elapsed,1), "s", flush=True)


def blocks(opt):
    for k in range(opt.first_draw, opt.draws):
        for a in range(0, opt.n, opt.batch):
            yield k, a, min(opt.n, a+opt.batch)


def validate(row, method, k, start, end):
    expected = dict(method=method, step=updates(method), sha256=WEIGHTS[method], test_sha256=TEST_SHA,
                    start=start, end=end, draw=k, seed=SEED, solver="dopri5",
                    time=[1.,0.], atol=1e-5, rtol=1e-5, torchdiffeq="0.2.5")
    if any(row[key] != val for key, val in expected.items()):
        raise ValueError("Different evaluation protocol")
    if len(row["logp"]) != end-start or row["nfe"] <= 0 or not np.isfinite(row["logp"]).all():
        raise ValueError("Incomplete item")


def aggregate(opt):
    if opt.first_draw:
        raise ValueError("Aggregate from draw zero")
    rows = []
    for k, a, b in blocks(opt):
        row = json.loads((opt.out / opt.method / f"{k:03d}-{a:05d}-{b:05d}.json").read_text())
        validate(row, opt.method, k, a, b)
        rows.append(row)
    bpd = to_bpd(np.concatenate([r["logp"] for r in rows]).reshape(opt.draws, opt.n))
    report = dict(method=opt.method, images=opt.n, draws=opt.draws, mean_bpd=float(bpd.mean()),
                  stderr_images=float(bpd.std(ddof=1) / np.sqrt(len(bpd))),
                  mean_nfe=sum((r["end"]-r["start"])*r["nfe"] for r in rows)/(opt.n*opt.draws),
                  gpu_seconds=sum(r["seconds"] for r in rows))
    print(json.dumps(report, allow_nan=False))
    report["rows"] = rows
    name = opt.out / f"{opt.method}-bpd-{opt.n}-k{opt.draws}.json"
    name.write_text(json.dumps(report, allow_nan=False)+"\n", encoding="utf8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=sorted(WEIGHTS), required=True)
    p.add_argument("--test", type=Path, default=Path("data/cifar10/cifar-10-batches-py/test_batch"))
    p.add_argument("--weights", type=Path, default=Path("outputs/weights"))
    p.add_argument("--out", type=Path, default=Path("outputs/likelihood"))
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--first-draw", type=int, default=0)
    p.add_argument("--draws", type=int, default=1)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--aggregate", action="store_true")
    opt = p.parse_args()
    if not (0 <= opt.worker < opt.workers and 1 < opt.n <= 10000 and opt.batch > 0
            and 0 <= opt.first_draw < opt.draws):
        p.error("Invalid data intervals or shards")
    (aggregate if opt.aggregate else evaluate)(opt)


if __name__ == "__main__":
    main()
