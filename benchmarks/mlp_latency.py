"""Two-process FP32 latency benchmark. Run Jittor first to export identical weights."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def measure(run, sync, iters, trials):
    times = []
    for i in range(1 + trials):
        sync()
        start = perf_counter()
        for j in range(iters if i else 10):
            y = run(j % 5)
            sync()
        if i:
            times.append(1000 * (perf_counter() - start) / iters)
    return {"median_ms": float(np.median(times)), "trial_ms": times}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend", choices=["jittor", "torch"])
    p.add_argument("--checkpoint", type=Path, default=ROOT / "outputs/checkerboard/checkpoints/fm_ot_mlp.pkl")
    p.add_argument("--out", type=Path, default=ROOT / "outputs/mlp-latency")
    p.add_argument("--batch", type=int, default=4096)
    args = p.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    shared = out / "same_inputs.npz"
    if args.backend == "jittor":
        import jittor as jt
        from jfm.models.mlp import ToyMLP
        jt.flags.use_cuda = 1
        model = ToyMLP()
        model.load(str(args.checkpoint))
        model.eval()
        rng = np.random.default_rng(99)
        weights = {k: v.numpy() for k, v in model.state_dict().items()}
        arrays = dict(x=rng.standard_normal((5, args.batch, 2)).astype("float32"),
                      ts=np.arange(16, dtype="float32") / 16, **weights)
        np.savez(shared, **arrays)
        xs = [jt.array(x) for x in arrays["x"]]
        ts = [jt.array([float(t)]) for t in arrays["ts"]]
        ctx = jt.no_grad()
        sync = lambda: jt.sync_all(True)
        cpu = lambda v: v.numpy()
        version = jt.__version__
    else:
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        class MLP(torch.nn.Module):
            def __init__(self):
                super().__init__()
                layers = []
                for i in range(4):
                    layers += [torch.nn.Linear(3 if i == 0 else 512, 512), torch.nn.SiLU()]
                self.main = torch.nn.Sequential(*layers, torch.nn.Linear(512, 2))

            def forward(self, x, t):
                return self.main(torch.cat((x, t.reshape(1, 1).expand(x.size(0), 1)), dim=1))

        model = MLP()
        with np.load(shared, allow_pickle=False) as arrays:
            assert arrays["x"].shape == (5, args.batch, 2)
            model.load_state_dict({k: torch.from_numpy(arrays[k]) for k in model.state_dict()})
            xs = [torch.from_numpy(x).cuda() for x in arrays["x"]]
            ts = [torch.tensor([float(t)], device="cuda") for t in arrays["ts"]]
        model = model.eval().cuda()
        ctx = torch.inference_mode()
        sync = torch.cuda.synchronize
        cpu = lambda v: v.cpu().numpy()
        version = torch.__version__

    def forward(i):
        return model(xs[i], ts[8])

    def euler16(i):
        v = xs[i]
        for t in ts:
            v = v + model(v, t) * (1 / 16)
        return v

    d = {"backend": args.backend, "version": version, "batch": args.batch,
         "weights_inputs_sha256": hashlib.sha256(shared.read_bytes()).hexdigest(),
         "protocol": "FP32, resident tensors, 10 warmups, synchronized latency, 7 rounds",
         "device": "CUDA", "warmup": 10}
    with ctx:
        for name, fn, n in [("forward", forward, 80), ("euler16", euler16, 12)]:
            result = cpu(fn(0)).copy()
            sync()
            if not np.isfinite(result).all():
                raise ValueError("Non-finite output")
            ref = out / (name + ".npy")
            if args.backend == "jittor":
                np.save(ref, result)
            else:
                baseline = np.load(ref, allow_pickle=False)
                d[name + "_rel_l2_vs_jittor"] = float(np.linalg.norm(result-baseline) / np.linalg.norm(baseline))
            d[name] = measure(fn, sync, n, 7)
            d[name]["calls_per_trial"] = n
            d[name]["points_per_second"] = 1000 * args.batch / d[name]["median_ms"]
    (out / (args.backend + ".json")).write_text(json.dumps(d, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps(d), flush=True)


if __name__ == "__main__":
    main()
