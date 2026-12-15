"""Synchronized, single-GPU U-Net microbenchmark using one matched EMA.

Run each backend in its own process on the same idle device. The first
forward and first training update are separate from all steady-state times.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.export_ema import REVISION, arrays, torch_model
from scripts.paired_shards import WEIGHTS


class Memory:
    """Sample this process only. Captures allocator reservations and CUDA context."""
    def __init__(self):
        self.phase = "setup"
        self.observations = {}
        self.p = subprocess.Popen(
            ["stdbuf", "-oL", "nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
             "--format=csv,noheader,nounits", "-lms", "25"],
            stdout=subprocess.PIPE, text=True)
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()

    def read(self):
        for line in self.p.stdout:
            cols = line.strip().split(",")
            if len(cols) == 2 and cols[0].strip() == str(os.getpid()):
                self.observations.setdefault(self.phase, []).append(int(cols[1]))

    def stop(self):
        self.p.terminate()
        self.thread.join(timeout=4)
        self.p.wait(timeout=5)
        return {k: dict(peak_mib=max(v), samples=len(v)) for k, v in self.observations.items()}


def jittor_backend(state, meta, batch, x, t, target):
    import jittor as jt
    from jfm.models.unet import UNetModel

    jt.flags.use_cuda = 1
    model = UNetModel.from_preset(meta["preset"], num_classes=None)
    params = dict(model.named_parameters())
    if set(params) != set(state):
        raise ValueError("Key mismatch")
    for key, p in params.items():
        if tuple(p.shape) != state[key].shape:
            raise ValueError(key)
        p.assign(jt.array(state[key]).start_grad())
    model.eval()
    x, t, target = [jt.array(a).stop_grad() for a in (x, t, target)]
    grid = [jt.array(np.full(batch, j / 16, np.float32)).stop_grad() for j in range(16)]

    def sync(result=None):
        if result is not None:
            result.sync()
        jt.sync_all(True)

    def predict():
        with jt.no_grad():
            return model(x, t)

    def euler():
        with jt.no_grad():
            z = x
            for tau in grid:
                z = z + model(z, tau) * 0.0625
            return z

    def setup_training():
        model.train()
        if any(p.is_stop_grad() for p in params.values()):
            raise ValueError("A trainable weight is frozen")
        optim = jt.optim.AdamW(model.parameters(), lr=1e-6, betas=(.9, .999),
                               eps=1e-8, weight_decay=0.0)

        def update():
            loss = ((model(x, t) - target) ** 2).mean()
            optim.step(loss)
            return loss.detach()
        return update

    return jt.__version__, sync, predict, euler, setup_training, lambda v: v.numpy().copy()


def pytorch_backend(state, meta, batch, x, t, target, reference):
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = torch_model(reference, state, meta).eval().cuda()
    # Reference timestep_embedding creates arange without an explicit device.
    # Allocate it directly on CUDA without changing the reference source.
    torch.set_default_device("cuda")
    x, t, target = [torch.from_numpy(a).cuda() for a in (x, t, target)]
    grid = [torch.full((batch,), j / 16, device="cuda") for j in range(16)]

    def sync(result=None):
        torch.cuda.synchronize()

    @torch.no_grad()
    def predict():
        return model(x, t, {})

    @torch.no_grad()
    def euler():
        z = x
        for tau in grid:
            z = z + model(z, tau, {}) * 0.0625
        return z

    def setup_training():
        model.train()
        optim = torch.optim.AdamW(model.parameters(), lr=1e-6, betas=(.9, .999),
                                  eps=1e-8, weight_decay=0.0)

        def update():
            optim.zero_grad(set_to_none=True)
            loss = ((model(x, t, {}) - target) ** 2).mean()
            loss.backward()
            optim.step()
            return loss.detach()
        return update

    return torch.__version__, sync, predict, euler, setup_training, lambda v: v.detach().cpu().numpy().copy()


def timed(fun, sync):
    sync()
    t = time.perf_counter()
    out = fun()
    sync(out)
    return out, (time.perf_counter()-t)*1000


def bench(a):
    if os.environ.get("NVIDIA_TF32_OVERRIDE") != "0":
        raise RuntimeError("Set NVIDIA_TF32_OVERRIDE=0 in both processes")
    data, meta = arrays(a.archive)
    if meta["checkpoint_sha256"] != WEIGHTS["fm_ot"] or meta["step"] != 30000:
        raise ValueError("Use the paired FM-OT checkpoint")
    b = a.batch
    rng = np.random.default_rng(9451)
    x = rng.standard_normal((b, 3, 32, 32), np.float32)
    t = rng.random(b, dtype=np.float32)
    target = rng.standard_normal(x.shape, np.float32)
    gpu = subprocess.check_output(["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"],
                                   "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    row = dict(gpu=gpu, backend=a.backend, batch=b, warmups=a.warmups, repeats=a.repeats,
               checkpoint=meta, precision="FP32", tf32=False, seed=9451,
               input_sha256=hashlib.sha256(x.tobytes()+t.tobytes()+target.tobytes()).hexdigest(),
               reference_revision=REVISION, times={})
    mem = Memory()
    vectors = {}
    before = time.perf_counter()
    maker = jittor_backend if a.backend == "jittor" else pytorch_backend
    extra = {} if a.backend == "jittor" else {"reference": a.reference}
    version, sync, predict, euler, setup, read = maker(data, meta, b, x, t, target, **extra)
    sync()
    row["version"] = version
    row["setup_s"] = time.perf_counter() - before
    print("Ready", version, round(row["setup_s"], 2), flush=True)
    for name, fn in (("forward", predict), ("euler16", euler), ("train", None)):
        mem.phase = name
        if name == "train":
            fn = setup()
        first, first_ms = timed(fn, sync)
        vectors[name] = np.asarray(read(first)).copy()
        del first
        print(name, "first", round(first_ms, 3), flush=True)
        warmups = []
        times = []
        losses = []
        for j in range(a.warmups + a.repeats):
            val, duration = timed(fn, sync)
            (warmups if j < a.warmups else times).append(duration)
            if name == "train":
                losses.append(float(np.asarray(read(val)).item()))
            del val
        median = float(np.median(times))
        stats = dict(first_ms=first_ms, warmup_ms=warmups, repeat_ms=times, median_ms=median,
                     p10_ms=float(np.percentile(times, 10)), p90_ms=float(np.percentile(times, 90)),
                     images_per_second=b*1e3/median)
        if losses:
            stats["losses"] = losses
        row["times"][name] = stats
        print(name, "median", round(median, 3), flush=True)
    row["memory"] = mem.stop()
    if any(s not in row["memory"] for s in row["times"]):
        raise ValueError("nvidia-smi process memory missing")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / (a.backend+".json")).write_text(json.dumps(row, allow_nan=False)+"\n")
    np.savez(a.out / (a.backend+".npz"), **vectors)


def compare(out):
    rows = {k: json.loads((out / (k+".json")).read_text()) for k in ("jittor", "pytorch")}
    a, b = rows.values()
    for key in ("gpu", "batch", "warmups", "repeats", "checkpoint", "precision", "tf32", "seed", "input_sha256"):
        if a[key] != b[key]:
            raise ValueError(key)
    parity = {}
    with np.load(out / "jittor.npz") as j, np.load(out / "pytorch.npz") as p:
        for key in ("forward", "euler16", "train"):
            ref = p[key].astype(np.float64).reshape(-1)
            delta = j[key].astype(np.float64).reshape(-1) - ref
            parity[key] = dict(max_abs=float(abs(delta).max()), rms=float(np.sqrt(np.mean(delta**2))),
                               rel_l2=float(np.linalg.norm(delta) / np.linalg.norm(ref)))
    if parity["forward"]["rel_l2"] > 1e-3 or parity["train"]["rel_l2"] > 1e-3:
        raise ValueError(parity)
    result = dict(gpu=a["gpu"], protocol="sequential processes on one GPU",
                  memory="nvidia-smi sampled per-process MiB, 25 ms interval", parity=parity, runs=rows)
    (out / "profile.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps(parity))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend", choices=["jittor", "pytorch", "compare"])
    p.add_argument("--archive", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--warmups", type=int, default=5)
    p.add_argument("--repeats", type=int, default=25)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.backend == "compare":
        return compare(a.out)
    if not a.archive or (a.backend == "pytorch" and not a.reference):
        p.error("Need --archive for both backends, --reference examples/image for PyTorch")
    if min(a.batch, a.warmups, a.repeats) < 1:
        p.error("All counts must be positive")
    bench(a)


if __name__ == "__main__":
    main()
