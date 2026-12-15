"""Reproduce and audit the paired CIFAR-10 experiment at update 30,000.

Each row uses eight independent PCG64 streams. A stream is split on a
batch boundary so the same 392 adaptive solves can run on 1 to 16 GPUs.
Run one worker per GPU and one score command per completed row.
"""
import argparse
import hashlib
import math
from pathlib import Path
import subprocess
import sys
import time

if __package__:
    from .paired_cifar10 import GRAPH, METHODS, cases, load, save, sha
else:
    from paired_cifar10 import GRAPH, METHODS, cases, load, save, sha

HERE = Path(__file__).resolve().parent
PARTS = [(seed, offset, size) for seed in range(1000, 1008)
         for offset, size in ((0, 3200), (3200, 3050))]
GRID = cases([16, 32, 64])
BATCH = 128
WEIGHTS = {
    "fm_ot": "30f135e7fb6769f313c9f355550fbab240b0be95631578652b8480e4476d7b87",
    "fm_dif": "f152bf6d6e083f5e0d8ef219bd3a7708c186cd1b3f99e751d95e5c04a7bcc403",
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def label(solver, budget):
    return "pair" if solver == "dopri5" else f"{solver}-{budget}"


def part_path(root, method, solver, budget, seed, offset):
    return root / label(solver, budget) / method / f"{seed}-{offset}"


def check_part(x, method, solver, budget, seed, offset, size, *, extended=False):
    target = (method, solver, seed, offset, size, BATCH, 30000)
    found = tuple(x[k] for k in ("method", "solver", "noise_seed", "noise_offset",
                                "num_samples", "batch_size", "ema_updates"))
    require(found == target, f"Wrong shard: {found!r}, expected {target!r}")
    valid = (solver, budget) in GRID and method in METHODS
    if extended:
        valid |= solver == "dopri5" and budget is None and method in ("ddpm", "sm_dif")
        valid |= method == "fm_ot" and solver == "midpoint" and budget in (4, 8)
    require(valid, "Unknown case")
    require(x["end_time"] == (1.0 if method == "fm_ot" else 0.99999), "Wrong endpoint")
    require(x["pixel_divisor"] == 127.5 and x["time_grid_power"] == 1.0
            and x["tail_steps"] == 0, "Unexpected scaling or time grid")
    for key in ("noise_sha256", "images_sha256"):
        require(len(x[key]) == 64 and all(c in "0123456789abcdef" for c in x[key]), key)
    times = x["sampling_seconds"]
    require(math.isfinite(times) and times > 0, "Bad timing")
    sizes = [min(size - i, BATCH) for i in range(0, size, BATCH)]
    calls = x["nfe_by_batch"]
    require(len(calls) == len(sizes) and all(type(n) is int and n > 0 for n in calls),
            "Incomplete NFE series")
    total = sum(n * b for n, b in zip(calls, sizes))
    require(abs(total / size - x["mean_nfe"]) < 1e-9, "Bad NFE weighting")
    tail = None
    if budget is not None:
        require(all(n == budget for n in calls), "Fixed NFE budget mismatch")
    else:
        require(x["dopri5_backend"] == "torchdiffeq" and x["torchdiffeq_version"] == "0.2.5"
                and x["dopri5_time_coordinate"] == "physical" and x["atol"] == x["rtol"] == 1e-5,
                "Unexpected adaptive protocol")
        last = x["nfe_at_or_after_0p99_by_batch"]
        require(len(last) == len(calls) and all(type(t) is int and 0 <= t <= n
                for t, n in zip(last, calls)), "Inconsistent tail counts")
        tail = sum(n * b for n, b in zip(last, sizes))
        require(abs(tail / size - x["mean_nfe_at_or_after_0p99"]) < 1e-9, "Bad tail weighting")
    return total, tail


def aggregate(parts, method, solver, budget, *, extended=False):
    require(len(parts) == len(PARTS), "Expected all 16 parts")
    count = tail = batches = 0
    seconds = 0.0
    for x, (seed, off, size) in zip(parts, PARTS):
        n, t = check_part(x, method, solver, budget, seed, off, size, extended=extended)
        count += n
        tail += t or 0
        batches += len(x["nfe_by_batch"])
        seconds += x["sampling_seconds"]
    require(len({x["noise_sha256"] for x in parts}) == 16, "Repeated noise")
    require(batches == 392 and sum(p[2] for p in PARTS) == 50000, "Coverage error")
    return dict(method=method, solver=solver, budget=budget, generated=50000, batches=batches,
                mean_nfe=count / 50000, tail_nfe=tail / 50000 if budget is None else None,
                sampler_gpu_seconds=seconds, images_per_gpu_second=50000 / seconds)


def check_images(part, x):
    import numpy as np
    rng = np.random.default_rng(x["noise_seed"])
    shape = (3, 32, 32)
    rng.standard_normal((x["noise_offset"], *shape), dtype=np.float32)
    z = rng.standard_normal((x["num_samples"], *shape), dtype=np.float32)
    require(hashlib.sha256(z.tobytes()).hexdigest() == x["noise_sha256"], "PCG64 mismatch")
    with np.load(part / "samples.npz", allow_pickle=False) as archive:
        a = archive["images"]
        require(a.shape == (len(z), 32, 32, 3) and a.dtype == np.uint8, "Image format")
        require(hashlib.sha256(a.tobytes()).hexdigest() == x["images_sha256"], "Image mismatch")


def worker(a, method, solver, budget):
    seed, off, size = PARTS[a.part]
    p = part_path(a.root, method, solver, budget, seed, off)
    p.mkdir(parents=True, exist_ok=True)
    if (p / "finished").is_file():
        x = load(p / "samples.json")
        check_part(x, method, solver, budget, seed, off, size)
        check_images(p, x)
        return
    ckpt = a.weights / f"{method}-ema-step-030000.pkl"
    require(sha(ckpt) == WEIGHTS[method], "These results use the original 30k snapshots")
    cmd = [sys.executable, str(HERE / "eval_cifar10.py"), "--use-cuda",
           "--config", str(HERE.parent / "configs/cifar10_paired.yaml"),
           "--method", method, "--ema", "--expect-ema-updates", "30000",
           "--checkpoint", str(ckpt), "--solver", solver, "--time-coordinate", "physical",
           "--noise-seed", str(seed), "--noise-offset", str(off), "--batch-size", "128",
           "--num-samples", str(size), "--output", str(p / "samples.npz")]
    if budget is None:
        cmd += ["--dopri5-backend", "torchdiffeq"]
    else:
        cmd += ["--nfe", str(budget)]
    (p / "start").write_text(str(int(time.time())))
    with (p / "run.log").open("w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    (p / "end").write_text(str(int(time.time())))
    x = load(p / "samples.json")
    check_part(x, method, solver, budget, seed, off, size)
    check_images(p, x)
    (p / "finished").write_text(str(int(time.time())))


def score(a, method, solver, budget):
    dest = a.root / label(solver, budget) / method
    records, files, starts, ends = [], [], [], []
    for seed, off, size in PARTS:
        p = part_path(a.root, method, solver, budget, seed, off)
        require((p / "finished").is_file(), f"Unfinished: {p}")
        x = load(p / "samples.json")
        check_part(x, method, solver, budget, seed, off, size)
        check_images(p, x)
        starts.append(int((p / "start").read_text()))
        ends.append(int((p / "end").read_text()))
        records.append({k: v for k, v in x.items() if k not in ("samples", "checkpoint")})
        files.append(str(p / "samples.npz"))
    row = aggregate(records, method, solver, budget)
    require(sha(a.graph) == GRAPH, "Wrong Inception graph")
    cmd = [a.fid_python, str(HERE / "fid_tfgan.py"), *files, "--graph", str(a.graph),
           "--cifar-root", str(a.cifar_root), "--real-activations", str(a.real),
           "--batch-size", "64", "--expected-samples", "50000", "--output", str(dest / "fid.json")]
    subprocess.run(cmd, check=True)
    fid = load(dest / "fid.json")
    require(fid["num_real"] == fid["num_generated"] == 50000 and fid["inception_sha256"] == GRAPH
            and math.isfinite(fid["fid"]), "Bad FID result")
    row.update(fid=fid["fid"], score=fid, checkpoint_sha256=WEIGHTS[method],
               wall_seconds=max(ends) - min(starts), parts=records)
    save(dest / "record.json", row)
    print(method, label(solver, budget), row["mean_nfe"], row["fid"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("worker", "score"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--weights", type=Path)
    p.add_argument("--method", required=True, choices=METHODS)
    opts = {label(s, b): (s, b) for s, b in GRID}
    p.add_argument("--case", choices=list(opts), required=True)
    p.add_argument("--part", type=int, choices=range(16))
    p.add_argument("--fid-python", default=sys.executable)
    p.add_argument("--graph", type=Path)
    p.add_argument("--real", type=Path)
    p.add_argument("--cifar-root", type=Path)
    a = p.parse_args()
    if a.action == "worker" and (a.weights is None or a.part is None):
        p.error("worker requires --weights and --part")
    if a.action == "score" and not all((a.graph, a.real, a.cifar_root)):
        p.error("score requires --graph, --real and --cifar-root")
    (worker if a.action == "worker" else score)(a, a.method, *opts[a.case])


if __name__ == "__main__":
    main()
