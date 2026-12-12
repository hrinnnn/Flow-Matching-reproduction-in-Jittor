"""Matched-cost integration on the three trained 2D Jittor models, without training."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import jittor as jt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jfm.solvers.ode_solver import ODESolver
from jfm.utils.load_model import load_velocity

COSTS = {"euler": 1, "midpoint": 2, "rk4": 4}
MODELS = ("sm_dif", "fm_dif", "fm_ot")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def solve(ode, x, end, solver, budget=None):
    # Sample the two non-initial, shared observation times for fixed methods.
    # Do not insert an artificial stopping boundary for adaptive Dopri5.
    fixed = solver in COSTS
    knots = [0., end / 2, end] if fixed else [0., end]
    dt = end / (budget // COSTS[solver]) if fixed else None
    t0 = time.perf_counter()
    value = ode.sample(x, method=solver, step_size=dt, time_grid=knots, atol=1e-5,
                       rtol=1e-5, return_intermediates=True).numpy()[1:].copy()
    seconds = time.perf_counter() - t0
    if fixed and ode.last_nfe != budget:
        raise RuntimeError(f"Expected {budget} function evaluations, observed {ode.last_nfe}")
    if not np.isfinite(value).all():
        raise FloatingPointError(f"{solver} returned a non-finite trajectory")
    return value.astype(np.float64), ode.last_nfe, seconds


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints", type=Path, default=ROOT / "outputs/checkerboard/checkpoints")
    p.add_argument("--output", type=Path, default=ROOT / "outputs/checkerboard/solver-study.json")
    p.add_argument("--seeds", nargs="+", type=int, default=[101, 102, 103])
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--budgets", type=int, nargs="+", default=[8, 16, 32, 64, 128])
    p.add_argument("--use-cuda", action="store_true")
    args = p.parse_args()
    if not all(n > 0 and n % 8 == 0 for n in args.budgets) or args.batch < 1:
        p.error("Budgets must be positive multiples of eight and batch must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        p.error("Use distinct sampling seeds")
    if args.use_cuda:
        jt.flags.use_cuda = 1
    data = {"jittor": jt.__version__, "cuda": bool(jt.flags.use_cuda), "batch": args.batch,
            "reference": "RK4 250 uniform steps (1000 NFE), per model and sampling seed",
            "trajectory_mse": "Mean squared coordinate error at 0.5*T and T; fixed grids only",
            "endpoint_mse": "Mean squared coordinate error at T; all solvers",
            "timing": "Seconds to host-synchronized trajectory, may include JIT; not a speed benchmark",
            "atol": 1e-5, "rtol": 1e-5, "weights_sha256": {}, "rows": []}
    for method in MODELS:
        ckpt = args.checkpoints / f"{method}_mlp.pkl"
        data["weights_sha256"][method] = digest(ckpt.read_bytes())
        velocity, end = load_velocity(SimpleNamespace(
            config=ROOT / "configs/checkerboard_2d.yaml", method=method, arch="mlp",
            checkpoint=str(ckpt)))
        ode = ODESolver(velocity)
        for seed in args.seeds:
            noise = np.random.default_rng(seed).standard_normal((args.batch, 2)).astype("float32")
            x = jt.array(noise)
            ref, _, _ = solve(ode, x, end, "rk4", 1000)
            cases = [(s, n) for n in args.budgets for s in COSTS] + [("dopri5", None)]
            for solver, budget in cases:
                pred, measured, seconds = solve(ode, x, end, solver, budget)
                row = dict(model=method, seed=seed, noise_sha256=digest(noise.tobytes()),
                           solver=solver, nfe=measured, seconds=seconds, end_time=end,
                           endpoint_mse=float(((pred[-1] - ref[-1])**2).mean()))
                if budget is not None:
                    row["trajectory_mse"] = float(((pred - ref)**2).mean())
                data["rows"].append(row)
            print(method, seed, "Dopri5 NFE", measured, "endpoint MSE", row["endpoint_mse"], flush=True)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
