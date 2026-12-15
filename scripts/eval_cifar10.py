"""Sample a trained CIFAR-10 velocity field and record NFE.

Use the torchdiffeq backend with dopri5 and atol=rtol=1e-5 for Table 1.
Fixed-step methods take
``eval.nfe`` or ``--nfe`` as the velocity-evaluation budget. A fixed-step
``eval.time_grid_power`` above 1 clusters steps near the integration endpoint.
``eval.tail_steps`` optionally allocates steps to a geometric grid from
``eval.tail_start`` to the integration endpoint.
"""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import jittor as jt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jfm.models.ema import EMA
from jfm.models.unet import UNetModel
from jfm.objectives.losses import build_objective
from jfm.paths.scheduler import VPScheduler
from jfm.solvers.ode_solver import ODESolver
from jfm.solvers.torch_dopri5 import TorchDopri5
from jfm.solvers.vp_multistep import VPExponentialMultistep
from jfm.utils.seed import set_seed

STEP_COST = {"euler": 1, "midpoint": 2, "heun3": 3, "rk4": 4, "vp_exp3": 1}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample CIFAR-10 Flow Matching")
    parser.add_argument("--config", default=str(ROOT / "configs/cifar10_paper.yaml"))
    parser.add_argument("--checkpoint", required=True, help="model.pkl or ema.pkl")
    parser.add_argument("--method", choices=("fm_dif", "fm_ot"), help="Override the unconditioned probability path")
    parser.add_argument("--noise-seed", type=int, help="Use an isolated NumPy PCG64 noise stream and record its SHA-256")
    parser.add_argument("--noise-offset", type=int, default=0, help="Skip this many images of a seeded PCG64 stream")
    parser.add_argument("--expect-ema-updates", type=int, help="Abort if the loaded EMA update counter differs")
    parser.add_argument("--time-coordinate", choices=("physical", "log_remaining"))
    parser.add_argument("--ema", action="store_true")
    parser.add_argument("--output", default=str(ROOT / "outputs/cifar10/samples.npz"))
    parser.add_argument("--solver", default=None)
    parser.add_argument("--dopri5-backend", choices=("jittor", "torchdiffeq"))
    parser.add_argument("--nfe", type=int, default=None, help="Override the fixed-step eval.nfe budget. Ignored by dopri5.")
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--cfg-scale", type=float, default=None)
    labels = parser.add_mutually_exclusive_group()
    labels.add_argument("--label-mode", choices=("balanced", "random", "unconditional"))
    labels.add_argument("--class-id", type=int, help="Generate only this class, numbered from zero")
    parser.add_argument("--use-cuda", action="store_true")
    return parser.parse_args()


def to_uint8(samples: jt.Var, pixel_divisor: float = 127.5) -> np.ndarray:
    if not jt.isfinite(samples).all().item():
        raise RuntimeError("The ODE solver produced non-finite samples.")
    images = jt.clamp(samples.float32() * 0.5 + 0.5, 0.0, 1.0)
    pixels = np.clip(images.numpy() * (2.0 * pixel_divisor), 0.0, 255.0)
    array = np.floor(pixels + 0.5).astype(np.uint8)
    return np.transpose(array, (0, 2, 3, 1))


def main() -> None:
    args = parse_args()
    if args.use_cuda:
        jt.flags.use_cuda = 1
    with open(args.config, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if args.method:
        cfg["method"] = args.method
    noise = np.random.default_rng(args.noise_seed) if args.noise_seed is not None else None
    if args.noise_offset < 0 or (args.noise_offset and noise is None):
        raise ValueError("A nonnegative offset and an explicit noise seed are required for sharding.")
    for step in range(0, args.noise_offset, 128):
        noise.standard_normal((min(128, args.noise_offset - step), 3, 32, 32), dtype=np.float32)
    noise_hash = hashlib.sha256()
    set_seed(int(cfg["seed"]) + 1000)
    pixel_divisor = float(cfg.get("data", {}).get("pixel_divisor", 127.5))

    num_classes = cfg["model"].get("num_classes")
    if num_classes is None and (args.label_mode or args.class_id is not None or args.cfg_scale):
        raise ValueError("Class selection requires a conditional checkpoint")
    if args.class_id is not None and not 0 <= args.class_id < num_classes:
        raise ValueError("Class index out of range")
    requested_labels = []
    model = UNetModel.from_preset(
        cfg["model"]["preset"],
        num_classes=num_classes,
        center_time_embedding=bool(cfg["model"].get("center_time_embedding", False)),
    )
    ema_updates = None
    if args.expect_ema_updates is not None and not args.ema:
        raise ValueError("--expect-ema-updates requires --ema")
    if args.ema:
        ema = EMA(model, decay=float(cfg["train"]["ema_decay"]))
        ema.load(args.checkpoint)
        ema_updates = int(ema.num_updates.item())
        print(f"EMA updates: {ema_updates}", flush=True)
        if args.expect_ema_updates is not None and ema_updates != args.expect_ema_updates:
            raise ValueError(f"Expected {args.expect_ema_updates} EMA updates, found {ema_updates}")
        ema.copy_to_model()
    else:
        model.load(args.checkpoint)
    model.eval()

    solver_name = (args.solver or cfg["eval"]["solver"]).lower()
    cfg_scale = cfg["eval"].get("cfg_scale", 0.0) if args.cfg_scale is None else args.cfg_scale
    if num_classes is None:
        cfg_scale = 0.0
    if args.label_mode == "unconditional" and cfg_scale:
        raise ValueError("CFG requires class labels")
    bundle = build_objective(
        method=cfg["method"],
        sigma_min=cfg["path"]["sigma_min"],
        beta_min=cfg["path"]["beta_min"],
        beta_max=cfg["path"]["beta_max"],
        time_eps=cfg["path"]["time_eps"],
        cfg_scale=None if cfg_scale == 0.0 else cfg_scale,
    )
    velocity = bundle.wrap_velocity(model)
    dopri5_backend = args.dopri5_backend or cfg["eval"].get("dopri5_backend", "jittor")
    if solver_name == "dopri5" and dopri5_backend not in {"jittor", "torchdiffeq"}:
        raise ValueError(f"Unknown Dopri5 backend {dopri5_backend!r}.")
    use_reference = solver_name == "dopri5" and dopri5_backend == "torchdiffeq"
    time_coordinate = args.time_coordinate or cfg["eval"].get("dopri5_time_coordinate", "physical")
    if time_coordinate != "physical" and not use_reference:
        raise ValueError("A Dopri5 time coordinate requires the torchdiffeq backend.")
    solver = TorchDopri5(velocity, time_coordinate=time_coordinate) if use_reference else ODESolver(velocity)
    t_end = bundle.sample_t_end
    use_vp_multistep = solver_name == "vp_exp3"

    step_size = None
    time_grid = [0.0, t_end]
    grid_power = 1.0
    tail_steps = 0
    tail_start = None
    if solver_name != "dopri5":
        cost = STEP_COST[solver_name]
        nfe = args.nfe if args.nfe is not None else cfg["eval"].get("nfe", cost * 10)
        if isinstance(nfe, bool) or not isinstance(nfe, int) or nfe <= 0 or nfe % cost:
            raise ValueError(f"{solver_name} needs a positive integer NFE divisible by {cost}, got {nfe}.")
        if use_vp_multistep:
            scheduler = bundle.path.scheduler
            if not isinstance(scheduler, VPScheduler):
                raise ValueError("vp_exp3 requires a VP probability path.")
            solver = VPExponentialMultistep(
                velocity, scheduler, t_end, nfe, cfg["eval"].get("vp_time_segments"),
            )
        else:
            steps = nfe // cost
            grid_power = float(cfg["eval"].get("time_grid_power", 1.0))
            if not math.isfinite(grid_power) or grid_power < 1.0:
                raise ValueError("eval.time_grid_power must be finite and at least 1.")
            tail_steps = cfg["eval"].get("tail_steps", 0)
            if isinstance(tail_steps, bool) or not isinstance(tail_steps, int) or not 0 <= tail_steps < steps:
                raise ValueError(f"eval.tail_steps must be an integer in [0, {steps}).")
            if tail_steps:
                tail_start = float(cfg["eval"].get("tail_start", 0.99))
                if not 0.0 < tail_start < t_end < 1.0:
                    raise ValueError("The geometric tail grid requires 0 < eval.tail_start < t_end < 1.")

            if grid_power == 1.0 and not tail_steps:
                step_size = t_end / steps
            else:
                grid_end = t_end if tail_start is None else tail_start
                # A power grid upstream and geometric spacing in the remaining time near t_end.
                head = np.linspace(1.0, (1.0 - grid_end) ** (1.0 / grid_power), steps - tail_steps + 1)
                grid = 1.0 - head ** grid_power
                grid[-1] = grid_end
                if tail_steps:
                    late = np.geomspace(1.0 - tail_start, 1.0 - t_end, tail_steps + 1)
                    grid = np.concatenate((grid, 1.0 - late[1:]))
                grid[-1] = t_end
                if np.any(np.diff(grid) <= 0.0):
                    raise ValueError("The configured grid produced repeated integration times.")
                time_grid = grid.tolist()

    total = int(args.num_samples or cfg["eval"]["num_samples"])
    batch_size = int(args.batch_size or cfg["eval"]["batch_size"])
    written = []
    nfe_total = 0
    nfe_by_batch = []
    terminal_nfe_total = 0
    terminal_nfe_by_batch = []
    start = time.perf_counter()
    remaining = total
    while remaining > 0:
        this = min(batch_size, remaining)
        extras = {}
        if num_classes is not None and args.label_mode != "unconditional":
            if args.class_id is not None:
                ids = np.full(this, args.class_id, np.int32)
            elif args.label_mode == "balanced":
                first = args.noise_offset + total - remaining
                ids = np.arange(first, first + this, dtype=np.int32) % int(num_classes)
            else:
                ids = jt.randint(0, int(num_classes), shape=(this,)).numpy().astype(np.int32)
            requested_labels.append(ids)
            extras["label"] = jt.array(ids)
        if noise is None:
            x_init = jt.randn((this, 3, 32, 32))
        else:
            eps = noise.standard_normal((this, 3, 32, 32), dtype=np.float32)
            noise_hash.update(eps.tobytes())
            x_init = jt.array(eps)
        if use_vp_multistep:
            samples = solver.sample(x_init, **extras)
        else:
            samples = solver.sample(
                x_init=x_init,
                method=solver_name,
                step_size=step_size,
                atol=float(cfg["eval"]["atol"]),
                rtol=float(cfg["eval"]["rtol"]),
                time_grid=time_grid,
                **extras,
            )
        written.append(to_uint8(samples, pixel_divisor))
        nfe_total += this * solver.last_nfe
        nfe_by_batch.append(solver.last_nfe)
        if use_reference:
            terminal_nfe_total += this * solver.last_nfe_at_or_after_0p99
            terminal_nfe_by_batch.append(solver.last_nfe_at_or_after_0p99)
        remaining -= this
        print(f"generated {total - remaining}/{total}, last batch NFE {solver.last_nfe}")

    sample_seconds = time.perf_counter() - start
    images = np.concatenate(written, axis=0)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    targets = np.concatenate(requested_labels) if requested_labels else None
    np.savez_compressed(out, images=images, **({"labels": targets} if targets is not None else {}))
    summary = {
        "num_samples": int(images.shape[0]),
        "solver": solver_name,
        "method": cfg["method"],
        "noise_seed": args.noise_seed,
        "noise_offset": args.noise_offset,
        "ema_updates": ema_updates,
        "images_sha256": hashlib.sha256(images.tobytes()).hexdigest(),
        "noise_sha256": noise_hash.hexdigest() if noise is not None else None,
        "mean_nfe": nfe_total / total,
        "nfe_by_batch": nfe_by_batch,
        "sampling_seconds": sample_seconds,
        "samples_per_second": total / sample_seconds,
        "batch_size": batch_size,
        "atol": None if use_vp_multistep else float(cfg["eval"]["atol"]),
        "rtol": None if use_vp_multistep else float(cfg["eval"]["rtol"]),
        "time_grid_power": grid_power,
        "tail_steps": tail_steps,
        "tail_start": tail_start,
        "end_time": t_end,
        "pixel_divisor": pixel_divisor,
        "checkpoint": args.checkpoint,
        "samples": str(out),
    }
    if num_classes is not None:
        summary.update(cfg_scale=cfg_scale, class_id=args.class_id,
                       label_mode="fixed" if args.class_id is not None else (args.label_mode or "random"))
        if targets is not None:
            summary["labels_sha256"] = hashlib.sha256(targets.tobytes()).hexdigest()
            summary["label_counts"] = np.bincount(targets, minlength=num_classes).tolist()
    if solver_name == "dopri5":
        summary["dopri5_backend"] = dopri5_backend
        if use_reference:
            summary["torchdiffeq_version"] = solver.torchdiffeq.__version__
            summary["dopri5_time_coordinate"] = time_coordinate
            summary["mean_nfe_at_or_after_0p99"] = terminal_nfe_total / total
            summary["nfe_at_or_after_0p99_by_batch"] = terminal_nfe_by_batch
    if use_vp_multistep:
        summary["vp_time_segments"] = cfg["eval"].get("vp_time_segments")
    summary_path = out.with_suffix(".json")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
