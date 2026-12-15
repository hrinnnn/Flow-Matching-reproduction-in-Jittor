"""Train a CIFAR-10 Flow Matching U-Net in Jittor.

Examples:
    python scripts/train_cifar10.py --config configs/cifar10_smoke.yaml --fake-data
    python scripts/train_cifar10.py --config configs/cifar10_paper.yaml --method fm_ot --use-cuda
    python scripts/train_cifar10.py --config configs/cifar10_paper.yaml --method fm_dif --use-cuda
    python scripts/train_cifar10.py --config configs/cifar10_cfg.yaml --use-cuda
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import jittor as jt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jfm.datasets.cifar10 import build_cifar10
from jfm.models.ema import EMA
from jfm.models.unet import UNetModel
from jfm.objectives.losses import build_objective
from jfm.utils.schedule import linear_warmup_decay
from jfm.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CIFAR-10 Flow Matching in Jittor")
    parser.add_argument("--config", default=str(ROOT / "configs/cifar10_paper.yaml"))
    parser.add_argument("--output-dir", default=str(ROOT / "outputs/cifar10"))
    parser.add_argument("--method", default=None)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--use-cuda", action="store_true")
    parser.add_argument("--stop-after", type=int, help="End at this step while preserving the configured schedule")
    parser.add_argument("--save-state", action="store_true", help="Write a resumable optimizer/model checkpoint")
    parser.add_argument("--resume", type=Path, help="Resume training from a saved state")
    parser.add_argument("--fake-data", action="store_true", help="Skip CIFAR-10 and train on noise")
    return parser.parse_args()


def load_config(args: argparse.Namespace) -> dict:
    with open(args.config, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if args.method is not None:
        cfg["method"] = args.method
    if args.iterations is not None:
        cfg["train"]["iterations"] = args.iterations
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size
    return cfg


def build_optimizer(model: UNetModel, train_cfg: dict):
    parameters = model.parameters()
    if train_cfg.get("time_weight_lr_by_fan_in", False):
        by_scale = {}
        for name, parameter in model.named_parameters():
            time_weight = name.endswith(".weight") and (
                name.startswith("time_embed.") or ".emb_linear." in name
            )
            # A coordinated Adam update can add across every input column.
            # Normalize its upper bound by the input vector's L2 norm.
            scale = 1.0 / math.sqrt(parameter.shape[1]) if time_weight else 1.0
            by_scale.setdefault(scale, []).append(parameter)
        parameters = [
            {"params": group, "lr_scale": scale} for scale, group in by_scale.items()
        ]
    # Zero-decay AdamW applies epsilon after the second-moment bias correction.
    return jt.optim.AdamW(
        parameters, lr=float(train_cfg["lr"]), eps=1e-8,
        betas=(0.9, 0.999), weight_decay=0.0,
    )


def set_lr(optimizer, lr: float) -> None:
    optimizer.lr = lr
    for group in optimizer.param_groups:
        group["lr"] = lr * group.get("lr_scale", 1.0)


def next_batch(loader, iterator, fake: bool, batch_size: int, num_classes):
    if fake:
        images = jt.randn((batch_size, 3, 32, 32))
        labels = jt.randint(0, 10, shape=(batch_size,))
        return images, labels, iterator
    try:
        images, labels = next(iterator)
    except StopIteration:
        iterator = iter(loader)
        images, labels = next(iterator)
    return images, labels, iterator


def maybe_drop_labels(labels, num_classes, drop_prob: float):
    if num_classes is None:
        return None
    labels = labels.int32().reshape(-1)
    if drop_prob <= 0.0:
        return labels
    keep = (jt.rand(labels.shape) >= drop_prob).int32()
    null = jt.zeros_like(labels) + int(num_classes)
    return labels * keep + null * (1 - keep)


def save_atomic(saver, path: Path) -> None:
    temporary = path.with_name(f".{path.stem}.tmp{path.suffix}")
    saver(str(temporary))
    os.replace(temporary, path)


def save_checkpoint(out_dir, cfg, history, step, model, ema, optimizer, save_state):
    save_atomic(model.save, out_dir / "model.pkl")
    save_atomic(ema.save, out_dir / "ema.pkl")
    if save_state:
        optim_state = optimizer.state_dict()
        defaults = optim_state["defaults"]
        defaults["param_groups"] = [
            {key: val for key, val in group.items() if key not in {"params", "grads"}}
            for group in defaults["param_groups"]
        ]
        state = {
            "config": cfg, "history": history, "step": step,
            "model": model.state_dict(), "ema": ema.state_dict(), "optimizer": optim_state,
        }
        save_atomic(lambda path: jt.save(state, path), out_dir / "training_state.pkl")
    metadata = {"config": cfg, "history": history, "checkpoint_step": step}
    save_atomic(
        lambda path: Path(path).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8"),
        out_dir / "train_log.json",
    )
    snapshot_every = int(cfg["train"].get("snapshot_every", 0))
    if snapshot_every and (step % snapshot_every == 0 or step == cfg["train"]["iterations"]):
        os.link(out_dir / "ema.pkl", out_dir / f"ema-step-{step:06d}.pkl")
    print(f"saved {out_dir / 'model.pkl'} at step {step}", flush=True)


def main() -> None:
    args = parse_args()
    if args.use_cuda:
        jt.flags.use_cuda = 1
    cfg = load_config(args)
    train_cfg = cfg["train"]
    time_importance = bool(train_cfg.get("vp_time_importance_sampling", False))
    if time_importance and cfg["method"] != "fm_dif":
        raise ValueError("VP time importance sampling is available for fm_dif.")
    rank = jt.rank if jt.in_mpi else 0
    world_size = jt.world_size if jt.in_mpi else 1
    global_batch = int(train_cfg["batch_size"])
    if global_batch < world_size or global_batch % world_size:
        raise ValueError("The global batch size must be divisible by the MPI world size.")
    seed = int(cfg["seed"])
    set_seed(seed)

    num_classes = cfg["model"].get("num_classes")
    model = UNetModel.from_preset(
        cfg["model"]["preset"],
        num_classes=num_classes,
        center_time_embedding=bool(cfg["model"].get("center_time_embedding", False)),
    )
    model.train()
    parameters = model.parameters()
    ema = EMA(model, decay=float(train_cfg["ema_decay"])) if rank == 0 else None
    bundle = build_objective(
        method=cfg["method"],
        sigma_min=cfg["path"]["sigma_min"],
        beta_min=cfg["path"]["beta_min"],
        beta_max=cfg["path"]["beta_max"],
        time_eps=cfg["path"]["time_eps"],
        coupling=cfg["path"].get("coupling", "independent"),
    )
    optimizer = build_optimizer(model, train_cfg)

    accum = int(train_cfg["accum_steps"])
    total = int(train_cfg["iterations"])
    limit = total if args.stop_after is None else args.stop_after
    if not 0 < limit <= total:
        raise ValueError("--stop-after must be between 1 and the configured iteration count.")
    step = 0
    history = []
    if args.resume is not None:
        state = jt.load(str(args.resume))
        if state["config"] != cfg:
            raise ValueError("The checkpoint and requested training configurations differ.")
        step = int(state["step"])
        if not 0 <= step < limit:
            raise ValueError("The checkpoint has already reached or passed the requested step.")
        model.load_state_dict(state["model"])
        if ema is not None:
            ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        del state
        print(f"rank {rank} resumed at optimizer step {step}", flush=True)
    if jt.in_mpi or args.resume is not None:
        # Materialize identical initialization before giving ranks different random streams.
        jt.sync(parameters)
        set_seed(seed + rank + 4096 * step)

    out_dir = Path(args.output_dir) / cfg["method"]
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"world_size={world_size} global_batch={global_batch} accumulation={accum} effective_batch={global_batch * accum}", flush=True)
    loader = None
    iterator = None
    if not args.fake_data:
        loader = build_cifar10(
            root=cfg["data"]["root"],
            train=True,
            download=bool(cfg["data"]["download"]),
            random_flip=bool(cfg["data"]["random_flip"]),
            batch_size=int(train_cfg["batch_size"]),
            shuffle=True,
            num_workers=int(cfg["data"].get("num_workers", 0)),
            pixel_divisor=float(cfg["data"].get("pixel_divisor", 127.5)),
        )
        if jt.in_mpi or train_cfg.get("drop_last", False):
            loader.set_attrs(drop_last=True)
        if step:
            # Restart the shuffle deterministically, with the same order on every rank.
            loader._shuffle_rng = np.random.default_rng(seed + step)
        iterator = iter(loader)

    micro = step * accum
    t0 = time.time()
    loss_window = None
    while step < limit:
        images, labels, iterator = next_batch(
            loader, iterator, args.fake_data, global_batch // world_size, num_classes
        )
        y = maybe_drop_labels(labels, num_classes, float(train_cfg["class_drop_prob"]))
        if step == 0 and micro == 0:
            if tuple(images.shape) != (global_batch // world_size, 3, 32, 32):
                raise ValueError("Unexpected first microbatch shape")
            if y is not None:
                observed = y.numpy()
                if not np.all((observed >= 0) & (observed <= num_classes)):
                    raise ValueError("Invalid conditional labels")
                print("first label histogram", np.bincount(observed, minlength=num_classes + 1).tolist(), flush=True)
        kwargs = {} if y is None else {"y": y}
        if time_importance:
            uniform = jt.rand((images.shape[0],)).cast(images.dtype)
            kwargs["t"], kwargs["sample_weight"] = bundle.path.importance_time(uniform)
        loss = bundle.loss_fn(model, x_1=images, **kwargs)
        if micro == step * accum and (step == 0 or (step + 1) % int(train_cfg["log_every"]) == 0 or step + 1 == limit):
            loss_window = []
        if loss_window is not None:
            loss_window.append(loss.detach())
        optimizer.backward(loss / float(accum))
        micro += 1
        if micro % accum != 0:
            continue
        step += 1
        lr = linear_warmup_decay(
            step,
            total,
            int(train_cfg["warmup_steps"]),
            float(train_cfg["lr"]),
            float(train_cfg["min_lr"]),
        )
        set_lr(optimizer, lr)
        if accum > 1:
            # Adam bias correction counts optimizer updates rather than backward calls.
            optimizer.n_step = step
        optimizer.step()
        if ema is not None:
            ema.update()
        else:
            jt.sync(parameters)

        if step == 1 or step % int(train_cfg["log_every"]) == 0 or step == limit:
            report = sum(loss_window) / len(loss_window)
            loss_window = None
            if jt.in_mpi:
                report = report.mpi_all_reduce("mean")
            loss_val = float(report.item())
            if not math.isfinite(loss_val):
                raise RuntimeError(f"Non-finite training loss at step {step}: {loss_val}")
            if rank == 0:
                elapsed = time.time() - t0
                print(f"[{cfg['method']}] step {step}/{total} loss {loss_val:.4f} lr {lr:.3e} {elapsed:.1f}s", flush=True)
                history.append({"step": step, "loss": loss_val, "lr": lr})
                t0 = time.time()
        if rank == 0 and (step % int(train_cfg["ckpt_every"]) == 0 or step == limit):
            save_checkpoint(out_dir, cfg, history, step, model, ema, optimizer, args.save_state or args.resume is not None)


if __name__ == "__main__":
    main()
