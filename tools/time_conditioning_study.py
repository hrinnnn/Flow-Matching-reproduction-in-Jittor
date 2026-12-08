"""Matched FM-Dif continuation with checks on the learned time conditioning."""

import argparse
import json
import math
from pathlib import Path
import pickle
import sys
import time

import jittor as jt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jfm.models.ema import EMA
from jfm.models.nn import timestep_embedding
from jfm.models.unet import UNetModel
from jfm.objectives.losses import build_objective
from jfm.utils.schedule import linear_warmup_decay
from jfm.utils.seed import set_seed
from scripts.train_cifar10 import build_optimizer, save_checkpoint, set_lr


def read_images(path):
    with path.open("rb") as handle:
        return pickle.load(handle, encoding="bytes")[b"data"].reshape(-1, 3, 32, 32)


def fold_constant(in_weights, bias, half):
    # Start with an independent bias so its gradient does not flow to the weights.
    folded_value = bias.numpy() + in_weights.numpy()[:, :half].sum(axis=1)
    folded_bias = jt.array(folded_value)
    if bias.is_stop_grad():
        folded_bias.stop_grad()
    else:
        folded_bias.start_grad()
    bias.assign(folded_bias)


def prepare_holdout(path, vp, divisor):
    rng = np.random.default_rng(20261206)
    rows = read_images(path)
    images = rows[rng.choice(len(rows), 16, replace=False)].astype(np.float32) / divisor - 1
    noise = rng.standard_normal(images.shape, dtype=np.float32)
    times = np.array([0.5, 0.75, 0.9, 0.99], dtype=np.float32)
    t = jt.array(np.repeat(times, len(images)))
    x1 = jt.array(np.tile(images, (len(times), 1, 1, 1)))
    x0 = jt.array(np.tile(noise, (len(times), 1, 1, 1)))
    sample = vp.sample(x_0=x0, x_1=x1, t=t)
    target = sample.dx_t.reshape(len(times), -1)
    return sample.x_t, t, target


def measure(model, inputs):
    x, time_values, target = inputs
    with jt.no_grad():
        emb = model.time_embed(timestep_embedding(
            time_values, model.model_channels, centered=model.center_time_embedding
        ))
        first_block = model.input_blocks[1](model.input_blocks[0](x, emb), emb)
        prediction = model(x, time_values).reshape(target.shape)
        ratio = ((prediction - target) ** 2).mean(dims=[1]) / (target ** 2).mean(dims=[1])
        return {
            "ratio_over_zero": ratio.numpy().tolist(),
            "time_mlp_peak": float(emb.abs().max().item()),
            "first_block_peak": float(first_block.abs().max().item()),
        }


def data_stream(images, seed, global_batch, local_batch, rank):
    epoch_batches = len(images) // global_batch
    order = None
    epoch = -1

    def for_step(step):
        nonlocal order, epoch
        next_epoch, batch = divmod(step - 1, epoch_batches)
        if next_epoch != epoch:
            order = np.random.default_rng(np.random.SeedSequence([seed, next_epoch, 100])).permutation(len(images))
            epoch = next_epoch
        start = batch * global_batch + rank * local_batch
        # Preserve the short run's two random streams if the same batch is split across more ranks.
        logical_batch = max(global_batch // 2, local_batch)
        logical_rank, offset = divmod(rank * local_batch, logical_batch)
        assert offset + local_batch <= logical_batch
        portion = slice(offset, offset + local_batch)
        rng = np.random.default_rng(np.random.SeedSequence([seed, step, logical_rank, 101]))
        pixels = images[order[start : start + local_batch]]
        flipped = rng.random(logical_batch)[portion] < 0.5
        pixels[flipped] = pixels[flipped, :, :, ::-1]
        noise = rng.standard_normal((logical_batch, *pixels.shape[1:]), dtype=np.float32)[portion]
        times = rng.random(logical_batch, dtype=np.float32)[portion]
        return pixels, noise, times

    return for_step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    start = parser.add_mutually_exclusive_group(required=True)
    start.add_argument("--from-ema", type=Path)
    start.add_argument("--resume", type=Path)
    parser.add_argument("--resume-with-time-importance", action="store_true",
                        help="Enable the weighted VP time sampler on the resumed run")
    parser.add_argument("--stop-after", type=int, required=True)
    args = parser.parse_args()

    jt.flags.use_cuda = 1
    cfg = yaml.safe_load(args.config.read_text())
    train = cfg["train"]
    time_importance = bool(train.get("vp_time_importance_sampling", False))
    if args.resume_with_time_importance and (args.resume is None or not time_importance):
        parser.error("--resume-with-time-importance requires a checkpoint and the enabled sampler")
    assert cfg["method"] == "fm_dif" and cfg["model"].get("num_classes") is None
    rank = jt.rank if jt.in_mpi else 0
    world = jt.world_size if jt.in_mpi else 1
    global_batch = int(train["batch_size"])
    accum = int(train["accum_steps"])
    assert global_batch % (world * accum) == 0
    seed = int(cfg["seed"])
    set_seed(seed)
    model = UNetModel.from_preset(cfg["model"]["preset"], num_classes=None)
    parameters = dict(model.named_parameters())
    names = list(parameters)
    assert len(names) == 304 and all(not p.is_stop_grad() for p in parameters.values())
    ema = EMA(model, decay=float(train["ema_decay"])) if rank == 0 else None
    vp = build_objective(method=cfg["method"], **cfg["path"])
    optimizer = build_optimizer(model, train)
    centered = bool(cfg["model"].get("center_time_embedding", False))
    divisor = float(cfg["data"]["pixel_divisor"])
    cifar = Path(cfg["data"]["root"]) / "cifar-10-batches-py"
    holdout = prepare_holdout(cifar / "test_batch", vp.path, divisor) if rank == 0 else None
    wname, bname = "time_embed.0.weight", "time_embed.0.bias"
    tw, tb = parameters[wname], parameters[bname]
    weight_group, weight_index = next(
        (group, index)
        for group in optimizer.param_groups
        for index, parameter in enumerate(group["params"])
        if parameter is tw
    )
    half = model.model_channels // 2
    out = args.output_dir / cfg["method"]
    continuity = None
    history = []

    if args.from_ema:
        source = jt.load(str(args.from_ema))
        step = int(source["num_updates"].item())
        assert step == 20000
        model.load_state_dict({key: source["model." + key] for key in names})
        if ema is not None:
            ema.load_state_dict(source)
        del source
        if centered:
            if rank == 0:
                with jt.no_grad():
                    before = model(*holdout[:2]).numpy()
            fold_constant(tw, tb, half)
            if ema is not None:
                fold_constant(ema._shadow_vars[names.index(wname)], ema._shadow_vars[names.index(bname)], half)
            model.center_time_embedding = True
            if rank == 0:
                with jt.no_grad():
                    after = model(*holdout[:2]).numpy()
                continuity = float(np.linalg.norm(before - after) / np.linalg.norm(before))
                assert continuity < 1e-4, continuity
    else:
        source = jt.load(str(args.resume))
        previous_cfg = source["config"]
        if args.resume_with_time_importance:
            previous_train = previous_cfg["train"]
            assert not previous_train.get("vp_time_importance_sampling", False)
            previous_cfg = {**previous_cfg, "train": {**previous_train, "vp_time_importance_sampling": True}}
        assert previous_cfg == cfg
        step = int(source["step"])
        model.center_time_embedding = centered
        assert step >= 20000 and centered
        model.load_state_dict(source["model"])
        optimizer.load_state_dict(source["optimizer"])
        if ema is not None:
            ema.load_state_dict(source["ema"])
        history = source["history"]
        del source

    assert step < args.stop_after <= int(train["iterations"])
    jt.sync(model.parameters())
    assert all(not p.is_stop_grad() for p in model.parameters())
    initial_step, initial_adam_step = step, optimizer.n_step
    images = np.concatenate([read_images(cifar / f"data_batch_{i}") for i in range(1, 6)])
    for_step = data_stream(images, seed, global_batch, global_batch // world, rank)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        print(json.dumps(dict(event="start", step=step, centered=centered, world_size=world,
                              effective_batch=global_batch, optimizer_step=initial_adam_step,
                              time_weight_lr_scales=[g.get("lr_scale", 1.0) for g in optimizer.param_groups],
                              vp_time_importance_sampling=time_importance,
                              field_relative_l2=continuity)), flush=True)

    def check(step_now, streak, final):
        status = 0
        row = None
        if rank == 0:
            row = measure(model, holdout)
            r = row["ratio_over_zero"]
            finite = all(math.isfinite(x) for x in r + [row["first_block_peak"], row["time_mlp_peak"]])
            high = max(r[1:3]) > 0.5 or row["first_block_peak"] > 100
            streak = (streak + 1) if high else 0
            status = int(not finite or streak >= 2 or (final and high))
            print(json.dumps(dict(event="holdout", step=step_now, degraded=bool(status), **row)), flush=True)
        if jt.in_mpi:
            status = int(jt.array([status], dtype=jt.int32).mpi_broadcast().item())
        return bool(status), streak, row

    degraded, streak, row = check(step, 0, False)
    assert not degraded
    t0 = time.monotonic()
    while step < args.stop_after:
        step += 1
        pixels, noise, times = for_step(step)
        images_batch = pixels.astype(np.float32) / divisor - 1
        if not time_importance:
            times = times * (1.0 - float(cfg["path"]["time_eps"]))
        for x1, x0, time_values in zip(np.split(images_batch, accum), np.split(noise, accum), np.split(times, accum)):
            t = jt.array(time_values)
            sample_weight = None
            if time_importance:
                t, sample_weight = vp.path.importance_time(t)
            loss = vp.loss_fn(model, x_1=jt.array(x1), x_0=jt.array(x0), t=t, sample_weight=sample_weight)
            optimizer.backward(loss / accum)
        lr = linear_warmup_decay(step, int(train["iterations"]), int(train["warmup_steps"]),
                                float(train["lr"]), float(train["min_lr"]))
        set_lr(optimizer, lr)
        optimizer.n_step = initial_adam_step + step - initial_step
        trace_step = rank == 0 and (step == initial_step + 1 or step % 200 == 0)
        if trace_step:
            gw = weight_group["grads"][weight_index].numpy()
            coherence = np.linalg.norm(gw[:, :half].sum(axis=1)) / max(np.linalg.norm(gw) * math.sqrt(half), 1e-30)
            before = tb.numpy().copy() if centered else tb.numpy() + tw.numpy()[:, :half].sum(axis=1)
        optimizer.step()
        if ema is not None:
            ema.update()
        else:
            jt.sync(model.parameters())
        if trace_step:
            after = tb.numpy() if centered else tb.numpy() + tw.numpy()[:, :half].sum(axis=1)
            print(json.dumps(dict(event="time_update", step=step, gradient_fraction_dc=float(coherence),
                                  delta_affine_at_zero_rms=float(np.sqrt(np.mean((after - before)**2))))), flush=True)

        if step == initial_step + 1 or step % 100 == 0 or step == args.stop_after:
            report = loss.detach().mpi_all_reduce("mean") if jt.in_mpi else loss
            value = float(report.item())
            if not math.isfinite(value):
                raise RuntimeError(f"Non-finite loss at step {step}")
            if rank == 0:
                history.append({"step":step, "loss":value, "lr":lr})
                print(f"[fm_dif] step {step}/{args.stop_after} loss {value:.5f} lr {lr:.5g} {time.monotonic()-t0:.1f}s", flush=True)
                t0 = time.monotonic()

        if step % 200 == 0 or step == args.stop_after:
            degraded, streak, row = check(step, streak, step == args.stop_after)
        save_every = 500 if step >= 22000 and args.stop_after <= 30200 else int(train["ckpt_every"])
        if rank == 0 and (step % save_every == 0 or step == args.stop_after or degraded):
            save_checkpoint(out, cfg, history, step, model, ema, optimizer, True)
        if degraded:
            break

    if rank == 0:
        result = {"step":step, "target":args.stop_after, "centered":centered,
                  "completed":step == args.stop_after and not degraded, "degraded":degraded, "last_holdout":row}
        (args.output_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(dict(event="result", **result)), flush=True)


if __name__ == "__main__":
    main()
