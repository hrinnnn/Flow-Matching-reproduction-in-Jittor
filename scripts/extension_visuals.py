"""Coupling costs and reproducible progressions. No generated samples selected by eye."""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.paired_cifar10 import save, sha
from scripts.extension_shards import CASES, config, snapshot
from scripts.likelihood_shards import get_test


def costs(a):
    from jfm.paths.minibatch_ot import assignment_for_targets, squared_cost

    # The last 16 test items cannot form a 64-image batch.
    x = get_test(a.test)
    y = x[:len(x)//64*64].astype(np.float32) / 127.5 - 1.
    rng = np.random.default_rng(1000)
    items = []
    for i in range(0, len(y), 64):
        target = y[i:i+64]
        noise = rng.standard_normal(target.shape, dtype=np.float32)
        c = squared_cost(noise, target) / 3072.
        indices = assignment_for_targets(c)
        np.testing.assert_array_equal(np.sort(indices), np.arange(64))
        random = np.diag(c).mean()
        paired = c[indices, np.arange(64)].mean()
        if paired > random + 1e-12:
            raise ValueError("The independent assignment is feasible")
        items.append([float(random), float(paired)])
    mean = np.mean(items, axis=0)
    result = dict(n=len(y), batches=len(items), batch_size=64, seed=1000, unit="mean squared pixel distance",
                  baseline=float(mean[0]), minibatch_ot=float(mean[1]),
                  relative_reduction=float(1.0 - mean[1]/mean[0]), paired_costs=items)
    save(a.out / "coupling.json", result)
    print(mean, result["relative_reduction"])


def trajectory(a):
    import jittor as jt
    import torchdiffeq
    import yaml
    from jfm.models.ema import EMA
    from jfm.models.unet import UNetModel
    from jfm.objectives.losses import build_objective
    from jfm.solvers.torch_dopri5 import TorchDopri5
    from scripts.eval_cifar10 import to_uint8

    jt.flags.use_cuda = 1
    key, method, solver, _, scale = (("fm_dif", "fm_dif", "dopri5", None, None)
                                      if a.case == "fm_dif" else CASES[a.case])
    if key == "fm_dif":
        cfg = yaml.safe_load((config("control").parent / "cifar10_paired.yaml").read_text())
    else:
        cfg = yaml.safe_load(config(key).read_text())
    model = UNetModel.from_preset("cifar10_paper", num_classes=cfg["model"]["num_classes"])
    path = snapshot(a.weights, key)
    ema = EMA(model, decay=.9999)
    ema.load(str(path))
    if int(ema.num_updates.item()) != 30000:
        raise ValueError("Wrong EMA")
    ema.copy_to_model()
    model.eval()
    objective = build_objective(method=method, cfg_scale=scale, **cfg["path"])
    integrator = TorchDopri5(objective.wrap_velocity(model))
    noise = np.random.default_rng(1000).standard_normal((8, 3, 32, 32), dtype=np.float32)
    options = {}
    if scale is not None:
        # Three rows of 10 classes. Each row reuses a single latent.
        noise = np.repeat(noise[:3], repeats=10, axis=0)
        options["label"] = jt.array(np.tile(np.arange(10, dtype=np.int32), 3))
    times = [0., .2, .4, .6, .8, objective.sample_t_end]
    states = integrator.sample(jt.array(noise), method=solver, step_size=None,
                               time_grid=times, return_trajectory=True, atol=1e-5, rtol=1e-5, **options)
    frames = np.stack([to_uint8(states[i]) for i in range(len(times))])
    np.savez_compressed(a.out / (a.case + ".npz"), images=frames)
    out = dict(case=a.case, nfe=integrator.last_nfe, images=len(noise), seed=1000,
               times=times, rtol=1e-5, atol=1e-5, solver=solver, cfg_scale=scale,
               checkpoint_sha256=sha(path), torchdiffeq=torchdiffeq.__version__,
               noise_sha256=hashlib.sha256(noise.tobytes()).hexdigest(),
               pixels_sha256=hashlib.sha256(frames.tobytes()).hexdigest())
    save(a.out / (a.case + ".json"), out)
    print(a.case, integrator.last_nfe)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=["costs", "fm_dif", "control", "ddpm", "sm", "mbot",
                                      "cfg-0", "cfg-1", "cfg-2"], required=True)
    p.add_argument("--weights", type=Path, default=Path("outputs/weights"))
    p.add_argument("--out", type=Path, default=Path("outputs/trajectories"))
    p.add_argument("--test", type=Path, default=Path("data/cifar10/cifar-10-batches-py/test_batch"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    (costs if a.case == "costs" else trajectory)(a)


if __name__ == "__main__":
    main()
