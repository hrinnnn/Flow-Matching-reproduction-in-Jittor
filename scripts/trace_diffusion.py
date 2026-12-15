"""Locate the cost of adaptive VP sampling on one fixed CIFAR-10 batch.

A passive wrapper records actual RHS query times (including rejected steps)
and keeps the original solver, precision, network and error norm.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.extension_shards import config, config_hash, sha

CUTS = [i / 10 for i in range(10)] + [.99, 1.]


class Trace:
    def __init__(self, backend):
        self.backend = backend
        self.queries = []
        self.steps = []

    def odeint(self, field, *a, **kw):
        import torch
        from torchdiffeq._impl.dopri5 import Dopri5Solver
        fsal, last, stages = None, None, []

        def begin(t, y, dt):
            stages[:] = [fsal]

        def probe(t, x):
            nonlocal fsal, last
            v = field(t, x)
            if fsal is None:
                fsal = v
            if stages:
                stages.append(v)
            last = x
            rms = v.flatten(1).square().mean(1).sqrt()
            i = int(rms.argmax())
            self.queries.append([float(t), float(x.square().mean().sqrt()),
                                 float(x.abs().max()), float(rms.median()), float(rms[i]), i])
            return v

        def record(ok):
            def callback(t, y, dt):
                nonlocal fsal
                # Reconstruct the embedded error on this trial from exactly
                # the same seven slopes. Control remains in torchdiffeq.
                if len(stages) != 7:
                    raise ValueError("Expected FSAL and six new slopes")
                w = Dopri5Solver.tableau.c_error.to(y) * dt.to(y)
                err = (torch.stack(stages, dim=-1) * w).sum(-1)
                tol = 1e-5 * (1 + torch.maximum(y.abs(), last.abs()))
                energy = (err / tol).flatten(1).square().mean(1)
                ratio = float(energy.mean().sqrt())
                if (ratio < 0.999 and not ok) or (ratio > 1.001 and ok):
                    raise ValueError("Reconstructed error disagrees with solver")
                share = float(energy.max() / energy.sum().clamp_min(1e-30))
                self.steps.append((float(t), float(dt), ok, ratio, share, int(energy.argmax())))
                if ok:
                    fsal = stages[-1]
            return callback

        probe.callback_step = begin
        probe.callback_accept_step = record(True)
        probe.callback_reject_step = record(False)
        return self.backend.odeint(probe, *a, **kw)

    def summary(self, nfe):
        t, x, peak, med, high, ids = np.array(self.queries).T
        start, dt, ok, ratio, share, dominant = np.array(self.steps).T
        if len(t) != nfe or nfe != 2 + 6 * len(start):
            raise ValueError("Unexpected adaptive evaluation count")
        bins = []
        for j, cut in enumerate(CUTS):
            upper = CUTS[j+1] if j+1 < len(CUTS) else np.inf
            q = (t >= cut) & (t < upper)
            s = (start >= cut) & (start < upper)
            row = dict(t_min=cut, calls=int(sum(q)), accepted=int(sum(ok[s])),
                       rejected=int(sum(1-ok[s])))
            if q.any():
                row.update(median_x_rms=float(np.median(x[q])), peak_x=float(max(peak[q])),
                           median_v_rms=float(np.median(med[q])), max_v_rms=float(max(high[q])),
                           most_frequent_largest_rms=int(np.bincount(ids[q].astype(int)).argmax()))
            if s.any():
                counts = np.bincount(dominant[s].astype(int))
                row.update(median_trial_dt=float(np.median(dt[s])),
                           median_max_image_error_share=float(np.median(share[s])),
                           median_error_ratio=float(np.median(ratio[s])),
                           max_error_image_index=int(counts.argmax()),
                           max_error_image_trials=int(counts.max()),
                           unique_dominant_images=int(np.count_nonzero(counts)))
            bins.append(row)
        return dict(bins=bins, nfe=nfe, accepted=int(sum(ok)), rejected=int(sum(1-ok)),
                    min_dt=float(min(dt)), largest_trial_time=float(max(t)))


def main():
    import jittor as jt
    from scripts.eval_cifar10 import (EMA, TorchDopri5, UNetModel, build_objective,
                                     set_seed, to_uint8)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--key", choices=("sm", "ddpm"), required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--updates", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    jt.flags.use_cuda = 1
    cfg = yaml.safe_load(config(a.key).read_text(encoding="utf8"))
    set_seed(int(cfg["seed"]) + 1000)
    net = UNetModel.from_preset(cfg["model"]["preset"], num_classes=None,
                               center_time_embedding=cfg["model"].get("center_time_embedding", False))
    ema = EMA(net, decay=float(cfg["train"]["ema_decay"]))
    ema.load(str(a.checkpoint))
    if int(ema.num_updates.item()) != a.updates:
        raise ValueError("Unexpected checkpoint")
    ema.copy_to_model()
    net.eval()
    bundle = build_objective(cfg["method"], **cfg["path"])
    ode = TorchDopri5(bundle.wrap_velocity(net))
    trace = Trace(ode.torchdiffeq)
    ode.torchdiffeq = trace
    x = np.random.default_rng(1000).standard_normal((128, 3, 32, 32), dtype=np.float32)
    y = ode.sample(jt.array(x), method="dopri5", step_size=None,
                   atol=1e-5, rtol=1e-5, time_grid=[0., bundle.sample_t_end])
    images = to_uint8(y, cfg.get("data", {}).get("pixel_divisor", 127.5))
    result = trace.summary(ode.last_nfe)
    result.update(method=cfg["method"], updates=a.updates, checkpoint_sha256=sha(a.checkpoint),
                  config_sha256=config_hash(a.key), noise_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                  images_sha256=hashlib.sha256(images.tobytes()).hexdigest(),
                  samples=len(x), seed=1000, atol=1e-5, rtol=1e-5, t_end=bundle.sample_t_end,
                  torchdiffeq=trace.backend.__version__)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(result["method"], result["nfe"], result["rejected"], [b["calls"] for b in result["bins"]])


if __name__ == "__main__":
    main()
