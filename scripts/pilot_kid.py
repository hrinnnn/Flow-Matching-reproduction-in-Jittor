"""Pilot-only CIFAR-10 learning curves via a cubic-kernel two-sample estimate.

Compare fixed small batches. These evaluations cannot replace the full FID.
"""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.extension_shards import GRAPH, REFERENCE_SHA, load, require, save, sha

KEYS = ("ddpm", "sm", "control", "mbot", "cfg-0", "cfg-1", "cfg-2")
STEPS = (5000, 10000, 20000, 30000)


def kernel(x, y):
    return (1 + (x @ y.T) / x.shape[1]) ** 3


def within(x):
    if len(x) < 2:
        raise ValueError("KID requires at least two samples")
    a = kernel(x, x)
    return float((a.sum() - a.trace()) / (len(x) * (len(x) - 1)))


def read(folder, step, key):
    m = load(folder / "samples.json")
    require(m["ema_updates"] == step and m["noise_seed"] == 1000 and m["noise_offset"] == 0 and
            m["num_samples"] == m["batch_size"] == 128 and m["atol"] == m["rtol"] == 1e-5 and
            m["dopri5_time_coordinate"] == "physical" and m["torchdiffeq_version"] == "0.2.5",
            f"Pilot protocol at {step} for {key}")
    if key.startswith("cfg-"):
        require(m["cfg_scale"] == int(key[-1]) and m["label_mode"] == "balanced", "Wrong labels")
    with np.load(folder / "samples.npz", allow_pickle=False) as z:
        images = z["images"]
    require(hashlib.sha256(images.tobytes()).hexdigest() == m["images_sha256"], "Invalid pixels")
    record = {k: v for k, v in m.items() if k not in ("samples", "checkpoint")}
    record.update(case=key, saturated=float(np.mean((images == 0) | (images == 255))))
    return record, images


def main():
    from scripts.fid_tfgan import feature_graph, features
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="<root>/<step>/<case>/samples.{json,npz}")
    parser.add_argument("--real", type=Path, required=True)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", nargs="+", type=int, choices=STEPS, default=STEPS)
    a = parser.parse_args()
    require(sha(a.graph) == GRAPH, "Unexpected Inception graph")
    real_digest = sha(a.real)
    if real_digest != REFERENCE_SHA:
        print("Local reference hash differs from the published run.")
    with np.load(a.real, allow_pickle=False) as z:
        require(str(z["model_sha256"]) == GRAPH, "Wrong features")
        reference = z["features"]
        require(reference.shape == (50000, 2048), "Expected the full training set")
        real = reference[:2048].astype(np.float64)
    rows = []
    blocks = []
    for step in a.steps:
        for c in KEYS:
            m, x = read(a.root / str(step) / c, step, c)
            rows.append(m)
            blocks.append(x)
    require(len({m["noise_sha256"] for m in rows}) == 1, "Unpaired pilots")
    fake = features(np.concatenate(blocks), feature_graph(a.graph), 64)
    rr = within(real)
    for row, x in zip(rows, np.split(fake.astype(np.float64), len(rows))):
        ff = within(x)
        rf = float(kernel(real, x).mean())
        row.update(fake_offdiagonal=ff, cross=rf, kid=rr + ff - 2*rf)
        print(row["ema_updates"], row["case"], round(row["kid"], 6), row["mean_nfe"])
    save(a.out, dict(real_n=len(real), real_selection="first 2048 training activations",
                     real_reference_sha256=real_digest, graph_sha256=GRAPH, real_offdiagonal=rr,
                     kernel="(1 + dot(x,y)/2048)^3", rows=rows))


if __name__ == "__main__":
    main()
