"""Audit conditioning with a ridge probe on the same frozen TF-GAN features.

Fit only on real training images. Report real test accuracy alongside
agreement with requested labels on generated images. This is a diagnostic,
not an oracle or a component of FID.
"""
import argparse
import json
from pathlib import Path
import pickle
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.paired_cifar10 import GRAPH, sha, save
from scripts.likelihood_shards import TEST_SHA

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog",
           "frog", "horse", "ship", "truck"]
REG = 1e-2


def fit(x, y):
    x = x.astype(np.float64)
    mu = x.mean(axis=0)
    std = x.std(axis=0).clip(min=1e-6)
    x -= mu
    x /= std
    gram = x.T @ x
    gram.flat[::len(gram)+1] += REG * len(x)
    w = np.linalg.solve(gram, x.T @ np.eye(10)[y])
    return w, mu, std


def predict(x, w, mu, std):
    return ((x.astype(np.float64) - mu) / std @ w).argmax(axis=1)


def measure(targets, predicted):
    n = len(targets)
    counts = np.bincount(10*targets.astype(np.int64)+predicted, minlength=100).reshape(10,10)
    if not np.all(counts.sum(1) == n // 10):
        raise ValueError("Expected balanced evaluation labels")
    return dict(n=n, accuracy=float(np.trace(counts) / n), confusion=counts.tolist(),
                per_class=(np.diag(counts) / counts.sum(1)).tolist())


def train(args):
    from scripts.fid_tfgan import feature_graph, features

    if sha(args.graph) != GRAPH:
        raise ValueError("Inception graph mismatch")
    with np.load(args.real, allow_pickle=False) as f:
        if str(f["model_sha256"]) != GRAPH or f["features"].shape != (50000, 2048):
            raise ValueError("Bad real reference")
        x = f["features"]
    labels = []
    cifar = args.cifar_root / "cifar-10-batches-py"
    for i in range(1, 6):
        with (cifar / f"data_batch_{i}").open("rb") as f:
            labels.extend(pickle.load(f, encoding="bytes")[b"labels"])
    y = np.asarray(labels)
    if not (np.bincount(y) == 5000).all():
        raise ValueError("Unexpected CIFAR-10 training labels")
    w, mu, std = fit(x, y)
    test = cifar / "test_batch"
    if sha(test) != TEST_SHA:
        raise ValueError("Unexpected test split")
    with test.open("rb") as f:
        data = pickle.load(f, encoding="bytes")
    images = data[b"data"].reshape(10000, 3, 32, 32).transpose(0, 2, 3, 1)
    test_x = features(images, feature_graph(args.graph), 64)
    metrics = measure(np.asarray(data[b"labels"]), predict(test_x, w, mu, std))
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "probe.npz", w=w, mu=mu, std=std)
    save(args.out / "test.json", dict(classes=CLASSES, test=metrics, regularization=REG,
                                     real_features_sha256=sha(args.real), graph_sha256=GRAPH,
                                     test_sha256=TEST_SHA))
    print("Test accuracy", metrics["accuracy"])


def evaluate(args):
    metrics = json.loads((args.out / "test.json").read_text())
    with np.load(args.out / "probe.npz", allow_pickle=False) as f:
        params = {k: f[k] for k in ("w", "mu", "std")}
    metrics["generated"] = {}
    outputs = []
    for k in (0, 1, 2):
        folder = args.root / f"cfg-{k}"
        meta = json.loads((folder / "record.json").read_text())
        if meta["cfg_scale"] != k or meta["reference_sha256"] != metrics["real_features_sha256"]:
            raise ValueError("Mismatched scale or reference")
        features = np.load(folder / "features.npy", allow_pickle=False)
        if features.shape != (50000, 2048) or not np.isfinite(features).all():
            raise ValueError("Unexpected generated features")
        labels = []
        for i in range(16):
            with np.load(folder / f"shard-{i:02d}" / "samples.npz", allow_pickle=False) as archive:
                labels.append(archive["labels"])
        y = np.concatenate(labels)
        np.testing.assert_array_equal(y, np.arange(len(y)) % 10)
        pred = predict(features, **params)
        metrics["generated"][str(k)] = measure(y, pred)
        outputs.append((y == pred).astype(np.int32))
        print(k, metrics["generated"][str(k)]["accuracy"])
    metrics["paired_differences_vs_0"] = {}
    for k in (1, 2):
        delta = outputs[k] - outputs[0]
        metrics["paired_differences_vs_0"][str(k)] = dict(
            increase=int((delta == 1).sum()), decrease=int((delta == -1).sum()),
            delta=float(delta.mean()), descriptive_se=float(delta.std(ddof=1) / np.sqrt(len(delta))))
    save(args.out / "class_probe.json", metrics)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("train", "evaluate"))
    p.add_argument("--cifar-root", type=Path, default=Path("data/cifar10"))
    p.add_argument("--real", type=Path, default=Path("outputs/real.npz"))
    p.add_argument("--graph", type=Path)
    p.add_argument("--root", type=Path, default=Path("outputs/extensions"))
    p.add_argument("--out", type=Path, default=Path("outputs/probe"))
    a = p.parse_args()
    if a.action == "train" and not a.graph:
        p.error("Supply --graph")
    (train if a.action == "train" else evaluate)(a)


if __name__ == "__main__":
    main()
