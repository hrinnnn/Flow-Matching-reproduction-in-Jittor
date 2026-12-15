"""Package three complete likelihood reports without discarding per-image evidence."""
import argparse
import gzip
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.likelihood_shards import WEIGHTS, to_bpd, validate

PREFIXES = (1, 20, 50)


def estimates(logp):
    """Use the same images and nested sets of draws for every estimate."""
    if logp.ndim != 2 or logp.shape[0] != 50 or logp.shape[1] < 2:
        raise ValueError("Expected 50 draws and at least two images")
    result = {}
    for k in PREFIXES:
        bpd = to_bpd(logp[:k])
        result[str(k)] = dict(mean_bpd=float(bpd.mean()),
                              stderr_images=float(bpd.std(ddof=1) / math.sqrt(len(bpd))))
    return result


def summarize(report, method):
    if (report["method"], report["images"], report["draws"]) != (method, 10000, 50):
        raise ValueError("Expected a complete 10,000-image K=50 report")
    rows = report["rows"]
    if len(rows) != 50 * 157:
        raise ValueError("Expected 157 batches per draw, including the 16-image tail")
    for i, row in enumerate(rows):
        draw, batch = divmod(i, 157)
        start = batch * 64
        validate(row, method, draw, start, min(start + 64, 10000))
    logp = np.concatenate([r["logp"] for r in rows]).reshape(50, 10000)
    stats = estimates(logp)
    if not math.isclose(stats["50"]["mean_bpd"], report["mean_bpd"], abs_tol=1e-10):
        raise ValueError("Reported K=50 estimate differs from the raw data")
    return dict(images=10000, sha256=WEIGHTS[method], prefixes=stats,
                mean_nfe=report["mean_nfe"], gpu_seconds=report["gpu_seconds"],
                new_gpu_seconds=sum(r["seconds"] for r in rows if r["draw"] and r["start"] >= 512))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="Directory of aggregate JSON reports")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for key in WEIGHTS:
        name = f"{key}-bpd-10000-k50.json"
        raw = (args.input / name).read_bytes()
        summary[key] = summarize(json.loads(raw), key)
        (args.out / (name + ".gz")).write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))
    text = json.dumps(summary, allow_nan=False, indent=2) + "\n"
    (args.out / "bpd_full.json").write_bytes(text.encode("utf8"))
    print(text)


if __name__ == "__main__":
    main()
