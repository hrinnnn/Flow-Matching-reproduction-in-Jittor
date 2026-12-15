"""30k matched evaluation of diffusion, class guidance and minibatch OT.

All models use the same PCG64 noise partition as scripts/paired_shards.py.
A score is computed once on concatenated samples, never averaged over FIDs.
"""
import argparse
import hashlib
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.paired_shards import (BATCH, PARTS, GRAPH, aggregate,
                                   check_images, check_part, load, require, save, sha)

REFERENCE_SHA = "5f929e0f7c4ca7cf056ef4a25f735d4fd9cf7c4651f85c56602aeaad685b7a9e"
# (checkpoint prefix, model objective, solver, fixed budget, CFG scale)
CASES = {
    "ddpm": ("ddpm", "ddpm", "dopri5", None, None),
    "sm": ("sm", "sm_dif", "dopri5", None, None),
    "control": ("control", "fm_ot", "dopri5", None, None),
    "mbot": ("mbot", "fm_ot", "dopri5", None, None),
    **{f"cfg-{k}": ("cfg", "fm_ot", "dopri5", None, k) for k in (0, 1, 2)},
    **{f"{key}-midpoint-{n}": (key, "fm_ot", "midpoint", n, None)
       for key in ("control", "mbot") for n in (4, 8)},
    "control-midpoint-16": ("control", "fm_ot", "midpoint", 16, None),
    "control-euler-16": ("control", "fm_ot", "euler", 16, None),
    "mbot-midpoint-16": ("mbot", "fm_ot", "midpoint", 16, None),
    "mbot-euler-16": ("mbot", "fm_ot", "euler", 16, None),
}


def snapshot(weights, key):
    return weights / f"{key}-ema-step-030000.pkl"


def config(key):
    yaml = "extension_" + key
    return ROOT / "configs" / (yaml + ".yaml")


def config_hash(key):
    # Ignore checkout-specific CRLF translation.
    return hashlib.sha256(config(key).read_text(encoding="utf8").encode("utf8")).hexdigest()


def validate_case(row, case, spec):
    key, method, solver, budget, scale = CASES[case]
    seed, offset, size = spec
    check_part(row, method, solver, budget, seed, offset, size, extended=True)
    require(row["case"] == case and row["config_sha256"] == config_hash(key), "Configuration drift")
    if scale is not None:
        require(row["cfg_scale"] == scale and row["label_mode"] == "balanced", "Unexpected guidance")
        ids = np.arange(offset, offset+size, dtype=np.int32) % 10
        require(np.bincount(ids, minlength=10).tolist() == row["label_counts"], "Unbalanced targets")
        require(hashlib.sha256(ids.tobytes()).hexdigest() == row["labels_sha256"], "Bad labels")
    else:
        require("label_mode" not in row, "Unexpected labels")
    if solver == "dopri5":
        cost = 2 if scale else 1
        for calls in row["nfe_by_batch"]:
            require(calls >= cost * 8 and (calls - 2*cost) % (6*cost) == 0, "Dopri5 NFE")
        require(all(n % cost == 0 for n in row["nfe_at_or_after_0p99_by_batch"]), "CFG tail")


def validate_images(part, row):
    check_images(part, row)
    if "labels_sha256" in row:
        with np.load(part / "samples.npz", allow_pickle=False) as data:
            require(hashlib.sha256(data["labels"].tobytes()).hexdigest() == row["labels_sha256"],
                    "Wrong stored labels")


def case_worker(args):
    case = args.case
    key, method, solver, budget, scale = CASES[case]
    pilot = args.action == "pilot"
    spec = (1000, 0, BATCH) if pilot else PARTS[args.part]
    seed, off, size = spec
    dest = args.root / case
    p = dest / ("pilot" if pilot else f"shard-{args.part:02d}")
    p.mkdir(parents=True, exist_ok=True)
    weights = snapshot(args.weights, key)
    digest = sha(weights)
    if not pilot:
        smoke = load(dest / "pilot" / "record.json")
        validate_case(smoke, case, (1000, 0, BATCH))
        require(smoke["checkpoint_sha256"] == digest, "Bad smoke checkpoint")
    if (p / "record.json").exists():
        row = load(p / "record.json")
        validate_case(row, case, spec)
        validate_images(p, row)
        require(row["checkpoint_sha256"] == digest, "Mixed weights")
        return
    cmd = [sys.executable, str(ROOT / "scripts/eval_cifar10.py"), "--use-cuda",
           "--config", str(config(key)), "--ema", "--expect-ema-updates", "30000",
           "--checkpoint", str(weights), "--solver", solver, "--time-coordinate", "physical",
           "--noise-seed", str(seed), "--noise-offset", str(off), "--batch-size", str(BATCH),
           "--num-samples", str(size), "--output", str(p / "samples.npz")]
    if scale is not None:
        cmd += ["--label-mode", "balanced", "--cfg-scale", str(scale)]
    if budget is None:
        cmd += ["--dopri5-backend", "torchdiffeq"]
    else:
        cmd += ["--nfe", str(budget)]
    with (p / "run.log").open("w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
    row = load(p / "samples.json")
    for k in ("samples", "checkpoint"):
        del row[k]
    row.update(case=case, checkpoint_sha256=digest, config_sha256=config_hash(key))
    validate_case(row, case, spec)
    validate_images(p, row)
    with np.load(p / "samples.npz", allow_pickle=False) as data:
        x = data["images"]
        row.update(channel_mean=x.mean(axis=(0, 1, 2)).tolist(), pixel_sd=float(x.std()),
                   saturated=float(np.mean((x == 0) | (x == 255))))
    require(row["pixel_sd"] > 0, "Images collapsed to a constant")
    if pilot and row["saturated"] > 0.8:
        raise ValueError("Inspect saturated pilot before proceeding")
    if pilot and row["mean_nfe"] / (2 if scale else 1) > 2000:
        # High VP cost is an experimental result. Never censor high-NFE batches.
        print("Expensive pilot, retaining all actual solver calls", flush=True)
    save(p / "record.json", row)
    print(case, p.name, row["mean_nfe"], row["saturated"], flush=True)


def collect(dest, case):
    key, method, solver, budget, scale = CASES[case]
    records = []
    files = []
    for i, spec in enumerate(PARTS):
        p = dest / f"shard-{i:02d}"
        row = load(p / "record.json")
        validate_case(row, case, spec)
        validate_images(p, row)
        files.append(str(p / "samples.npz"))
        records.append(row)
    require(len({x["checkpoint_sha256"] for x in records}) == 1, "Mixed weights")
    if scale is not None:
        require((np.sum([x["label_counts"] for x in records], axis=0) == 5000).all(), "Class totals")
    result = aggregate(records, method, solver, budget, extended=True)
    result.update(case=case, cfg_scale=scale, checkpoint_sha256=records[0]["checkpoint_sha256"],
                  parts=records, mean_rhs=result["mean_nfe"] / (2 if scale else 1),
                  saturated=sum(x["saturated"] * x["num_samples"] for x in records) / 50000)
    return files, result


def score(a):
    dest = a.root / a.case
    files, row = collect(dest, a.case)
    require(sha(a.graph) == GRAPH, "Unexpected graph")
    if sha(a.real) != REFERENCE_SHA:
        print("Real activations differ from published reference. Recording the local hash.", flush=True)
    command = [a.fid_python, str(ROOT / "scripts/fid_tfgan.py"), *files,
               "--graph", str(a.graph), "--real-activations", str(a.real),
               "--cifar-root", str(a.cifar_root), "--expected-samples", "50000",
               "--batch-size", "64", "--output", str(dest / "fid.json")]
    if row["cfg_scale"] is not None:
        command += ["--save-features", str(dest / "features.npy")]
    subprocess.run(command, check=True)
    score = load(dest / "fid.json")
    require(score["num_generated"] == score["num_real"] == 50000 and
            score["inception_sha256"] == GRAPH and math.isfinite(score["fid"]), "Bad FID")
    row.update(fid=score["fid"], score=score, reference_sha256=sha(a.real))
    save(dest / "record.json", row)
    print(a.case, row["mean_nfe"], row["fid"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["pilot", "worker", "score"])
    p.add_argument("--case", choices=list(CASES), required=True)
    p.add_argument("--part", choices=range(len(PARTS)), type=int)
    p.add_argument("--root", type=Path, default=Path("outputs/extensions"))
    p.add_argument("--weights", type=Path, default=Path("outputs/weights"))
    p.add_argument("--real", type=Path, default=Path("outputs/real.npz"))
    p.add_argument("--cifar-root", type=Path, default=Path("data/cifar10"))
    p.add_argument("--graph", type=Path)
    p.add_argument("--fid-python", default=sys.executable)
    a = p.parse_args()
    if a.action == "worker" and a.part is None:
        p.error("Supply --part in [0, 15]")
    if a.action == "score" and not a.graph:
        p.error("Supply --graph for TF-GAN")
    (score if a.action == "score" else case_worker)(a)


if __name__ == "__main__":
    main()
