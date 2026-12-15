"""Offline evidence checks. Requires NumPy. No checkpoints or GPU needed."""
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from scripts.download_ema import catalogue
from scripts.extension_shards import (CASES, GRAPH, PARTS, REFERENCE_SHA, aggregate, load,
                                       require, snapshot, validate_case)
from scripts.likelihood_shards import (WEIGHTS, checkpoint_name, to_bpd,
                                       validate as validate_bpd)

E = HERE / "evidence/extensions"


def close(value, wanted):
    require(math.isfinite(wanted) and math.isclose(value, wanted, abs_tol=1e-8, rel_tol=1e-10),
            f"Inconsistent measurement: {value} vs {wanted}")


def verify_likelihood():
    matching = {}
    table = load(E / "bpd_full.json")
    require(set(table) == set(WEIGHTS), "Missing BPD checkpoint")
    for method in WEIGHTS:
        for n, draws in ((10000, 1), (512, 50), (10000, 50)):
            path = E / f"{method}-bpd-{n}-k{draws}.json"
            if n == 10000 and draws == 50:
                with gzip.open(str(path) + ".gz", "rt", encoding="utf8") as f:
                    d = json.load(f)
            else:
                d = load(path)
            require((d["method"], d["draws"], d["images"]) == (method, draws, n), "BPD coverage")
            parts = d["rows"]
            stride = math.ceil(n / 64)
            require(len(parts) == stride * draws, "Missing likelihood items")
            calls = 0
            for i, p in enumerate(parts):
                k, part = divmod(i, stride)
                lo, hi = 64 * part, min(64 * (part + 1), n)
                validate_bpd(p, method, k, lo, hi)
                require(0 < p["seconds"] < math.inf and p["nfe"] % 6 == 2, "Invalid likelihood solve")
                key = k, lo, hi
                digest = p["noise_sha256"]
                require(len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)
                        and digest == matching.setdefault(key, digest), "Unpaired BPD")
                calls += p["nfe"] * (hi - lo)
            logp = np.concatenate([r["logp"] for r in parts]).reshape(draws, n)
            value = to_bpd(logp)
            close(d["mean_bpd"], float(value.mean()))
            close(d["stderr_images"], float(value.std(ddof=1) / math.sqrt(n)))
            close(d["mean_nfe"], calls / (draws * n))
            close(d["gpu_seconds"], sum(p["seconds"] for p in parts))
            if draws == 1:
                first = parts
            elif n == 512:
                subset = parts
            else:
                # Each overlap is exactly one original solve, including its noise, NFE and timing.
                require(first == parts[:stride], "The 10k K=1 record was changed")
                require(subset == [p for p in parts if p["end"] <= 512], "The 512 K=50 record was changed")
                summary = table[method]
                require(summary["images"] == n and summary["sha256"] == WEIGHTS[method],
                        "BPD summary references the wrong data")
                close(summary["mean_nfe"], d["mean_nfe"])
                close(summary["gpu_seconds"], d["gpu_seconds"])
                close(summary["new_gpu_seconds"], sum(p["seconds"] for p in parts
                                                   if p["draw"] >= 1 and p["start"] >= 512))
                require(set(summary["prefixes"]) == {"1", "20", "50"}, "BPD prefix coverage")
                for count in (1, 20, 50):
                    # Independent, max-shifted evaluation of log(mean(exp(logp))) for each image.
                    prefix = logp[:count]
                    maxima = prefix.max(axis=0)
                    iw = maxima + np.log(np.exp(prefix - maxima).mean(axis=0))
                    score = 7 - iw / (3072 * math.log(2))
                    np.testing.assert_allclose(score, to_bpd(prefix), atol=1e-10, rtol=0)
                    row = summary["prefixes"][str(count)]
                    close(row["mean_bpd"], float(score.mean()))
                    close(row["stderr_images"], float(score.std(ddof=1) / math.sqrt(n)))
                    print(f"{method:12s} test={n:5d} K={count:2d} BPD={score.mean():.5f}")
    require(len(matching) == 50 * 157, "Expected 50 draws and 157 batches per draw")


def verify_profile():
    d = load(E / "profile.json")
    j, p = (d["runs"][k] for k in ("jittor", "pytorch"))
    for k in ("gpu", "batch", "warmups", "repeats", "checkpoint", "precision", "tf32", "input_sha256"):
        require(j[k] == p[k], k)
    require(j["checkpoint"]["checkpoint_sha256"] == WEIGHTS["fm_ot"] and j["batch"] == 64
            and j["precision"] == "FP32" and not j["tf32"], "Profile protocol")
    for run in (j, p):
        for phase in ("forward", "euler16", "train"):
            t = run["times"][phase]
            series = t["repeat_ms"]
            require(len(series) == 25 and len(t["warmup_ms"]) == 5, "Bad repetition count")
            require(min(series) > 0 and run["memory"][phase]["samples"] > 0, "No timing or memory")
            close(t["median_ms"], float(np.median(series)))
            close(t["images_per_second"], 64000/t["median_ms"])
            close(t["p10_ms"], float(np.percentile(series, 10)))
            close(t["p90_ms"], float(np.percentile(series, 90)))
            require(d["parity"][phase]["rel_l2"] < 1e-3, "Backend outputs diverge")
    back = load(E / "roundtrip.json")
    require(back["checkpoint"] == WEIGHTS["fm_ot"] and back["max_abs"] == 0 and
            back["parameters"] == j["checkpoint"]["parameters"] and
            back["equal_tensors"] == j["checkpoint"]["keys"], "Conversion parity")
    print("Profile medians, throughput and parity checks passed")


def verify_training(items):
    d = load(E / "training.json")
    expected = {v[0] for v in CASES.values()}
    require(set(d) == expected, "Incomplete training histories")
    for k, v in d.items():
        train = v["config"]["train"]
        require(train["batch_size"] == 64 and train["accum_steps"] == 4 and
                train["iterations"] == 391000 and train["warmup_steps"] == 45000, "Wrong schedule")
        require(v["checkpoint_step"] == 30000 and v["resume_at"] == 8 and
                v["seconds_after_resume"] > 0, "Wrong checkpoint")
        require(v["checkpoint_sha256"] == items[snapshot(Path("."), k).name][1], "Training SHA")
        steps = [r["step"] for r in v["history"]]
        require(steps == [1, 8] + list(range(100, 30001, 100)), f"{k} incomplete history")
        for r in v["history"]:
            require(np.isfinite(r["loss"]) and r["loss"] >= 0, "Invalid training loss")
            close(r["lr"], 1.e-8 + (5.e-4-1.e-8) * r["step"] / 45000)
    a, b = d["control"]["config"], d["mbot"]["config"]
    require((a["path"].pop("coupling"), b["path"].pop("coupling")) == ("independent", "minibatch")
            and a == b, "OT control drift")
    c = load(E / "coupling.json")
    cost = np.asarray(c["paired_costs"])
    require(cost.shape == (156, 2) and (cost[:, 0] >= cost[:, 1]).all(), "Pairing")
    close(c["relative_reduction"], 1 - cost[:, 1].mean()/cost[:, 0].mean())
    close(c["baseline"], cost[:, 0].mean())
    close(c["minibatch_ot"], cost[:, 1].mean())


def verify_sampling(items):
    d = load(E / "sampling.json")
    original = load(HERE / "evidence/paired_30000.json")["rows"][0]["parts"]
    require({r["case"] for r in d} == set(CASES) and len(d) == len(CASES), "Missing sample rows")
    for row in d:
        c = row["case"]
        key, method, solver, budget, scale = CASES[c]
        require((row["method"], row["solver"], row["budget"], row["cfg_scale"]) ==
                (method, solver, budget, scale), "Unexpected model or solver")
        digest = items[snapshot(Path("."), key).name][1]
        require(row["checkpoint_sha256"] == digest, "Wrong weights")
        for i, (p, spec) in enumerate(zip(row["parts"], PARTS)):
            validate_case(p, c, spec)
            require(p["checkpoint_sha256"] == digest, "Mixed checkpoints")
            require(p["noise_sha256"] == original[i]["noise_sha256"], "Unpaired noise")
        audit = aggregate(row["parts"], method, solver, budget, extended=True)
        for k in ("mean_nfe", "generated", "batches", "sampler_gpu_seconds", "images_per_gpu_second"):
            close(audit[k], row[k])
        close(row["mean_rhs"], row["mean_nfe"]/(2 if scale else 1))
        if budget is None:
            close(audit["tail_nfe"], row["tail_nfe"])
        fid = row["score"]
        require(row["reference_sha256"] == REFERENCE_SHA and fid["inception_sha256"] == GRAPH
                and fid["num_real"] == fid["num_generated"] == 50000, "FID protocol")
        close(fid["fid"], row["fid"])
        print(f"{c:20s}  FID={row['fid']:.4f}  NFE={row['mean_nfe']:.2f}")
    probe = load(E / "class_probe.json")
    require(probe["graph_sha256"] == GRAPH and probe["real_features_sha256"] == REFERENCE_SHA
            and set(probe["generated"]) == {"0", "1", "2"}, "Probe inputs")
    for k, row in probe["paired_differences_vs_0"].items():
        close(row["delta"], probe["generated"][k]["accuracy"]-probe["generated"]["0"]["accuracy"])
        close(row["delta"], (row["increase"]-row["decrease"])/50000)
    for k, x in [("test", probe["test"]), *probe["generated"].items()]:
        conf = np.array(x["confusion"])
        count = 10000 if k == "test" else 50000
        require(conf.shape == (10, 10) and (conf.sum(1) == count//10).all(), "Class totals")
        close(float(np.trace(conf)/count), x["accuracy"])


def verify_frames(items):
    info = load(E / "trajectories.json")
    with np.load(E / "trajectories.npz", allow_pickle=False) as z:
        require(len(info) == len(z.files) == 8, "Incomplete progressions")
        for case, v in info.items():
            key = "fm_dif" if case == "fm_dif" else CASES[case][0]
            require(v["checkpoint_sha256"] == items[snapshot(Path("."), key).name][1], "Image weights")
            require(hashlib.sha256(z[case].tobytes()).hexdigest() == v["pixels_sha256"], "Frame hash")
            base = z["control"][0]
            if case.startswith("cfg-"):
                base = np.repeat(base[:3], 10, axis=0)
            np.testing.assert_array_equal(z[case][0], base)


def verify_diagnostics(items):
    from scripts.pilot_kid import KEYS, STEPS
    from scripts.extension_shards import config_hash
    p = load(E / "pilot.json")
    require(p["real_reference_sha256"] == REFERENCE_SHA and p["graph_sha256"] == GRAPH
            and p["real_n"] == 2048, "KID reference")
    expected = [(s, k) for s in STEPS for k in KEYS]
    require([(r["ema_updates"], r["case"]) for r in p["rows"]] == expected, "Pilot coverage")
    require(len({r["noise_sha256"] for r in p["rows"]}) == 1, "Pilot seeds")
    for r in p["rows"]:
        k, method, _, _, scale = CASES[r["case"]]
        require(r["method"] == method and r.get("cfg_scale") == scale and r["num_samples"] == 128
                and r["noise_seed"] == 1000 and r["noise_offset"] == 0, "Pilot inputs")
        require(r["atol"] == r["rtol"] == 1e-5 and r["dopri5_time_coordinate"] == "physical"
                and r["solver"] == "dopri5" and r["torchdiffeq_version"] == "0.2.5",
                "Pilot settings")
        close(r["kid"], p["real_offdiagonal"] + r["fake_offdiagonal"] - 2*r["cross"])
        close(r["mean_nfe"], r["nfe_by_batch"][0])
        close(r["mean_nfe_at_or_after_0p99"], r["nfe_at_or_after_0p99_by_batch"][0])
    for fn in ("adaptive_trace", "trace_repeat"):
        traces = load(E / (fn + ".json"))
        require({t["method"] for t in traces} == {"sm_dif", "ddpm"}, "Trace coverage")
        for t in traces:
            key = "sm" if t["method"] == "sm_dif" else "ddpm"
            require(t["config_sha256"] == config_hash(key) and t["samples"] == 128 and
                    t["noise_sha256"] == p["rows"][0]["noise_sha256"] and
                    t["atol"] == t["rtol"] == 1.e-5 and t["t_end"] == .99999, "Trace protocol")
            if t["updates"] == 30000:
                require(t["checkpoint_sha256"] == items[snapshot(Path("."), key).name][1], "Trace EMA")
            bins = t["bins"]
            require(sum(r["calls"] for r in bins) == t["nfe"] == 2 + 6*(t["accepted"]+t["rejected"]),
                    "Trace NFE")
            for k in ("accepted", "rejected"):
                require(sum(r[k] for r in bins) == t[k], "Trace step counts")
            if fn == "adaptive_trace":
                for r in bins:
                    if r["accepted"]+r["rejected"]:
                        require(0 <= r["median_max_image_error_share"] <= 1, "Image error share")
    with np.load(E / "examples.npz", allow_pickle=False) as data:
        require(set(data.files) == set(CASES), "Preview cases")
        for row in load(E / "sampling.json"):
            pixels = data[row["case"]]
            require(pixels.shape == (24, 32, 32, 3) and pixels.dtype == np.uint8 and
                    hashlib.sha256(pixels.tobytes()).hexdigest() == row["first_24_sha256"],
                    "Preview hash")
    print("Pilot, trajectory cost and preview checks passed")


def main():
    items = catalogue()
    for k, digest in WEIGHTS.items():
        require(items[checkpoint_name(k)][1] == digest, "BPD checkpoint")
    verify_profile()
    verify_training(items)
    verify_likelihood()
    verify_sampling(items)
    verify_frames(items)
    verify_diagnostics(items)
    print("All extension records passed. Recompute FID from generated images to check feature extraction.")


if __name__ == "__main__":
    main()
