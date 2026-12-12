"""Run two same-schedule CIFAR-10 checkpoints with matched inputs. No training."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
GRAPH = "009d6814d1bc560d4e7b236e170e9b2d5ca6f4b57bd8037f6db05776204415c6"
METHODS = ("fm_ot", "fm_dif")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, x):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(x, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def cases(grid):
    if any(n <= 0 or n % 4 for n in grid) or len(grid) != len(set(grid)):
        raise ValueError("NFE budgets must be distinct positive multiples of four")
    return [("dopri5", None)] + [(s, n) for n in grid for s in ("euler", "midpoint", "rk4")]


def verify_models(root, step):
    hashes, train = {}, None
    for method in METHODS:
        d = root / method
        meta = load(d / "train_log.json")
        cfg = meta["config"].copy()
        if meta["checkpoint_step"] != step or cfg.pop("method") != method:
            raise ValueError(f"{method}: need its training log at step {step}")
        cfg.pop("eval", None)
        cfg["data"] = {k: v for k, v in cfg["data"].items() if k not in ("root", "download", "num_workers")}
        if train is not None and cfg != train:
            raise ValueError("Training configurations differ beyond the path")
        train = cfg
        hashes[method] = sha(d / f"ema-step-{step:06d}.pkl")
    if len(set(hashes.values())) != 2:
        raise ValueError("Both weight files are identical")
    if train["model"].get("num_classes") is not None or train["model"]["preset"] != "cifar10_paper":
        raise ValueError("Expected unconditional paper U-Nets")
    return hashes, train


def verify_result(log, score, method, solver, budget, samples, batch):
    if (log["num_samples"], log["batch_size"], log["method"], log["solver"]) != (samples, batch, method, solver):
        raise ValueError("Wrong sample metadata")
    if score["num_generated"] != samples or score["num_real"] != 50000 or score["inception_sha256"] != GRAPH:
        raise ValueError("Wrong FID protocol")
    if not math.isfinite(score["fid"]) or not log.get("noise_sha256"):
        raise ValueError("Missing FID or noise digest")
    if solver == "dopri5" and (log["dopri5_backend"] != "torchdiffeq" or
                              log["dopri5_time_coordinate"] != "physical" or
                              log["atol"] != 1e-5 or log["rtol"] != 1e-5):
        raise ValueError("Dopri5 must use physical time and both tolerances of 1e-5")
    nfe = log["nfe_by_batch"]
    if len(nfe) != math.ceil(samples / batch) or any(n <= 0 for n in nfe):
        raise ValueError("Incomplete NFE series")
    if budget is not None and any(n != budget for n in nfe):
        raise ValueError("Incorrect fixed-step cost")
    actual = sum(n * min(batch, samples - i * batch) for i, n in enumerate(nfe)) / samples
    if not math.isclose(actual, log["mean_nfe"], abs_tol=1e-9):
        raise ValueError("NFE must be weighted by batch size")
    return dict(method=method, solver=solver, budget=budget, nfe=actual, fid=score["fid"],
                sampling_seconds=log["sampling_seconds"], noise_sha256=log["noise_sha256"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("outputs/paired"))
    p.add_argument("--step", type=int, default=30000)
    p.add_argument("--samples", type=int, default=50000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--noise-seed", type=int, default=1000)
    p.add_argument("--graph", type=Path, default=Path("data/classify_image_graph_def.pb"))
    p.add_argument("--cifar-root", type=Path, default=Path("data/cifar10"))
    p.add_argument("--fid-python", default=sys.executable)
    p.add_argument("--grid", type=int, nargs="+", default=[])
    p.add_argument("--out", type=Path, default=Path("outputs/paired-eval"))
    p.add_argument("--dry-run", action="store_true", help="Show plan without loading weights or writing results")
    a = p.parse_args()
    if min(a.step, a.batch, a.samples, a.noise_seed + 1) < 1:
        p.error("Use positive sizes and a nonnegative seed")
    plan = cases(a.grid)
    if a.dry_run:
        print(json.dumps(dict(step=a.step, generated_per_case=a.samples, methods=METHODS,
                              solvers=plan, total_images=len(plan) * len(METHODS) * a.samples), indent=2))
        return
    if sha(a.graph) != GRAPH:
        raise ValueError("Unexpected TF Inception GraphDef")
    weights, cfg = verify_models(a.root, a.step)
    if a.out.exists() and any(a.out.iterdir()):
        p.error("Select a fresh output directory to avoid overwriting a run")
    a.out.mkdir(parents=True, exist_ok=True)
    cfg["data"]["root"] = str(a.cifar_root)
    cfg["eval"] = dict(atol=1.e-5, rtol=1.e-5, batch_size=a.batch, num_samples=a.samples,
                       solver="dopri5", dopri5_backend="torchdiffeq", dopri5_time_coordinate="physical")
    config = a.out / "shared.json"  # JSON is valid YAML
    save(config, cfg)
    report = dict(step=a.step, generated_per_case=a.samples, batch=a.batch, noise_seed=a.noise_seed,
                  checkpoints_sha256=weights, graph_sha256=GRAPH, complete=False, rows=[])
    common = [a.fid_python, str(HERE / "fid_tfgan.py"), "--graph", str(a.graph),
              "--real-activations", str(a.out / "real.npz"), "--cifar-root", str(a.cifar_root)]
    # Fail before expensive sampling if the reference images or TensorFlow environment are missing.
    subprocess.run(common, check=True)
    for solver, budget in plan:
        for method in METHODS:
            dest = a.out / f"{method}-{solver}-{budget or 'adaptive'}"
            dest.mkdir()
            ema = a.root / method / f"ema-step-{a.step:06d}.pkl"
            cmd = [sys.executable, str(HERE / "eval_cifar10.py"), "--config", str(config),
                   "--checkpoint", str(ema), "--ema", "--expect-ema-updates", str(a.step),
                   "--method", method, "--use-cuda", "--solver", solver,
                   "--noise-seed", str(a.noise_seed), "--output", str(dest / "samples.npz")]
            if budget is not None:
                cmd.extend(["--nfe", str(budget)])
            subprocess.run(cmd, check=True)
            subprocess.run(common + [str(dest / "samples.npz"), "--expected-samples", str(a.samples),
                                     "--output", str(dest / "fid.json")], check=True)
            row = verify_result(load(dest / "samples.json"), load(dest / "fid.json"), method, solver,
                                budget, a.samples, a.batch)
            if report["rows"] and row["noise_sha256"] != report["rows"][0]["noise_sha256"]:
                raise ValueError("Input noises differ across runs")
            report["rows"].append(row)
            save(a.out / "paired.json", report)
    report["complete"] = True
    save(a.out / "paired.json", report)


if __name__ == "__main__":
    main()
