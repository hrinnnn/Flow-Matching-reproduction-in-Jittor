"""Optional shared-directory scheduler for extension_shards.py.

Use one process per assigned GPU. A worker claims a single task atomically,
executes it in a child process, then looks for more work. Failed jobs keep a
diagnostic and block dependent jobs until retried. See the experiment guide.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from scripts.extension_shards import CASES, PARTS, snapshot


def ready(weights, key, require_manifest):
    f = snapshot(weights, key)
    return f.is_file() and (not require_manifest or f.with_suffix(".pkl.sha256").is_file())


def tasks(a):
    """Yield only ready tasks. Pilots and complete-row scores run first."""
    cases = [c for c in a.cases if ready(a.weights, CASES[c][0], a.require_manifest)]
    sampled = []
    for case in cases:
        folder = a.root / case
        if (folder / "record.json").is_file():
            continue
        if not (folder / "pilot/record.json").is_file():
            yield case, "pilot", None
        elif all((folder / f"shard-{i:02d}/record.json").is_file() for i in range(len(PARTS))):
            yield case, "score", None
        else:
            sampled.append(case)
    if a.visuals:
        for case in cases:
            if CASES[case][2] == "dopri5" and not (a.visuals / f"{case}.json").is_file():
                yield case, "trajectory", None
    for i in range(len(PARTS)):
        for case in sampled:
            record = a.root / case / f"shard-{i:02d}/record.json"
            if not record.is_file():
                yield case, "worker", i


def command(a, case, action, part):
    if action == "trajectory":
        return [sys.executable, str(HERE / "extension_visuals.py"), "--case", case,
                "--weights", str(a.weights), "--out", str(a.visuals)]
    cmd = [sys.executable, str(HERE / "extension_shards.py"), action, "--case", case,
           "--weights", str(a.weights), "--root", str(a.root)]
    if part is not None:
        cmd += ["--part", str(part)]
    if action == "score":
        cmd += ["--graph", str(a.graph), "--real", str(a.real),
                "--fid-python", a.fid_python, "--cifar-root", str(a.cifar_root)]
    return cmd


def completed(a):
    for c in a.cases:
        if not (a.root / c / "record.json").is_file():
            return False
        if a.visuals and CASES[c][2] == "dopri5" and not (a.visuals / f"{c}.json").is_file():
            return False
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("outputs/extensions"))
    p.add_argument("--weights", type=Path, default=Path("outputs/weights"))
    p.add_argument("--visuals", type=Path)
    p.add_argument("--cases", choices=CASES, nargs="+", default=list(CASES))
    p.add_argument("--require-manifest", action="store_true")
    p.add_argument("--graph", type=Path, required=True)
    p.add_argument("--real", type=Path, required=True)
    p.add_argument("--fid-python", required=True)
    p.add_argument("--cifar-root", type=Path, default=Path("data/cifar10"))
    p.add_argument("--one", action="store_true", help="Exit after one job, 75 if no work is ready")
    a = p.parse_args()
    locks = a.root / "jobs"
    locks.mkdir(parents=True, exist_ok=True)
    while not completed(a):
        for case, action, part in tasks(a):
            name = case + "-" + action + ("" if part is None else f"-{part:02d}")
            job = locks / name
            try:
                job.mkdir()
            except FileExistsError:
                continue
            if (case, action, part) not in tasks(a):
                continue
            print(time.strftime("%H:%M:%S"), name, "start", flush=True)
            env = os.environ.copy()
            if action == "score":
                env["PYTHONPATH"] = str(HERE.parent)
                env.update(TF_NUM_INTEROP_THREADS="2", TF_NUM_INTRAOP_THREADS="4", TF_CPP_MIN_LOG_LEVEL="2")
            start = time.time()
            with (job / "run.log").open("w") as f:
                r = subprocess.run(command(a, case, action, part), stdout=f, stderr=subprocess.STDOUT, env=env)
            (job / "duration").write_text(str(time.time()-start))
            if r.returncode:
                (job / "failed").write_text(str(r.returncode))
                print("Failed", name, (job / "run.log").read_text()[-500:], flush=True)
                return 1
            (job / "done").write_text(str(int(time.time())))
            print(time.strftime("%H:%M:%S"), name, "done", flush=True)
            if a.one:
                return 0
            break
        else:
            if a.one:
                return 75
            if any(locks.glob("*/failed")):
                print("No runnable tasks. Check failed jobs.", file=sys.stderr)
                return 1
            if not all(ready(a.weights, CASES[c][0], a.require_manifest) for c in a.cases):
                print("One or more input checkpoints are absent.", file=sys.stderr)
                return 1
            time.sleep(25)
    return 0


if __name__ == "__main__":
    sys.exit(main())
