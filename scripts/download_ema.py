"""Fetch named release assets and verify them before they are used as checkpoints."""
import argparse
import hashlib
from pathlib import Path
import re
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/releases/download"
TAGS = {"SHA256SUMS": "cifar10-weights-v1", "EXTENSION_SHA256SUMS": "cifar10-extensions-v1"}


def catalogue():
    items = {}
    for manifest, tag in TAGS.items():
        path = ROOT / "pretrained/cifar10" / manifest
        if not path.exists():
            raise FileNotFoundError(path)
        for line in path.read_text(encoding="utf8").splitlines():
            if not line.strip():
                continue
            digest, filename = line.split()
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("Malformed digest")
            if not re.fullmatch(r"[a-z_]+-ema-step-\d{6}\.pkl", filename) or filename in items:
                raise ValueError("Unexpected or duplicate file")
            items[filename] = (tag, digest)
    return items


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(4 << 20), b""):
            digest.update(buf)
    return digest.hexdigest()


def fetch(path, tag, expected, verify_only=False):
    if path.exists():
        if sha256(path) != expected:
            raise ValueError(f"{path} exists with a different SHA-256. It was left untouched.")
        print("verified", path)
        return
    if verify_only:
        raise FileNotFoundError(path)
    partial = path.with_suffix(".pkl.part")
    req = Request(f"{BASE}/{tag}/{path.name}", headers={"User-Agent": "Jittor-FM-CIFAR10"})
    size = partial.stat().st_size if partial.exists() else 0
    if size:
        if sha256(partial) == expected:
            partial.rename(path)
            print("verified", path)
            return
        req.add_header("Range", f"bytes={size}-")
    with urlopen(req, timeout=100) as response:
        if response.status == 206:
            if not response.headers.get("Content-Range", "").startswith(f"bytes {size}-"):
                raise ValueError("Wrong response range")
            mode = "ab"
        elif response.status == 200:
            mode = "wb"
        else:
            raise ValueError("Expected a release asset")
        with partial.open(mode) as f:
            for buf in iter(lambda: response.read(4 << 20), b""):
                f.write(buf)
    if sha256(partial) != expected:
        raise ValueError(f"SHA-256 check failed for {partial}. Do not load it.")
    if path.exists():
        raise FileExistsError(path)
    partial.rename(path)
    print("verified", path)


def main():
    items = catalogue()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="*", help="Exact filename(s) from --list")
    p.add_argument("--out", type=Path, default=ROOT / "outputs/weights")
    p.add_argument("--all", action="store_true", help="Fetch all EMA files, over 11 GiB")
    p.add_argument("--list", action="store_true")
    p.add_argument("--verify-only", action="store_true")
    a = p.parse_args()
    if a.list or not (a.names or a.all):
        for name, (tag, _) in items.items():
            print(name, tag)
        return
    if not set(a.names) <= items.keys():
        p.error("Unknown model. See --list")
    if a.names and a.all:
        p.error("Specify filenames or --all")
    if not a.verify_only:
        a.out.mkdir(parents=True, exist_ok=True)
    for name in items if a.all else a.names:
        fetch(a.out / name, *items[name], verify_only=a.verify_only)


if __name__ == "__main__":
    main()
