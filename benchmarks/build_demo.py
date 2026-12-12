"""Build a standalone, offline viewer from the measured 50k rows and previews."""
import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"


def read(name):
    return json.loads((EVIDENCE / name).read_text(encoding="utf8"))


def mosaic(a):
    if a.shape != (24, 32, 32, 3) or a.dtype != np.uint8:
        raise ValueError("Expected the first 24 uint8 images in generation order")
    grid = np.full((98, 263, 3), 246, np.uint8)
    for i, x in enumerate(a):
        r, c = divmod(i, 8)
        grid[r * 33:r * 33 + 32, c * 33:c * 33 + 32] = x
    stream = io.BytesIO()
    Image.fromarray(grid).save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def build(out):
    rows = read("paired_30000.json")["rows"]
    time_rows = read("time_391000.json")["rows"]
    data = {}
    with np.load(EVIDENCE / "paired_examples.npz", allow_pickle=False) as examples:
        for r in rows:
            key = r["solver"] + str(r["budget"] or "") + "_" + r["method"]
            data[key] = dict(fid=r["fid"], nfe=r["mean_nfe"], tail=r["tail_nfe"], seconds=r["sampler_gpu_seconds"] / 50,
                             wall=r["wall_seconds"], image=mosaic(examples[key]))
        for r in time_rows:
            key = r["coordinate"]
            data[key] = dict(fid=r["fid"], nfe=r["nfe"], wall=r["wall_seconds"], image=mosaic(examples[key]))
    if len(data) != 22:
        raise ValueError("Incomplete evidence")
    template = (HERE / "viewer.template.html").read_text(encoding="utf8")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(template.replace("__MEASURED_ROWS__", json.dumps(data, allow_nan=False)), encoding="utf8")
    print(out, out.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE.parent / "outputs" / "viewer.html")
    build(p.parse_args().out)
