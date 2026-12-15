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


def strip(a):
    """Actual solver states in chronological order. No interpolation."""
    if a.shape != (6, 32, 32, 3) or a.dtype != np.uint8:
        raise ValueError("Expected six trajectory frames")
    buf = io.BytesIO()
    img = np.full((32, 197, 3), 246, np.uint8)
    for i, frame in enumerate(a):
        img[:, i*33:i*33+32] = frame
    Image.fromarray(img).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def extensions():
    ext = EVIDENCE / "extensions"
    rows = read("extensions/sampling.json")
    samples = {}
    with np.load(ext / "examples.npz", allow_pickle=False) as z:
        for r in rows:
            case = r["case"]
            samples[case] = dict(image=mosaic(z[case]), fid=r["fid"], nfe=r["mean_nfe"],
                                 seconds=r["sampler_gpu_seconds"]/50, tail=r["tail_nfe"])
    if len(samples) != 15:
        raise ValueError("Missing extension results")
    with np.load(ext / "trajectories.npz", allow_pickle=False) as z:
        for key in z.files:
            if key == "fm_dif":
                continue
            x = z[key]
            samples[key]["frames"] = [strip(x[:, i]) for i in range(x.shape[1])]
    probe = read("extensions/class_probe.json")
    profile = read("extensions/profile.json")["runs"]
    times = {k: [v["times"][p]["median_ms"] for p in ("forward", "train", "euler16")]
             for k, v in profile.items()}
    likelihood = read("extensions/bpd_full.json")
    bpd = {key: [likelihood[key]["prefixes"][k]["mean_bpd"] for k in ("1", "20", "50")]
           for key in ("fm_ot", "fm_dif", "fm_dif_391k")}
    return dict(samples=samples, times=times, bpd=bpd, test=probe["test"]["accuracy"],
                agreement=[probe["generated"][str(i)]["accuracy"] for i in range(3)])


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
    template = template.replace("__EXTENSIONS__", json.dumps(extensions(), allow_nan=False))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(template.replace("__MEASURED_ROWS__", json.dumps(data, allow_nan=False)), encoding="utf8")
    print(out, out.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE.parent / "outputs" / "viewer.html")
    build(p.parse_args().out)
