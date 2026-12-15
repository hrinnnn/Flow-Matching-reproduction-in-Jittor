"""Export a trusted Jittor EMA as an FP32 NumPy archive or a PyTorch state dict."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.convert_unet_weights import pytorch_from_jittor

REVISION = "11568d37f8d5a080e12aa7b5305d9c35ae07d136"
REFERENCE = {
    "nn.py": "7943211a2eb063d891984267272c9615b086049b9000d97e46ceeb4c73a04f99",
    "unet.py": "4888da830915ada9543622f4842f83e7b010cf16359585d9ad7ee7d3675a6a9a",
}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def export(checkpoint, archive, preset, expected_step):
    from jfm.models.unet import PRESETS, UNetModel
    from jfm.models.ema import EMA

    model = UNetModel.from_preset(preset, num_classes=None)
    ema = EMA(model, decay=0.9999)
    ema.load(str(checkpoint))
    step = int(ema.num_updates.item())
    if expected_step != step:
        raise ValueError(f"Expected update {expected_step}, got {step}")
    ema.copy_to_model()
    state = {k: v.numpy().copy() for k, v in model.named_parameters()}
    if any(v.dtype != np.float32 or not np.isfinite(v).all() for v in state.values()):
        raise ValueError("Missing or invalid FP32 parameters")
    meta = dict(checkpoint_sha256=sha256(checkpoint), step=step, preset=preset,
                kwargs=PRESETS[preset], keys=len(state), parameters=sum(x.size for x in state.values()))
    archive.parent.mkdir(parents=True, exist_ok=True)
    with archive.open("wb") as f:
        np.savez(f, metadata=json.dumps(meta), **state)
    print(json.dumps(meta))


def arrays(archive):
    with np.load(archive, allow_pickle=False) as f:
        meta = json.loads(str(f["metadata"]))
        state = {k: f[k] for k in f.files if k != "metadata"}
    return state, meta


def torch_model(reference, state, meta):
    import torch

    for name, expected in REFERENCE.items():
        path = reference / "models" / name
        if sha256(path) != expected:
            raise ValueError(f"Expected unmodified examples/image/models/{name} at {REVISION}")
    sys.path.insert(0, str(reference.resolve()))
    from models.unet import UNetModel

    with torch.device("meta"):
        model = UNetModel(**meta["kwargs"])
    mapped = pytorch_from_jittor(state, {k: v.shape for k, v in model.state_dict().items()})
    model.load_state_dict({k: torch.from_numpy(v) for k, v in mapped.items()}, strict=True, assign=True)
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--preset", default="cifar10_paper")
    p.add_argument("--step", type=int, default=30000)
    p.add_argument("--to-torch", type=Path, metavar="EXAMPLES_IMAGE",
                   help="Read a NumPy archive and write .pt using the reference model")
    a = p.parse_args()
    if a.to_torch:
        import torch
        model = torch_model(a.to_torch, *arrays(a.input))
        torch.save(model.state_dict(), a.output)
    else:
        export(a.input, a.output, a.preset, a.step)


if __name__ == "__main__":
    main()
