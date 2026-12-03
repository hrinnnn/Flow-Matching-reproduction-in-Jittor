"""Compute FID for eval_cifar10.py's uint8 sample archive."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pytorch_fid.fid_score import calculate_frechet_distance
from pytorch_fid.inception import InceptionV3
from torchvision.datasets import CIFAR10


@torch.inference_mode()
def feature_stats(images, model, batch_size, device):
    features = []
    if images.ndim != 4 or images.shape[1:] != (32, 32, 3) or images.dtype != np.uint8:
        raise ValueError("Expected uint8 CIFAR-10 images with shape [N, 32, 32, 3].")
    for start in range(0, len(images), batch_size):
        batch = torch.from_numpy(images[start : start + batch_size])
        batch = batch.permute(0, 3, 1, 2).to(device=device, dtype=torch.float32).div_(255)
        features.append(model(batch)[0].flatten(1).cpu().numpy())
    feats = np.concatenate(features)
    if not np.isfinite(feats).all():
        raise ValueError("Inception produced non-finite features.")
    return feats.mean(axis=0, dtype=np.float64), np.cov(feats, rowvar=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", nargs="+", type=Path)
    parser.add_argument("--cifar-root", required=True)
    parser.add_argument("--real-stats", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    block = InceptionV3.BLOCK_INDEX_BY_DIM[2048]
    model = InceptionV3([block]).to(args.device).eval()
    if args.real_stats.exists():
        with np.load(args.real_stats) as stats:
            mu_real, cov_real = stats["mu"], stats["sigma"]
    else:
        real = CIFAR10(args.cifar_root, train=True, download=False).data
        mu_real, cov_real = feature_stats(real, model, args.batch_size, args.device)
        args.real_stats.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.real_stats, mu=mu_real, sigma=cov_real)
    for sample_file in args.samples:
        with np.load(sample_file, allow_pickle=False) as data:
            images = data["images"]
        if len(images) < 2:
            raise ValueError("FID requires at least two samples.")
        mu_fake, cov_fake = feature_stats(images, model, args.batch_size, args.device)
        fid = float(calculate_frechet_distance(mu_real, cov_real, mu_fake, cov_fake))
        if not np.isfinite(fid):
            raise ValueError("Computed FID is not finite.")
        result = {
            "fid": fid,
            "features": "pytorch-fid 0.3.0, FID Inception v3 pool3 (2048)",
            "reference": "CIFAR-10 training split (50000 images)",
            "num_generated": len(images),
            "samples": sample_file.name,
        }
        sample_file.with_suffix(".fid.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        grid = Image.new("RGB", (32 * 8, 32 * 8))
        for i, image in enumerate(images[:64]):
            grid.paste(Image.fromarray(image), (32 * (i % 8), 32 * (i // 8)))
        grid.save(sample_file.with_suffix(".grid.png"))
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
