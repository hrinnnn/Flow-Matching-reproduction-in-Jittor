"""Rescore saved CIFAR-10 samples with TensorFlow's public TF-GAN v1.12 graph."""

import argparse
import hashlib
import json
import math
import runpy
import tarfile
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_gan as tfgan


GRAPH_NAME = "inceptionv1_for_inception_score.pb"
ARCHIVE_NAME = "frozen_inception_v1_2015_12_05.tar.gz"
ARCHIVE_URL = "https://storage.googleapis.com/download.tensorflow.org/models/" + ARCHIVE_NAME
PROTOCOL_SOURCE = (
    "https://github.com/tensorflow/tensorflow/blob/v1.12.0/"
    "tensorflow/contrib/gan/python/eval/python/classifier_metrics_impl.py"
)


def legacy_model(archive_path):
    with tarfile.open(archive_path, "r:*") as archive:
        member, = (
            member for member in archive.getmembers()
            if member.isfile() and Path(member.name).name == GRAPH_NAME
        )
        with archive.extractfile(member) as file:
            graph_bytes = file.read()

    graph = tf.Graph()
    definition = tf.compat.v1.GraphDef.FromString(graph_bytes)
    with graph.as_default():
        pixels = tf.compat.v1.placeholder(tf.float32, (None, 32, 32, 3))
        # TF-GAN v1.12 preprocess_image uses the legacy bilinear resize.
        resized = tf.compat.v1.image.resize_bilinear(pixels, (299, 299))
        normalized = (resized - 128.0) / 128.0
        pool, = tf.import_graph_def(
            definition, input_map={"Mul:0": normalized}, return_elements=["pool_3:0"]
        )
    return (graph, pixels, pool), hashlib.sha256(graph_bytes).hexdigest()


def read_samples(folder):
    with np.load(folder / "samples.npz", allow_pickle=False) as archive:
        images = archive["images"]
    if images.dtype != np.uint8 or images.shape != (50000, 32, 32, 3):
        raise ValueError(f"Expected 50,000 uint8 CIFAR-10 images in {folder}")
    return images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation_dir", type=Path)
    parser.add_argument("--cifar-root", type=Path, required=True)
    parser.add_argument("--original-graph", type=Path, required=True)
    parser.add_argument("--legacy-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--probe-only", action="store_true")
    args = parser.parse_args()
    utilities = runpy.run_path(str(Path(__file__).with_name("fid_tfgan.py")))
    features = utilities["features"]
    original_graph = args.original_graph
    legacy, legacy_sha = legacy_model(args.legacy_archive)
    real_images = utilities["dataset_images"](args.cifar_root)
    evaluation = args.evaluation_dir
    sample_root = evaluation / "50000/full"

    probe = np.concatenate(
        (
            real_images[:32],
            read_samples(sample_root / "fm_ot")[:16].copy(),
            read_samples(sample_root / "fm_dif")[:16].copy(),
        )
    )
    baseline_probe = features(probe, utilities["feature_graph"](original_graph), len(probe))
    legacy_probe = features(probe, legacy, len(probe))
    difference = np.abs(baseline_probe - legacy_probe)
    report = {
        "public_protocol_source": PROTOCOL_SOURCE,
        "legacy_graph_archive": ARCHIVE_URL,
        "legacy_graph_member": GRAPH_NAME,
        "legacy_graph_sha256": legacy_sha,
        "original_graph_sha256": hashlib.sha256(original_graph.read_bytes()).hexdigest(),
        "reference": "CIFAR-10 training split",
        "num_real": len(real_images),
        "resize": "legacy TensorFlow bilinear, 299 x 299, align_corners=False",
        "scale": "(pixel - 128) / 128",
        "features": "pool_3",
        "distance": "tfgan.eval.frechet_classifier_distance_from_activations",
        "tensorflow_version": tf.__version__,
        "tensorflow_gan_version": tfgan.__version__,
        "probe_feature_comparison": {
            "num_images": len(probe),
            "max_abs_diff": float(difference.max()),
            "mean_abs_diff": float(difference.mean()),
        },
    }
    print(json.dumps(report, indent=2), flush=True)
    if args.probe_only:
        return

    real = features(real_images, legacy, 64)
    with np.load(evaluation / "real_activations.npz", allow_pickle=False) as reference:
        original_real = reference["features"]
    real_difference = np.abs(real - original_real)
    report["real_feature_comparison"] = {
        "max_abs_diff": float(real_difference.max()),
        "mean_abs_diff": float(real_difference.mean()),
    }
    del real_difference, original_real
    results = {}
    for method in ("fm_ot", "fm_dif"):
        folder = sample_root / method
        generated = features(read_samples(folder), legacy, 64)
        with tf.device("/CPU:0"):
            fid = float(tfgan.eval.frechet_classifier_distance_from_activations(real, generated).numpy())
        if not math.isfinite(fid):
            raise ValueError(f"Nonfinite FID for {method}")
        previous = json.loads((folder / "fid.tf.json").read_text(encoding="utf-8"))["fid"]
        results[method] = {
            "num_generated": len(generated),
            "fid_legacy_tfgan": fid,
            "fid_previously_reported": previous,
            "difference": fid - previous,
        }
        del generated
        print(f"{method}: {fid:.8f}", flush=True)
    report["results"] = results
    destination = args.output
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)


if __name__ == "__main__":
    main()
