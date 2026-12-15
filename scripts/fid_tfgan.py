"""Evaluate generated CIFAR-10 samples with TensorFlow Inception and TF-GAN FID.

The original Inception GraphDef uses the pixel input and pool_3 output
documented by the TTUR FID implementation. All references and generated
images go through the same TensorFlow graph.
"""
import argparse
import hashlib
import json
import os
import pickle
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_gan as tfgan


def dataset_images(root: Path) -> np.ndarray:
    batches = []
    for index in range(1, 6):
        path = root / "cifar-10-batches-py" / f"data_batch_{index}"
        with path.open("rb") as file:
            batches.append(pickle.load(file, encoding="bytes")[b"data"])
    pixels = np.concatenate(batches, axis=0)
    assert pixels.shape == (50000, 3072)
    return pixels.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)


def feature_graph(graph_file: Path):
    graph = tf.Graph()
    definition = tf.compat.v1.GraphDef()
    definition.ParseFromString(graph_file.read_bytes())
    with graph.as_default():
        # Feed a batch at the same point as TTUR, after the original JPEG input.
        pixels = tf.compat.v1.placeholder(tf.float32, shape=(None, 32, 32, 3), name="cifar_pixels")
        (pool,) = tf.import_graph_def(
            definition,
            input_map={"ExpandDims:0": pixels},
            return_elements=["pool_3:0"],
            name="inception",
        )
    return graph, pixels, pool


def features(images, model, batch_size):
    if images.ndim != 4 or images.shape[1:] != (32, 32, 3) or images.dtype != np.uint8:
        raise ValueError("Expected uint8 NHWC CIFAR-10 images.")
    graph, pixels, pool = model
    output = np.empty((len(images), 2048), dtype=np.float32)
    config = tf.compat.v1.ConfigProto(intra_op_parallelism_threads=4, inter_op_parallelism_threads=2)
    config.gpu_options.allow_growth = True
    with tf.compat.v1.Session(graph=graph, config=config) as session:
        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size].astype(pixels.dtype.as_numpy_dtype)
            values = session.run(pool, feed_dict={pixels: batch})
            output[start : start + len(batch)] = values.reshape(len(batch), 2048)
            if start == 0 or start // batch_size % 100 == 0:
                print(f"extracted {start + len(batch)}/{len(images)} image features", flush=True)
    if not np.isfinite(output).all():
        raise ValueError("Inception features are not finite.")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", nargs="*", type=Path, help="NPZ archives containing generated images")
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--real-activations", type=Path, required=True)
    parser.add_argument("--cifar-root", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--expected-samples", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--save-features", type=Path, help="Also keep generated pool_3 for class evaluation")
    args = parser.parse_args()
    if args.batch_size <= 0 or (args.samples and args.output is None):
        parser.error("A positive batch size and an output for any generated samples are required.")

    digest = hashlib.sha256(args.graph.read_bytes()).hexdigest()
    model = feature_graph(args.graph)
    if args.real_activations.exists():
        with np.load(args.real_activations, allow_pickle=False) as cached:
            if cached["model_sha256"].item() != digest:
                raise ValueError("The reference features use a different Inception graph.")
            real = cached["features"]
    else:
        real = features(dataset_images(args.cifar_root), model, args.batch_size)
        args.real_activations.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.real_activations.with_name("." + args.real_activations.name)
        np.savez(temporary, features=real, model_sha256=digest)
        os.replace(temporary, args.real_activations)
    if not args.samples:
        print(f"Reference features ready: {real.shape}", flush=True)
        return

    parts = []
    for path in args.samples:
        with np.load(path, allow_pickle=False) as archive:
            parts.append(archive["images"])
    generated = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
    if args.expected_samples and len(generated) != args.expected_samples:
        raise ValueError(f"Found {len(generated)} generated images, expected {args.expected_samples}.")
    fake = features(generated, model, args.batch_size)
    if args.save_features:
        np.save(args.save_features, fake, allow_pickle=False)
    with tf.device("/CPU:0"):
        fid = float(tfgan.eval.frechet_classifier_distance_from_activations(real, fake).numpy())
    if not np.isfinite(fid):
        raise ValueError("FID is not finite.")
    result = {
        "fid": fid, "num_generated": len(fake), "num_real": len(real), "inception_sha256": digest,
        "fid_features": "TensorFlow Inception 2015 GraphDef, TTUR pixel input, pool_3",
        "distance": "tfgan.eval.frechet_classifier_distance_from_activations",
        "reference": "CIFAR-10 training split",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
