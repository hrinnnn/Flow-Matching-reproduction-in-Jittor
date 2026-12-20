# Flow Matching in Jittor

English · [简体中文](README.zh-CN.md)

We compare how two probability paths affect image quality and sampling cost in [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747). Jittor trains and evaluates the vector fields on a 2D checkerboard and CIFAR-10. The paired adaptive runs use torchdiffeq 0.2.5. The [native Jittor ODE library](jittor_ode/README.md) also runs independently of PyTorch.

[Generate 16 images](#preview) · [Extension results](#extensions) · [Quick start](#2-quick-start) · [Sampling results](benchmarks/paired.md) · [Diffusion, CFG and minibatch OT](benchmarks/extensions.md) · [Reproduction guide](benchmarks/extension_recipes.md) · [Checkpoints](pretrained/cifar10/README.md)

**Explore the results without a GPU.** Download the [offline viewer](https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/releases/download/cifar10-bpd-v1/experiments.zip), extract it and open `demo.html`. The [technical report](https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/releases/download/cifar10-extensions-v1/technical-report.pdf) and [poster](https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/releases/download/cifar10-extensions-v1/sampling-poster.pdf) cover the sampling experiments in Chinese.

The linked PDFs predate the full likelihood study. The report used 512 images at K=50. The results below cover all 10,000 test images.

| Data | Contents |
|---|---|
| [Likelihood estimates](https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/releases/tag/cifar10-bpd-v1) | Per-image records for three checkpoints, with 50 dequantization draws per test image. |
| [Generated images](https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/releases/tag/cifar10-samples-v1) | 24 sets of 50,000 generated images in NPZ format, with SHA-256 checksums. |
| [Model weights](pretrained/cifar10/README.md) | Five [FM-OT and FM-Dif checkpoints](https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/releases/tag/cifar10-weights-v1) and five [additional models](https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/releases/tag/cifar10-extensions-v1). |

## 1. Results

![First 24 shared-noise pairs, FM-OT on the left and FM-Dif on the right](benchmarks/evidence/paired.png)

Each cell shows **Fréchet Inception Distance (FID) / mean number of network evaluations (NFE)**. Lower FID indicates a closer match to the reference features. NFE includes rejected steps. Each measured result uses 50,000 generated images and the CIFAR-10 training set as the reference.

| Protocol | FM-Dif | FM-OT |
|---|---:|---:|
| Matched 30k updates, physical-time Dopri5 | 13.8591 / 960.67 | 6.8752 / 147.53 |
| Separate 50k continuations, native Dopri5 | 7.3775 / 1506.53 | 6.4641 / 147.74 |
| Stabilized 391k, physical time | 9.3133 / 318.37 | — |
| Same 391k weights, log remaining time | 9.3067 / 185.69 | — |
| [Paper, Table 1](https://arxiv.org/html/2210.02747v2#S6.T1), 391k | 8.06 / 183 | 6.35 / 142 |

**The 30k comparison uses the same training schedule for both paths.** Both unconditional U-Nets were still warming up (45k updates), with one training seed. At equal tolerances of 1e-5 and identical initial noise, FM-Dif used 6.51× as many evaluations. Calls at t ≥ 0.99 accounted for 85.8% of the gap. At 50k, FM-Dif had restarted Adam from EMA with a lower peak learning rate. There is no matching 391k OT run.

**Solver choice.** At 16 and 32 NFE, Midpoint gave the lowest FID on both paths among Euler, Midpoint and RK4. At 64, the lowest FID came from RK4 on OT (6.5987) and Midpoint on Dif (13.0501). Compare GPU-seconds for the fixed grid because job waits affect wall time. On the stabilized Dif model, changing variables to `s = -log(1-t)` reduced eight-H100 sampling time from 1,798 to 1,090 seconds at the same endpoint (0.99999).

[20 measured runs](benchmarks/evidence/paired_30000.csv) · [Batch records](benchmarks/evidence/paired_30000.json) · [Time comparison](benchmarks/evidence/time_391000.json) · [Training history](benchmarks/evidence/training_30000.csv)

![Checkerboard trajectories and low-budget Midpoint samples](benchmarks/evidence/checkerboard.png)

At four evaluations, SM-Dif, FM-Dif and FM-OT hit valid squares 53.33%, 54.05% and 92.88% of the time. At eight, the rates were 97.43%, 97.38% and 95.26%. This measures support membership only.

### Likelihood on the CIFAR-10 test set

With 50 dequantization draws for each of 10,000 images, FM-OT and FM-Dif reached **3.17023** and **3.27171 bits per dimension** at 30k updates. The stabilized 391k FM-Dif reached **2.89987** under a different training schedule. Lower values indicate higher estimated likelihood. See the [estimator and uncertainty](benchmarks/extensions.md#likelihood) and [results for 1, 20 and 50 draws](benchmarks/evidence/extensions/bpd_full.json).

<a id="extensions"></a>

### Additional experiments

We trained a fresh FM-OT control alongside the other single-GPU models for 30k updates. Each row uses 50,000 generated images and physical-time Dopri5. The main comparison above used four training GPUs. [Table 1 of the paper](https://arxiv.org/abs/2210.02747) reports a longer 391k schedule.

| Model | Here, FID / NFE | Paper, FID / NFE |
|---|---:|---:|
| DDPM | 12.56 / 396.58 | 7.48 / 274 |
| SM-Dif | 56.71 / 4132.03 | 19.94 / 242 |
| FM-OT, independent pairs | 6.81 / 149.41 | 6.35 / 142 |
| FM-OT, minibatch OT | 6.47 / 144.88 | — |

- **Few-step sampling.** With four Midpoint evaluations, minibatch pairing reduced FID from 21.23 to 14.41. At 16 evaluations the gap narrowed to 0.31.
- **Class guidance.** Raising guidance from 0 to 1 increased target agreement under a linear probe from 83.59% to 97.40%, while FID rose from 4.72 to 8.47.
- **Framework timing.** On the same H100 with fixed inputs and batch size 64, warmed-up training updates reached 263.96 images/s in Jittor and 230.19 in PyTorch, excluding data loading and communication.

[15 sampling runs](benchmarks/evidence/extensions/sampling.csv) · [Class and pairing studies](benchmarks/extensions.md) · [Framework timings](benchmarks/evidence/extensions/profile.json) · [Reproduction commands](benchmarks/extension_recipes.md)

## 2. Quick start

```bash
git clone https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor.git
cd Flow-Matching-reproduction-in-Jittor
```

### Check the records on CPU

Run from the repository root. Check saved results and preview the evaluation plan using only Python's standard library.

```bash
python -m unittest discover -s tests -p 'test_paired_evidence.py' -v
python -m unittest discover -s tests -p 'test_cifar_traces.py' -v
python scripts/paired_cifar10.py --dry-run
```

Expect 8 and 4 passing tests. The dry run prints a two-model plan totaling 100,000 images without launching inference.

To verify the additional experiments offline, install NumPy and run `python benchmarks/verify_extensions.py`. The check uses the bundled measurements and requires no checkpoints or GPU. Use `python scripts/download_ema.py --list` to list downloadable models.

For training, use Linux, Python 3.10, GCC and compatible CUDA/cuDNN (tested with CUDA 12.2). Allow time for Jittor compilation. [Three trained MLPs](pretrained/checkerboard) are included. Only load trusted checkpoints. Omit the CUDA flags for CPU execution.

```bash
python -m pip install -r requirements.txt jittor==1.3.11.0 numpy==1.26.4 scipy==1.15.3
mkdir -p outputs/replay/checkpoints
cp pretrained/checkerboard/*_mlp.pkl outputs/replay/checkpoints/
python scripts/run_2d_checkerboard.py --eval_only --use_cuda --output_dir outputs/replay
python benchmarks/checkerboard_solvers.py --checkpoints pretrained/checkerboard --use-cuda
python benchmarks/plot_evidence.py --out outputs/plots
python benchmarks/build_demo.py --out outputs/viewer.html
```

Open `outputs/viewer.html` offline to explore recorded samples and costs. The solver study uses three sampling seeds and a 1,000-NFE RK4 reference. To train all three MLPs from scratch (20k updates each), run

```bash
python scripts/run_2d_checkerboard.py --config configs/checkerboard_2d.yaml --use_cuda --output_dir outputs/checkerboard
```

<a id="preview"></a>

### Generate 16 images from one pretrained model

Use Linux, Python 3.10, GCC, an NVIDIA GPU with CUDA and matching cuDNN. This downloads one 30k FM-OT checkpoint (~1.14 GiB). No training, CIFAR-10 files or FID environment are required. Allow time for Jittor to compile. Only load trusted checkpoints.

```bash
python -m pip install -r requirements.txt jittor==1.3.11.0 numpy==1.26.4 scipy==1.15.3
python scripts/download_ema.py fm_ot-ema-step-030000.pkl
python scripts/eval_cifar10.py --config configs/cifar10_paired.yaml \
  --method fm_ot --ema --expect-ema-updates 30000 --use-cuda \
  --checkpoint outputs/weights/fm_ot-ema-step-030000.pkl \
  --solver midpoint --nfe 16 --num-samples 16 --batch-size 16 \
  --noise-seed 1000 --output outputs/preview/ot.npz
python - <<'PYTHON'
import numpy as np
from PIL import Image
images = np.load("outputs/preview/ot.npz")["images"]
grid = images.reshape(4, 4, 32, 32, 3).transpose(0, 2, 1, 3, 4)
Image.fromarray(grid.reshape(128, 128, 3)).resize((512, 512), Image.Resampling.NEAREST).save("outputs/preview/ot.png")
PYTHON
```

Open `outputs/preview/ot.png` for a 4×4 grid. The same directory contains the raw images in `ot.npz` and run statistics in `ot.json`. This 16-NFE example demonstrates inference. Section 3 covers full FID evaluation.

## 3. CIFAR-10 training and evaluation

**Checkpoint availability.** [The five original CIFAR-10 snapshots](https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/releases/tag/cifar10-weights-v1) total about 5.70 GiB. [Five additional snapshots](https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/releases/tag/cifar10-extensions-v1) cover the matched single-GPU control, DDPM, score matching, conditional FM and minibatch OT. See the [download and verification instructions](pretrained/cifar10/README.md). The commands below train new models. Install a CUDA-compatible PyTorch build first. Training downloads [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) to `data/cifar10`. Both commands retain the 391k learning-rate schedule and stop at 30k updates.

```bash
python -m pip install -r requirements-eval.txt
python scripts/train_cifar10.py --config configs/cifar10_paired.yaml --method fm_ot  --use-cuda --stop-after 30000 --save-state --output-dir outputs/paired
python scripts/train_cifar10.py --config configs/cifar10_paired.yaml --method fm_dif --use-cuda --stop-after 30000 --save-state --output-dir outputs/paired
```

Use a separate TF-GAN environment. The evaluator expects the five training batches under `data/cifar10/cifar-10-batches-py/`.

```bash
python3.10 -m venv outputs/fid-env
outputs/fid-env/bin/python -m pip install -r requirements-fid.txt
mkdir -p data
curl -fL https://storage.googleapis.com/download.tensorflow.org/models/image/imagenet/inception-2015-12-05.tgz -o data/inception.tgz
tar -xzf data/inception.tgz -C data classify_image_graph_def.pb
python scripts/paired_cifar10.py --root outputs/paired --step 30000 --samples 50000 --batch 128 --fid-python outputs/fid-env/bin/python --out outputs/paired-eval
```

Check that `paired.json` reports `complete: true`. Add `--grid 16 32 64` for all 20 cases (one million images). Use a fresh output directory. This driver uses one noise stream and requires matching training logs and snapshots.

### Replay the archived runs

For the published 30k results use the [sharded replay commands](benchmarks/paired.md) with eight PCG64 streams of 6,250 images per method. For the 391k FM-Dif comparison, prepare the data and FID environment. The commands below fetch the checkpoint, check its digest and run both time coordinates. Serial replay preserves the noise setup but changes elapsed time.

```bash
set -e
export NVIDIA_TF32_OVERRIDE=0
export use_mpi=0
python scripts/download_ema.py fm_dif-ema-step-391000.pkl
EMA=outputs/weights/fm_dif-ema-step-391000.pkl
root=outputs/replay-391000
mkdir -p "$root"
for mode in physical log_remaining; do
  mkdir -p "$root/$mode"
  for i in {0..7}; do
    cfg="$root/seed-$i.yaml"
    sed "s/^seed: 0[[:space:]]*$/seed: $i/" configs/cifar10_fm_dif_stable.yaml > "$cfg"
    grep -qx "seed: $i" "$cfg"
    python scripts/eval_cifar10.py --config "$cfg" --ema --checkpoint "$EMA" \
      --expect-ema-updates 391000 --use-cuda --num-samples 6250 --batch-size 128 \
      --solver dopri5 --dopri5-backend torchdiffeq --time-coordinate "$mode" \
      --output "$root/$mode/part$i.npz"
  done
  outputs/fid-env/bin/python scripts/fid_tfgan.py --graph data/classify_image_graph_def.pb \
    --cifar-root data/cifar10 --real-activations "$root/reference.npz" \
    --expected-samples 50000 --output "$root/$mode/fid.json" "$root/$mode"/part{0..7}.npz
done
```

## 4. Tests and scope

Run the two latency commands in order on the same GPU. They share saved inputs.

```bash
python -m pytest -q tests
python benchmarks/compare_frameworks.py
python benchmarks/mlp_latency.py jittor --checkpoint pretrained/checkerboard/fm_ot_mlp.pkl
python benchmarks/mlp_latency.py torch
```

[MLP timing](benchmarks/evidence/mlp_latency.json) and [U-Net parity](benchmarks/evidence/unet_parity.json) cover different checks. The [extended study](benchmarks/extensions.md) includes synchronized U-Net profiling, BPD, two diffusion baselines, guidance and low-budget OT comparisons. All three checkpoints have [K=1, 20 and 50 BPD estimates](benchmarks/evidence/extensions/bpd_full.json) on the same 10,000 CIFAR-10 test images.

See [Jittor](https://github.com/Jittor/jittor), the [reference implementation](https://github.com/facebookresearch/flow_matching) and [torchdiffeq](https://github.com/rtqichen/torchdiffeq).
