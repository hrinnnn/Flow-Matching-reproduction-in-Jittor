# Flow Matching in Jittor

English · [简体中文](README.zh-CN.md)

How much does the probability path affect sampling cost? We reproduce Figure 4 and the CIFAR-10 path comparison from [Lipman et al., ICLR 2023](https://arxiv.org/abs/2210.02747). Jittor trains the networks and runs their forward passes. The main adaptive comparison uses torchdiffeq 0.2.5 for integration. The repository also includes a [native Jittor ODE library](jittor_ode/README.md).

**CIFAR-10 experiments** · [30k diffusion baselines, guidance, minibatch OT, likelihood and full U-Net timings](benchmarks/extensions.md) · [Reproduction guide](benchmarks/extension_recipes.md) · [Download models](pretrained/cifar10/README.md)

```bash
python scripts/download_ema.py --list
python scripts/download_ema.py fm_ot-ema-step-030000.pkl fm_dif-ema-step-030000.pkl
python benchmarks/verify_extensions.py
```

## 1. Results

![First 24 shared-noise pairs, FM-OT on the left and FM-Dif on the right](benchmarks/evidence/paired.png)

Each cell gives **FID / mean function evaluations (NFE)**. Lower is better. Our evaluations use 50,000 generated images per cell and the CIFAR-10 training set as reference.

| Protocol | FM-Dif | FM-OT |
|---|---:|---:|
| Matched 30k updates, physical-time Dopri5 | 13.8591 / 960.67 | 6.8752 / 147.53 |
| Separate 50k continuations, native Dopri5 | 7.3775 / 1506.53 | 6.4641 / 147.74 |
| Stabilized 391k, physical time | 9.3133 / 318.37 | — |
| Same 391k weights, log remaining time | 9.3067 / 185.69 | — |
| [Paper, Table 1](https://arxiv.org/html/2210.02747v2#S6.T1), 391k | 8.06 / 183 | 6.35 / 142 |

**Only the 30k row isolates the path under a shared training schedule.** Both unconditional U-Nets were still warming up (45k updates), with one training seed. At equal tolerances of 1e-5 and identical initial noise, FM-Dif used 6.51× as many evaluations. Calls at t ≥ 0.99 accounted for 85.8% of the gap. At 50k, FM-Dif had restarted Adam from EMA with a lower peak learning rate. There is no matching 391k OT run.

**Solver choice.** At 16 and 32 NFE, Midpoint gave the lowest FID on both paths among Euler, Midpoint and RK4. At 64, RK4 won on OT (6.5987) and Midpoint on Dif (13.0501). Compare GPU-seconds for the fixed grid because job waits affect wall time. On the stabilized Dif model, changing variables to `s = -log(1-t)` reduced eight-H100 sampling time from 1,798 to 1,090 seconds at the same endpoint (0.99999).

[20 measured runs](benchmarks/evidence/paired_30000.csv) · [Batch records](benchmarks/evidence/paired_30000.json) · [Time comparison](benchmarks/evidence/time_391000.json) · [Training history](benchmarks/evidence/training_30000.csv)

![Checkerboard trajectories and low-budget Midpoint samples](benchmarks/evidence/checkerboard.png)

At four evaluations, SM-Dif, FM-Dif and FM-OT hit valid squares 53.33%, 54.05% and 92.88% of the time. At eight, the rates were 97.43%, 97.38% and 95.26%. This measures support membership only.

## 2. Quick start

Run from the repository root. Check saved results and preview the evaluation plan using only Python's standard library.

```bash
python -m unittest discover -s tests -p 'test_paired_evidence.py' -v
python -m unittest discover -s tests -p 'test_cifar_traces.py' -v
python scripts/paired_cifar10.py --dry-run
```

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

## 3. CIFAR-10 training and evaluation

**Checkpoint availability.** [The five original CIFAR-10 snapshots](https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/releases/tag/cifar10-weights-v1) total about 5.70 GiB. [Five additional snapshots](https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/releases/tag/cifar10-extensions-v1) cover the matched single-GPU control, DDPM, score matching, conditional FM and minibatch OT. Download individual assets and check the [manifests](pretrained/cifar10/README.md). The following workflow trains fresh models without the archive. Install a CUDA-compatible PyTorch build first. Training downloads [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) to `data/cifar10`. Keep the 391k scheduler and stop both jobs at 30k.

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

If you have `cifar10_weights.zip`, extract the five EMA files directly into `outputs/weights/`. For the published 30k results use the [sharded replay commands](benchmarks/paired.md) with eight PCG64 streams of 6,250 images per method. For the 391k FM-Dif comparison, run both coordinates below after preparing the data and FID environment. Serial replay preserves the noise setup but changes elapsed time.

```bash
set -e
export NVIDIA_TF32_OVERRIDE=0
export use_mpi=0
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

[MLP timing](benchmarks/evidence/mlp_latency.json) and [U-Net parity](benchmarks/evidence/unet_parity.json) cover different checks. The [extension record](benchmarks/extensions.md) includes synchronized U-Net profiling, BPD, two diffusion baselines, guidance and low-budget OT comparisons. Full-test likelihood uses K=1. The K=50 study uses the first 512 test images.

See [Jittor](https://github.com/Jittor/jittor), the [reference implementation](https://github.com/facebookresearch/flow_matching) and [torchdiffeq](https://github.com/rtqichen/torchdiffeq).
