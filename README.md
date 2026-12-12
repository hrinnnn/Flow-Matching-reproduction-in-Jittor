# Flow Matching 的 Jittor 复现与采样分析

复现 Lipman 等人的 [Flow Matching for Generative Modeling](https://arxiv.org/html/2210.02747v2) 中的二维棋盘格和 CIFAR-10 无条件生成实验。训练与速度网络前向使用 Jittor。仓库附带 **三份二维预训练权重**、逐批 NFE 记录、完整采样成本对照以及复核脚本。CIFAR-10 U-Net 权重未随仓库发布。

[二维权重](pretrained/checkerboard) · [可复核的测量记录](benchmarks/evidence) · [采样分析](benchmarks/README.md) · [独立 ODE 模块](jittor_ode/README.md) · [原论文表 1](https://arxiv.org/html/2210.02747v2#S6.T1)

## 1. 先看结果

![二维棋盘格的演化及低 NFE 对照](benchmarks/evidence/checkerboard.png)

三个 5 层 MLP 各训练 20,000 步。只调用 4 次速度网络时，Midpoint 的有效棋格命中率分别为 SM-Dif 53.33%、FM-Dif 54.05%、FM-OT 92.88%。到 8 次调用时分别为 97.43%、97.38%、95.26%。命中率不衡量格内密度。

### CIFAR-10 质量与开销

每格为 **FID / 平均 NFE**。训练步数表示参数更新次数，生成张数用于 FID。FID 统一使用 50,000 张 CIFAR-10 训练图作为参考。所有自适应对照均设 `atol = rtol = 1e-5`。

| 训练步数及设置 | 每条路径生成张数 | FM-Dif | FM-OT |
|---|---:|---:|---:|
| 30,000 步，同训练配置，原生 Dopri5 | 5,120 | 18.7696 / 1263.58 | 11.4209 / 146.53 |
| 50,000 步，分别续训，原生 Dopri5 | 50,000 | 7.3775 / 1506.53 | 6.4641 / 147.74 |
| 391,000 步，修复版，物理时间 | 50,000 | 9.3133 / 318.37 | 未测 |
| 391,000 步，同权重，对数剩余时间 | 50,000 | 9.3067 / 185.69 | 未测 |
| 论文表 1 与附录 E，391,000 步 | 论文报告 | 8.06 / 183 | 6.35 / 142 |

- **路径比较**以 30,000 步的同配置结果为准。训练总日程为 391,000 步，前 45,000 步预热。该短程结果不能直接和 50,000 张的 FID 比大小。
- **已有完整 FID** 使用 50,000 张生成图。第 50,000 步的 FM-Dif 从第 30,000 步 EMA 重置 Adam，峰值学习率由 5e-4 降至 2.5e-4。OT 保持原配方。两者只展示各自的效果。
- **时间变量对照**使用 391,000 步的同一份 FM-Dif EMA 和相同的 50,000 个初始噪声，Jittor 前向配合 torchdiffeq 0.2.5 的自适应 Dopri5。改用 `s = -log(1-t)`，按链式法则乘以 `1-t`，物理终点仍为 0.99999。NFE 降低 41.68%，八张 H100 采样墙钟从 1,798 秒降为 1,090 秒。对数时间属于额外改进，FID 仍高于论文。固定 183 次的 VP 指数多步实验独立列在[采样对照](benchmarks/README.md)中。

![5 万步模型生成的 CIFAR-10 样本](benchmarks/evidence/cifar10.png)

## 2. 快速开始

在仓库根目录执行。建议 Linux 或 WSL 2，Python 3.10，匹配的 GCC、CUDA 和 cuDNN。实测 Jittor 1.3.11.0、NumPy 1.26.4、CUDA 12.2。首次调用 Jittor 需要编译。`Dockerfile.h100` 提供基础环境，torchdiffeq 和 TF-GAN 另装。

**只检查已有结果**。下列命令仅需 Python 标准库，不下载数据、不训练。

```bash
python -m unittest discover -s tests -p 'test_paired_evidence.py' -v
python scripts/paired_cifar10.py --dry-run
```

**用已附权重直接评估**。只加载可信来源的权重。先核对文件摘要，再把权重复制到实验输出目录，防止训练时覆盖原件。

```bash
python -m pip install -r requirements.txt jittor==1.3.11.0 numpy==1.26.4 scipy==1.15.3
(cd pretrained/checkerboard && sha256sum -c SHA256SUMS)
mkdir -p outputs/replay/checkpoints
cp pretrained/checkerboard/*_mlp.pkl outputs/replay/checkpoints/
python scripts/run_2d_checkerboard.py --eval_only --use_cuda --output_dir outputs/replay
python benchmarks/checkerboard_solvers.py --checkpoints pretrained/checkerboard --use-cuda
python benchmarks/plot_evidence.py --out outputs/plots
```

首条评估命令生成分布图和命中率。第二条加载三份权重，用种子 101、102、103 各生成 2,048 个初始点，共记录 144 条结果，保存在 `outputs/checkerboard/solver-study.json`。固定网格比较在中点和终点计算相对 250 步 RK4 的均方误差。自适应求解只观察终点，避免中途强制停步。绘图命令默认读取仓库里的原始测量记录。CPU 可移除两个 CUDA 选项，但运行会慢。

**从头训练棋盘格**。使用新输出目录，默认 20,000 步、批大小 4,096、Adam 学习率 1e-3。

```bash
python scripts/run_2d_checkerboard.py --config configs/checkerboard_2d.yaml --use_cuda --output_dir outputs/checkerboard
```

## 3. CIFAR-10 同配置训练与成对评测

下面是为补测准备的可执行流程。默认让两组各生成 50,000 张，并使用隔离的同一 NumPy 初始噪声流。**这项新增的 30,000 步双路径全量评测尚未执行**。已有的 5,120 张记录使用原生求解器和分片生成，不能作为本命令的结果。

先在 Jittor 环境安装与 CUDA 匹配的 PyTorch，再执行以下命令。`--stop-after` 会保留 391,000 步日程。完整训练请同时移除两条命令中的该选项，并在评测时指定实际步数。需要足够显存和磁盘。不要将正式输出放在演示实验目录中。

```bash
python -m pip install -r requirements-eval.txt
python scripts/train_cifar10.py --config configs/cifar10_paired.yaml --method fm_ot  --use-cuda --stop-after 30000 --save-state --output-dir outputs/paired
python scripts/train_cifar10.py --config configs/cifar10_paired.yaml --method fm_dif --use-cuda --stop-after 30000 --save-state --output-dir outputs/paired
```

为 TF-GAN 建立独立 Python 3.10 环境，下载 TensorFlow Inception 2015。评测脚本核对 GraphDef 的 SHA-256。真实图像位于 `data/cifar10/cifar-10-batches-py/data_batch_1` 至 `data_batch_5`。

```bash
python3.10 -m venv outputs/fid-env
outputs/fid-env/bin/python -m pip install -r requirements-fid.txt
mkdir -p data
curl -fL https://storage.googleapis.com/download.tensorflow.org/models/image/imagenet/inception-2015-12-05.tgz -o data/inception.tgz
tar -xzf data/inception.tgz -C data classify_image_graph_def.pb
python scripts/paired_cifar10.py --root outputs/paired --step 30000 --samples 50000 --batch 128 --fid-python outputs/fid-env/bin/python --out outputs/paired-eval
```

脚本检查目录中的 `train_log.json` 和对应步数的 `ema-step-030000.pkl`。它比对训练配置、初始噪声摘要、每批 NFE、求解器和 FID 图。日志必须与权重同一保存时刻。自动核对配置无法发现日志外的人工恢复或超参数改动，请保存所有训练历史。对照输出的 `paired.json` 必须显示 `"complete": true`。默认只做物理时间 Dopri5。加 `--grid 16 32 64 128` 后还会测 Euler、Midpoint、RK4，两个模型合计生成 130 万张，先用 `--dry-run` 看计划。独立运行使用不同的空输出目录。

**已有 391,000 步权重时单独采样**。`configs/cifar10_fm_dif_stable.yaml` 适用于修复后的 FM-Dif。先设置 `EMA` 为实际权重路径。以下命令各产生一个 6,250 张的分片。重放八分片实验时将配置的 `seed` 依次设为 0 至 7，分别保存分片，再将同一坐标下的八个 NPZ 一次性传给 FID 脚本。历史恢复过程与训练设置见[实验记录说明](benchmarks/README.md)。

```bash
python scripts/eval_cifar10.py --config configs/cifar10_fm_dif_stable.yaml --ema --checkpoint "$EMA" --use-cuda --num-samples 6250 --time-coordinate physical --output outputs/physical/part0.npz
python scripts/eval_cifar10.py --config configs/cifar10_fm_dif_stable.yaml --ema --checkpoint "$EMA" --use-cuda --num-samples 6250 --time-coordinate log_remaining --output outputs/log/part0.npz
outputs/fid-env/bin/python scripts/fid_tfgan.py --graph data/classify_image_graph_def.pb --cifar-root data/cifar10 --real-activations outputs/reference.npz --expected-samples 50000 --output outputs/physical/fid.json outputs/physical/part*.npz
```

## 4. 框架与数值检查

```bash
python -m pytest -q tests
python benchmarks/compare_frameworks.py
python benchmarks/mlp_latency.py jittor --checkpoint pretrained/checkerboard/fm_ot_mlp.pkl
python benchmarks/mlp_latency.py torch
```

最后两条命令需在同一台 GPU 机器的两个进程中依次执行。可分别使用 Jittor 与 PyTorch 环境，共用 `outputs/mlp-latency/same_inputs.npz`。RTX 4060 Laptop GPU 上，批大小 4,096，预热 10 次、每次同步，取 7 轮中位数。Jittor / PyTorch 的 MLP 前向延迟为 1.81 / 1.62 毫秒，16 步 Euler 批延迟为 25.80 / 22.87 毫秒，终点相对 L2 误差 1.23e-7。单次小模型基准不代表 H100 的 U-Net 训练性能。

## 5. 项目边界与参考

- `jfm/` 实现路径、目标函数、MLP、U-Net、EMA 与求解器。`jittor_ode/` 实现原生求解和伴随接口。`tools/time_conditioning_study.py` 用于时间条件失稳的配对续训研究。
- BPD、DDPM / SM 图像基线、条件生成和小批量 OT 有部分代码或配置，这里没有把它们列为完成的实证结果。当前图像采样成本图由 6 个实测点构成，完整等预算三求解器扫描只在二维模型上完成。
- [原论文](https://arxiv.org/abs/2210.02747) · [Flow Matching 参考库](https://github.com/facebookresearch/flow_matching) · [torchdiffeq](https://github.com/rtqichen/torchdiffeq) · [Jittor](https://github.com/Jittor/jittor)
