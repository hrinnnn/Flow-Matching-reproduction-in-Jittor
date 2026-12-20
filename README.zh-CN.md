# Flow Matching 的 Jittor 复现与采样分析

[English](README.md) · 简体中文

本项目使用 Jittor 复现 [Flow Matching for Generative Modeling](https://arxiv.org/html/2210.02747v2) 的二维棋盘格和 CIFAR-10 实验，比较概率路径对生成质量与采样成本的影响。模型训练和速度场前向由 Jittor 执行。双路径自适应评测使用 torchdiffeq 0.2.5。仓库也提供可独立使用的 [Jittor 原生 ODE 求解器](jittor_ode/README.md)。

[生成 16 张图片](#preview) · [扩展实验结果](#extensions) · [快速开始](#2-快速开始) · [采样对照](benchmarks/paired.md) · [扩散基线、CFG 与批内 OT](benchmarks/extensions.md) · [复现实验](benchmarks/extension_recipes.md) · [模型权重](pretrained/cifar10/README.md)

**无需 GPU 即可查看结果。** 下载[离线浏览包](https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/releases/download/cifar10-bpd-v1/experiments.zip)，解压后打开 `demo.html`，可对照同一初始噪声生成的图像。采样实验另有[技术报告](https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/releases/download/cifar10-extensions-v1/technical-report.pdf)和[海报](https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/releases/download/cifar10-extensions-v1/sampling-poster.pdf)。

上述 PDF 为早期版本，其中 K=50 的似然实验只覆盖 512 张图。下方的完整测试集结果覆盖 10,000 张图。

| 数据 | 内容 |
|---|---|
| [测试集似然](https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/releases/tag/cifar10-bpd-v1) | 三份权重的逐图记录，每张测试图独立反量化 50 次。 |
| [生成样本](https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/releases/tag/cifar10-samples-v1) | 24 组 NPZ 文件，每组 50,000 张图，附 SHA-256 校验清单。 |
| [模型权重](pretrained/cifar10/README.md) | 五份 [FM-OT 与 FM-Dif 权重](https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/releases/tag/cifar10-weights-v1)和五份[扩展实验权重](https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/releases/tag/cifar10-extensions-v1)。 |

## 1. 主要结果

![二维棋盘格的演化及低 NFE 对照](benchmarks/evidence/checkerboard.png)

三个 5 层 MLP 各训练 20,000 步。只调用 4 次速度网络时，Midpoint 的有效棋格命中率分别为 SM-Dif 53.33%、FM-Dif 54.05%、FM-OT 92.88%。到 8 次调用时分别为 97.43%、97.38%、95.26%。命中率不衡量格内密度。

### CIFAR-10 质量与开销

每格为 **FID / 平均 NFE**。FID 衡量生成图与参考图的特征分布差异，越低越好。NFE 统计每次生成实际调用网络的次数，包含拒绝步。训练步数表示参数更新次数，生成张数用于 FID。FID 统一使用 50,000 张 CIFAR-10 训练图作为参考。所有自适应对照均设 `atol = rtol = 1e-5`。

| 训练步数及设置 | 每条路径生成张数 | FM-Dif | FM-OT |
|---|---:|---:|---:|
| **30,000 步，主对照，物理时间 Dopri5** | **50,000** | **13.8591 / 960.67** | **6.8752 / 147.53** |
| 30,000 步，早期筛查，原生 Dopri5 | 5,120 | 18.7696 / 1263.58 | 11.4209 / 146.53 |
| 50,000 步，分别续训，原生 Dopri5 | 50,000 | 7.3775 / 1506.53 | 6.4641 / 147.74 |
| 391,000 步，修复版，物理时间 | 50,000 | 9.3133 / 318.37 | 未测 |
| 391,000 步，同权重，对数剩余时间 | 50,000 | 9.3067 / 185.69 | 未测 |
| 论文表 1 与附录 E，391,000 步 | 论文报告 | 8.06 / 183 | 6.35 / 142 |

- **主对照**取原始 30,000 步 EMA。两条路径使用同一网络结构、训练日程和初始噪声序列。网络前向用 Jittor，物理时间上的自适应 Dopri5 用 torchdiffeq 0.2.5，两个容差各为 1e-5，每组 392 批。FM-Dif 平均调用次数是 FM-OT 的 6.51 倍。在 t ≥ 0.99 的区间内，FM-Dif 与 FM-OT 平均调用次数分别为 742.79 和 44.99，差额占全部调用差额的 85.81%。两组都在 45,000 步的预热阶段，只能说明这个训练阶段的结果。5,120 张的旧筛查采用不同的后端、批大小和噪声。
- **同预算采样**在两条路径上分别比较 Euler、Midpoint、经典 RK4，预算 16、32、64 次调用。每组 50,000 张，18 组固定预算加 2 组自适应共生成 100 万张。16、32 次时两条路径上 Midpoint 的 FID 均最低。64 次时 FM-OT 为 RK4 最低（6.5987），FM-Dif 为 Midpoint 最低（13.0501）。[结果表](benchmarks/evidence/paired_30000.csv) · [逐批数据](benchmarks/evidence/paired_30000.json) · [复核方法](benchmarks/paired.md)
- **50,000 步续训**采用两套优化器设置。第 50,000 步的 FM-Dif 从第 30,000 步 EMA 重置 Adam，峰值学习率由 5e-4 降至 2.5e-4。OT 保持原配方。这组 FID 的差异不能单独归因于概率路径。
- **时间变量对照**使用 391,000 步的同一份 FM-Dif EMA 和相同的 50,000 个初始噪声，Jittor 前向配合 torchdiffeq 0.2.5 的自适应 Dopri5。改用 `s = -log(1-t)`，按链式法则乘以 `1-t`，物理终点仍为 0.99999。NFE 降低 41.68%，八张 H100 采样墙钟从 1,798 秒降为 1,090 秒。对数时间属于额外改进，FID 仍高于论文。固定 183 次的 VP 指数多步实验独立列在[采样对照](benchmarks/README.md)中。

![同配置 30,000 步模型的前 24 对样本，左为 FM-OT，右为 FM-Dif](benchmarks/evidence/paired.png)

左侧为 FM-OT，右侧为 FM-Dif。相同位置从同一个噪声出发，展示主对照的前 24 对样本。另见[50,000 步样本](benchmarks/evidence/cifar10.png)。

### CIFAR-10 测试集似然

在全部 10,000 张测试图上，每张独立反量化 50 次。训练 30,000 步后，FM-OT 和 FM-Dif 的每维比特数（BPD）分别为 **3.17023** 和 **3.27171**。采用不同训练日程的 391,000 步 FM-Dif 为 **2.89987**。BPD 越低，估计似然越高。详见[估计方法与标准误](benchmarks/extensions.md#likelihood)和[反量化 1、20、50 次的结果](benchmarks/evidence/extensions/bpd_full.json)。

<a id="extensions"></a>

### 扩展实验如何比较

单卡实验统一训练 3 万步，每组生成 5 万张图。独立配对的 FM-OT 在相同单卡设置下重新训练。上方主表使用四卡训练。论文列取自[原论文表 1](https://arxiv.org/abs/2210.02747) 的 39.1 万步结果，供参照。

| 模型 | 本项目 FID / NFE | 论文 FID / NFE |
|---|---:|---:|
| DDPM | 12.56 / 396.58 | 7.48 / 274 |
| SM-Dif | 56.71 / 4132.03 | 19.94 / 242 |
| FM-OT（独立配对） | 6.81 / 149.41 | 6.35 / 142 |
| FM-OT（批内配对） | 6.47 / 144.88 | — |

- **少步采样**。中点法仅调用 4 次网络时，批内最优配对将 FID 从 21.23 降至 14.41。调用 16 次时，两者相差 0.31。
- **类别引导**。将引导强度从 0 提高到 1，线性探针测得的类别一致率从 83.59% 升至 97.40%，FID 从 4.72 升至 8.47。
- **框架对照**。在同一张 H100 上，固定输入、批大小 64，预热后 Jittor 与 PyTorch 的训练更新吞吐分别为 263.96 和 230.19 张/秒，不含数据加载或多卡通信。

[15 组采样数据](benchmarks/evidence/extensions/sampling.csv) · [类别与配对消融](benchmarks/extensions.md) · [框架计时](benchmarks/evidence/extensions/profile.json) · [复现命令](benchmarks/extension_recipes.md)

## 2. 快速开始

```bash
git clone https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor.git
cd Flow-Matching-reproduction-in-Jittor
```

### 无 GPU 复核

在仓库根目录执行。建议使用 Linux 或 WSL 2，Python 3.10，匹配的 GCC、CUDA 和 cuDNN。实测 Jittor 1.3.11.0、NumPy 1.26.4、CUDA 12.2。首次调用 Jittor 需要编译。`Dockerfile.h100` 提供基础环境，torchdiffeq 和 TF-GAN 另装。

以下命令仅用 Python 标准库复核采样记录并预览评测计划。

```bash
python -m unittest discover -s tests -p 'test_paired_evidence.py' -v
python -m unittest discover -s tests -p 'test_cifar_traces.py' -v
python scripts/paired_cifar10.py --dry-run
```

前两条测试命令应分别通过 8 项和 4 项测试。最后一条仅打印计划，默认共 100,000 张，不启动采样。

安装 NumPy 后，可运行 `python benchmarks/verify_extensions.py` 离线复核扩展实验。此步骤不需要 GPU 或模型权重。用 `python scripts/download_ema.py --list` 查看可下载的权重。

### 用已有权重评测棋盘格

只加载可信来源的权重。先核对文件摘要，再把权重复制到实验输出目录，防止训练时覆盖原件。

```bash
python -m pip install -r requirements.txt jittor==1.3.11.0 numpy==1.26.4 scipy==1.15.3
mkdir -p outputs/replay/checkpoints
cp pretrained/checkerboard/*_mlp.pkl outputs/replay/checkpoints/
python scripts/run_2d_checkerboard.py --eval_only --use_cuda --output_dir outputs/replay
python benchmarks/checkerboard_solvers.py --checkpoints pretrained/checkerboard --use-cuda
python benchmarks/plot_evidence.py --out outputs/plots
python benchmarks/build_demo.py --out outputs/viewer.html
```

打开生成的 outputs/viewer.html 可离线切换两条路径、三种固定求解器的三档预算和自适应求解，并查看同权重时间变量对照。这一页使用已有的测量值与生成样本。

首条评估命令生成分布图和命中率。第二条加载三份权重，用种子 101、102、103 各生成 2,048 个初始点，共记录 144 条结果，保存在 `outputs/checkerboard/solver-study.json`。固定网格比较在中点和终点计算相对 250 步 RK4 的均方误差。自适应求解只观察终点，避免中途强制停步。绘图命令默认读取仓库里的原始测量记录。CPU 可移除两个 CUDA 选项，但运行会慢。

### 从头训练棋盘格

使用新输出目录，默认 20,000 步、批大小 4,096、Adam 学习率 1e-3。

```bash
python scripts/run_2d_checkerboard.py --config configs/checkerboard_2d.yaml --use_cuda --output_dir outputs/checkerboard
```

<a id="preview"></a>

### 用一份预训练权重生成 16 张图

在 Linux、Python 3.10、GCC、支持 CUDA 的 NVIDIA GPU 和匹配的 cuDNN 环境中执行。仅下载 FM-OT 3 万步权重（约 1.14 GiB），无需训练或下载 CIFAR-10。首次运行会编译 Jittor。仅加载可信来源的权重。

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

打开 `outputs/preview/ot.png` 查看 4×4 网格。原始样本和运行统计分别保存在 `ot.npz` 和 `ot.json`。这是 16 NFE 的生成示例，正式 FID 评测见第 3 节。

## 3. CIFAR-10 同配置训练与成对评测

[成对评测指南](benchmarks/paired.md)包含 30,000 步模型的下载、校验和重放命令。每个方法用八条独立 PCG64 流，每条 6,250 张。相同的 16 个分片可以串行执行，也可按机器分配。重放入口会核对文件 SHA-256、权重内部更新次数、每批 NFE 和噪声摘要。

### 训练并评测新快照

`paired_cifar10.py` 每组使用一条 PCG64 随机流，生成样本与上表采用八条流的实验逐张有别。

先在 Jittor 环境安装与 CUDA 匹配的 PyTorch，再执行以下命令。`--stop-after` 会保留 391,000 步日程。完整训练请同时移除两条命令中的该选项，并在评测时指定实际步数。为各次独立实验指定不同的输出目录。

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

脚本检查目录中的 `train_log.json` 和对应步数的 `ema-step-030000.pkl`。它比对训练配置、初始噪声摘要、每批 NFE、求解器和 FID 图。日志必须与权重同一保存时刻。自动核对配置无法发现日志外的人工恢复或超参数改动，请保存所有训练历史。对照输出的 `paired.json` 必须显示 `"complete": true`。默认只做物理时间 Dopri5。加 `--grid 16 32 64` 后还会测 Euler、Midpoint、RK4，两个模型合计生成 100 万张，先用 `--dry-run` 看计划。独立运行使用不同的空输出目录。

### 重放 391,000 步 FM-Dif 的时间变量对照

准备好上文的 Inception 模型、CIFAR-10 和 FID 环境。下列 Bash 脚本下载并验证 EMA，在单卡上顺序重放两组各八个分片，保留原始配置。脚本将配置的 `seed` 依次设为 0 至 7，采样程序内部会加 1000，使用 Jittor 生成噪声。对每种时间坐标，将八个 NPZ 一次传给 FID 脚本。两次都使用相同的物理终点 0.99999、同一求解器和两个 1e-5 容差。计时与原始八卡并行运行不可直接比较。历史训练设置见[实验记录说明](benchmarks/README.md)。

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

## 4. 框架与数值检查

```bash
python -m pytest -q tests
python benchmarks/compare_frameworks.py
python benchmarks/mlp_latency.py jittor --checkpoint pretrained/checkerboard/fm_ot_mlp.pkl
python benchmarks/mlp_latency.py torch
```

最后两条命令需在同一台 GPU 机器的两个进程中依次执行。可分别使用 Jittor 与 PyTorch 环境，共用 `outputs/mlp-latency/same_inputs.npz`。RTX 4060 Laptop GPU 上，批大小 4,096，预热 10 次、每次同步，取 7 轮中位数。Jittor / PyTorch 的 MLP 前向延迟为 1.81 / 1.62 毫秒，16 步 Euler 批延迟为 25.80 / 22.87 毫秒，终点相对 L2 误差 1.23e-7。单次小模型基准不代表 H100 的 U-Net 训练性能。

## 5. 代码结构与参考资料

- `jfm/` 实现路径、目标函数、MLP、U-Net、EMA 与求解器。`jittor_ode/` 实现原生求解和伴随接口。`tools/time_conditioning_study.py` 用于时间条件失稳的配对续训研究。
- [扩展图像实验](benchmarks/extensions.md)包含 DDPM、SM-Dif、CFG、批内 OT 和完整 U-Net 性能实测。[三份权重的 BPD](benchmarks/evidence/extensions/bpd_full.json) 均覆盖完整测试集 10,000 张，按相同的图像和抽样顺序比较 K=1、20、50。三求解器的等预算比较覆盖二维模型和 CIFAR-10。50,000 步 FM-Dif 另有 6 个采样实测点。
- [原论文](https://arxiv.org/abs/2210.02747) · [Flow Matching 参考库](https://github.com/facebookresearch/flow_matching) · [torchdiffeq](https://github.com/rtqichen/torchdiffeq) · [Jittor](https://github.com/Jittor/jittor)
