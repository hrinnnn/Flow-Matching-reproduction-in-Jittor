# CIFAR-10 扩展实验复现指南

[实验结果和图表](extensions.md) · [逐批记录](evidence/extensions/) · [基础实验](paired.md) · [模型清单](../pretrained/cifar10/README.md)

## 离线校验与绘图

在项目根目录执行。第一条命令只依赖 NumPy，直接读取仓库内的数据。第二条命令还需要 Matplotlib 和 Pillow，用来重建图表。

```bash
python benchmarks/verify_extensions.py
python benchmarks/plot_extensions.py --out outputs/figures
```

核对项目包括训练步数和学习率、两种配对的配置差异、条件类别分布、逐批 NFE、输入噪声摘要、似然对数均值和框架计时中位数。FID 的离线核对只检查评测口径、结果文件和样本数。重新提取特征需要生成全部图像。

## 环境与模型

实测使用 H100 80 GB HBM3、CUDA 12.2、Python 3.10、Jittor 1.3.11.0、NumPy 1.26.4、PyTorch 2.4.0a0（NVIDIA 24.06）和 torchdiffeq 0.2.5。按[主说明](../README.zh-CN.md)准备 CUDA 兼容的 PyTorch、requirements-eval.txt、独立的 TF-GAN 环境和 Inception 图。训练数据和测试数据取自 [CIFAR-10 Python 版](https://www.cs.toronto.edu/~kriz/cifar.html)，解压到 `data/cifar10/cifar-10-batches-py/`。下文的 Bash 命令用同一个工作目录。

```bash
export CUDA_VISIBLE_DEVICES=0
export NVIDIA_TF32_OVERRIDE=0 use_mpi=0 use_mkl=0 conv_opt=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export use_parallel_op_compiler=0
export TF_PYTHON="$PWD/outputs/fid-env/bin/python"
export GRAPH="$PWD/data/classify_image_graph_def.pb"
export REAL="$PWD/outputs/real.npz"
python scripts/download_ema.py --list
python scripts/download_ema.py cfg-ema-step-030000.pkl
```

`TF_PYTHON` 和 `GRAPH` 按实际安装位置修改。下载脚本会先核对 SHA-256，再将文件保存为正式文件名。运行全部实验时用 `python scripts/download_ema.py --all`，只跑单项时直接指定所需的文件名。

### 指定 CIFAR-10 类别

下例生成 32 张类别 3（猫）的样本。类别编号见[官方数据集](https://www.cs.toronto.edu/~kriz/cifar.html)。更换 `--class-id` 可指定其他类别。

```bash
python scripts/eval_cifar10.py --config configs/extension_cfg.yaml \
  --checkpoint outputs/weights/cfg-ema-step-030000.pkl --ema --expect-ema-updates 30000 \
  --solver dopri5 --dopri5-backend torchdiffeq --time-coordinate physical \
  --noise-seed 1000 --class-id 3 --cfg-scale 1 --batch-size 32 --num-samples 32 \
  --use-cuda --output outputs/cats.npz
python -c "import numpy as np; from PIL import Image; a=np.load('outputs/cats.npz')['images']; Image.fromarray(a.reshape(4,8,32,32,3).transpose(0,2,1,3,4).reshape(128,256,3)).save('outputs/cats.png')"
```

引导向量场为 $v_c+s(v_c-v_\varnothing)$。这里 $s=0$ 表示只算条件网络，$s=1$ 和 $s=2$ 每次向量场求值都要算两遍网络。可用 `--label-mode unconditional` 单独走空标签分支。50,000 张正式评测改用 `--label-mode balanced`，每类 5,000 张，三种强度共享同一组标签和噪声。

## 五组训练

| 命令中的名称 | 训练目标 | 保存目录中的子目录 |
|---|---|---|
| control | 独立配对 FM-OT | fm_ot |
| mbot | 批内最优配对 FM-OT | fm_ot |
| ddpm | VP 路径噪声回归 | ddpm |
| sm | VP 路径加权分数匹配 | sm_dif |
| cfg | 带 10% 空标签的条件 FM-OT | fm_ot |

每组单卡 FP32，每个更新累积四个 64 张的微批，优化器更新 30,000 次。延用 391,000 步学习率日程和 45,000 步预热。前 8 步验证训练流程并保存状态，后续训练从该检查点恢复。恢复时按步数重置随机流，与无中断运行的随机序列有差异。每组使用独立的输出目录，以免覆盖下载的权重。

```bash
key=mbot
method=fm_ot
cfg="configs/extension_$key.yaml"
root="outputs/train-$key"
python scripts/train_cifar10.py --config "$cfg" --use-cuda --save-state \
  --output-dir "$root/smoke" --stop-after 8
python scripts/train_cifar10.py --config "$cfg" --use-cuda --save-state \
  --resume "$root/smoke/$method/training_state.pkl" --stop-after 30000 --output-dir "$root/full"
mkdir -p outputs/new-weights
cp "$root/full/$method/ema-step-030000.pkl" "outputs/new-weights/$key-ema-step-030000.pkl"
```

批内 OT 在每个 64 张微批上对展平的像素与高斯噪声计算平方欧氏距离，使用 SciPy 的线性分配算法。一次更新包含四个独立的 64 阶分配。用 `control` 和 `mbot` 做配对消融，两份配置只差 `path.coupling`。原有 `fm_ot-ema-step-030000.pkl` 训练时采用四卡并行，仍用于原主表的路径比较和 BPD。

## 50,000 张 FID 与 NFE

初始化一次 50,000 张真实训练图像的参考特征。每个实验先做一个 128 张的小批量校验，正式采样重新生成整套 50,000 张图像。沿用[双路径实验](paired.md) 的 8 个随机流、每个流的 2 个分片和所有 392 个批次边界。每批实际网络调用次数按图像数加权。保存均值时计入 Dopri5 的拒绝步，也计入 CFG 的两次前向。

```bash
"$TF_PYTHON" scripts/fid_tfgan.py --graph "$GRAPH" --real-activations "$REAL" \
  --cifar-root data/cifar10 --batch-size 64
python scripts/download_ema.py ddpm-ema-step-030000.pkl
python scripts/extension_queue.py --cases ddpm --weights outputs/weights \
  --graph "$GRAPH" --real "$REAL" --fid-python "$TF_PYTHON" \
  --root outputs/extensions --visuals outputs/trajectories
```

省略 `--cases ddpm` 会依次运行 [15 组](../scripts/extension_shards.py) 共 750,000 张正式样本。重训后替换 `--weights`，并另选空的结果目录。多卡时每个进程绑定一张空闲 GPU，指向相同的输入和结果目录。任务按目录原子创建领取，异常退出保留各任务的 run.log。确认原进程已退出后，将出错任务的 `jobs/<任务名>` 改名备份，排查完故障再重放相同命令。也可用 `scripts/extension_shards.py` 依次调用 `pilot`、`worker --part 0` 到 `worker --part 15` 和 `score`。

每行只计算一次 TF-GAN FID，输入为全部生成样本拼接后的 pool_3 激活。DDPM 与 SM-Dif 均通过 VP 概率流 ODE 采样。DDPM 回归噪声，SM-Dif 预测负分数，训练目标为 $\|\sigma_t s_\theta-\epsilon\|^2$。两者在 $t=0.99999$ 停止，OT 在 1 停止。自适应行全程在物理时间运行，两个容差均为 $10^{-5}$。定步长行使用原生 Jittor 求解器。所有采样行直接记录模型调用次数。

### 训练中途的诊断

[单批记录](evidence/extensions/pilot.json)用相同的 PCG64 流（种子 1000，首批 128 张），在 5k、10k、20k 和 30k 步做独立抽查。对每个快照运行上述采样脚本，参数改为 `--num-samples 128 --batch-size 128 --noise-seed 1000`，EMA 步数按实际快照设置，输出到 `outputs/pilot/<步数>/<实验名>/samples.npz`。实验名为 ddpm、sm、control、mbot、cfg-0、cfg-1、cfg-2。CFG 各行用对应强度和均衡标签。5k 步快照需在下一次覆盖 ema.pkl 之前保存，也可在第 5,000 步停止后单独重放。

```bash
"$TF_PYTHON" scripts/pilot_kid.py --root outputs/pilot --real "$REAL" \
  --graph "$GRAPH" --out outputs/pilot/summary.json
python scripts/trace_diffusion.py --key sm --updates 30000 \
  --checkpoint outputs/weights/sm-ema-step-030000.pkl --out outputs/trace-sm.json
```

[KID](https://arxiv.org/abs/1801.01401) 采用三次多项式核 $(1+x^\top y/2048)^3$，真实侧固定为参考特征的前 2,048 张。两个同分布内的核均值都去掉对角线，再减去两倍跨组均值。有限样本估计可能为负。单批曲线只描述训练过程，不能替代正式 FID。

[步长诊断](evidence/extensions/adaptive_trace.json)按网络实际收到的时刻统计调用。求解器偶尔会在目标终点之外试探，$t\ge1$ 单列。接受与拒绝次数按试探起点统计。脚本从本步的七个斜率重建嵌入式误差，逐像素按同一容差归一化，核对接受判据，再统计单张图占整批平方误差的最大比例。独立回放和正式评测分开保存，GPU 浮点计算和自适应分步可能使同一噪声的像素与调用数不同。

### 类别验证与过程图

```bash
"$TF_PYTHON" scripts/class_probe.py train --graph "$GRAPH" --real "$REAL"
python scripts/class_probe.py evaluate
python scripts/extension_visuals.py --case costs
python scripts/extension_visuals.py --case fm_dif
```

类别诊断仅用真实训练集的 Inception 特征训练带正则的线性分类器。先在真实测试集评价分类能力，再对三组 CFG 生成图计算预测类别与目标类别的一致率。类别统计和 FID 使用相同的图像。此模型不参与生成。过程图按固定顺序取样，额外生成的 8 张小批量轨迹只用于可视化。自适应求解的批量不同，轨迹的 NFE 也可能不同。

## 反向似然评估

```bash
python scripts/download_ema.py fm_ot-ema-step-030000.pkl fm_dif-ema-step-030000.pkl fm_dif-ema-step-391000.pkl
for key in fm_ot fm_dif fm_dif_391k; do
  python scripts/likelihood_shards.py --method "$key" --n 10000 --batch 64 --draws 50
  python scripts/likelihood_shards.py --method "$key" --n 10000 --batch 64 --draws 50 --aggregate
done
python benchmarks/collect_bpd.py --input outputs/likelihood --out outputs/bpd-replay
```

按测试集原顺序、每批 64 张积分，最后一批保留 16 张。每一个反量化样本使用一条固定 Rademacher 探针，以 Jittor 的向量–雅可比积估计散度。用同一组探针和均匀噪声评估三个模型。设 $x=(p+u)/128-1$，从 $t=1$ 反向到 0，累积散度后得到连续对数密度 $\ell_k$。每张图片先计算 $\log\sum_k \exp(\ell_k)-\log K$，最终 BPD 等于 7 减去这个量除以 $3072\log 2$。脚本包含解析线性场测试以检查积分符号。训练除数 127.5 的两份短程权重和训练除数 128 的长程权重使用相同的反量化评测。

上面的命令按单卡顺序执行完整评测，计算量较大。离线复核已有记录时，运行 `python benchmarks/verify_extensions.py`。原始记录压缩为 JSON.gz，汇总见 [bpd_full.json](evidence/extensions/bpd_full.json)。K=1、20、50 来自相同 10,000 张测试图的前 1、20、50 次抽样。K 指每图抽样次数，NFE 按每批实际图像数加权。

增量评测从包含 K=1 全集和 K=50 前 512 张的逐批目录继续。各模型保留第 0 轮全 157 批，第 1 至 49 轮前 8 批。其余任务使用 `--first-draw 1 --draws 50 --n 10000 --batch 64 --workers 192 --worker i`，其中 i 取 0 至 191 的每个整数。192 是任务分片数，多卡只需领取不同分片。脚本验证已有批次的编号和配置后跳过，汇总时从第 0 轮开始并去掉分片参数。全新运行请按上面的命令从第 0 轮开始。

离线核验覆盖 23,550 个批次。校验程序逐批核对权重、数据、调用次数、配对噪声摘要以及重用的原始记录，通过两种数值稳定的计算方式复算对数平均密度。重现积分还需要相同权重与测试图。对照 [论文附录 E 与表 4](https://arxiv.org/html/2210.02747v2#A5.SS2) 时需同时标注训练步数、测试集大小和 K。

## 双向权重转换与同卡性能对照

参考 U-Net 取自 [Meta Flow Matching 的固定版本](https://github.com/facebookresearch/flow_matching/tree/11568d37f8d5a080e12aa7b5305d9c35ae07d136/examples/image/models)，脚本校验上游两个文件的 SHA-256。这里对照同一份 EMA 和网络结构在两个框架上的运行表现。计时结果只适用于下述软件与硬件配置。

```bash
rev=11568d37f8d5a080e12aa7b5305d9c35ae07d136
ref=outputs/adm
mkdir -p "$ref/models" outputs/profile
for f in nn.py unet.py; do
  curl -fL "https://raw.githubusercontent.com/facebookresearch/flow_matching/$rev/examples/image/models/$f" -o "$ref/models/$f"
done
python tools/export_ema.py outputs/weights/fm_ot-ema-step-030000.pkl outputs/profile/ot.npz
python tools/export_ema.py outputs/profile/ot.npz outputs/profile/ot.pt --to-torch "$ref"
python tools/convert_checkpoint.py --pytorch-checkpoint outputs/profile/ot.pt \
  --output outputs/profile/ot-return.pkl --strict
python scripts/profile_unet.py pytorch --archive outputs/profile/ot.npz --reference "$ref" --out outputs/profile
JITTOR_HOME="$PWD/outputs/jit-profile" CUDA_CACHE_PATH="$PWD/outputs/cuda-profile" \
  python scripts/profile_unet.py jittor --archive outputs/profile/ot.npz --out outputs/profile
python scripts/profile_unet.py compare --out outputs/profile
```

开始前选一张空闲卡并固定 `CUDA_VISIBLE_DEVICES` 为物理编号。Python 进程分开运行。首次编译 Jittor 运行库后若出现 `jit_utils updated`，重跑同一命令。首次前向使用独立的算子缓存。启动及加载参数单独计时，依次记录前向、Euler 16 次调用和一次 AdamW 更新的首次耗时。后两者可复用已经编译的前向内核。各阶段再预热 5 次，记录 25 次设备同步墙钟时间，报告中位数和 P10/P90。

两框架使用相同的 FP32 输入、目标和 304 个参数张量。PyTorch 的默认张量设备设为 CUDA，确保时间嵌入在 GPU 创建。计时的训练步骤为 64 个固定合成输入的一次均方误差前向、反向及 AdamW 更新，学习率 $10^{-6}$，无权重衰减，不含数据加载、EMA、通信或存盘。采样为 64 张的无条件 Euler 16 步，计时不含 FID。显存用 Linux 的 `nvidia-smi` 以 25 ms 请求间隔采集对应进程的使用量，包含缓存和上下文。采样峰值可能漏掉短暂分配。不同驱动、缓存和并发负载都会影响计时。
