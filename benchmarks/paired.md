# CIFAR-10 的成对评测

## 数据与运行环境

对比使用 FM-OT 和 FM-Dif 各自在第 30,000 步保存的 EMA。原始训练日志分别记录到 50,000 和 35,000 步。[共同训练区间](evidence/training_30000.csv)内的步数与 302 条学习率记录逐项一致。[日志摘要](evidence/training_30000.json)记录两份日志的终点和文件摘要。权重文件名、SHA-256 和 EMA 内部更新计数均已核对。相同配置下的并行计算仍可能有数值差异。

Jittor 1.3.11.0 在 H100 80 GB HBM3 上运行。使用 NumPy 1.26.4、PyYAML 6.0.4、CUDA 12.2、PyTorch 2.4.0a0（NVIDIA 24.06）、torchdiffeq 0.2.5，关闭 TF32。两条路径均为无条件 U-Net，FP32，采样批大小 128，像素变换使用除数 127.5。评测另用 TensorFlow 2.15.1 与 TF-GAN 2.1.0。早期 5,120 张筛查与 391,000 步的实验均使用另一套 Jittor 随机数流程，不要求与这里的 PCG64 序列相同。

## 重放一组或全部实验

按[环境与数据准备](../README.zh-CN.md)安装依赖并准备 CIFAR-10 和 FID 环境。以下命令下载两份 30,000 步 EMA，并核对 SHA-256。分片脚本只接受这两份原始权重。自行训练的模型可使用 [paired_cifar10.py](../scripts/paired_cifar10.py)。

~~~bash
set -e
mkdir -p outputs/weights
url=https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/releases/download/cifar10-weights-v1
for file in fm_ot-ema-step-030000.pkl fm_dif-ema-step-030000.pkl; do
  curl -fL "$url/$file" -o "outputs/weights/$file"
  grep -F "  $file" pretrained/cifar10/SHA256SUMS | (cd outputs/weights && sha256sum -c -)
done
export NVIDIA_TF32_OVERRIDE=0
export use_mpi=0
root=outputs/replay-30000
cases=(pair)
# 需要全量扫描时取消下一行注释，总计 1,000,000 张图像
# cases+=(euler-16 midpoint-16 rk4-16 euler-32 midpoint-32 rk4-32 euler-64 midpoint-64 rk4-64)
for case_id in "${cases[@]}"; do
  for method in fm_ot fm_dif; do
    for part in {0..15}; do
      python scripts/paired_shards.py worker --root "$root" --weights outputs/weights \
        --case "$case_id" --method "$method" --part "$part"
    done
    python scripts/paired_shards.py score --root "$root" --case "$case_id" --method "$method" \
      --graph data/classify_image_graph_def.pb --cifar-root data/cifar10 \
      --real "$root/real.npz" --fid-python outputs/fid-env/bin/python
  done
done
~~~

每个分片独立运行。上面的 Bash 示例在单卡上顺序执行。主对照实测用两台各 8 卡的机器，分片编号 0、2、…、14 在同一台，1、3、…、15 在另一台。并行执行时，所有分片写入不同目录，全部完成后再运行一次对应的 score。将所有分片的特征合并后计算一次 FID。实测自适应部分直接按相同参数调用 eval_cifar10.py，固定预算部分使用上述 worker 封装，全部经过同一个 score 程序。

每个种子从 PCG64 的独立标准正态流取 6,250 个三通道 32×32 的 FP32 噪声。八个种子为 1000 至 1007。每个流在 3,200 张处分成两段，第二段从同一流跳过 3,200 张再生成 3,050 张。每个流对应 48 个满批与一个 106 张的尾批。原实验和 Linux 环境内独立复核均为 NumPy 1.26.4。Windows 上的 NumPy 2.3.1 对相同参数生成的噪声摘要不相同，请按上述环境复核。所有方法按种子和偏移量排序，共 392 批。逐段重新生成噪声并核验摘要，逐批加权统计 NFE。每个条件的 50,000 张 uint8 图像统一提取一次特征，与同一份 CIFAR-10 训练集统计计算 FID。

物理时间起点为 0，FM-OT 的终点为 1，FM-Dif 的终点为 0.99999。自适应步骤由 torchdiffeq 控制，绝对和相对容差均为 1e-5。固定预算采用均匀物理时间网格，Euler、Midpoint、经典 RK4 每步依次使用 1、2、4 次前向。均用 Jittor 计算速度场。尾段统计以每次实际评估时 t ≥ 0.99 为准，含拒绝步和越过终点的试探。

## 固定预算的结果

表中每格为 FM-OT / FM-Dif 的 FID。全部采用相同的两份 30,000 步权重。

| 求解器 | NFE 16 | NFE 32 | NFE 64 |
|---|---:|---:|---:|
| Euler | 10.5414 / 92.4357 | 8.7053 / 44.7035 | 7.9331 / 18.4442 |
| Midpoint | 9.5645 / 15.6546 | 7.8599 / 14.5428 | 6.9787 / 13.0501 |
| RK4 | 29.6947 / 144.6061 | 10.9246 / 68.2083 | 6.5987 / 32.5214 |

三档预算中有五个路径和预算组合以 Midpoint 的 FID 最低，另一个是 64 次调用的 FM-OT，采用 RK4。一个容易忽略的区别是，16 次调用只够做 4 步经典 RK4 或 8 步 Midpoint。RK4 的最后一个阶段恰好评估积分终点，Midpoint 的末次调用在最后一步的中点。求解器测试对这 18 个组合逐次记录调用时刻，检查终点和调用总数。实验没有单独干预末次评估位置，无法量化其因果作用。

固定预算下的 FID 也可能低于自适应结果。例如 FM-Dif 用 64 次 Midpoint 得到 13.0501，Dopri5 为 13.8591。FID 衡量生成分布，求解器误差容限约束局部数值误差。这两个指标没有单调关系。这里只比较单个训练种子的一次成对评测。

## 样本下载与结果验证

[生成样本归档](https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/releases/tag/cifar10-samples-v1)提供 24 个 NPZ，每个 50,000 张。包括 30k 的 2 组自适应、18 组固定预算，50k 的 2 组自适应，以及 391k 的 2 种时间坐标。可以单独下载一组，跳过重新采样。归档清单校验压缩文件本身，逐批记录校验解压后的像素。

以下示例下载 FM-OT 训练 30,000 步后生成的 50,000 张图像并校验存档。在 Python 中可用 `np.load(path, allow_pickle=False)["images"]` 读取形状为 `[50000,32,32,3]` 的 uint8 数组。

~~~bash
mkdir -p outputs/archived
cd outputs/archived
url=https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/releases/download/cifar10-samples-v1
curl -fL "$url/SHA256SUMS" -o SHA256SUMS
curl -fL "$url/fm_ot-30k.npz" -o fm_ot-30k.npz
grep '  fm_ot-30k[.]npz$' SHA256SUMS | sha256sum -c -
cd ../..
~~~

- [20 组结果表](evidence/paired_30000.csv)提供训练步数、生成量、NFE、FID 和采样成本。[分批数据](evidence/paired_30000.json)还包含每个批次的调用次数与噪声、生成样本的 SHA-256。图像哈希基于未压缩、按 C 顺序排列的 NHWC 字节。
- 主对照使用 16 张 H100。固定预算实验中的部分分片重新调度，保留了种子、偏移和批大小。记录中的 `rescheduled` 标注了重新调度的分片。固定预算组墙钟含等待，比较速度时以卡秒为准。
- 每千图卡秒等于每个分片采样循环的秒数之和除以 50，含首批开销，排除模型载入、NPZ 写盘和 FID。进程墙钟按最早的开始与最晚的结束计，包含不同卡启动时间差。相邻任务连续执行，墙钟区间可能重叠。显存约每 2 秒读取一次设备占用，OT 自适应任务从运行中途开始记录，仅代表观察到的最大值。
- [稳定模型实测](evidence/time_391000.json)保留物理与对数剩余时间各 392 批的调用数。逐批末段计数仅对对数时间全量留存。物理时间的 62.86% 来自另一次 8 批回放。[续训记录](evidence/training_391000.csv)从 20,001 步开始。
- `python benchmarks/build_demo.py --out outputs/viewer.html` 生成独立的离线展示页。页面按原始生成顺序显示每组前 24 张。完整指标由全部图像计算。所有 20 组短程对照共享输入，稳定版的两个时间坐标仅在各自的一对实验内共享输入。

~~~bash
python -m unittest discover -s tests -p 'test_cifar_traces.py' -v
python benchmarks/plot_evidence.py --out outputs/plots
python benchmarks/build_demo.py --out outputs/viewer.html
~~~
