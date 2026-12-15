# CIFAR-10 权重与评测

[原始实验的五份权重](https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/releases/tag/cifar10-weights-v1) · [扩展实验的五份权重](https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/releases/tag/cifar10-extensions-v1) · [原始 SHA-256](SHA256SUMS) · [扩展 SHA-256](https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/blob/xishiqing/h100-reproduction/pretrained/cifar10/EXTENSION_SHA256SUMS)

每份图像模型约 1.14 GiB。下载至 `outputs/weights/` 后，按相应清单校验 SHA-256。只加载可信来源的 pickle 文件。二维模型位于 [pretrained/checkerboard](../checkerboard)。

在仓库根目录执行以下 Bash 命令可下载并核验两份用于成对实验的权重。将文件名替换为下表中的其他原始模型，可单独下载相应快照。

```bash
set -e
mkdir -p outputs/weights
url=https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/releases/download/cifar10-weights-v1
for file in fm_ot-ema-step-030000.pkl fm_dif-ema-step-030000.pkl; do
  curl -fL "$url/$file" -o "outputs/weights/$file"
  grep -F "  $file" pretrained/cifar10/SHA256SUMS | (cd outputs/weights && sha256sum -c -)
done
```

## 原始实验

| 权重文件 | 训练来源 | 评测配置 |
|---|---|---|
| fm_ot-ema-step-030000.pkl | FM-OT 原始预热期 | cifar10_paired.yaml，指定 fm_ot |
| fm_dif-ema-step-030000.pkl | FM-Dif 原始预热期，重置优化器前 | cifar10_paired.yaml，指定 fm_dif |
| fm_ot-ema-step-050000.pkl | 原 FM-OT 日程 | cifar10_paired.yaml，指定 fm_ot |
| fm_dif-ema-step-050000.pkl | 30,000 步后用 EMA 重启 Adam 并降低峰值学习率 | cifar10_paired.yaml，指定 fm_dif，仅用于评测 |
| fm_dif-ema-step-391000.pkl | 20,000 步起的稳定化分支 | cifar10_fm_dif_stable.yaml |

Jittor EMA 快照包含模型参数和影子参数，采样时使用 `--ema`。恢复完整训练还需要 Adam 状态。训练步数通过 EMA 内部计数、快照文件和训练日志交叉核对。原始双路径的两份 30,000 步 EMA 共享训练日程。早期实验像素除数为 127.5，稳定化实验为 128。详见[成对评测](../../benchmarks/paired.md)。

## 单卡扩展实验

对应的下载脚本、配置和运行命令位于[扩展实验分支](https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/tree/xishiqing/h100-reproduction)。使用这一分支的 `python scripts/download_ema.py --list` 可查看全部权重。

| 权重 | 训练目标 | 配置 |
|---|---|---|
| control-ema-step-030000.pkl | 独立配对 FM-OT，批内 OT 的直接对照 | extension_control.yaml |
| mbot-ema-step-030000.pkl | 微批内线性分配，64 个样本一组 | extension_mbot.yaml |
| ddpm-ema-step-030000.pkl | VP 噪声回归 | extension_ddpm.yaml |
| sm-ema-step-030000.pkl | VP 加权分数匹配 | extension_sm.yaml |
| cfg-ema-step-030000.pkl | 条件 FM-OT，十类加空标签 | extension_cfg.yaml |

这五份模型均为 30,000 次更新的 EMA，匹配的配置在[扩展实验配置](https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/tree/xishiqing/h100-reproduction/configs)。单卡每次累积 4 个 64 张的微批。三种 CFG 强度共享同一份条件权重。运行方法见[扩展实验说明](https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/blob/xishiqing/h100-reproduction/benchmarks/extension_recipes.md)。
