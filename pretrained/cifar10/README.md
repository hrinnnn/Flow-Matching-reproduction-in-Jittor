# CIFAR-10 权重与评测

[原始实验的五份权重](https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/releases/tag/cifar10-weights-v1) · [扩展实验的五份权重](https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/releases/tag/cifar10-extensions-v1) · [原始 SHA-256](SHA256SUMS) · [扩展 SHA-256](EXTENSION_SHA256SUMS)

每份约 1.14 GiB。从仓库根目录运行下列命令可单独下载和校验，默认保存到 `outputs/weights/`。已取得 `cifar10_weights.zip` 时也可把原始五份解压到该目录，再用 `--verify-only` 复核。加载前检查摘要，只使用可信来源的 pickle。二维模型可直接从 `pretrained/checkerboard` 加载。

```bash
python scripts/download_ema.py --list
python scripts/download_ema.py fm_ot-ema-step-030000.pkl fm_dif-ema-step-030000.pkl
python scripts/download_ema.py cfg-ema-step-030000.pkl
python scripts/download_ema.py --verify-only cfg-ema-step-030000.pkl
```

## 原始实验

| 权重文件 | 训练来源 | 评测配置 |
|---|---|---|
| fm_ot-ema-step-030000.pkl | FM-OT 原始预热期 | cifar10_paired.yaml，指定 fm_ot |
| fm_dif-ema-step-030000.pkl | FM-Dif 原始预热期，重置优化器前 | cifar10_paired.yaml，指定 fm_dif |
| fm_ot-ema-step-050000.pkl | 原 FM-OT 日程 | cifar10_paired.yaml，指定 fm_ot |
| fm_dif-ema-step-050000.pkl | 30,000 步后用 EMA 重启 Adam 并降低峰值学习率 | cifar10_paired.yaml，指定 fm_dif，仅用于评测 |
| fm_dif-ema-step-391000.pkl | 20,000 步起的稳定化分支 | cifar10_fm_dif_stable.yaml |

文件均为 Jittor EMA 快照，包含模型和影子参数。采样时使用 --ema。它们不包含完整 Adam 状态，不能当作无损续训存档。训练步数来自 EMA 内部计数、快照文件和训练日志的交叉核对。这里的两份 30,000 步权重用于原始 FM-OT 与 FM-Dif 成对比较。早期实验像素除数为 127.5，稳定化实验为 128。五份权重只供已确认来源的复现使用，加载前按清单校验。

在解压目录执行下面的核验命令。具体采样命令见代码仓库 README 第 3 节。

~~~bash
sha256sum -c SHA256SUMS
~~~

## 单卡扩展实验

| 权重 | 训练目标 | 配置 |
|---|---|---|
| control-ema-step-030000.pkl | 独立配对 FM-OT，批内 OT 的直接对照 | extension_control.yaml |
| mbot-ema-step-030000.pkl | 微批内线性分配，64 个样本一组 | extension_mbot.yaml |
| ddpm-ema-step-030000.pkl | VP 噪声回归 | extension_ddpm.yaml |
| sm-ema-step-030000.pkl | VP 加权分数匹配 | extension_sm.yaml |
| cfg-ema-step-030000.pkl | 条件 FM-OT，十类加空标签 | extension_cfg.yaml |

这五份模型均为 30,000 次更新的 EMA，匹配的配置在 `configs/`。单卡每次累积 4 个 64 张的微批。三种 CFG 强度共享同一份条件权重。运行方法见[扩展实验说明](../../benchmarks/extension_recipes.md)。
