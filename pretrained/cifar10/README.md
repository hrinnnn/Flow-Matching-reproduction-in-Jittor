# CIFAR-10 权重与评测

解压独立的 cifar10_weights.zip 到仓库 outputs/weights，五份文件位于这个目录的第一层。仓库只存放 CIFAR-10 文件清单、两条训练路径的配置、原始日志摘录和测量数据。完整的五份模型约 5.70 GiB，作为大文件单独交付。二维模型可直接从 pretrained/checkerboard 加载。

| 权重文件 | 训练来源 | 评测配置 |
|---|---|---|
| fm_ot-ema-step-030000.pkl | FM-OT 原始预热期 | cifar10_paired.yaml，指定 fm_ot |
| fm_dif-ema-step-030000.pkl | FM-Dif 原始预热期，重置优化器前 | cifar10_paired.yaml，指定 fm_dif |
| fm_ot-ema-step-050000.pkl | 原 FM-OT 日程 | cifar10_paired.yaml，指定 fm_ot |
| fm_dif-ema-step-050000.pkl | 30,000 步后用 EMA 重启 Adam 并降低峰值学习率 | cifar10_paired.yaml，指定 fm_dif，仅用于评测 |
| fm_dif-ema-step-391000.pkl | 20,000 步起的稳定化分支 | cifar10_fm_dif_stable.yaml |

文件均为 Jittor EMA 快照，包含模型和影子参数。采样时使用 --ema。它们不包含完整 Adam 状态，不能当作无损续训存档。训练步数来自 EMA 内部计数、快照文件和训练日志的交叉核对。两份 30,000 步权重为唯一的同日程双路径对照。早期实验像素除数为 127.5，稳定化实验为 128。五份权重只供已确认来源的复现使用，加载前按清单校验。

在解压目录执行下面的核验命令。具体采样命令见代码仓库 README 第 3 节。

~~~bash
sha256sum -c SHA256SUMS
~~~
