# CIFAR-10 生成实验与采样成本

[重放命令](extension_recipes.md) · [15 组结果 CSV](evidence/extensions/sampling.csv) · [逐批记录](evidence/extensions/sampling.json) · [模型下载与校验](../pretrained/cifar10/README.md)

| 主题 | 实验设计 | 结果与实现 |
|---|---|---|
| 概率路径 | 棋盘格三模型，CIFAR-10 双路径同预算比较，长期 FM-Dif 模型的时间变量对照 | [主实验](paired.md) · [稳定性分析](../tools/time_conditioning_study.py) |
| BPD | 三份权重各测完整测试集 K=1。另取相同 512 张做多次反量化 | [似然](#likelihood) |
| 多求解器 | 按实际调用数匹配 Euler、Midpoint 和 RK4，比较误差、FID 和计时 | [图像对照](paired.md) · [二维误差](checkerboard_solvers.py) |
| Profiling | 同一张 H100，完整 U-Net 的冷启动、预热后速度与显存 | [同卡实测](#profile) |
| 扩散基线 | DDPM 与 SM-Dif 各训练 30,000 步，给出概率流 ODE 的轨迹、FID 和 NFE | [扩散](#diffusion) |
| CFG | 指定类别生成。10 类、三种引导强度，每种生成 50,000 张 | [条件生成](#cfg) |
| Minibatch OT | 独立配对与 64 阶批内指派，同训练设置，五种采样比较 | [配对消融](#coupling) |
| 社区组件 | 独立 ODE 包、双向转换、十份图像 EMA 和三份二维权重 | [ODE](../jittor_ode/) · [转换](#profile) · [权重](../pretrained/cifar10/README.md) |

**比较范围**　主表的 30,000 步 FM-OT 和 FM-Dif 采用四卡训练。新增五组各用单张 H100，FP32，四个 64 张微批累积成一次更新。使用 391,000 步日程与 45,000 步预热，在第 30,000 步取 EMA。新增训练都从第 8 步的完整状态恢复。每组只用一个训练种子，采样使用八个独立噪声流。FM-Dif 的 391,000 步修复版单列，缺少同配方训练到 391,000 步的 FM-OT。

15 组各生成 50,000 张，共 750,000 张。每组与原主表共享 16 个分片、392 个批次边界和逐分片噪声摘要。由 TensorFlow Inception 2015 提取特征，参考集为相同的 CIFAR-10 训练集。每组的生成特征拼接后一次计算 TF-GAN FID。采样循环累计 73.73 H100 卡时，含首批，不含装载、写盘和特征提取。五个训练进程从恢复到最后保存合计 40.04 卡时。独立的单批验证和轨迹演示均未计入 75 万张。

<a id="likelihood"></a>
## 反向积分与每维比特数

[似然代码](../scripts/likelihood_shards.py) · [原论文附录 E 与表 4](https://arxiv.org/html/2210.02747v2#A5.SS2)

在 CIFAR-10 测试图上使用均匀反量化。每条轨迹固定一个 Rademacher 向量，通过 Jittor 的 jt.grad 做 Hutchinson 随机迹估计，从 1 向 0 积分。采用 torchdiffeq 0.2.5 的 Dopri5，绝对和相对容差均为 1e-5。K 次评估先用 log-mean-exp 汇总密度，再换算每维比特数。越低越好。

| 模型 | 全部 10,000 张 K=1 | 图像间标准误 | 前 512 张 K=1 | 同 512 张 K=20 | 同 512 张 K=50 | 逐图记录 |
|---|---:|---:|---:|---:|---:|---|
| FM-OT 30k | 3.28880 | 0.00591 | 3.29210 | 3.19211 | 3.17113 | [全量](evidence/extensions/fm_ot-bpd-10000-k1.json) · [子集](evidence/extensions/fm_ot-bpd-512-k50.json) |
| FM-Dif 30k | 3.38978 | 0.00578 | 3.39284 | 3.29409 | 3.27329 | [全量](evidence/extensions/fm_dif-bpd-10000-k1.json) · [子集](evidence/extensions/fm_dif-bpd-512-k50.json) |
| FM-Dif 391k | 3.02490 | 0.00602 | 3.03141 | 2.92471 | 2.90274 | [全量](evidence/extensions/fm_dif_391k-bpd-10000-k1.json) · [子集](evidence/extensions/fm_dif_391k-bpd-512-k50.json) |

三份权重使用相同的反量化随机数与探针。前 512 张的第一次抽样和完整测试集重叠处逐项一致。增加 K 时只比较相同的 512 张。标准误没有覆盖重训和随机迹估计带来的不确定性。论文表 1 的 CIFAR-10 BPD 对应全测试集 K=50。这里的 K=50 仅为子集核对。

<a id="profile"></a>
## 跨框架运行成本与参数转换

[计时代码](../scripts/profile_unet.py) · [原始计时](evidence/extensions/profile.json) · [转换验证](evidence/extensions/roundtrip.json) · [导出](../tools/export_ema.py) · [导入](../tools/convert_checkpoint.py)

同一张 H100 80 GB 上分进程顺序运行。原主实验的 FM-OT 30k 权重、FP32 输入、batch 64、关闭 TF32。每个阶段记录第一次调用，再预热 5 次，测 25 次同步耗时。显存是 nvidia-smi 在该阶段以 25 ms 请求间隔采集的进程峰值，包含缓存，可能遗漏短时分配。

| 测量项 | Jittor 首次 / 秒 | PyTorch 首次 / 秒 | Jittor 中位数 / ms | PyTorch 中位数 / ms | 两者峰值 / MiB |
|---|---:|---:|---:|---:|---:|
| 前向 | 131.225 | 0.350 | 77.97 | 111.32 | 12,882 / 10,284 |
| Euler 16 步 | 4.899 | 1.777 | 1241.42 | 1776.06 | 12,882 / 10,286 |
| 训练更新 | 242.308 | 0.389 | 242.46 | 278.03 | 21,582 / 25,960 |

Jittor 与 PyTorch 的训练吞吐分别为 **263.96 与 230.19 张/秒**。此处测的是固定输入、MSE 损失、反向和 AdamW 一次更新，排除了数据、EMA、通信和保存。Jittor 首次前向含算子编译，稳态速度不能反映短任务的总延迟。两框架前向相对 L2 误差为 1.14e-6。与 [Meta 参考实现](https://github.com/facebookresearch/flow_matching/tree/11568d37f8d5a080e12aa7b5305d9c35ae07d136) 做参数往返转换，304 个张量、153,094,915 个参数逐元素一致。工具和组件在本仓库提供，未宣称上游项目已经合入。

<a id="diffusion"></a>
## 同架构扩散基线与生成轨迹

[训练记录](evidence/extensions/training.json) · [单批诊断](evidence/extensions/pilot.json) · [逐段调用与误差](evidence/extensions/adaptive_trace.json) · [独立回放](evidence/extensions/trace_repeat.json) · [过程帧](evidence/extensions/trajectories.npz)

DDPM 预测噪声，SM-Dif 预测负分数。两者通过 VP 概率流 ODE 采样，终点为 0.99999。FM-OT 回归速度并积分到 1。下表全部使用物理时间，torchdiffeq Dopri5 的两个容差均为 1e-5。包括拒绝步与试探在内的全部网络调用按各批图像数加权。卡秒/千图由实际采样循环时间折算。

| 模型 | 恢复后训练卡时 | FID-50k | 平均 NFE | t ≥ 0.99 调用 | 该段占比 | 卡秒/千图 |
|---|---:|---:|---:|---:|---:|---:|
| DDPM | 7.98 | 12.5583 | 396.58 | 197.15 | 49.71% | 349.0 |
| SM-Dif | 7.99 | 56.7072 | 4132.03 | 324.25 | 7.85% | 3815.5 |
| FM-OT 独立配对 | 7.98 | 6.8115 | 149.41 | 44.33 | 29.67% | 157.4 |
| FM-OT 批内 OT | 8.12 | 6.4707 | 144.88 | 43.49 | 30.02% | 135.5 |

这次短程训练中，SM-Dif 的 FID 为 56.7072，平均 NFE 为 4,132.03，均明显差于同预算 DDPM。SM-Dif 单独占 52.99 H100 卡时，约占新增采样的 72%。第 20k 到 30k 步，固定单批 KID 从 0.0135 升到 0.0484。正式结果保留预定的 30k 检查点，没有改用较早的权重。单批回放能定位开销区间，不能据此确定根因或判断充分训练后的算法优劣。

![五个模型的训练损失和 11 点滚动中位数](figures/extensions/training.png)

五组实线分别给出训练损失的 11 点滚动中位数，浅线是原始记录。不同目标的损失刻度不能直接排序。下图使用同一批 128 张噪声，在四个训练步数单独计算 [KID](https://arxiv.org/abs/1801.01401) 和网络调用数。真实侧取前 2,048 张训练图。每个点只有一个小批，适合发现变化和异常，最终质量比较采用上表。

![四个检查点上的单批 KID 和调用数](figures/extensions/pilots.png)

**为什么有的单批调用很高？** 第 10,000 步的 SM-Dif 初查为 3,080 次，两个独立回放为 3,158 和 3,110 次。后一回放有 2,990 次落在 [0.8, 0.99) 内。按试探起点计，这段接受 475 步、拒绝 21 步。对 [0.8, 0.9) 的每次试探，取归一化平方误差贡献最大的单张图，其份额中位数为 60.3%。批内共享步长，少量图像可以明显影响整批成本。这个诊断没有剔除任何样本。重复回放的步数和像素未逐位一致。

| 单批回放 | 训练步 | 总 NFE | [0.8,0.99) | ≥ 0.99 | 接受步数 | 拒绝步数 |
|---|---:|---:|---:|---:|---:|---:|
| ddpm | 10,000 | 1142 | 902 | 178 | 157 | 33 |
| sm_dif | 10,000 | 3110 | 2990 | 58 | 492 | 26 |
| ddpm | 20,000 | 332 | 118 | 168 | 29 | 26 |
| sm_dif | 20,000 | 3422 | 3145 | 226 | 528 | 42 |
| ddpm | 30,000 | 338 | 128 | 156 | 30 | 26 |
| sm_dif | 30,000 | 4016 | 3650 | 306 | 634 | 35 |

![两组噪声按 0、0.2、0.4、0.6、0.8、终点排列](figures/extensions/progressions.png)

每组从相同的噪声开始，显示过程实验中按顺序取出的前两个起点。FM-Dif 用原主实验 30k 权重。轨迹演示批次为 8 张，与正式评测的批次大小不同。

<a id="cfg"></a>
## 无分类器引导

[类别与混淆矩阵](evidence/extensions/class_probe.json) · [探针](../scripts/class_probe.py) · [配置](../configs/extension_cfg.yaml) · [指定类别的命令](extension_recipes.md)

训练时以 10% 的概率丢弃标签，生成时按 v = v_c + s(v_c − v_null) 引导。每种设置每类 5,000 张，三组复用标签和噪声。s=0 只算条件分支。s 非零时每次 ODE 求值做两次网络前向，两次都计入 NFE。

| s | 平均向量场求值 | 平均 NFE | FID-50k | 与目标类别一致率 | 卡秒/千图 |
|---|---:|---:|---:|---:|---:|
| 0 | 147.48 | 147.48 | 4.7216 | 83.59% | 129.9 |
| 1 | 153.63 | 307.25 | 8.4710 | 97.40% | 305.5 |
| 2 | 167.43 | 334.85 | 17.6503 | 99.11% | 333.3 |

线性探针仅用真实训练图的 Inception 特征训练，真实测试集准确率 89.38%。从 s=0 到 2，类别一致率提高 15.52 个百分点，FID 升高 12.9286。类别一致率只能作为条件信号的辅助证据，不能替代人评和样本多样性指标。

![固定三个起点，每个起点改变十个标签与三档引导强度](figures/extensions/guidance.png)

<a id="coupling"></a>
## 批内 OT 对照

[平方代价](evidence/extensions/coupling.json) · [独立配对配置](../configs/extension_control.yaml) · [OT 配置](../configs/extension_mbot.yaml) · [实现](../jfm/paths/minibatch_ot.py)

两份配置仅 path.coupling 不同。每个 64 张微批各自解一次线性指派，累计四次梯度再更新，避免将微批大小变化混入消融。差值按批内 OT 减独立配对计算，负值表示批内 OT 的 FID 较低。

| 采样方式与 NFE | 独立配对 FID | 批内 OT FID | 差值 | 两组平均 NFE |
|---|---:|---:|---:|---:|
| Midpoint 4 | 21.2334 | 14.4058 | -6.8276 | 4.00 / 4.00 |
| Midpoint 8 | 11.7849 | 11.1606 | -0.6243 | 8.00 / 8.00 |
| Midpoint 16 | 9.3057 | 8.9991 | -0.3066 | 16.00 / 16.00 |
| Euler 16 | 10.1593 | 10.0781 | -0.0812 | 16.00 / 16.00 |
| Dopri5 | 6.8115 | 6.4707 | -0.3408 | 149.41 / 144.88 |

在测试集前 9,984 张的 156 个完整微批中，平均配对平方代价从 1.25501 降至 1.21955，相对减少 2.825%。四组固定预算中有 4 组获得更低 FID。这里没有直接测量边缘轨迹的交叉次数，也只有一次训练，不能从代价下降推断普遍的生成优势。

![相同预算和引导强度比较](figures/extensions/tradeoffs.png)

![三个低调用预算下的前十对生成样本](figures/extensions/low_budget.png)

## 如何复核

在仓库根目录运行 `python benchmarks/verify_extensions.py` 可核算逐批 NFE、训练记录、子集 BPD、框架计时、图像摘要与类别统计。重算图像特征和 FID 需要按[实验命令](extension_recipes.md)重放。运行 `python benchmarks/build_demo.py --out outputs/viewer.html` 生成单文件离线演示。
