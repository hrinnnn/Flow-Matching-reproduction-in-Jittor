# 数值精度与采样性能

[成对采样](paired.md) · [图像实验](https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/blob/xishiqing/h100-reproduction/benchmarks/extensions.md) · [U-Net 计时记录](https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/blob/xishiqing/h100-reproduction/benchmarks/evidence/extensions/profile.json) · [复现命令](https://github.com/hrinnnn/Flow-Matching-reproduction-in-Jittor/blob/xishiqing/h100-reproduction/benchmarks/extension_recipes.md)

## CPU 算子与微分方程检查

在仓库根目录运行 `python benchmarks/compare_frameworks.py` 可复核 [CPU 数值结果](framework_parity.json)。自适应求解器以解析解和 SciPy 的 RK45 为参照，Jittor Dopri5 和 SciPy RK45 都采用 Dormand–Prince 5(4) 方法。固定步长 RK4 使用 PyTorch 实现的相同积分公式作为参照。

激活值整体偏移 50，用来放大 GroupNorm 方差算法的差别。`GroupNorm32` 用两遍公式 `E[(x-E[x])^2]`，和 PyTorch `F.group_norm` 的最大绝对误差是 `1.7e-5`。Jittor 自带的 `nn.GroupNorm` 用 `E[x^2]-E[x]^2`，激活值较大时可能发生数值相消。U-Net 使用前一种实现。

| 对照 | 结果 |
|---|---|
| GroupNorm32 对 NumPy 两遍公式 | 最大绝对误差 `1.6e-5` |
| GroupNorm32 对 PyTorch | 最大绝对误差 `1.7e-5` |
| Jittor dopri5 对 `exp(-1)`，容差 `1e-5` | 绝对误差 `3.0e-6` |
| SciPy RK45 对 `exp(-1)`，同样容差 | 绝对误差 `2.3e-6`，26 次函数调用 |
| Jittor RK4，100 步，对 `exp(-1)` | 绝对误差 `1.6e-7` |
| PyTorch 同样的 RK4 | 绝对误差 `1.6e-7`，和 Jittor 的差是 `0` |

`odeint_adjoint` 用 `dz/dt = c z` 的解析梯度验证。对 `c` 的梯度相对误差在 `2e-3` 以内（RK4，步长 0.05）。

## 同配置 30,000 步双路径对照

[查看全部 20 组实验和重放步骤](paired.md)。两条路径各有一组物理时间 Dopri5 和九组固定预算。每组共享相同的 50,000 个初始噪声。原始 5,120 张筛查和后续改变学习率的分支分开保留。

## CIFAR-10 FM-Dif 第 391,000 步的自适应采样结果

[分批记录](evidence/time_391000.json)来自原始 16 个分片，含逐批调用数、两次 TF-GAN 报告和未压缩图像字节摘要。

| 时间变量 | 平均 NFE | TF-GAN FID | 八张 H100 采样墙钟 |
|---|---:|---:|---:|
| 物理时间 | 318.37496 | 9.3133 | 1,798 秒 |
| 对数剩余时间 | 185.68640 | 9.3067 | 1,090 秒 |
| 论文表 1 | 183 | 8.06 | 未报告 |

两次使用同一份 EMA 权重、50,000 张生成图和 50,000 张 CIFAR-10 训练集参考图。采样批大小为 128，八个分片各生成 6,250 张，随机种子为 1000–1007。两次均使用 `torchdiffeq 0.2.5` 的自适应 Dopri5，`atol = rtol = 1e-5`，物理时间积分至 `0.99999`。NFE 按各批实际样本数加权，包含拒绝步的网络调用。 [论文表 1](https://arxiv.org/html/2210.02747v2#S6.T1)

原时间变量下回放八个批次，平均 317.75 次调用中有 199.75 次发生在 `t >= 0.99`。对数时间取 `s = -log(1-t)`，右端按链式法则为 `dx/ds = (1-t) u(x,t)`，求解器继续对样本 `x` 控制误差。对数时间的 50,000 张结果中 `t >= 0.99` 的平均 NFE 为 103.65。

[稳定版配置](../configs/cifar10_fm_dif_stable.yaml) 与最终 EMA 的中心化时间嵌入和像素变换匹配。在仓库根目录按[权重说明](../pretrained/cifar10/README.md)下载并校验相关模型。下方示例按默认物理时间采样。将配置的 `eval.dopri5_time_coordinate` 设为 `log_remaining` 即可验证对数时间。要复测表中八分片的噪声序列，每个分片分别使用 `seed` 0–7 和 `--num-samples 6250`，最后用 `scripts/fid_tfgan.py` 合并样本并评估。

```bash
python scripts/eval_cifar10.py --config configs/cifar10_fm_dif_stable.yaml \
    --checkpoint outputs/weights/fm_dif-ema-step-391000.pkl --ema --use-cuda \
    --output outputs/cifar10/fm_dif_391000/samples.npz
```

该模型从第 20,000 步的检查点恢复训练，启用中心化时间嵌入和按输入宽度缩放的时间权重学习率。26,800 步恢复完整 Adam 和 EMA 状态后启用加权 VP 时间采样，保留原均匀时间损失的期望。采样验证后，训练从第 30,200 步的完整状态继续到第 391,000 步。配对续训入口为 [tools/time_conditioning_study.py](../tools/time_conditioning_study.py)。

## CIFAR-10 FM-Dif 第 50,000 步的采样效率（H100）

采样对照统一使用训练 50,000 步的无条件 FM-Dif EMA 权重、八个相同的初始噪声种子（1000–1007）、128 张的批大小和积分终点 `0.99999`。FID 使用同一 TensorFlow Inception `pool_3` 图、TF-GAN 距离和 CIFAR-10 训练集，生成图与真实图各 50,000 张。

| 采样器 | 平均 NFE | FID ↓ | 采样墙钟 |
|---|---:|---:|---:|
| Jittor 原生 Dopri5，`atol = rtol = 1e-5` | 1506.53 | 7.3775 | 1 小时 57 分 44 秒 |
| `torchdiffeq` 自适应 Dopri5，`atol = rtol = 1e-5` | 983.61 | 7.3762 | 1 小时 24 分 54 秒 |
| 均匀步长 RK4 | 192 | 8.0181 | 15 分 24 秒 |
| 四次幂时间网格 RK4 | 192 | 7.8119 | 15 分 24 秒 |
| 末段几何步长 RK4 | 480 | 7.5520 | 49 分 09 秒 |
| VP 三阶指数多步 | 183 | 7.4483 | 14 分 41 秒 |

相对原生 Dopri5，末段几何步长 RK4 的 FID 增加 0.1746。八个分片的采样进程耗时总和由 15.47 降至 4.98 H100·小时，快 3.11 倍。采样墙钟从首个分片启动计到最后一个分片结束。基线在一台机器使用八张 H100，末段几何步长版在两台机器使用 7+1 张 H100，最后一个分片晚启动 7 分 55 秒。两次 FID 特征提取的时间单独计算。

在同一份权重和 16 张配对样本的诊断中，原生 Dopri5 共调用速度网络 1,352 次，其中 1,223 次落在积分最后 1%。同一速度场接入 `torchdiffeq` 后，最后 1% 仍占 899/1,028 次。固定步长预设把 120 个 RK4 积分步中的 88 步分配到 `t = 0.99` 之后，末段按剩余时间 `1 - t` 作几何间隔。每积分步调用速度网络四次，固定预算为 480 NFE。 [采样预设](../configs/cifar10_fm_dif_rk4.yaml)

```bash
python scripts/eval_cifar10.py --config configs/cifar10_fm_dif_rk4.yaml \
    --checkpoint outputs/weights/fm_dif-ema-step-050000.pkl --ema --use-cuda \
    --output outputs/cifar10/fm_dif_rk4/samples.npz
```

### 物理时间的自适应 Dopri5

论文表 1 的 CIFAR-10 FM-Dif 为平均 NFE 183、FID 8.06。运行下面的预设时，Jittor 仍执行 U-Net 前向，步长控制和误差估计交给 `torchdiffeq`。预设使用 `atol = rtol = 1e-5`，区间 `[0, 0.99999]`。记录每个批次的实际速度场调用次数，包含被拒绝步的调用，按批次中的样本数计算加权平均 NFE。建议使用验证过的 `torchdiffeq==0.2.5` 及与运行环境的 CUDA 兼容的 PyTorch。[论文表 1 与附录 E](https://arxiv.org/html/2210.02747v2#S6.T1)

```bash
python scripts/eval_cifar10.py --config configs/cifar10_fm_dif_paper_dopri5.yaml \
    --checkpoint outputs/weights/fm_dif-ema-step-050000.pkl --ema --use-cuda \
    --output outputs/cifar10/fm_dif_paper_dopri5/samples.npz
```

50,000 步的对照使用同一份 Jittor EMA 权重生成了 50,000 张图。392 个批次的实际 NFE 为 818–1,130，样本加权平均为 983.61，TF-GAN FID 为 7.3762。八张 H100 上采样墙钟为 5,094 秒，分片采样耗时合计为 11.09 H100·小时。复现权重训练了 50,000 步，第 30,000 步以 EMA 权重恢复并重置 Adam，峰值学习率改为 `2.5e-4`。论文表 3 的训练步数为 391,000、峰值学习率为 `5e-4`。[论文附录 E](https://arxiv.org/html/2210.02747v2#A5.SS2)

配对的 16 张样本上，torchdiffeq 步长控制用了 1,058 次，其中 942 次在 `t >= 0.99`。在同一配对诊断中复用原生版的误差系数和步长更新规则，NFE 升至 1,370。双精度复核在 `t ≈ 0.99505` 估出速度场 Jacobian 的局部负特征值约为 `-65,000`，对应的理论 VP 流场下界约为 `-134`。这一段的数值刚性迫使显式积分器缩小步长。

同批次、同种子、同求解器的 2,048 张筛查中，50,000 步 EMA 权重测得 NFE 989.00、FID 20.30，原始训练权重测得 NFE 573.88、FID 39.13。这些 FID 均用 50,000 张真实参考图和同一特征图计算。

### FM-Dif 末段诊断与训练修正

50,000 步 EMA 在一批 128 张图上使用自适应 Dopri5（`atol = rtol = 1e-5`）。整段 1,034 次速度网络调用中，846 次发生在 `t >= 0.99`。前段接受步长的中位数为 0.0281，末段约为 0.0000606。

保持同一个速度场和同一积分区间 `[0.992781, 0.99999]`，从两张生成轨迹状态重新积分用了 884 NFE。换成真实图按 VP 路径加噪的中间状态，每批同为两张，六批用了 56–140 NFE。在 `t ≈ 0.99506`，其中一个生成状态的局部负特征值约为 −52,400，真实图加噪对照约为 −142 至 −166。按 Dopri5 的负实轴稳定区间估算，前一个收缩方向允许的步长量级为 `6.3e-5`，与上面的末段实测接近。

从头训练的参考配置使用 391,000 次参数更新、全局批 256、45,000 步学习率预热和峰值学习率 `5e-4`。预设使用零权重衰减的 Jittor AdamW 实现标准 Adam 更新，通过稳定计算修正末端 VP 方差，并使用附录 C 的像素变换 `x/128 - 1`。该配置与上文从第 20,000 步恢复的稳定化模型有不同的训练历史。 [论文附录 C](https://arxiv.org/html/2210.02747v2#A3) · [论文表 3](https://arxiv.org/html/2210.02747v2#A5.SS2)

```bash
python scripts/train_cifar10.py --use-cuda --save-state \
    --config configs/cifar10_fm_dif_table1.yaml --output-dir outputs/fm_dif_table1
```

### 固定 183 NFE 的指数多步采样

指数多步求解复用同一份训练 50,000 步的 EMA 权重、八个初始噪声种子（1000–1007）和同一 50,000 张 TF-GAN FID 流程。392 个批次各实测 183 次速度网络前向，积分终点仍为 `0.99999`。FID 为 7.4483，相对 Dopri5 基线增加 0.0708。同一台主机的八张 H100 采样墙钟从 7,064 秒降到 881 秒，分片采样耗时合计从 15.47 降到 1.88 H100·小时。

细分自适应诊断发现，在 16 张配对图上，`t=0.990–0.998` 占 941/1,400 次前向。指数多步预设在该区间安排 105 步。它对同一个 VP 速度场做数据预测换元，解析积分线性部分，并复用历史网络输出，每步实际调用一次。2,048 张筛查的配对 FID 差为 +0.0797，表中 7.4483 来自完整的 50,000 张。[DPM-Solver++](https://arxiv.org/abs/2211.01095) · [采样配置](../configs/cifar10_fm_dif_nfe183.yaml)

Flow Matching 论文表 1 的 CIFAR-10 FM-Dif 行报告 NFE 183，数值协议为 `atol=rtol=1e-5` 的自适应 Dopri5。本节的 183 对应固定步数的指数多步求解器。[Flow Matching 论文表 1](https://arxiv.org/html/2210.02747v2#S6.T1)

```bash
python scripts/eval_cifar10.py --config configs/cifar10_fm_dif_nfe183.yaml \
    --checkpoint outputs/weights/fm_dif-ema-step-050000.pkl --ema --use-cuda \
    --output outputs/cifar10/fm_dif_nfe183/samples.npz
```
