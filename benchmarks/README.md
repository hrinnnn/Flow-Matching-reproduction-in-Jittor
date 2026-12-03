# Jittor 与 PyTorch / SciPy 对照

这些数字来自本机 CPU，命令是 `python benchmarks/compare_frameworks.py`，原始结果在 `framework_parity.json`。没有安装 `torchdiffeq`，所以自适应求解器对的是 SciPy 的 `RK45`（同样是 Dormand–Prince 5(4)）和闭式解，定步长 RK4 直接对 PyTorch 手写的同一步法。

激活值整体偏移 50，用来放大 GroupNorm 方差算法的差别。`GroupNorm32` 用两遍公式 `E[(x-E[x])^2]`，和 PyTorch `F.group_norm` 的最大绝对误差是 `1.7e-5`。Jittor 自带的 `nn.GroupNorm` 用 `E[x^2]-E[x]^2]`，大激活时会相消，U-Net 没有用它。

| 对照 | 结果 |
|---|---|
| GroupNorm32 对 NumPy 两遍公式 | 最大绝对误差 `1.6e-5` |
| GroupNorm32 对 PyTorch | 最大绝对误差 `1.7e-5` |
| Jittor dopri5 对 `exp(-1)`，容差 `1e-5` | 绝对误差 `3.0e-6` |
| SciPy RK45 对 `exp(-1)`，同样容差 | 绝对误差 `2.3e-6`，26 次函数调用 |
| Jittor RK4，100 步，对 `exp(-1)` | 绝对误差 `1.6e-7` |
| PyTorch 同样的 RK4 | 绝对误差 `1.6e-7`，和 Jittor 的差是 `0` |

`odeint_adjoint` 用 `dz/dt = c z` 的闭式梯度做过检查：对 `c` 的梯度相对误差在 `2e-3` 以内（RK4，步长 0.05）。

## CIFAR-10 FM-Dif 采样效率（H100）

采样对照统一使用训练 50,000 步的无条件 FM-Dif EMA 权重、八个相同的初始噪声种子（1000–1007）、128 张的批大小和积分终点 `0.99999`。FID 使用同一 TensorFlow Inception `pool_3` 图、TF-GAN 距离和 CIFAR-10 训练集，生成图与真实图各 50,000 张。

| 采样器 | 平均 NFE | FID ↓ | 采样墙钟 |
|---|---:|---:|---:|
| Dopri5，`atol = rtol = 1e-5` | 1506.53 | 7.3775 | 1 小时 57 分 44 秒 |
| 均匀步长 RK4 | 192 | 8.0181 | 15 分 24 秒 |
| 四次幂时间网格 RK4 | 192 | 7.8119 | 15 分 24 秒 |
| 末段几何步长 RK4 | 480 | 7.5520 | 49 分 09 秒 |
| VP 三阶指数多步 | 183 | 7.4483 | 14 分 41 秒 |

末段几何步长版的 FID 增加 0.1746，通过本次 0.25 的退化容许线。八个分片的采样进程耗时总和由 15.47 降至 4.98 H100·小时，快 3.11 倍。采样墙钟从首个分片启动计到最后一个分片结束。基线在一台机器使用八张 H100，末段几何步长版在两台机器使用 7+1 张 H100，最后一个分片晚启动 7 分 55 秒。两次 FID 特征提取的时间单独计算。

在同一份权重和 16 张配对样本的诊断中，原生 Dopri5 共调用速度网络 1,352 次，其中 1,223 次落在积分最后 1%。同一速度场接入 `torchdiffeq` 后，最后 1% 仍占 899/1,028 次。固定步长预设把 120 个 RK4 积分步中的 88 步分配到 `t = 0.99` 之后，末段按剩余时间 `1 - t` 作几何间隔。每积分步调用速度网络四次，固定预算为 480 NFE。 [采样预设](../configs/cifar10_fm_dif_rk4.yaml)

```bash
python scripts/eval_cifar10.py --config configs/cifar10_fm_dif_rk4.yaml \
    --checkpoint path/to/ema-step-050000.pkl --ema --use-cuda \
    --output outputs/cifar10/fm_dif_rk4/samples.npz
```

### 183 NFE 指数多步采样

新预设复用同一份训练 50,000 步的 EMA 权重、八个初始噪声种子（1000–1007）和同一 50,000 张 TF-GAN FID 流程。392 个批次各实测 183 次速度网络前向，积分终点仍为 `0.99999`。FID 为 7.4483，相对 Dopri5 基线增加 0.0708。同一台主机的八张 H100 采样墙钟从 7,064 秒降到 881 秒，分片采样耗时合计从 15.47 降到 1.88 H100·小时。

细分自适应诊断发现，在 16 张配对图上，`t=0.990–0.998` 占 941/1,400 次前向。指数多步预设在该区间安排 105 步。它对同一个 VP 速度场做数据预测换元，解析积分线性部分，并复用历史网络输出，每步实际调用一次。2,048 张筛查的配对 FID 差为 +0.0797，表中 7.4483 来自完整的 50,000 张。[DPM-Solver++](https://arxiv.org/abs/2211.01095) · [采样配置](../configs/cifar10_fm_dif_nfe183.yaml)

Flow Matching 论文表 1 的 CIFAR-10 FM-Dif 行报告 NFE 183，数值协议为 `atol=rtol=1e-5` 的自适应 Dopri5。本节的 183 对应固定步数的指数多步求解器。[Flow Matching 论文表 1](https://arxiv.org/html/2210.02747v2#S6.T1)

```bash
python scripts/eval_cifar10.py --config configs/cifar10_fm_dif_nfe183.yaml \
    --checkpoint path/to/ema-step-050000.pkl --ema --use-cuda \
    --output outputs/cifar10/fm_dif_nfe183/samples.npz
```
