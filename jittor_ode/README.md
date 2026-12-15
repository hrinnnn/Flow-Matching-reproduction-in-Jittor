# jittor_ode

独立的 Jittor 常微分方程求解器。采样、轨迹积分、伴随梯度和散度估计均可直接调用。示例在安装 Jittor 后从仓库根目录运行，计算无需下载图像模型。

## 接口

| 接口 | 用途 |
|---|---|
| `ODESolver.sample` | 按 `velocity(x=..., t=...)` 调用速度场，`last_nfe` 记录实际函数求值次数 |
| `odeint` | 按 `func(t, y)` 调用右端函数，返回指定时间点上的状态 |
| `odeint_adjoint` | 反向求解伴随方程，避免保留每个 Runge–Kutta 阶段的计算图 |
| `hutchinson_divergence` | 用向量雅可比积估计散度，默认使用 Rademacher 探针 |
| `ODESolver.compute_likelihood` | 在反向积分时累积散度，估计输入数据的对数密度 |

定步长方法包括 `euler`、`midpoint`、`heun3` 和 `rk4`。自适应 `dopri5` 使用 Dormand–Prince 5(4) 误差估计，按指定容差调整步长。被拒绝的试探也会产生函数调用。

## 用法

```python
import jittor as jt
from jittor_ode import ODESolver, hutchinson_divergence

def velocity(x, t, **kwargs):
    return -x

solver = ODESolver(velocity)
x1 = solver.sample(jt.randn((16, 8)), method="dopri5", atol=1e-5, rtol=1e-5)
print("NFE", solver.last_nfe)

x = jt.randn((4, 8))
x.start_grad()
y = -0.3 * x
div, _ = hutchinson_divergence(y, x)
```

对于上述线性场 `y = -0.3 * x`，每个 8 维样本的解析散度为 −2.4。更多测试覆盖收敛阶、函数调用计数和解析似然。

```bash
python -m pytest -q tests/test_ode_solver.py
```

[求解器实现](solver.py) · [伴随法](adjoint.py) · [权重转换](../tools/convert_unet_weights.py) · [CIFAR-10 权重](../pretrained/cifar10/README.md) · [性能与数值对照](../benchmarks/README.md)
