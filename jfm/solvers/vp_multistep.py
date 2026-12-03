"""Exponential multistep sampling for a variance-preserving velocity field."""

import math

import jittor as jt
import numpy as np

from jfm.paths.scheduler import VPScheduler
from jfm.utils.model_wrapper import ModelWrapper


class VPExponentialMultistep:
    """Integrate the VP probability-flow ODE with third-order data prediction.

    For log-SNR time lambda = log(alpha / sigma), d(x / sigma)/d lambda
    equals exp(lambda) times the data prediction. Integrating the linear
    part exactly gives the DPM-Solver++ data-prediction update. Approximate
    the remaining integral using the last three network evaluations.

    https://arxiv.org/abs/2211.01095
    """

    def __init__(
        self,
        velocity: ModelWrapper,
        scheduler: VPScheduler,
        t_end: float,
        nfe: int,
        time_segments=None,
    ):
        self.velocity = velocity
        self.last_nfe = 0
        b = scheduler.beta_min
        db = scheduler.beta_max - b

        if not 0.0 < t_end < 1.0 or b < 0.0 or db < 0.0 or b + db <= 0.0:
            raise ValueError("VP sampling needs a positive schedule and an endpoint between zero and one.")
        if isinstance(nfe, bool) or not isinstance(nfe, int) or nfe <= 0:
            raise ValueError("The VP sampler requires a positive integer NFE budget.")

        def half_log_snr(t):
            time_to_data = 1.0 - t
            integral = time_to_data * (b + 0.5 * time_to_data * db)
            return -0.5 * (integral + math.log(-math.expm1(-integral)))

        # Each pair sets a physical-time endpoint and a step count in log-SNR.
        segments = time_segments if time_segments is not None else [(t_end, nfe)]
        start = 0.0
        parts = [np.array([half_log_snr(start)])]
        for end, count in segments:
            if not start < end <= t_end or isinstance(count, bool) or not isinstance(count, int) or count <= 0:
                raise ValueError("VP time segments need increasing endpoints and positive integer step counts.")
            parts.append(np.linspace(half_log_snr(start), half_log_snr(end), count + 1)[1:])
            start = end
        lambdas = np.concatenate(parts)
        if start != t_end or len(lambdas) != nfe + 1:
            raise ValueError("VP time segments must reach the sampling endpoint and sum to the NFE budget.")

        integral = np.logaddexp(0.0, -2.0 * lambdas)
        times = 1.0 - 2.0 * integral / (b + np.sqrt(b * b + 2.0 * db * integral))
        times[0], times[-1] = 0.0, t_end
        if np.any(np.diff(times) <= 0.0):
            raise ValueError("The configured VP time grid is not strictly increasing.")
        alpha = np.exp(-0.5 * integral)
        sigma = np.sqrt(-np.expm1(-integral))
        beta = b + db * (1.0 - times)

        # Precompute the exponential quadrature weights on the nonuniform mesh.
        self.steps = []
        unit, quadrature = np.polynomial.legendre.leggauss(8)
        unit = (unit + 1.0) / 2.0
        for i in range(nfe):
            h = lambdas[i + 1] - lambdas[i]
            order = min(3, i + 1)
            past = (lambdas[i - np.arange(order)] - lambdas[i]) / h
            basis = np.vander(past, N=order, increasing=True).T
            kernel = np.exp(-h * (1.0 - unit))
            moments = [0.5 * h * np.dot(quadrature, kernel * unit ** k) for k in range(order)]
            weights = np.linalg.solve(basis, moments)
            weights *= alpha[i + 1]
            state_scale = sigma[i + 1] / sigma[i]
            velocity_scale = 2.0 * sigma[i] ** 2 / (beta[i] * alpha[i])
            self.steps.append((
                float(times[i]), float(state_scale), float(alpha[i]),
                float(velocity_scale), weights.tolist(),
            ))

    def sample(self, x_init, **extras):
        self.velocity.reset_nfe_counter()
        previous = []
        x = x_init
        with jt.no_grad():
            for t, state_scale, alpha, velocity_scale, weights in self.steps:
                velocity = self.velocity(x=x, t=jt.array([t], dtype=x.dtype), **extras)
                prediction = alpha * x + velocity_scale * velocity
                previous.insert(0, prediction)
                result = state_scale * x
                for weight, value in zip(weights, previous):
                    result = result + weight * value
                previous = previous[:3]
                x = result
        self.last_nfe = self.velocity.get_nfe()
        return x
