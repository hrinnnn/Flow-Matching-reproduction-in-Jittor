"""Checks the VP exponential update against an analytic Gaussian path."""

import jittor as jt
import numpy as np

from jfm.paths.scheduler import VPScheduler
from jfm.solvers.vp_multistep import VPExponentialMultistep
from jfm.utils.model_wrapper import ModelWrapper


class ConstantTargetField(ModelWrapper):
    def __init__(self, scheduler, target):
        super().__init__(None)
        self.scheduler = scheduler
        self.target = target

    def execute(self, x, t, **extras):
        self.nfe_counter += 1
        coeff = self.scheduler(t)
        drift = coeff.d_sigma_t / coeff.sigma_t
        data = coeff.d_alpha_t - drift * coeff.alpha_t
        return drift * x + data * self.target


def test_vp_multistep_constant_target_and_nfe_on_segmented_grid():
    scheduler = VPScheduler()
    noise = jt.array([0.35, -0.7])
    target = jt.array([0.7, -0.2])
    end_time = 0.97
    initial = scheduler(jt.array([0.0]))
    end = scheduler(jt.array([end_time]))
    x_init = initial.sigma_t * noise + initial.alpha_t * target
    exact = end.sigma_t * noise + end.alpha_t * target
    field = ConstantTargetField(scheduler, target)
    sampler = VPExponentialMultistep(field, scheduler, end_time, 12, [(0.8, 8), (end_time, 4)])
    result = sampler.sample(x_init)
    np.testing.assert_allclose(result.numpy(), exact.numpy(), rtol=1e-5, atol=1e-6)
    assert sampler.last_nfe == field.get_nfe() == 12
