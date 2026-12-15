"""Standalone ODE integrators and divergence estimators for Jittor.

Integrate a neural vector field using fixed or adaptive steps. The solvers
are independent of the training and image evaluation packages.

Example::

    import jittor as jt
    from jittor_ode import ODESolver, odeint

    def velocity(x, t, **_):
        return -x

    solver = ODESolver(velocity)
    x1 = solver.sample(jt.randn((8, 4)), method="dopri5", atol=1e-5, rtol=1e-5)
    print(solver.last_nfe)
"""

from jittor_ode.adjoint import odeint_adjoint
from jittor_ode.compat import odeint
from jittor_ode.hutchinson import hutchinson_divergence, rademacher_like
from jittor_ode.solver import ODESolver, SUPPORTED_SOLVERS, odeint_jittor
from jittor_ode.tensor_utils import gaussian_log_prob, gradient

__all__ = [
    "ODESolver",
    "SUPPORTED_SOLVERS",
    "gaussian_log_prob",
    "gradient",
    "hutchinson_divergence",
    "odeint",
    "odeint_adjoint",
    "odeint_jittor",
    "rademacher_like",
]
