"""Use torchdiffeq's adaptive Dopri5 with a Jittor velocity model."""

import math

import jittor as jt


class TorchDopri5:
    """Bridge data across frameworks and leave all step control to torchdiffeq."""

    def __init__(self, velocity_model, *, time_coordinate="physical"):
        if time_coordinate not in {"physical", "log_remaining"}:
            raise ValueError(f"Unknown Dopri5 time coordinate: {time_coordinate!r}")
        try:
            import torch
            import torchdiffeq
        except ImportError as exc:
            raise RuntimeError("The torchdiffeq backend requires torch and torchdiffeq.") from exc
        self.torch = torch
        self.torchdiffeq = torchdiffeq
        self.velocity_model = velocity_model
        self.time_coordinate = time_coordinate
        self.last_nfe = 0
        self.last_nfe_at_or_after_0p99 = 0

    def sample(self, x_init, *, method, step_size, atol, rtol, time_grid, return_trajectory=False, **extras):
        if method != "dopri5" or step_size is not None:
            raise ValueError("The torchdiffeq backend uses adaptive Dopri5.")
        torch = self.torch
        device = torch.device("cuda" if jt.flags.use_cuda else "cpu")
        x0 = torch.from_numpy(x_init.numpy()).to(device)
        use_log_time = self.time_coordinate == "log_remaining"
        if use_log_time:
            if not all(0.0 <= t < 1.0 for t in time_grid):
                raise ValueError("Log remaining time requires physical times in [0, 1).")
            time_grid = [-math.log1p(-t) for t in time_grid]
        times = torch.tensor(time_grid, device=device, dtype=torch.float64)
        self.velocity_model.reset_nfe_counter()
        terminal_calls = 0

        def rhs(t, state):
            nonlocal terminal_calls
            coordinate = float(t)
            physical_time = -math.expm1(-coordinate) if use_log_time else coordinate
            before = self.velocity_model.get_nfe()
            x = jt.array(state.detach().cpu().contiguous().numpy())
            t_jittor = jt.array([physical_time], dtype=x.dtype)
            velocity = self.velocity_model(x=x, t=t_jittor, **extras)
            if physical_time >= 0.99:
                terminal_calls += self.velocity_model.get_nfe() - before
            drift = torch.from_numpy(velocity.numpy()).to(device=state.device, dtype=state.dtype)
            # s = -log(1-t), so dx/ds = (1-t) dx/dt. The error norm still sees x.
            return drift * math.exp(-coordinate) if use_log_time else drift

        with jt.no_grad(), torch.no_grad():
            trajectory = self.torchdiffeq.odeint(rhs, x0, times, method="dopri5", atol=atol, rtol=rtol)
            result = jt.array((trajectory if return_trajectory else trajectory[-1]).cpu().numpy())
        self.last_nfe = self.velocity_model.get_nfe()
        self.last_nfe_at_or_after_0p99 = terminal_calls
        return result
