"""Exponential moving average of a Jittor module.

The decay warmup matches ``facebookresearch/flow_matching/examples/image/models/ema.py``:
``decay = min(decay, (1 + n) / (10 + n))``. Shadow weights are ``stop_grad`` so Adam
does not update them. Call :meth:`update` after each optimizer step, and
:meth:`copy_to_model` before evaluation.
"""

from typing import List

import jittor as jt
from jittor import nn


class EMA(nn.Module):
    def __init__(self, model: nn.Module, decay: float = 0.9999):
        super().__init__()
        self.model = model
        self.decay = float(decay)
        self.num_updates = jt.zeros((1,), dtype=jt.int32).stop_grad()
        self.shadows = nn.Module()
        self._shadow_vars: List[jt.Var] = []
        for i, param in enumerate(model.parameters()):
            shadow = jt.zeros_like(param).stop_grad()
            shadow.assign(param.detach())
            setattr(self.shadows, f"p{i}", shadow)
            self._shadow_vars.append(shadow)
        self._backup: List[jt.Var] = []

    def update(self) -> None:
        self.num_updates.assign(self.num_updates + 1)
        step = int(self.num_updates.item())
        decay = min(self.decay, (1.0 + step) / (10.0 + step))
        one_minus = 1.0 - decay
        for shadow, param in zip(self._shadow_vars, self.model.parameters()):
            shadow.assign(shadow * decay + param.detach() * one_minus)
        # Materialize shadows before the next update to bound Jittor's lazy graph.
        jt.sync(self._shadow_vars)

    @staticmethod
    def _assign_weights(param: jt.Var, value: jt.Var) -> None:
        # Jittor assign adopts the source node, including its gradient state.
        restored = value.detach()
        if param.is_stop_grad():
            restored.stop_grad()
        else:
            restored.start_grad()
        param.assign(restored)

    def copy_to_model(self) -> None:
        self._backup = []
        for shadow, param in zip(self._shadow_vars, self.model.parameters()):
            self._backup.append(param.detach().stop_grad())
            self._assign_weights(param, shadow)

    def restore(self) -> None:
        if not self._backup:
            raise RuntimeError("restore() called before copy_to_model().")
        for backup, param in zip(self._backup, self.model.parameters()):
            self._assign_weights(param, backup)
        self._backup = []
