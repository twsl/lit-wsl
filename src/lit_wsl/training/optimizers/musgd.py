"""Optimizer implementations shared across YOLO models."""

from collections.abc import Callable
from typing import Any, overload

import torch
from torch import Tensor
from torch.optim.optimizer import Optimizer, ParamsT


class MuSGD(Optimizer):
    """Hybrid SGD optimizer with Muon-inspired adaptive scaling.

    This optimizer combines classic SGD momentum updates with a lightweight
    adaptive normalization term inspired by Muon-style update scaling.
    """

    def __init__(
        self,
        params: ParamsT,
        lr: float = 1e-2,
        momentum: float = 0.9,
        dampening: float = 0.0,
        weight_decay: float = 0.0,
        nesterov: bool = False,
        mu_lr: float = 0.1,
        mu_momentum: float = 0.95,
        eps: float = 1e-8,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if mu_lr < 0.0 or mu_lr > 1.0:
            raise ValueError(f"Invalid mu_lr value: {mu_lr}")
        if mu_momentum < 0.0 or mu_momentum >= 1.0:
            raise ValueError(f"Invalid mu_momentum value: {mu_momentum}")
        if eps <= 0.0:
            raise ValueError(f"Invalid eps value: {eps}")
        if nesterov and (momentum <= 0.0 or dampening != 0.0):
            raise ValueError("Nesterov momentum requires a momentum and zero dampening")

        defaults = {
            "lr": lr,
            "momentum": momentum,
            "dampening": dampening,
            "weight_decay": weight_decay,
            "nesterov": nesterov,
            "mu_lr": mu_lr,
            "mu_momentum": mu_momentum,
            "eps": eps,
        }
        super().__init__(params, defaults)

    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        """Perform a single optimization step.

        Args:
            closure: Optional closure that reevaluates the model and returns the loss.

        Returns:
            The loss returned by closure when provided.
        """
        loss: float | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            dampening = group["dampening"]
            weight_decay = group["weight_decay"]
            nesterov = group["nesterov"]
            mu_lr = group["mu_lr"]
            mu_momentum = group["mu_momentum"]
            eps = group["eps"]

            for parameter in group["params"]:
                if parameter.grad is None:
                    continue

                gradient = parameter.grad
                if gradient.is_sparse:
                    raise RuntimeError("MuSGD does not support sparse gradients")

                update = gradient
                if weight_decay != 0:
                    update = update.add(parameter, alpha=weight_decay)

                state = self.state[parameter]

                if momentum != 0:
                    momentum_buffer = state.get("momentum_buffer")
                    if momentum_buffer is None:
                        momentum_buffer = torch.clone(update).detach()
                    else:
                        momentum_buffer.mul_(momentum).add_(update, alpha=1 - dampening)
                    state["momentum_buffer"] = momentum_buffer
                    update = update.add(momentum_buffer, alpha=momentum) if nesterov else momentum_buffer

                if mu_lr > 0:
                    mu_buffer = state.get("mu_buffer")
                    squared = update.square()
                    if mu_buffer is None:
                        mu_buffer = torch.clone(squared).detach()
                    else:
                        mu_buffer.mul_(mu_momentum).add_(squared, alpha=1.0 - mu_momentum)
                    state["mu_buffer"] = mu_buffer

                    adaptive_update = update / mu_buffer.sqrt().add_(eps)
                    update = update.mul(1.0 - mu_lr).add(adaptive_update, alpha=mu_lr)

                parameter.add_(update, alpha=-lr)

        return loss
