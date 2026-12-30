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

            buckets: dict[tuple[torch.device, torch.dtype], tuple[list[Tensor], list[Tensor]]] = {}
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None:
                    continue
                if gradient.is_sparse:
                    raise RuntimeError("MuSGD does not support sparse gradients")

                bucket_key = (parameter.device, parameter.dtype)
                bucket = buckets.get(bucket_key)
                if bucket is None:
                    buckets[bucket_key] = ([parameter], [gradient])
                else:
                    bucket[0].append(parameter)
                    bucket[1].append(gradient)

            for params, grads in buckets.values():
                updates: list[Tensor] = (
                    list(torch._foreach_add(grads, params, alpha=weight_decay)) if weight_decay != 0 else list(grads)
                )

                if momentum != 0:
                    all_mom_bufs: list[Tensor] = []
                    existing_bufs: list[Tensor] = []
                    existing_updates: list[Tensor] = []
                    for param, update in zip(params, updates, strict=True):
                        state = self.state[param]
                        momentum_buffer = state.get("momentum_buffer")
                        if momentum_buffer is None:
                            momentum_buffer = torch.clone(update).detach()
                            state["momentum_buffer"] = momentum_buffer
                        else:
                            existing_bufs.append(momentum_buffer)
                            existing_updates.append(update)
                        all_mom_bufs.append(momentum_buffer)

                    if existing_bufs:
                        torch._foreach_mul_(existing_bufs, momentum)
                        torch._foreach_add_(existing_bufs, existing_updates, alpha=1.0 - dampening)

                    updates = (
                        list(torch._foreach_add(updates, all_mom_bufs, alpha=momentum)) if nesterov else all_mom_bufs
                    )

                if mu_lr > 0:
                    squared = torch._foreach_mul(updates, updates)
                    all_mu_bufs: list[Tensor] = []
                    existing_mu_bufs: list[Tensor] = []
                    existing_squared: list[Tensor] = []
                    for param, sq in zip(params, squared, strict=True):
                        state = self.state[param]
                        mu_buffer = state.get("mu_buffer")
                        if mu_buffer is None:
                            mu_buffer = torch.clone(sq).detach()
                            state["mu_buffer"] = mu_buffer
                        else:
                            existing_mu_bufs.append(mu_buffer)
                            existing_squared.append(sq)
                        all_mu_bufs.append(mu_buffer)

                    if existing_mu_bufs:
                        torch._foreach_mul_(existing_mu_bufs, mu_momentum)
                        torch._foreach_add_(existing_mu_bufs, existing_squared, alpha=1.0 - mu_momentum)

                    denom = list(torch._foreach_sqrt(all_mu_bufs))
                    torch._foreach_add_(denom, eps)
                    adaptive_updates = list(torch._foreach_div(updates, denom))
                    if mu_lr == 1.0:
                        updates = adaptive_updates
                    else:
                        blended = list(torch._foreach_mul(updates, 1.0 - mu_lr))
                        torch._foreach_add_(blended, adaptive_updates, alpha=mu_lr)
                        updates = blended

                torch._foreach_add_(params, updates, alpha=-lr)

        return loss
