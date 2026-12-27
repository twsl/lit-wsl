from typing import Any

import pytest
import torch
from torch import nn

from lit_wsl.training import MuSGD


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"lr": -0.1}, "learning rate"),
        ({"momentum": -0.1}, "momentum"),
        ({"weight_decay": -0.1}, "weight_decay"),
        ({"mu_lr": 1.1}, "mu_lr"),
        ({"mu_momentum": 1.0}, "mu_momentum"),
        ({"eps": 0.0}, "eps"),
        ({"nesterov": True, "momentum": 0.0}, "Nesterov"),
    ],
)
def test_musgd_rejects_invalid_hyperparameters(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        MuSGD([nn.Parameter(torch.tensor([1.0]))], **kwargs)


def test_musgd_applies_momentum_with_sgd_update() -> None:
    parameter = nn.Parameter(torch.tensor([1.0]))
    optimizer = MuSGD([parameter], lr=0.1, momentum=0.5, mu_lr=0.0)

    parameter.grad = torch.tensor([1.0])
    optimizer.step()
    parameter.grad = torch.tensor([3.0])
    optimizer.step()

    assert parameter.item() == pytest.approx(0.55)
    assert optimizer.state[parameter]["momentum_buffer"].item() == pytest.approx(3.5)


def test_musgd_blends_adaptive_unit_gradient() -> None:
    parameter = nn.Parameter(torch.tensor([2.0, 4.0]))
    optimizer = MuSGD(
        [parameter],
        lr=0.25,
        momentum=0.0,
        mu_lr=1.0,
        mu_momentum=0.0,
        eps=1e-12,
    )
    parameter.grad = torch.tensor([3.0, -4.0])

    optimizer.step()

    assert torch.allclose(parameter, torch.tensor([1.75, 4.25]), atol=1e-6)
    assert torch.equal(optimizer.state[parameter]["mu_buffer"], torch.tensor([9.0, 16.0]))


def test_musgd_returns_closure_loss() -> None:
    parameter = nn.Parameter(torch.tensor([1.0]))
    optimizer = MuSGD([parameter])
    calls = 0

    def closure() -> float:
        nonlocal calls
        calls += 1
        parameter.grad = torch.tensor([1.0])
        return 2.5

    loss = optimizer.step(closure)

    assert loss == 2.5
    assert calls == 1
    assert parameter.item() != 1.0


def test_musgd_rejects_sparse_gradients() -> None:
    parameter = nn.Parameter(torch.ones(2))
    optimizer = MuSGD([parameter])
    parameter.grad = torch.sparse_coo_tensor(
        indices=torch.tensor([[0]]),
        values=torch.tensor([1.0]),
        size=(2,),
    )

    with pytest.raises(RuntimeError, match="sparse"):
        optimizer.step()
