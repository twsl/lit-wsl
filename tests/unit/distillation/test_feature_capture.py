import pytest
import torch
from torch import nn

from lit_wsl.distillation.features import FeatureCapture, FeatureRef
from lit_wsl.distillation.model_invocation import ModelInvocation


class RepeatedModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block = nn.Identity()

    def forward(self, value: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
        return self.block(self.block(value)) + offset


class RaisingModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block = nn.Identity()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        _ = self.block(value)
        raise RuntimeError("forward failed")


def test_feature_capture_selects_output_and_repeated_intermediate_calls() -> None:
    model = RepeatedModel()
    capture = FeatureCapture(
        [
            FeatureRef("repeated", "block"),
            FeatureRef("last", "block", call_selection="last"),
            FeatureRef("output", extractor=lambda value: value.sum()),
        ]
    )

    features, output = capture(
        model,
        ModelInvocation((torch.tensor([[2.0]]),), {"offset": torch.tensor([[3.0]])}),
    )

    assert torch.equal(output, torch.tensor([[5.0]]))
    assert len(features["repeated"]) == 2
    assert torch.equal(features["last"], torch.tensor([[2.0]]))
    assert torch.equal(features["output"], torch.tensor(5.0))
    assert not model.block._forward_hooks


def test_model_invocation_copies_keyword_arguments() -> None:
    kwargs = {"offset": torch.tensor([[1.0]])}
    invocation = ModelInvocation((torch.tensor([[2.0]]),), kwargs)

    kwargs["new"] = "value"

    assert "new" not in invocation.kwargs


def test_feature_capture_removes_hooks_after_forward_error() -> None:
    model = RaisingModel()
    capture = FeatureCapture([FeatureRef("block", "block")])

    with pytest.raises(RuntimeError, match="forward failed"):
        capture(model, ModelInvocation((torch.ones(1),)))

    assert not model.block._forward_hooks


def test_feature_capture_rejects_duplicate_aliases() -> None:
    with pytest.raises(ValueError, match="unique"):
        FeatureCapture([FeatureRef("feature"), FeatureRef("feature", "layer")])
