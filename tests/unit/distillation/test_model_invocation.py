import torch
from torch import nn

from lit_wsl.distillation import FeatureCapture, FeatureRef, ModelInvocation


class OffsetModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block = nn.Identity()

    def forward(self, value: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
        return self.block(value) + offset


def test_model_invocation_copies_keyword_arguments() -> None:
    kwargs = {"offset": torch.tensor([[1.0]])}
    invocation = ModelInvocation((torch.tensor([[2.0]]),), kwargs)

    kwargs["new"] = "value"

    assert "new" not in invocation.kwargs


def test_feature_capture_invoke_accepts_model_invocation() -> None:
    model = OffsetModel()
    capture = FeatureCapture([FeatureRef("block", "block")])
    invocation = ModelInvocation((torch.tensor([[2.0]]),), {"offset": torch.tensor([[3.0]])})

    features, output = capture.invoke(model, invocation)

    assert torch.equal(features["block"], torch.tensor([[2.0]]))
    assert torch.equal(output, torch.tensor([[5.0]]))
    assert not model.block._forward_hooks
