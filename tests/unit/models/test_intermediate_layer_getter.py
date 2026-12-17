import pytest
import torch
from torch import nn

from lit_wsl.models import IntermediateLayerGetter
from lit_wsl.models.intermediate_layer_getter import rgetattr


class SimpleModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block = nn.Sequential(nn.Identity(), nn.Identity())
        self.forward_calls = 0

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        self.forward_calls += 1
        return self.block(value)


class RepeatedModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Identity()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = self.layer(value)
        return self.layer(value)


class ListOutputModule(nn.Module):
    def forward(self, value: torch.Tensor) -> list[torch.Tensor]:
        return [value, value + 1]


class ListOutputModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer = ListOutputModule()

    def forward(self, value: torch.Tensor) -> list[torch.Tensor]:
        return self.layer(value)


class RepeatedThreeTimesModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Identity()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = self.layer(value)
        value = self.layer(value)
        return self.layer(value)


class RaisingModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Identity()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("forward failed")


class KeywordModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Identity()

    def forward(self, value: torch.Tensor, offset: float = 0.0) -> torch.Tensor:
        return self.layer(value + offset)


def test_keep_output_true_and_nested_module() -> None:
    model = SimpleModel()
    getter = IntermediateLayerGetter(model, {"block.1": "second"})

    intermediates, output = getter(torch.tensor([1.0]))

    assert model.forward_calls == 1
    assert torch.equal(output, torch.tensor([1.0]))
    assert torch.equal(intermediates["second"], torch.tensor([1.0]))


def test_keep_output_false_still_runs_forward() -> None:
    model = SimpleModel()
    getter = IntermediateLayerGetter(model, {"block": "block"}, keep_output=False)

    intermediates, output = getter(torch.tensor([2.0]))

    assert model.forward_calls == 1
    assert output is None
    assert torch.equal(intermediates["block"], torch.tensor([2.0]))


def test_repeated_module_calls_are_aggregated() -> None:
    model = RepeatedModel()
    getter = IntermediateLayerGetter(model, {"layer": "layer_output"})

    intermediates, _ = getter(torch.tensor([3.0]))

    assert isinstance(intermediates["layer_output"], list)
    assert len(intermediates["layer_output"]) == 2
    assert torch.equal(intermediates["layer_output"][0], torch.tensor([3.0]))
    assert torch.equal(intermediates["layer_output"][1], torch.tensor([3.0]))


def test_list_output_is_not_treated_as_repeated_calls() -> None:
    model = ListOutputModel()
    getter = IntermediateLayerGetter(model, {"layer": "layer_output"})

    intermediates, _ = getter(torch.tensor([4.0]))

    assert isinstance(intermediates["layer_output"], list)
    assert len(intermediates["layer_output"]) == 2


def test_missing_module_removes_already_registered_hooks() -> None:
    model = SimpleModel()
    getter = IntermediateLayerGetter(model, {"block": "block", "missing": "missing"})

    with pytest.raises(AttributeError, match="Module missing not found"):
        getter(torch.tensor([1.0]))

    assert not model.block._forward_hooks


def test_forward_exception_removes_hooks() -> None:
    model = RaisingModel()
    getter = IntermediateLayerGetter(model, {"layer": "layer_output"})

    with pytest.raises(RuntimeError, match="forward failed"):
        getter(torch.tensor([1.0]))

    assert not model.layer._forward_hooks


def test_three_repeated_calls_are_all_aggregated() -> None:
    model = RepeatedThreeTimesModel()
    getter = IntermediateLayerGetter(model, {"layer": "layer_output"})

    intermediates, _ = getter(torch.tensor([5.0]))

    assert isinstance(intermediates["layer_output"], list)
    assert len(intermediates["layer_output"]) == 3
    assert all(torch.equal(output, torch.tensor([5.0])) for output in intermediates["layer_output"])


def test_intermediates_reset_between_calls() -> None:
    model = RepeatedModel()
    getter = IntermediateLayerGetter(model, {"layer": "layer_output"})

    first, _ = getter(torch.tensor([1.0]))
    second, _ = getter(torch.tensor([2.0]))

    assert len(first["layer_output"]) == 2
    assert len(second["layer_output"]) == 2
    assert torch.equal(second["layer_output"][0], torch.tensor([2.0]))


def test_kwargs_are_forwarded_to_model() -> None:
    model = KeywordModel()
    getter = IntermediateLayerGetter(model, {"layer": "layer_output"})

    intermediates, output = getter(torch.tensor([1.0]), offset=4.0)

    assert torch.equal(output, torch.tensor([5.0]))
    assert torch.equal(intermediates["layer_output"], torch.tensor([5.0]))


def test_empty_return_layers_still_runs_model() -> None:
    model = SimpleModel()
    getter = IntermediateLayerGetter(model, {})

    intermediates, output = getter(torch.tensor([7.0]))

    assert intermediates == {}
    assert model.forward_calls == 1
    assert torch.equal(output, torch.tensor([7.0]))


def test_success_removes_registered_hooks() -> None:
    model = SimpleModel()
    getter = IntermediateLayerGetter(model, {"block.1": "second"})

    getter(torch.tensor([1.0]))

    assert not model.block[1]._forward_hooks


def test_rgetattr_resolves_nested_attributes_and_defaults() -> None:
    model = SimpleModel()

    assert rgetattr(model, "block.1") is model.block[1]
    assert rgetattr(model, "missing", nn.Identity()) is not None


def test_non_module_attribute_is_reported_as_missing_module() -> None:
    model = SimpleModel()
    model.custom_attr = "test_value"
    getter = IntermediateLayerGetter(model, {"custom_attr": "custom"})

    with pytest.raises(AttributeError, match="Module custom_attr not found"):
        getter(torch.tensor([1.0]))
