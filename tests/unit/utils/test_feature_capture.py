from lit_wsl.utils.feature_ref import FeatureRef
import pytest
import torch
from torch import nn

from lit_wsl.utils.feature_capture import FeatureCapture, rgetattr


class SimpleModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block = nn.Sequential(nn.Identity(), nn.Identity())
        self.unused = nn.Identity()
        self.forward_calls = 0

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        self.forward_calls += 1
        return self.block(value)


class RepeatedModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Identity()

    def forward(self, value: torch.Tensor, offset: float = 0.0) -> torch.Tensor:
        first = self.layer(value)
        second = self.layer(first + 1.0)
        return second + offset


class RepeatedThreeTimesModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Identity()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = self.layer(value)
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


class RaisingModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Identity()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        _ = self.layer(value)
        raise RuntimeError("forward failed")


def test_from_layers_captures_nested_module_and_cleans_up_hooks() -> None:
    model = SimpleModel()
    capture = FeatureCapture.from_layers({"block.1": "second"})

    features, output = capture(model, torch.tensor([1.0]))

    assert model.forward_calls == 1
    assert torch.equal(output, torch.tensor([1.0]))
    assert torch.equal(features["second"], torch.tensor([1.0]))
    assert not model.block[1]._forward_hooks


def test_capture_selects_output_extractor_and_repeated_calls() -> None:
    model = RepeatedModel()
    capture = FeatureCapture(
        [
            FeatureRef("all_calls", "layer"),
            FeatureRef("first_call", "layer", call_selection="first"),
            FeatureRef("last_call", "layer", call_selection="last"),
            FeatureRef("output", extractor=lambda value: value.sum()),
        ]
    )

    features, output = capture(model, torch.tensor([[2.0]]), offset=3.0)

    assert torch.equal(output, torch.tensor([[6.0]]))
    assert isinstance(features["all_calls"], list)
    assert len(features["all_calls"]) == 2
    assert torch.equal(features["all_calls"][0], torch.tensor([[2.0]]))
    assert torch.equal(features["all_calls"][1], torch.tensor([[3.0]]))
    assert torch.equal(features["first_call"], torch.tensor([[2.0]]))
    assert torch.equal(features["last_call"], torch.tensor([[3.0]]))
    assert torch.equal(features["output"], torch.tensor(6.0))
    assert not model.layer._forward_hooks


def test_three_repeated_calls_are_all_aggregated() -> None:
    model = RepeatedThreeTimesModel()
    capture = FeatureCapture.from_layers({"layer": "layer_output"})

    features, _ = capture(model, torch.tensor([5.0]))

    assert isinstance(features["layer_output"], list)
    assert len(features["layer_output"]) == 3
    assert all(torch.equal(output, torch.tensor([5.0])) for output in features["layer_output"])


def test_list_output_is_not_treated_as_repeated_calls() -> None:
    model = ListOutputModel()
    capture = FeatureCapture.from_layers({"layer": "layer_output"})

    features, _ = capture(model, torch.tensor([4.0]))

    assert isinstance(features["layer_output"], list)
    assert len(features["layer_output"]) == 2


def test_invoke_runs_custom_callable_with_hooks() -> None:
    model = RepeatedModel()
    capture = FeatureCapture([FeatureRef("last", "layer", call_selection="last")])

    features, output = capture.invoke(model, lambda current_model: current_model(torch.tensor([2.0]), offset=4.0))

    assert torch.equal(output, torch.tensor([7.0]))
    assert torch.equal(features["last"], torch.tensor([3.0]))
    assert not model.layer._forward_hooks


def test_empty_features_still_runs_model() -> None:
    model = SimpleModel()
    capture = FeatureCapture()

    features, output = capture(model, torch.tensor([7.0]))

    assert features == {}
    assert model.forward_calls == 1
    assert torch.equal(output, torch.tensor([7.0]))


def test_final_output_only_capture_registers_no_hooks() -> None:
    model = SimpleModel()
    capture = FeatureCapture([FeatureRef("sum", extractor=lambda value: value.sum())])

    features, output = capture(model, torch.tensor([2.0, 3.0]))

    assert torch.equal(output, torch.tensor([2.0, 3.0]))
    assert torch.equal(features["sum"], torch.tensor(5.0))
    assert not model.block._forward_hooks


def test_captured_features_reset_between_calls() -> None:
    model = RepeatedModel()
    capture = FeatureCapture.from_layers({"layer": "layer_output"})

    first, _ = capture(model, torch.tensor([1.0]))
    second, _ = capture(model, torch.tensor([10.0]))

    assert len(first["layer_output"]) == 2
    assert len(second["layer_output"]) == 2
    assert torch.equal(second["layer_output"][0], torch.tensor([10.0]))
    assert torch.equal(second["layer_output"][1], torch.tensor([11.0]))


def test_missing_module_raises_and_leaves_no_hooks() -> None:
    model = SimpleModel()
    capture = FeatureCapture.from_layers({"block": "block", "missing": "missing"})

    with pytest.raises(AttributeError, match="missing"):
        capture(model, torch.tensor([1.0]))

    assert not model.block._forward_hooks


def test_non_module_attribute_raises_type_error() -> None:
    model = SimpleModel()
    model.custom_attr = "test_value"
    capture = FeatureCapture.from_layers({"custom_attr": "custom"})

    with pytest.raises(TypeError, match="not a torch.nn.Module"):
        capture(model, torch.tensor([1.0]))


def test_uncalled_hooked_module_raises_runtime_error() -> None:
    model = SimpleModel()
    capture = FeatureCapture([FeatureRef("unused", "unused")])

    with pytest.raises(RuntimeError, match="was not called"):
        capture(model, torch.tensor([1.0]))

    assert not model.unused._forward_hooks


def test_forward_exception_removes_hooks() -> None:
    model = RaisingModel()
    capture = FeatureCapture([FeatureRef("layer", "layer")])

    with pytest.raises(RuntimeError, match="forward failed"):
        capture(model, torch.tensor([1.0]))

    assert not model.layer._forward_hooks


def test_rejects_duplicate_names_and_invalid_entries() -> None:
    with pytest.raises(ValueError, match="unique"):
        FeatureCapture([FeatureRef("feature"), FeatureRef("feature", "layer")])

    with pytest.raises(TypeError, match="FeatureRef"):
        FeatureCapture(["not_a_ref"])  # type: ignore[list-item]  # intentional runtime validation test


def test_rgetattr_resolves_nested_attributes_and_defaults() -> None:
    model = SimpleModel()

    assert rgetattr(model, "block.1") is model.block[1]
    assert rgetattr(model, "missing", nn.Identity()) is not None
