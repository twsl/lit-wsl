from collections.abc import Callable
from functools import partial
from typing import Any

import pytest

from lit_wsl.data.weights.base import Weights, WeightsEnum
from lit_wsl.data.weights.hf import (
    HuggingFaceWeights,
    HuggingFaceWeightsEnum,
)


def make_base_weights(transform: Callable[..., Any], meta: dict[str, Any]) -> Weights:
    return Weights(url="https://example.com/model.bin", transforms=transform, meta=meta)


def make_hugging_face_weights(transform: Callable[..., Any], meta: dict[str, Any]) -> HuggingFaceWeights:
    return HuggingFaceWeights(
        organization="example",
        repo_name="model",
        filename="model.bin",
        transforms=transform,
        meta=meta,
    )


@pytest.mark.parametrize(
    ("weights", "weights_type"),
    [
        pytest.param(make_base_weights(print, {"size": 10}), Weights, id="base"),
        pytest.param(make_hugging_face_weights(print, {"size": 10}), HuggingFaceWeights, id="hugging-face"),
    ],
)
def test_public_inheritance(weights: Weights, weights_type: type[Weights]) -> None:
    assert isinstance(weights, Weights)
    assert isinstance(weights, weights_type)
    assert weights.transforms is print
    assert weights.meta == {"size": 10}


@pytest.mark.parametrize(
    "weights_factory",
    [make_base_weights, make_hugging_face_weights],
    ids=["base", "hugging-face"],
)
def test_partial_transform_equality(weights_factory: Callable[..., Weights]) -> None:
    transform = partial(print, "weights")

    first = weights_factory(transform, {"size": 10})
    second = weights_factory(transform, {"size": 10})

    assert first == second


class ExampleWeights(WeightsEnum):
    DEFAULT = make_base_weights(print, {"size": 10})


class ExampleHuggingFaceWeights(HuggingFaceWeightsEnum):
    DEFAULT = HuggingFaceWeights(
        organization="example",
        repo_name="model",
        filename="pytorch_model.bin",
        revision="main",
        additional_files=["config.json", "tokenizer.json"],
    )


@pytest.mark.parametrize(
    ("enum_member", "enum_type", "weights_type"),
    [
        pytest.param(ExampleWeights.DEFAULT, ExampleWeights, Weights, id="base"),
        pytest.param(
            ExampleHuggingFaceWeights.DEFAULT,
            ExampleHuggingFaceWeights,
            HuggingFaceWeights,
            id="hugging-face",
        ),
    ],
)
def test_weights_enum_inheritance(
    enum_member: WeightsEnum,
    enum_type: type[WeightsEnum],
    weights_type: type[Weights],
) -> None:
    assert isinstance(enum_member, WeightsEnum)
    assert isinstance(enum_member.value, weights_type)
    assert enum_type.verify(f"{enum_type.__name__}.DEFAULT") is enum_member


@pytest.mark.parametrize(
    ("enum_member", "expected_url"),
    [
        pytest.param(ExampleWeights.DEFAULT, "https://example.com/model.bin", id="base"),
        pytest.param(ExampleHuggingFaceWeights.DEFAULT, "enum-url", id="hugging-face"),
    ],
)
def test_weights_enum_url_property(mocker, enum_member: WeightsEnum, expected_url: str) -> None:
    url_mock = mocker.patch("lit_wsl.data.weights.hf.hf_hub_url", return_value="enum-url")

    assert enum_member.url == expected_url
    if isinstance(enum_member.value, HuggingFaceWeights):
        url_mock.assert_called_once()
    else:
        url_mock.assert_not_called()
