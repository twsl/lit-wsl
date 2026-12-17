import pytest

from lit_wsl.data.weights.hf import HuggingFaceWeights


@pytest.fixture
def hugging_face_weights() -> HuggingFaceWeights:
    return HuggingFaceWeights(
        organization="example",
        repo_name="model",
        filename="weights/model.bin",
        revision="v2",
        subfolder="weights",
    )


def test_hugging_face_repo_id(hugging_face_weights: HuggingFaceWeights) -> None:
    assert hugging_face_weights.repo_id == "example/model"


def test_hugging_face_url_is_calculated_dynamically(
    mocker,
    hugging_face_weights: HuggingFaceWeights,
) -> None:
    url_mock = mocker.patch("lit_wsl.data.weights.hf.hf_hub_url", return_value="resolved-url")

    assert hugging_face_weights.url == "resolved-url"
    url_mock.assert_called_once_with(
        repo_id="example/model",
        filename="weights/model.bin",
        subfolder="weights",
        repo_type=None,
        revision="v2",
        endpoint=None,
    )


def test_hugging_face_url_is_read_only(hugging_face_weights: HuggingFaceWeights) -> None:
    with pytest.raises(AttributeError, match="calculated dynamically"):
        hugging_face_weights.url = "https://example.com/other.bin"
