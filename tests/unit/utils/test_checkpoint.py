from pathlib import Path

import pytest
import torch
from torch import nn

from lit_wsl.utils.checkpoint import extract_state_dict, load_checkpoint_as_dict


class CustomModel(nn.Module):
    """A custom model for testing."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 64, 3)
        self.fc = nn.Linear(64, 10)
        self.custom_attr = "test_value"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x).flatten(1))


def test_load_checkpoint_as_dict(tmp_path: Path) -> None:
    """Test load_checkpoint_as_dict function."""
    # Create a simple checkpoint
    state_dict = {
        "conv.weight": torch.randn(64, 3, 3, 3),
        "conv.bias": torch.randn(64),
        "fc.weight": torch.randn(10, 64),
        "fc.bias": torch.randn(10),
    }
    checkpoint = {"state_dict": state_dict, "epoch": 5, "optimizer": "adam"}

    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save(checkpoint, checkpoint_path)

    # Load using our utility
    loaded = load_checkpoint_as_dict(str(checkpoint_path))

    assert isinstance(loaded, dict)
    assert "state_dict" in loaded
    assert "epoch" in loaded
    assert loaded["epoch"] == 5
    assert len(loaded["state_dict"]) == 4


def test_load_checkpoint_as_dict_nonexistent() -> None:
    """Test load_checkpoint_as_dict with nonexistent file."""
    with pytest.raises(FileNotFoundError):
        load_checkpoint_as_dict("nonexistent_file.pt")


def test_load_checkpoint_as_dict_rejects_custom_object(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "custom_model.pt"
    torch.save(CustomModel(), checkpoint_path)

    with pytest.raises(Exception, match="Weights only load failed|trusted"):
        load_checkpoint_as_dict(checkpoint_path)


def test_extract_state_dict_from_dict() -> None:
    """Test extracting state_dict from various checkpoint formats."""
    state_dict = {
        "layer.weight": torch.randn(10, 5),
        "layer.bias": torch.randn(10),
    }

    # Format 1: Direct state_dict
    checkpoint1 = {"state_dict": state_dict}
    extracted1 = extract_state_dict(checkpoint1)
    assert extracted1 == state_dict

    # Format 2: Model wrapper
    checkpoint2 = {"model": state_dict}
    extracted2 = extract_state_dict(checkpoint2)
    assert extracted2 == state_dict

    # Format 3: Already a state_dict
    extracted3 = extract_state_dict(state_dict)
    assert extracted3 == state_dict


def test_extract_state_dict_from_model() -> None:
    """Test extracting state_dict from a model instance."""
    model = nn.Linear(10, 5)
    state_dict = extract_state_dict(model)

    assert isinstance(state_dict, dict)
    assert "weight" in state_dict
    assert "bias" in state_dict
    assert state_dict["weight"].shape == (5, 10)


def test_extract_state_dict_invalid() -> None:
    """Test extract_state_dict with invalid input."""
    with pytest.raises(ValueError, match="Could not extract state_dict"):
        extract_state_dict({"random_key": "random_value"})
