from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from lit_wsl.cli import create_parser, load_checkpoint, load_model_class


class CliTarget(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Linear(4, 2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layer(inputs)


def not_a_model_class() -> None:
    return None


@pytest.fixture
def checkpoint_path(tmp_path: Path) -> Path:
    path = tmp_path / "weights.pt"
    torch.save(CliTarget().state_dict(), path)
    return path


@pytest.mark.parametrize(
    ("command_args", "attribute"),
    [
        (["visualize-hierarchy", "weights.pt", "--no-show-shapes"], "show_shapes"),
        (
            ["visualize-mapping", "weights.pt", "package:Target", "--no-show-unmatched"],
            "show_unmatched",
        ),
        (
            [
                "analyze-mapping",
                "weights.pt",
                "package:Target",
                "--no-show-hierarchy",
                "--no-show-unmatched",
            ],
            "show_hierarchy",
        ),
    ],
)
def test_create_parser_supports_disabling_default_display_options(
    command_args: list[str],
    attribute: str,
) -> None:
    args = create_parser().parse_args(command_args)

    assert getattr(args, attribute) is False


def test_load_checkpoint_uses_safe_tensor_loading(checkpoint_path: Path) -> None:
    state_dict = load_checkpoint(str(checkpoint_path))

    assert set(state_dict) == set(CliTarget().state_dict())


def test_load_checkpoint_rejects_custom_objects(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "model.pt"
    torch.save(CliTarget(), checkpoint_path)

    with pytest.raises(RuntimeError, match="Failed to load checkpoint"):
        load_checkpoint(str(checkpoint_path))


def test_load_model_class_rejects_non_module_symbols() -> None:
    with pytest.raises(TypeError, match="torch.nn.Module class"):
        load_model_class(f"{__name__}:not_a_model_class")


@pytest.mark.parametrize(
    "command_args",
    [
        ["visualize-hierarchy", "{checkpoint}", "--model", "{model}", "--side", "source"],
        ["visualize-mapping", "{checkpoint}", "{model}", "--max-matches", "2"],
        [
            "analyze-mapping",
            "{checkpoint}",
            "{model}",
            "--no-show-hierarchy",
            "--no-show-unmatched",
        ],
    ],
)
def test_mapping_commands_complete(
    checkpoint_path: Path,
    command_args: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    model_spec = f"{__name__}:CliTarget"
    rendered_args = [argument.format(checkpoint=checkpoint_path, model=model_spec) for argument in command_args]
    args = create_parser().parse_args(rendered_args)

    assert args.func(args) == 0
    captured = capsys.readouterr()
    assert "Error:" not in captured.err


def test_mapping_command_reports_checkpoint_error(checkpoint_path: Path) -> None:
    args = create_parser().parse_args(
        [
            "visualize-mapping",
            str(checkpoint_path.with_name("missing.pt")),
            f"{__name__}:CliTarget",
        ]
    )

    assert args.func(args) == 1
