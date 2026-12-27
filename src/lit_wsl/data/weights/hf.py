from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
import shutil
from typing import Any

from lightning_utilities.core.imports import RequirementCache, requires
import torch

from lit_wsl.data.weights.base import Weights, WeightsEnum
from lit_wsl.utils.dependencies import _HUGGINGFACE_HUB_AVAILABLE


def _default_transform[T](value: T) -> T:
    return value


if _HUGGINGFACE_HUB_AVAILABLE:
    from huggingface_hub import hf_hub_download, hf_hub_url


@dataclass(init=False)
class HuggingFaceWeights(Weights):
    """Pre-trained weights stored in a Hugging Face model repository."""

    def __init__(
        self,
        organization: str | None = None,
        repo_name: str | None = None,
        filename: str = "",
        transforms: Callable[..., Any] | None = None,
        meta: dict[str, Any] | None = None,
        revision: str | None = "main",
        subfolder: str | None = None,
        repo_type: str | None = None,
        endpoint: str | None = None,
        additional_files: Iterable[str] | None = None,
    ) -> None:
        if not organization:
            raise ValueError("organization is required")
        if not repo_name:
            raise ValueError("repo_name is required")

        if not filename:
            raise ValueError("filename is required")

        self.organization = organization
        self.repo_name = repo_name
        self.filename = filename
        self.transforms = transforms if transforms is not None else _default_transform
        self.meta = meta if meta is not None else {}
        self.revision = revision
        self.subfolder = subfolder
        self.repo_type = repo_type
        self.endpoint = endpoint
        self.additional_files = list(dict.fromkeys(additional_files or ()))

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(organization={self.organization!r}, "
            f"repo_name={self.repo_name!r}, filename={self.filename!r}, "
            f"revision={self.revision!r})"
        )

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, HuggingFaceWeights):
            return NotImplemented

        if (
            self.organization != other.organization
            or self.repo_name != other.repo_name
            or self.filename != other.filename
            or self.revision != other.revision
            or self.subfolder != other.subfolder
            or self.repo_type != other.repo_type
            or self.endpoint != other.endpoint
            or self.additional_files != other.additional_files
            or self.meta != other.meta
        ):
            return False

        if isinstance(self.transforms, partial) and isinstance(other.transforms, partial):
            return (
                self.transforms.func == other.transforms.func
                and self.transforms.args == other.transforms.args
                and self.transforms.keywords == other.transforms.keywords
            )
        return self.transforms == other.transforms

    @property
    def repo_id(self) -> str:
        return f"{self.organization}/{self.repo_name}"

    @property
    @requires("huggingface-hub")
    def url(self) -> str:
        return hf_hub_url(
            repo_id=self.repo_id,
            filename=self.filename,
            subfolder=self.subfolder,
            repo_type=self.repo_type,
            revision=self.revision,
            endpoint=self.endpoint,
        )

    @url.setter
    def url(self, value: str) -> None:
        raise AttributeError("HuggingFaceWeights.url is calculated dynamically")


class HuggingFaceWeightsEnum(WeightsEnum):
    """Enum base for Hugging Face-hosted pre-trained weights."""

    @requires("huggingface-hub")
    def get_state_dict(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        if not isinstance(self.value, HuggingFaceWeights):
            raise TypeError("HuggingFaceWeightsEnum values must be HuggingFaceWeights instances")

        weights = self.value
        download_kwargs: dict[str, Any] = {}

        download_argument_names = (
            "cache_dir",
            "force_download",
            "token",
            "local_files_only",
            "library_name",
            "library_version",
            "etag_timeout",
            "headers",
            "user_agent",
            "dry_run",
            "tqdm_class",
        )
        for name in download_argument_names:
            if name in kwargs:
                download_kwargs[name] = kwargs.pop(name)

        download_kwargs["revision"] = kwargs.pop("revision", weights.revision)
        download_kwargs["subfolder"] = kwargs.pop("subfolder", weights.subfolder)
        download_kwargs["repo_type"] = kwargs.pop("repo_type", weights.repo_type)
        download_kwargs["endpoint"] = kwargs.pop("endpoint", weights.endpoint)

        download_kwargs = {name: value for name, value in download_kwargs.items() if value is not None}
        downloaded_file = hf_hub_download(
            repo_id=weights.repo_id,
            filename=weights.filename,
            **download_kwargs,
        )
        kwargs.setdefault("weights_only", True)
        return torch.load(downloaded_file, *args, **kwargs)

    @requires("huggingface-hub")
    def download_additional_files(
        self,
        weights_file: str | Path,
        **download_kwargs: Any,
    ) -> dict[str, Path]:
        """Download additional repository files beside a weights file."""
        if not isinstance(self.value, HuggingFaceWeights):
            raise TypeError("HuggingFaceWeightsEnum values must be HuggingFaceWeights instances")

        weights = self.value
        download_kwargs["revision"] = download_kwargs.pop("revision", weights.revision)
        download_kwargs["subfolder"] = download_kwargs.pop("subfolder", weights.subfolder)
        download_kwargs["repo_type"] = download_kwargs.pop("repo_type", weights.repo_type)
        download_kwargs["endpoint"] = download_kwargs.pop("endpoint", weights.endpoint)

        weights_path = Path(weights_file).expanduser()
        destination_directory = weights_path.parent
        destination_directory.mkdir(parents=True, exist_ok=True)

        downloaded_files: dict[str, Path] = {}
        for additional_file in weights.additional_files:
            cached_file = Path(
                hf_hub_download(
                    repo_id=weights.repo_id,
                    filename=additional_file,
                    **download_kwargs,
                )
            )
            destination = destination_directory / Path(additional_file).name
            if cached_file.resolve() != destination.resolve():
                shutil.copy2(cached_file, destination)
            downloaded_files[additional_file] = destination

        return downloaded_files
