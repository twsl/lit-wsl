from types import SimpleNamespace
from typing import Any, cast

from lightning import LightningDataModule
from lightning.pytorch import LightningModule
import pytest
import torch
from torch import nn

from lit_wsl.callbacks.pretraining import PretrainingCallback, PretrainingHead, PretrainingSource
from lit_wsl.callbacks.pretraining.callback import PretrainingCallback as CallbackPretrainingCallback
from lit_wsl.callbacks.pretraining.module_resolver import resolve_module, resolve_parent
from lit_wsl.callbacks.pretraining.schedule import active_source_index, total_pretraining_epochs


class _DummyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Linear(4, 4)
        self.head = nn.Linear(4, 2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(inputs))


class _DummyLightningModule(LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.model = _DummyModel()


class _DummyDataModule(LightningDataModule):
    pass


def _batch_adapter(batch: Any, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    inputs, targets = batch
    return inputs.to(device), targets.to(device)


def _head_factory(in_features: int, device: torch.device) -> nn.Module:
    del device
    return nn.Linear(in_features, 2)


def _loss_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.cross_entropy(logits, targets)


def _source(datamodule: LightningDataModule, epochs: int = 2) -> PretrainingSource:
    return PretrainingSource(
        name="classification",
        datamodule=datamodule,
        batch_adapter=_batch_adapter,
        loss_fn=_loss_fn,
        epochs=epochs,
        heads=(
            PretrainingHead(
                name="classifier",
                target_module="backbone",
                replacement_target="head",
                head_factory=_head_factory,
            ),
        ),
    )


def test_pretraining_source_rejects_invalid_values() -> None:
    datamodule = _DummyDataModule()

    with pytest.raises(ValueError, match="epochs"):
        _source(datamodule, epochs=0)

    with pytest.raises(TypeError, match="LightningDataModule"):
        PretrainingSource(
            name="bad",
            datamodule=cast(Any, object()),
            batch_adapter=_batch_adapter,
            loss_fn=_loss_fn,
            heads=(PretrainingHead("classifier", "backbone", "head", _head_factory),),
        )


def test_shared_step_replaces_and_restores_named_head() -> None:
    pl_module = _DummyLightningModule()
    callback = PretrainingCallback([_source(_DummyDataModule())])

    inputs = torch.randn(3, 4)
    targets = torch.tensor([0, 1, 0])
    losses, logits, metrics = callback.shared_step(pl_module, (inputs, targets))

    assert len(losses) == 1
    assert losses[0].ndim == 0
    assert logits[0].shape == (3, 2)
    assert metrics == []
    assert isinstance(pl_module.model.head, nn.Linear)
    assert pl_module.model.head.in_features == 4
    assert callback._inferred_features["classification:classifier"] == 4
    assert all(not parameter.requires_grad for parameter in pl_module.model.backbone.parameters())

    callback._restore_heads()

    assert isinstance(pl_module.model.head, nn.Linear)
    assert pl_module.model.head.weight.shape == (2, 4)
    assert all(parameter.requires_grad for parameter in pl_module.model.backbone.parameters())


def test_setup_switches_datamodule_and_epoch_restores_original() -> None:
    pl_module = _DummyLightningModule()
    original_dm = _DummyDataModule()
    pretraining_dm = _DummyDataModule()
    callback = PretrainingCallback([_source(pretraining_dm, epochs=2)])

    class _Trainer:
        def __init__(self) -> None:
            self.datamodule = original_dm
            self.current_epoch = 0

        def reset_train_dataloader(self, model: LightningModule) -> None:
            del model

        def reset_val_dataloader(self, model: LightningModule) -> None:
            del model

    trainer = _Trainer()
    callback.setup(cast(Any, trainer), pl_module, "fit")

    assert trainer.datamodule is pretraining_dm
    assert callback.in_pretraining is True
    assert pl_module.automatic_optimization is False

    trainer.current_epoch = 2
    callback.on_train_epoch_start(cast(Any, trainer), pl_module)

    assert trainer.datamodule is original_dm
    assert callback.in_pretraining is False
    assert pl_module.automatic_optimization is True


def test_setup_rejects_explicit_dataloaders_before_mutating_model() -> None:
    pl_module = _DummyLightningModule()
    pretraining_dm = _DummyDataModule()
    callback = PretrainingCallback([_source(pretraining_dm)])
    trainer = SimpleNamespace(datamodule=None)

    with pytest.raises(TypeError, match="requires a LightningDataModule"):
        callback.setup(cast(Any, trainer), pl_module, "fit")

    assert callback.original_datamodule is None
    assert callback._methods_patched is False
    assert pl_module.automatic_optimization is True


def test_multiple_sources_restore_between_epoch_switches() -> None:
    pl_module = _DummyLightningModule()
    first_dm = _DummyDataModule()
    second_dm = _DummyDataModule()
    callback = PretrainingCallback(
        [
            _source(first_dm, epochs=1),
            PretrainingSource(
                name="segmentation",
                datamodule=second_dm,
                batch_adapter=_batch_adapter,
                loss_fn=_loss_fn,
                epochs=1,
                heads=(
                    PretrainingHead(
                        name="segmenter",
                        target_module="backbone",
                        replacement_target="head",
                        head_factory=_head_factory,
                    ),
                ),
            ),
        ]
    )

    trainer = SimpleNamespace(
        datamodule=first_dm,
        current_epoch=0,
        reset_train_dataloader=lambda model: None,
        reset_val_dataloader=lambda model: None,
    )

    callback.setup(cast(Any, trainer), pl_module, "fit")
    callback.shared_step(pl_module, (torch.randn(2, 4), torch.tensor([0, 1])))
    assert callback.active_source.name == "classification"

    trainer.current_epoch = 1
    callback.on_train_epoch_start(cast(Any, trainer), pl_module)

    assert callback.active_source.name == "segmentation"
    assert trainer.datamodule is second_dm


def test_public_import_preserves_callback_identity() -> None:
    assert CallbackPretrainingCallback is PretrainingCallback


def test_module_resolver_handles_root_and_nested_paths() -> None:
    model = _DummyModel()
    model.nested = nn.ModuleDict({"head": nn.Linear(4, 2)})

    assert resolve_module(model, "") is model
    assert resolve_module(model, "backbone") is model.backbone

    parent, child_name = resolve_parent(model, "nested.head")

    assert parent is model.nested
    assert child_name == "head"


def test_source_schedule_resolves_epoch_boundaries() -> None:
    first = _source(_DummyDataModule(), epochs=2)
    second = PretrainingSource(
        name="second",
        datamodule=_DummyDataModule(),
        batch_adapter=_batch_adapter,
        loss_fn=_loss_fn,
        epochs=3,
        heads=(PretrainingHead("second_head", "backbone", "head", _head_factory),),
    )
    sources = (first, second)

    assert total_pretraining_epochs(sources) == 5
    assert active_source_index(sources, 0) == 0
    assert active_source_index(sources, 1) == 0
    assert active_source_index(sources, 2) == 1
    assert active_source_index(sources, 4) == 1
