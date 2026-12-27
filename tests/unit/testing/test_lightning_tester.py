from inspect import isabstract
from pathlib import Path

import lightning.pytorch as pl
from lightning.pytorch.accelerators import AcceleratorRegistry
import pytest
import torch
from torch import nn

from lit_wsl.testing import EmulatedDDPStrategy
from lit_wsl.testing.lightning_tester import (
    ACCELERATOR_DEVICE_PARAMS,
    ACCELERATOR_PARAMS,
    AVAILABLE_ACCELERATORS,
    COMPILE_OPTIONS_PARAMS,
    AcceleratorDevice,
    ModelTester,
    ModelTesterMixin,
    get_accelerator_devices,
    get_available_accelerators,
)
from lit_wsl.training.stages import Stage


class DummyLightningModel(pl.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Linear(4, 2)

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        return self.layer(batch)

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        features, targets = batch
        prediction = self(features)
        return torch.nn.functional.mse_loss(prediction, targets.view_as(prediction))

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        features, targets = batch
        prediction = self(features)
        return torch.nn.functional.mse_loss(prediction, targets.view_as(prediction))

    def test_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        features, targets = batch
        prediction = self(features)
        return torch.nn.functional.mse_loss(prediction, targets.view_as(prediction))

    def predict_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        features, _targets = batch
        return self(features)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.1)


def test_constructor_uses_explicit_configuration() -> None:
    tester = ModelTester(
        DummyLightningModel,
        batch_size=3,
        num_samples=7,
        input_shape=(1, 4),
        output_shape=(1, 2),
    )

    model = tester.create_model()

    assert isinstance(model, DummyLightningModel)
    assert tester.batch_size == 3
    assert tester.num_samples == 7
    assert tester.input_shape == (1, 4)
    assert tester.output_shape == (1, 2)


@pytest.mark.parametrize("batch_size,num_samples", [(0, 100), (2, 0)])
def test_constructor_rejects_invalid_counts(batch_size: int, num_samples: int) -> None:
    with pytest.raises(ValueError):
        ModelTester(
            DummyLightningModel,
            batch_size=batch_size,
            num_samples=num_samples,
        )


def test_constructor_supports_compile_options() -> None:
    options = [{"mode": "default", "dynamic": False}]

    tester = ModelTester(DummyLightningModel, compile_options=options)

    assert tester.compile_options_params == options


def test_default_compile_options_cover_modes_and_dynamic_values() -> None:
    tester = ModelTester(DummyLightningModel)

    assert tester.compile_options_params == COMPILE_OPTIONS_PARAMS


def test_available_accelerators_always_include_cpu() -> None:
    available = get_available_accelerators()

    assert available
    assert available == ACCELERATOR_PARAMS
    assert available == AVAILABLE_ACCELERATORS


def test_accelerators_are_paired_with_torch_devices() -> None:
    accelerator_devices = get_accelerator_devices()

    assert accelerator_devices == ACCELERATOR_DEVICE_PARAMS
    assert all(isinstance(pair.device, torch.device) for pair in accelerator_devices)
    assert all(isinstance(pair, AcceleratorDevice) for pair in accelerator_devices)


def test_accelerator_discovery_uses_registry_names(monkeypatch: pytest.MonkeyPatch) -> None:
    class AvailableAccelerator:
        def name(self) -> str:
            return "custom"

        def is_available(self) -> bool:
            return True

        def get_parallel_devices(self, devices: int | list[int]) -> list[torch.device]:
            return [torch.device("cpu")]

    monkeypatch.setattr(AcceleratorRegistry, "available_accelerators", lambda: {"custom"})
    monkeypatch.setattr(AcceleratorRegistry, "get", lambda name: AvailableAccelerator())

    accelerator_devices = get_accelerator_devices()

    assert get_available_accelerators() == ["custom"]
    assert accelerator_devices == [AcceleratorDevice(accelerator="custom", device=torch.device("cpu"))]


def test_get_input_sample_moves_data_to_requested_device() -> None:
    tester = ModelTester(DummyLightningModel, num_samples=2, input_shape=(1, 4), output_shape=(1, 2))

    input_sample = tester.get_input_sample(torch.device("cpu"))

    assert input_sample.device.type == "cpu"


def test_save_load_round_trip_preserves_model_state(tmp_path: Path) -> None:
    tester = ModelTester(DummyLightningModel)
    model = tester.create_model()

    tester.test_lightning_save_load(model, tmp_path)

    serialized = tmp_path / DummyLightningModel.__name__
    assert serialized.exists()


def test_trainer_devices_default_to_auto() -> None:
    tester = ModelTester(DummyLightningModel)

    tester.get_trainer(accelerator="cpu")

    assert tester._trainer_devices == "auto"


def test_get_trainer_uses_custom_strategy_and_invalidates_cache() -> None:
    tester = ModelTester(DummyLightningModel)
    first_strategy = EmulatedDDPStrategy(parallel_devices=[torch.device("cpu")] * 2)
    second_strategy = EmulatedDDPStrategy(parallel_devices=[torch.device("cpu")] * 4)

    first_trainer = tester.get_trainer(accelerator="cpu", devices=1, strategy=first_strategy)
    same_trainer = tester.get_trainer(accelerator="cpu", devices=1, strategy=first_strategy)
    second_trainer = tester.get_trainer(accelerator="cpu", devices=1, strategy=second_strategy)

    assert first_trainer.strategy is first_strategy
    assert same_trainer is first_trainer
    assert second_trainer is not first_trainer
    assert second_trainer.strategy is second_strategy


def test_model_tester_mixin_requires_fixture_override() -> None:
    assert isabstract(ModelTesterMixin)

    with pytest.raises(TypeError, match="model_tester"):
        ModelTesterMixin()


class TestConcreteModelTesterMixin(ModelTesterMixin[DummyLightningModel, torch.Tensor]):
    @pytest.fixture()
    def model_tester(self) -> ModelTester[DummyLightningModel, torch.Tensor]:
        return ModelTester(
            DummyLightningModel,
            input_shape=(1, 4),
            output_shape=(1, 2),
        )


def test_model_tester_mixin_override_is_concrete() -> None:
    assert not isabstract(TestConcreteModelTesterMixin)
    assert TestConcreteModelTesterMixin.__name__.startswith("Test")


def test_model_tester_mixin_requires_test_class_name() -> None:
    with pytest.raises(TypeError, match="must start with 'Test'"):

        class ConcreteModelTesterMixin(ModelTesterMixin[DummyLightningModel, torch.Tensor]):
            @pytest.fixture()
            def model_tester(self) -> ModelTester[DummyLightningModel, torch.Tensor]:
                return ModelTester(DummyLightningModel)


def test_model_tester_mixin_rejects_constructor() -> None:
    with pytest.raises(TypeError, match="must not define a constructor"):

        class TestConcreteWithConstructor(ModelTesterMixin[DummyLightningModel, torch.Tensor]):
            def __init__(self) -> None:
                super().__init__()

            @pytest.fixture()
            def model_tester(self) -> ModelTester[DummyLightningModel, torch.Tensor]:
                return ModelTester(DummyLightningModel)


def test_get_dataset_uses_constructor_shapes() -> None:
    tester = ModelTester(
        DummyLightningModel,
        num_samples=5,
        input_shape=(1, 4),
        output_shape=(1, 2),
    )

    dataset = tester.get_dataset(Stage.Training)
    input_sample, output_sample = dataset[0]

    assert len(dataset) == 5
    assert input_sample.shape == (1, 4)
    assert output_sample.shape == (1, 2)
