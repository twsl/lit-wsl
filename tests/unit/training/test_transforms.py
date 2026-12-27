from dataclasses import dataclass
from typing import Any, NamedTuple, assert_type, cast

from lightning.pytorch.trainer.states import RunningStage
import pytest
import torch
from torch import Tensor

from lit_wsl.training import LightningTransform
from lit_wsl.training.augmentation import StageAugmentations
from lit_wsl.training.transforms import (
    Compose,
    DataTransformFn,
    DataTransformModule,
    IdentityTransform,
    LightningBatchAwareTransform,
    ModuleCompose,
    ToBatch,
    compose,
)
from lit_wsl.training.transforms.transform_placement_resolver import DeviceTransformSplit
from lit_wsl.utils.batch import move_batch_to_device


@dataclass(frozen=True)
class _Payload:
    value: int


class _Increment(DataTransformFn[_Payload, _Payload]):
    def __init__(self, amount: int) -> None:
        self.amount = amount

    def __call__(self, data: _Payload) -> _Payload:
        return _Payload(data.value + self.amount)


class _ReadValue(DataTransformFn[_Payload, int]):
    def __call__(self, data: _Payload) -> int:
        return data.value


@dataclass(frozen=True)
class _Sample:
    image: Tensor
    target: dict[str, Tensor]


class _SampleTuple(NamedTuple):
    image: Tensor
    label: int | Tensor


class _Offset(DataTransformModule[Tensor, Tensor]):
    def __init__(self, preferred_device: torch.device | str | None = None) -> None:
        super().__init__(preferred_device)
        self.offset = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, data: Tensor) -> Tensor:
        return data + self.offset


def test_generic_transform_exposes_typed_input_properties() -> None:
    transform = _ReadValue()

    result = transform(_Payload(value=3))

    assert result == 3
    assert isinstance(transform, DataTransformFn)


def test_compose_applies_typed_transforms_in_order() -> None:
    transform = Compose[_Payload, _Payload]([_Increment(2), _Increment(3)])

    result = transform(_Payload(value=5))

    assert result == _Payload(value=10)


def test_compose_helper_infers_intermediate_type() -> None:
    transform = compose(_Increment(2), _ReadValue())

    assert_type(transform, Compose[_Payload, int])
    assert transform(_Payload(value=3)) == 5


@pytest.mark.parametrize("composition_type", [Compose, ModuleCompose])
def test_direct_composition_rejects_empty_input(composition_type: type) -> None:
    with pytest.raises(ValueError, match="At least one"):
        composition_type([])


def test_compose_then_infers_next_output_type() -> None:
    transform = compose(_Increment(2)).then(_ReadValue())

    assert_type(transform, Compose[_Payload, int])
    assert transform(_Payload(value=3)) == 5


def test_compose_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="At least one"):
        cast(Any, compose)()


def test_stage_augmentations_composes_common_and_stage_transforms() -> None:
    augmentations = StageAugmentations[_Payload](common=_Increment(2), train=[_Increment(3)])

    result = augmentations[RunningStage.TRAINING](_Payload(value=5))

    assert result == _Payload(value=10)


def test_identity_transform_returns_exact_input() -> None:
    payload = {"samples": [_Payload(value=4)]}
    transform = IdentityTransform[dict[str, list[_Payload]]]()

    result = transform(payload)

    assert_type(result, dict[str, list[_Payload]])
    assert result is payload
    assert list(transform.parameters()) == []
    assert list(transform.buffers()) == []


def test_module_compose_registers_children_and_moves_state() -> None:
    transform = ModuleCompose[Tensor, Tensor]([_Offset(), _Offset()])

    result = transform(torch.zeros(1))
    transform.to(dtype=torch.float64)

    assert result.item() == 2
    assert len(list(transform.parameters())) == 2
    assert list(transform.state_dict()) == ["transforms.0.offset", "transforms.1.offset"]
    assert all(parameter.dtype == torch.float64 for parameter in transform.parameters())


def test_module_compose_rejects_plain_callables() -> None:
    with pytest.raises(TypeError, match="only nn.Module"):
        ModuleCompose([lambda data: data])


def test_lightning_split_keeps_mixed_plain_callable_and_module_in_compose() -> None:
    def plain(data: Tensor) -> Tensor:
        return data

    module = _Offset("cpu")
    wrapper = LightningTransform(Compose[Tensor, Tensor]([plain, module]))

    assert isinstance(wrapper.split.before, Compose)
    assert tuple(wrapper.split.before.transforms) == (plain, module)


def test_lightning_split_preserves_order_and_references() -> None:
    pre = IdentityTransform[Tensor]("cpu")
    post = IdentityTransform[Tensor]("meta")
    transform = Compose[Tensor, Tensor]([pre, post])
    wrapper = LightningTransform(transform)

    split = wrapper.split

    assert isinstance(split, DeviceTransformSplit)
    assert split.before is pre
    assert split.after is post


def test_lightning_split_flattens_nested_composition() -> None:
    first = IdentityTransform[Tensor]("cpu")
    second = IdentityTransform[Tensor]("cpu")
    third = IdentityTransform[Tensor]("meta")
    transform = Compose[Tensor, Tensor]([Compose[Tensor, Tensor]([first, second]), third])
    wrapper = LightningTransform(transform)

    split = wrapper.split

    assert isinstance(split.before, ModuleCompose)
    assert tuple(split.before.transforms) == (first, second)
    assert split.after is third


def test_lightning_split_does_not_execute_pipeline() -> None:
    calls = 0

    def count(data: Tensor) -> Tensor:
        nonlocal calls
        calls += 1
        return data

    LightningTransform(count)

    assert calls == 0


def test_lightning_split_uses_fallback_for_plain_callable() -> None:
    def transform(data: Tensor) -> Tensor:
        return data

    cpu_wrapper = LightningTransform(transform)
    device_wrapper = LightningTransform(transform, fallback_device="meta")

    cpu_split = cpu_wrapper.split
    device_split = device_wrapper.split

    assert cpu_split.before is transform
    assert cpu_split.after is None
    assert device_split.before is None
    assert device_split.after is transform


def test_lightning_transform_caches_split_and_applies_phases() -> None:
    pre = _Offset("cpu")
    post = _Offset("meta")
    wrapper = LightningTransform(Compose[Tensor, Tensor]([pre, post]))

    split = wrapper.split
    before = wrapper.apply(torch.tensor([0.0]), "before")
    after = wrapper.apply(before, "after")

    assert wrapper.split is split
    assert torch.equal(before, torch.tensor([1.0]))
    assert torch.equal(after, torch.tensor([2.0]))


def test_lightning_transform_applies_both_phases_with_null_phase() -> None:
    pre = _Offset("cpu")
    post = _Offset("meta")
    wrapper = LightningTransform([pre, post])

    result = wrapper.apply(torch.tensor([0.0]))

    assert torch.equal(result, torch.tensor([2.0]))


def test_lightning_transform_rejects_unknown_phase() -> None:
    wrapper = LightningTransform(IdentityTransform[Tensor]())

    with pytest.raises(ValueError, match="Unknown transform phase"):
        wrapper.apply(torch.tensor(1), cast(Any, "during"))


def test_lightning_transform_normalizes_callable_and_sequence() -> None:
    one = LightningTransform(_Increment(2))
    many = LightningTransform([_Increment(2), _ReadValue()])

    assert one(_Payload(value=3)) == _Payload(value=5)
    assert many(_Payload(value=3)) == 5


def test_lightning_transform_rejects_empty_null_and_noncallable_sequence() -> None:
    with pytest.raises(ValueError, match="At least one"):
        LightningTransform([])

    with pytest.raises(TypeError, match="must be callable"):
        LightningTransform(None)

    with pytest.raises(TypeError, match="All transforms must be callable"):
        LightningTransform([cast(Any, 1)])


def test_lightning_transform_satisfies_batch_aware_protocol() -> None:
    wrapper = LightningTransform(_Increment(1))

    assert isinstance(wrapper, LightningBatchAwareTransform)


def test_lightning_transform_applies_pre_post_and_custom_transfer() -> None:
    pre = _Offset("cpu")
    post = _Offset("cpu")

    def transfer(data: Tensor, device: torch.device, dataloader_idx: int) -> Tensor:
        assert device == torch.device("cpu")
        assert dataloader_idx == 4
        return data + 10

    wrapper = LightningTransform(
        [pre, post],
        module=True,
        transfer_fn=transfer,
    )

    before = wrapper.on_before_batch_transfer(torch.tensor(0.0), 4)
    moved = wrapper.transfer_batch_to_device(before, torch.device("cpu"), 4)
    after = wrapper.on_after_batch_transfer(moved, 4)

    assert torch.equal(before, torch.tensor(2.0))
    assert torch.equal(moved, torch.tensor(12.0))
    assert torch.equal(after, torch.tensor(12.0))


def test_lightning_transform_configuration_rebuilds_cached_split() -> None:
    def plain_transform(data: Tensor) -> Tensor:
        return data

    wrapper = LightningTransform(plain_transform)

    first = wrapper.split
    wrapper.configure(fallback_device="meta")

    assert wrapper.split is not first
    assert wrapper.split.before is None
    assert wrapper.split.after is wrapper.transform


def test_lightning_transform_configure_preserves_transfer_callback() -> None:
    def transfer(data: Tensor, device: torch.device, dataloader_idx: int) -> Tensor:
        return data + 10

    wrapper = LightningTransform(_Offset("cpu"), transfer_fn=transfer)

    wrapper.configure(strict=False)

    moved = wrapper.transfer_batch_to_device(torch.tensor(1.0), torch.device("cpu"), 3)
    assert torch.equal(moved, torch.tensor(11.0))


def test_lightning_transform_configure_can_clear_transfer_callback() -> None:
    def transfer(data: Tensor, device: torch.device, dataloader_idx: int) -> Tensor:
        return data + 10

    wrapper = LightningTransform(_Offset("cpu"), transfer_fn=transfer)

    wrapper.configure(transfer_fn=None)

    assert wrapper.transfer_fn is None


@pytest.mark.parametrize("configure", [False, True])
def test_lightning_transform_rejects_noncallable_transfer_callback(configure: bool) -> None:
    invalid_transfer = cast(Any, object())

    if configure:
        wrapper = LightningTransform(_Offset("cpu"))
        with pytest.raises(TypeError, match="transfer_fn must be callable"):
            wrapper.configure(transfer_fn=invalid_transfer)
        return

    with pytest.raises(TypeError, match="transfer_fn must be callable"):
        LightningTransform(_Offset("cpu"), transfer_fn=invalid_transfer)


def test_lightning_transform_refreshes_split_for_preferred_device_change() -> None:
    transform = _Offset("cpu")
    wrapper = LightningTransform(transform)

    transform.preferred_device = "meta"
    wrapper.configure()

    assert wrapper.split.before is None
    assert wrapper.split.after is transform


def test_stage_augmentations_accepts_lightning_transform_and_recomposes_split() -> None:
    pre = _Offset("cpu")
    post = _Offset("meta")
    transform = LightningTransform([pre, post])

    augmentations = StageAugmentations[_Payload](common=transform)
    stage_wrapper = augmentations.wrapper_for(RunningStage.TRAINING)

    assert stage_wrapper.transform is not transform
    split = stage_wrapper.split
    assert split.before is pre
    assert split.after is post


def test_stage_augmentations_preserves_nested_wrapper_post_placement() -> None:
    def post(data: Tensor) -> Tensor:
        return data + 1

    transform = LightningTransform(post, fallback_device="meta")
    augmentations = StageAugmentations[Tensor](common=transform)
    stage_wrapper = augmentations.wrapper_for(RunningStage.TRAINING)

    before = stage_wrapper.apply(torch.tensor(1.0), "before")
    after = stage_wrapper.apply(before, "after")

    assert torch.equal(before, torch.tensor(1.0))
    assert torch.equal(after, torch.tensor(2.0))


def test_stage_augmentations_exposes_stage_wrapper() -> None:
    augmentations = StageAugmentations[_Payload](common=_Increment(2), train=_ReadValue())

    wrapper = augmentations.wrapper_for(RunningStage.TRAINING)

    assert wrapper(_Payload(value=3)) == 5
    assert augmentations[RunningStage.TRAINING](_Payload(value=3)) == 5


def test_move_batch_to_device_handles_nested_dataclass() -> None:
    batch = _Sample(torch.tensor([1.0]), {"label": torch.tensor(2)})

    moved = move_batch_to_device(batch, torch.device("cpu"), dataloader_idx=3)

    assert isinstance(moved, _Sample)
    assert moved.image.device.type == "cpu"
    assert moved.target["label"].device.type == "cpu"


def test_move_batch_to_device_uses_custom_callback() -> None:
    batch = {"value": torch.tensor(1)}
    calls: list[tuple[object, torch.device, int]] = []

    def transfer(data: dict[str, Tensor], device: torch.device, dataloader_idx: int) -> dict[str, Tensor]:
        calls.append((data, device, dataloader_idx))
        return {"value": data["value"] + 1}

    moved = move_batch_to_device(batch, torch.device("cpu"), 4, transfer)

    assert torch.equal(moved["value"], torch.tensor(2))
    assert calls == [(batch, torch.device("cpu"), 4)]


def test_lightning_split_rejects_post_then_pre_placement_in_strict_mode() -> None:
    transform = Compose[Tensor, Tensor]([IdentityTransform[Tensor]("meta"), IdentityTransform[Tensor]("cpu")])

    with pytest.raises(ValueError, match="Post-transfer transform"):
        LightningTransform(transform)


def test_lightning_split_keeps_full_pipeline_after_transfer_without_strict_mode() -> None:
    transform = Compose[Tensor, Tensor]([IdentityTransform[Tensor]("meta"), IdentityTransform[Tensor]("cpu")])

    wrapper = LightningTransform(transform, strict=False)

    assert wrapper.split.before is None
    assert wrapper.split.after is transform


def test_to_batch_adds_tensor_batch_dimension() -> None:
    transform = ToBatch[Tensor, Tensor]()

    result = transform([torch.tensor([1, 2]), torch.tensor([3, 4])])

    assert torch.equal(result, torch.tensor([[1, 2], [3, 4]]))


def test_to_batch_preserves_nested_dataclass_structure() -> None:
    transform = ToBatch[_Sample, _Sample]()
    samples = [
        _Sample(torch.zeros(3, 2, 2), {"label": torch.tensor(1)}),
        _Sample(torch.ones(3, 2, 2), {"label": torch.tensor(2)}),
    ]

    batch = transform(samples)

    assert_type(batch, _Sample)
    assert isinstance(batch, _Sample)
    assert batch.image.shape == (2, 3, 2, 2)
    assert torch.equal(batch.target["label"], torch.tensor([1, 2]))


def test_to_batch_preserves_named_tuple() -> None:
    transform = ToBatch[_SampleTuple, _SampleTuple]()

    batch = transform([_SampleTuple(torch.tensor([1]), 2), _SampleTuple(torch.tensor([3]), 4)])

    assert isinstance(batch, _SampleTuple)
    assert torch.equal(batch.image, torch.tensor([[1], [3]]))
    assert isinstance(batch.label, Tensor)
    assert torch.equal(batch.label, torch.tensor([2, 4]))


def test_to_batch_uses_custom_whole_batch_collator() -> None:
    transform = ToBatch[int, tuple[int, int]](lambda samples: (samples[0], samples[1]))

    assert transform([1, 2]) == (1, 2)


def test_to_batch_uses_custom_leaf_collator_for_ragged_values() -> None:
    transform = ToBatch[dict[str, Tensor], dict[str, list[Tensor]]](leaf_collate_fn=list)
    first = torch.tensor([1.0])
    second = torch.tensor([2.0, 3.0])

    batch = transform([{"values": first}, {"values": second}])

    assert batch["values"][0] is first
    assert batch["values"][1] is second


def test_to_batch_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="empty sequence"):
        ToBatch[Tensor, Tensor]()([])


def test_to_batch_rejects_incompatible_mapping_structure() -> None:
    transform = ToBatch[dict[str, Tensor], dict[str, Tensor]]()

    with pytest.raises(TypeError, match="same keys"):
        transform([{"a": torch.tensor(1)}, {"b": torch.tensor(2)}])


def test_to_batch_supports_tensordict_through_custom_collator() -> None:
    tensordict = pytest.importorskip("tensordict")
    first = tensordict.TensorDict({"value": torch.tensor(1)}, batch_size=())
    second = tensordict.TensorDict({"value": torch.tensor(2)}, batch_size=())
    transform = ToBatch[Any, Any](collate_fn=tensordict.TensorDict.stack)

    batch = transform([first, second])

    assert batch.batch_size == (2,)
    assert torch.equal(batch["value"], torch.tensor([1, 2]))


def test_lightning_split_preserves_registered_module_pipeline() -> None:
    pre = _Offset("cpu")
    post = _Offset("meta")
    transform = ModuleCompose[Tensor, Tensor]([pre, post])
    wrapper = LightningTransform(transform, module=True)

    split = wrapper.split

    assert split.before is pre
    assert split.after is post
    assert pre.preferred_device == torch.device("cpu")
    assert post.preferred_device == torch.device("meta")
    assert list(transform.state_dict()) == ["transforms.0.offset", "transforms.1.offset"]


@pytest.mark.parametrize(
    "stage",
    [
        RunningStage.TRAINING,
        RunningStage.VALIDATING,
        RunningStage.TESTING,
        RunningStage.PREDICTING,
        RunningStage.SANITY_CHECKING,
    ],
)
def test_stage_augmentations_common_transform_applies_to_every_stage(stage: RunningStage) -> None:
    augmentations = StageAugmentations[_Payload](common=_Increment(2))

    assert augmentations[stage](_Payload(value=3)) == _Payload(value=5)


def test_stage_augmentations_rejects_noncallable_sequence_item() -> None:
    with pytest.raises(TypeError, match="must be callable"):
        StageAugmentations[_Payload](train=[cast(Any, 1)])


def test_stage_augmentations_registers_module_pipeline() -> None:
    augmentations = StageAugmentations[Tensor](common=_Offset("cpu"), train=_Offset("cpu"), module=True)

    pipeline = augmentations[RunningStage.TRAINING]

    assert isinstance(pipeline, ModuleCompose)
    assert list(pipeline.state_dict()) == ["transforms.0.offset", "transforms.1.offset"]


def test_stage_augmentations_rejects_plain_callable_in_module_mode() -> None:
    with pytest.raises(TypeError, match="only nn.Module"):
        StageAugmentations[Tensor](common=lambda data: data, module=True)


def test_stage_augmentations_splits_current_stage_pipeline() -> None:
    pre = _Offset("cpu")
    post = _Offset("meta")
    augmentations = StageAugmentations[Tensor](common=pre, train=post, module=True)

    split = augmentations.split(RunningStage.TRAINING)

    assert split.before is pre
    assert split.after is post
    assert pre.preferred_device == torch.device("cpu")
    assert post.preferred_device == torch.device("meta")
