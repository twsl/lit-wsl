from pathlib import Path

import torch
from torch import nn

from lit_wsl.mapper.hierarchy_analyzer import HierarchyAnalyzer
from lit_wsl.mapper.mapping_strategy import MappingStrategy
from lit_wsl.mapper.parameter_group import ParameterGroup
from lit_wsl.mapper.result_types import (
    MappingResult,
    ParameterMatchResult,
    ScoreBreakdown,
    TransformationInfo,
)
from lit_wsl.mapper.similarity_scorer import SimilarityScorer
from lit_wsl.mapper.weight_mapper import ParameterInfo, WeightMapper


def test_parameter_info() -> None:
    """Test ParameterInfo creation."""
    tensor = torch.randn(10, 20)
    info = ParameterInfo("model.layer.weight", tensor)

    assert info.name == "model.layer.weight"
    assert info.shape == (10, 20)
    assert info.depth == 3
    assert info.param_name == "weight"
    assert info.module_path == "model.layer"
    assert "weight" in info.tokens
    assert "layer" in info.tokens


def test_weight_mapper_initialization(simple_model: nn.Module, renamed_model: nn.Module) -> None:
    """Test WeightMapper initialization."""
    source = simple_model
    target = renamed_model

    mapper = WeightMapper(source, target)

    # Each model has:
    # - 2 conv layers with weight+bias (4 params)
    # - 2 BatchNorm layers with weight+bias+running_mean+running_var+num_batches_tracked (10 params+buffers)
    # - 2 fc layers with weight+bias (4 params)
    # Total: 12 trainable parameters (6 buffers excluded by default)
    assert len(mapper.source_params) == 12
    assert len(mapper.target_params) == 12
    assert len(mapper.target_by_shape) > 0


def test_suggest_mapping_best_match(simple_model: nn.Module, renamed_model: nn.Module) -> None:
    """Test basic mapping suggestion."""
    source = simple_model
    target = renamed_model

    mapper = WeightMapper(source, target)
    result = mapper.suggest_mapping(threshold=0.5)

    mapping = result.get_mapping()

    unmatched = result.get_unmatched()

    # Should find matches for most trainable parameters (buffers excluded by default)
    assert len(mapping) >= 10  # At least most trainable params should match

    # Check some specific nested mappings exist
    assert any("encoder.layers" in key for key in mapping)
    assert any("classifier.layers" in key for key in mapping)

    # Unmatched should be a dict
    assert isinstance(unmatched, dict)


def test_suggest_mapping_no_threshold(simple_model: nn.Module, renamed_model: nn.Module) -> None:
    """Test mapping without threshold (returns all matches)."""
    source = simple_model
    target = renamed_model

    mapper = WeightMapper(source, target)
    result = mapper.suggest_mapping()

    mapping = result.get_mapping()

    unmatched = result.get_unmatched()

    # Should match all or most trainable parameters by shape (buffers excluded by default)
    assert len(mapping) >= 10
    assert isinstance(unmatched, dict)


def test_suggest_mapping_high_threshold(simple_model: nn.Module, renamed_model: nn.Module) -> None:
    """Test mapping with high threshold."""
    source = simple_model
    target = renamed_model

    mapper = WeightMapper(source, target)
    result = mapper.suggest_mapping(threshold=0.95)

    mapping = result.get_mapping()

    unmatched = result.get_unmatched()

    # Very high threshold may filter out all matches depending on model similarity
    assert len(mapping) <= 18
    assert isinstance(mapping, dict)
    assert isinstance(unmatched, dict)
    # Verify unmatched dict contains source parameters not in mapping
    assert all(param not in mapping for param in unmatched)


def test_get_unmatched(simple_model: nn.Module, renamed_model: nn.Module) -> None:
    """Test unmatched parameter detection."""
    source = simple_model
    target = renamed_model

    mapper = WeightMapper(source, target)
    mapper.suggest_mapping(threshold=0.99)  # Very high threshold

    unmatched = mapper.get_unmatched()

    assert "source" in unmatched
    assert "target" in unmatched
    assert isinstance(unmatched["source"], list)
    assert isinstance(unmatched["target"], list)


def test_get_mapping_dict(simple_model: nn.Module, renamed_model: nn.Module) -> None:
    """Test getting mapping dictionary."""
    source = simple_model
    target = renamed_model

    mapper = WeightMapper(source, target)
    result = mapper.suggest_mapping()

    mapping = result.get_mapping()

    unmatched = result.get_unmatched()

    mapping_dict = mapper.get_mapping_dict()

    assert isinstance(mapping_dict, dict)
    assert len(mapping_dict) == len(mapping)


def test_get_mapping_with_scores(simple_model: nn.Module, renamed_model: nn.Module) -> None:
    """Test getting mapping with scores using return_scores parameter."""
    source = simple_model
    target = renamed_model

    mapper = WeightMapper(source, target)
    result = mapper.suggest_mapping()

    mappings = result.get_mapping_with_scores()

    unmatched = result.get_unmatched()

    assert isinstance(mappings, dict)
    assert isinstance(unmatched, dict)
    # Each value should be a tuple (target_name, score)
    for src, value in mappings.items():
        assert isinstance(value, tuple)
        assert len(value) == 2
        target_name, score = value
        assert isinstance(target_name, str)
        assert 0.0 <= score <= 1.0


def test_shape_matching(simple_model: nn.Module, renamed_model: nn.Module) -> None:
    """Test shape matching logic."""
    source = simple_model
    target = renamed_model

    mapper = WeightMapper(source, target)

    # Get info for first conv weights (should have same shape)
    source_conv = mapper.source_params["encoder.layers.0.weight"]
    target_conv = mapper.target_params["feature_extractor.layers.0.weight"]

    score = mapper.scorer.compute_shape_score(source_conv, target_conv)
    assert score == 1.0  # Exact match


def test_name_similarity(simple_model: nn.Module, renamed_model: nn.Module) -> None:
    """Test name similarity computation."""
    source = simple_model
    target = renamed_model

    mapper = WeightMapper(source, target)

    # Similar names should have higher scores
    source_fc = mapper.source_params["classifier.layers.0.weight"]
    target_fc = mapper.target_params["head.layers.0.weight"]

    # Name similarity is now part of the composite score
    score_breakdown = mapper.scorer.compute_composite_score(source_fc, target_fc)
    assert 0.0 <= score_breakdown.name_score <= 1.0
    assert score_breakdown.name_score > 0.0  # Should have some similarity due to "weight" and "layers" tokens


def test_custom_weights(simple_model: nn.Module, renamed_model: nn.Module) -> None:
    """Test custom scoring weights."""
    source = simple_model
    target = renamed_model

    mapper = WeightMapper(source, target)

    custom_weights = {"shape": 0.7, "name": 0.2, "hierarchy": 0.1}
    result = mapper.suggest_mapping(weights=custom_weights)

    mapping = result.get_mapping()

    unmatched = result.get_unmatched()

    # Should still find matches
    assert len(mapping) > 0
    assert isinstance(unmatched, dict)


def test_exact_match_names(simple_model_class: nn.Module) -> None:
    """Test that exact name matches get high scores."""
    source = simple_model_class()
    # Create target with same names
    target = simple_model_class()

    mapper = WeightMapper(source, target)
    result = mapper.suggest_mapping()

    mapping = result.get_mapping()

    unmatched = result.get_unmatched()

    # All trainable parameters should match with their exact counterparts (buffers excluded by default)
    assert len(mapping) == 12
    for source_name in mapping:
        assert mapping[source_name] == source_name  # Exact name match


def test_match_with_itself(simple_model: nn.Module) -> None:
    """Test that a model matches perfectly with itself."""
    # Use the same model instance as both source and target
    mapper = WeightMapper(simple_model, simple_model)
    result = mapper.suggest_mapping()

    mapping = result.get_mapping()

    unmatched = result.get_unmatched()

    # All trainable parameters should map to themselves (buffers excluded by default)
    assert len(mapping) == 12, "Should map all 12 trainable parameters"

    # Every parameter should map to itself with the same name
    for source_name, target_name in mapping.items():
        assert source_name == target_name, f"Parameter {source_name} should map to itself"

    # All scores should be perfect (1.0) since everything is identical
    result = mapper.suggest_mapping()
    mappings_with_scores = result.get_mapping_with_scores()
    unmatched_scores = result.get_unmatched()
    for source_name, (target_name, score) in mappings_with_scores.items():
        assert score >= 0.85, f"Score for {source_name} should be high (>= 0.85), got {score:.4f}"
        assert source_name == target_name, "Names should match exactly"

    # There should be no unmatched parameters
    unmatched = mapper.get_unmatched()
    assert len(unmatched["source"]) == 0, "No source parameters should be unmatched"
    assert len(unmatched["target"]) == 0, "No target parameters should be unmatched"


def test_from_state_dict(simple_model: nn.Module, renamed_model: nn.Module) -> None:
    """Test creating WeightMapper from state dict."""
    # Create a model and extract its state dict
    source = simple_model
    state_dict = source.state_dict()

    # Create target model
    target = renamed_model

    # Create mapper from state dict
    mapper = WeightMapper.from_state_dict(state_dict, target)

    # Both source and target now include parameters and buffers (18 total)
    assert len(mapper.source_params) == 18
    assert len(mapper.target_params) == 18

    # Should be able to create mapping
    result = mapper.suggest_mapping()

    mapping = result.get_mapping()

    unmatched = result.get_unmatched()
    assert len(mapping) > 0

    # Source module should be None when created from state dict
    assert mapper.source_module is None
    assert mapper.target_module is target


def test_from_state_dict_nested(simple_model: nn.Module, renamed_model: nn.Module) -> None:
    """Test from_state_dict with nested checkpoint structure."""
    source = simple_model
    # Simulate Lightning checkpoint structure
    checkpoint = {
        "state_dict": source.state_dict(),
        "epoch": 10,
        "global_step": 100,
    }

    target = renamed_model

    # Extract state_dict manually
    mapper = WeightMapper.from_state_dict(checkpoint["state_dict"], target)

    # Both source and target now include only trainable parameters (buffers excluded by default)
    assert len(mapper.source_params) == 12
    assert len(mapper.target_params) == 12

    result = mapper.suggest_mapping()

    mapping = result.get_mapping()

    unmatched = result.get_unmatched()
    assert len(mapping) > 0


def test_from_state_dict(tmp_path: Path, simple_model: nn.Module, renamed_model: nn.Module) -> None:
    """Test creating WeightMapper from state dict using from_state_dict method."""
    # Create a model
    source = simple_model

    # Save checkpoint to temporary file
    checkpoint_path = tmp_path / "checkpoint.pth"

    # Save as typical PyTorch checkpoint
    torch.save(
        {
            "state_dict": source.state_dict(),
            "epoch": 5,
            "optimizer_state": {},
        },
        checkpoint_path,
    )

    # Create target model
    target = renamed_model

    # Create mapper from checkpoint file
    checkpoint = torch.load(checkpoint_path)  # nosec B614
    mapper = WeightMapper.from_state_dict(checkpoint["state_dict"], target)

    # Both source and target now include only trainable parameters (buffers excluded by default)
    assert len(mapper.source_params) == 12
    assert len(mapper.target_params) == 12

    # Should be able to create mapping
    result = mapper.suggest_mapping()

    mapping = result.get_mapping()

    unmatched = result.get_unmatched()
    assert len(mapping) > 0

    # Source module should be None when created from checkpoint
    assert mapper.source_module is None
    assert mapper.target_module is target


def test_from_state_dict_simple(tmp_path: Path, simple_model: nn.Module, renamed_model: nn.Module) -> None:
    """Test from_state_dict with simple state dict (no nested structure)."""
    source = simple_model

    # Save checkpoint to temporary file
    checkpoint_path = tmp_path / "simple_checkpoint.pth"

    # Save as simple state dict (no wrapper)
    torch.save(source.state_dict(), checkpoint_path)

    # Create target model
    target = renamed_model

    # Create mapper from checkpoint file
    state_dict = torch.load(checkpoint_path)  # nosec B614
    mapper = WeightMapper.from_state_dict(state_dict, target)

    # Both source and target now include only trainable parameters (buffers excluded by default)
    assert len(mapper.source_params) == 12
    assert len(mapper.target_params) == 12

    # Should be able to create mapping
    result = mapper.suggest_mapping()

    mapping = result.get_mapping()

    unmatched = result.get_unmatched()
    assert len(mapping) > 0


def test_different_model_configurations(simple_model_class: nn.Module, renamed_model_class: nn.Module) -> None:
    """Test mapping between models with different constructor parameters."""
    # Source model with 3 conv layers and 3 fc layers
    source = simple_model_class(num_conv_layers=3, num_fc_layers=3, hidden_dim=256)

    # Target model with 2 conv layers and 2 fc layers (different configuration)
    target = renamed_model_class(num_conv_layers=2, num_fc_layers=2, hidden_dim=128)

    mapper = WeightMapper(source, target)

    # Source has more parameters due to extra layers
    assert len(mapper.source_params) > len(mapper.target_params)

    # Should still find some matches for compatible layers
    result = mapper.suggest_mapping(threshold=0.5)

    mapping = result.get_mapping()

    unmatched = result.get_unmatched()
    assert len(mapping) > 0

    # Verify unmatched parameters are detected
    unmatched = mapper.get_unmatched()
    assert len(unmatched["source"]) > 0  # Source has extra layers
    assert len(unmatched["target"]) >= 0  # Target may have unmatched params


def test_execution_order_tracking(simple_model: nn.Module, renamed_model: nn.Module) -> None:
    """Test that execution order tracking works when dummy_input is provided."""
    # Without dummy_input - no execution order
    mapper_no_order = WeightMapper(simple_model, renamed_model)
    assert all(p.execution_order is None for p in mapper_no_order.source_params.values())
    assert all(p.execution_order is None for p in mapper_no_order.target_params.values())

    # With dummy_input - execution order tracked
    dummy_input = torch.randn(1, 3, 32, 32)
    mapper_with_order = WeightMapper(simple_model, renamed_model, dummy_input=dummy_input)

    # Should have execution order for most parameters (those in modules that get executed)
    source_with_order = sum(1 for p in mapper_with_order.source_params.values() if p.execution_order is not None)
    target_with_order = sum(1 for p in mapper_with_order.target_params.values() if p.execution_order is not None)

    assert source_with_order > 0, "Should track execution order for at least some source parameters"
    assert target_with_order > 0, "Should track execution order for at least some target parameters"


def test_execution_order_improves_matching_scores(simple_model: nn.Module, renamed_model: nn.Module) -> None:
    """Test that execution order tracking can improve matching scores."""
    dummy_input = torch.randn(1, 3, 32, 32)

    # Create two mappers: one with execution order, one without
    mapper_no_order = WeightMapper(simple_model, renamed_model)
    mapper_with_order = WeightMapper(simple_model, renamed_model, dummy_input=dummy_input)

    # Generate mappings
    result_no_order = mapper_no_order.suggest_mapping(threshold=0.5)
    mapping_no_order = result_no_order.get_mapping()
    unmatched_no_order = result_no_order.get_unmatched()
    result_with_order = mapper_with_order.suggest_mapping(threshold=0.5)
    mapping_with_order = result_with_order.get_mapping()
    unmatched_with_order = result_with_order.get_unmatched()

    # Both should find the same number of mappings (same architectures)
    assert len(mapping_no_order) == len(mapping_with_order)

    # Get scores for comparison
    result_no_order_scores = mapper_no_order.suggest_mapping()
    scores_no_order = result_no_order_scores.get_mapping_with_scores()
    unmatched_scores_no = result_no_order_scores.get_unmatched()
    result_with_order_scores = mapper_with_order.suggest_mapping()
    scores_with_order = result_with_order_scores.get_mapping_with_scores()
    unmatched_scores_with = result_with_order_scores.get_unmatched()

    # Convert to dicts for easier comparison
    score_dict_no_order = {src: score for src, (_, score) in scores_no_order.items()}
    score_dict_with_order = {src: score for src, (_, score) in scores_with_order.items()}

    # Count how many scores improved, stayed the same, or got worse
    improved = 0
    same = 0
    worse = 0

    for src in score_dict_no_order:
        if src in score_dict_with_order:
            diff = score_dict_with_order[src] - score_dict_no_order[src]
            if abs(diff) < 1e-6:  # Essentially the same
                same += 1
            elif diff > 0:
                improved += 1
            else:
                worse += 1

    print(f"\nExecution order impact: {improved} improved, {same} same, {worse} worse")

    # For models with renamed but structurally similar architectures,
    # execution order should help or at least not hurt
    assert improved + same >= worse, "Execution order should improve or maintain scores"

    # Average scores should be at least as good
    avg_score_no_order = sum(score_dict_no_order.values()) / len(score_dict_no_order)
    avg_score_with_order = sum(score_dict_with_order.values()) / len(score_dict_with_order)

    print(f"Average score without order: {avg_score_no_order:.4f}")
    print(f"Average score with order: {avg_score_with_order:.4f}")

    # With execution order, average score should be at least as good
    assert avg_score_with_order >= avg_score_no_order - 1e-6


def test_execution_order_from_state_dict(tmp_path: Path, simple_model: nn.Module, renamed_model: nn.Module) -> None:
    """Test execution order tracking with from_state_dict method."""
    # Save source model
    checkpoint_path = tmp_path / "model.pth"
    torch.save({"state_dict": simple_model.state_dict()}, checkpoint_path)

    # Without dummy_input
    checkpoint = torch.load(checkpoint_path)  # nosec B614
    mapper_no_order = WeightMapper.from_state_dict(checkpoint["state_dict"], renamed_model)
    assert all(p.execution_order is None for p in mapper_no_order.target_params.values())

    # With dummy_input
    dummy_input = torch.randn(1, 3, 32, 32)
    mapper_with_order = WeightMapper.from_state_dict(checkpoint["state_dict"], renamed_model, dummy_input=dummy_input)

    target_with_order = sum(1 for p in mapper_with_order.target_params.values() if p.execution_order is not None)
    assert target_with_order > 0, "Should track execution order when dummy_input provided"


def test_execution_order_consistency(simple_model: nn.Module) -> None:
    """Test that execution order is consistent across multiple runs."""
    dummy_input = torch.randn(1, 3, 32, 32)

    # Create mapper twice with same input
    mapper1 = WeightMapper(simple_model, simple_model, dummy_input=dummy_input)
    mapper2 = WeightMapper(simple_model, simple_model, dummy_input=dummy_input)

    # Execution order should be the same
    for param_name in mapper1.source_params:
        order1 = mapper1.source_params[param_name].execution_order
        order2 = mapper2.source_params[param_name].execution_order
        assert order1 == order2, f"Execution order should be consistent for {param_name}"


def test_execution_order_with_complex_architectures(
    simple_model_class: nn.Module, renamed_model_class: nn.Module
) -> None:
    """Test execution order with more complex model configurations."""
    # Create larger models
    source = simple_model_class(num_conv_layers=3, num_fc_layers=3, hidden_dim=256)
    target = renamed_model_class(num_conv_layers=3, num_fc_layers=3, hidden_dim=256)

    dummy_input = torch.randn(1, 3, 32, 32)

    # With execution order tracking
    mapper = WeightMapper(source, target, dummy_input=dummy_input)
    result = mapper.suggest_mapping(threshold=0.5)

    mapping = result.get_mapping()

    unmatched = result.get_unmatched()

    # Should find good matches even with larger architectures
    assert len(mapping) > 15, "Should find many matches in larger identical architectures"

    # Get scores to verify quality
    scores = result.get_mapping_with_scores()
    unmatched_scores = result.get_unmatched()
    avg_score = sum(score for _, (_, score) in scores.items()) / len(scores)


def test_mapping_preserves_source_order(simple_model: nn.Module, renamed_model: nn.Module) -> None:
    """Test that the returned mapping preserves the order of source_params."""
    mapper = WeightMapper(simple_model, renamed_model)
    result = mapper.suggest_mapping()

    mapping = result.get_mapping()

    unmatched = result.get_unmatched()

    # Get the keys of both source_params and mapping
    source_keys = list(mapper.source_params.keys())
    mapping_keys = list(mapping.keys())

    # The mapping keys should appear in the same order as they appear in source_params
    # (minus any unmatched keys)
    expected_mapping_keys = [k for k in source_keys if k in mapping]
    assert mapping_keys == expected_mapping_keys, (
        f"Mapping order should preserve source_params order.\nExpected: {expected_mapping_keys}\nGot: {mapping_keys}"
    )


def test_mapping_with_scores_preserves_order(simple_model: nn.Module, renamed_model: nn.Module) -> None:
    """Test that mapping with scores also preserves source_params order."""
    mapper = WeightMapper(simple_model, renamed_model)
    result = mapper.suggest_mapping()

    mappings = result.get_mapping_with_scores()

    unmatched = result.get_unmatched()

    # Get the keys
    source_keys = list(mapper.source_params.keys())
    mapping_keys = list(mappings.keys())

    # The mapping keys should appear in the same order as they appear in source_params
    expected_mapping_keys = [k for k in source_keys if k in mappings]
    assert mapping_keys == expected_mapping_keys, (
        f"Mapping with scores should preserve source_params order.\n"
        f"Expected: {expected_mapping_keys}\n"
        f"Got: {mapping_keys}"
    )


def test_individual_mapping_rejects_mismatched_parameter_types() -> None:
    """Test that weight and bias parameters never match each other."""

    class SameShapeModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(4))
            self.bias = nn.Parameter(torch.ones(4))

        def forward(self, dummy_input: torch.Tensor) -> torch.Tensor:
            return dummy_input

    source = SameShapeModule()
    target = SameShapeModule()
    mapper = WeightMapper(source, target)

    mapping = mapper.suggest_mapping(threshold=0.0, validate_outputs=False).get_mapping()

    assert mapping["weight"] == "weight"
    assert mapping["bias"] == "bias"


def test_composite_score_rejects_dtype_mismatch() -> None:
    """Test that different dtypes cannot receive a positive match score."""
    source = ParameterInfo("layer.weight", torch.ones(4, dtype=torch.float32))
    target = ParameterInfo("layer.weight", torch.ones(4, dtype=torch.int32))

    mapper = WeightMapper(
        source_params={"layer.weight": source},
        target_params={"layer.weight": target},
    )

    score = mapper.scorer.compute_composite_score(source, target)

    assert score.composite_score == 0.0


def test_dummy_input_tracking_restores_training_mode() -> None:
    """Test that execution-order tracking preserves caller module state."""

    class TrainingModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(4, 2)

        def forward(self, dummy_input: torch.Tensor) -> torch.Tensor:
            return self.linear(dummy_input)

    source = TrainingModel()
    target = TrainingModel()

    assert source.training
    assert target.training

    WeightMapper(source, target, dummy_input=torch.randn(1, 4))

    assert source.training
    assert target.training


def test_output_validation_applies_reshape_transformation() -> None:
    """Test that validation reshapes source tensors for target state dicts."""

    class ScalarWeightModel(nn.Module):
        def __init__(self, shape: tuple[int, ...]) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(shape))

        def forward(self, dummy_input: torch.Tensor) -> torch.Tensor:
            return self.weight.sum().reshape(1)

    source = ScalarWeightModel((2, 2))
    target = ScalarWeightModel((1, 4))
    mapper = WeightMapper(source, target, shape_tolerance=1.0)
    transformation = TransformationInfo(
        type="reshape",
        note="Shape has the same number of elements",
        source_shape=(2, 2),
        target_shape=(1, 4),
    )

    metrics = mapper._validate_outputs(
        source,
        target,
        torch.ones(1),
        {"weight": "weight"},
        {"weight": transformation},
    )

    assert metrics.validation_passed
    assert metrics.error_message is None


def test_output_validation_applies_permutation_transformation() -> None:
    """Test that validation applies concrete dimension permutations."""

    class ScalarWeightModel(nn.Module):
        def __init__(self, shape: tuple[int, ...]) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(shape))

        def forward(self, dummy_input: torch.Tensor) -> torch.Tensor:
            return self.weight.sum().reshape(1)

    source = ScalarWeightModel((2, 3))
    target = ScalarWeightModel((3, 2))
    mapper = WeightMapper(source, target)
    transformation = TransformationInfo(
        type="transpose",
        note="Shapes are permutations of each other",
        source_shape=(2, 3),
        target_shape=(3, 2),
        permutation=(1, 0),
    )

    metrics = mapper._validate_outputs(
        source,
        target,
        torch.ones(1),
        {"weight": "weight"},
        {"weight": transformation},
    )

    assert metrics.validation_passed
    assert metrics.error_message is None


def test_shape_tolerance_rejects_different_element_counts() -> None:
    """Test that tolerance never emits a reshape with different element counts."""

    class VectorModel(nn.Module):
        def __init__(self, size: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(size))

        def forward(self, dummy_input: torch.Tensor) -> torch.Tensor:
            return dummy_input

    mapper = WeightMapper(VectorModel(10), VectorModel(9), shape_tolerance=0.2)

    result = mapper.suggest_mapping(threshold=0.0, validate_outputs=False)

    assert result.get_mapping() == {}


def test_greedy_strategy_applies_combined_score_threshold() -> None:
    """Test that greedy candidates pass or fail on combined score, not base score."""
    source_info = ParameterInfo("source.weight", torch.ones(4))
    target_info = ParameterInfo("target.weight", torch.ones(4))
    source_groups = {"source": ParameterGroup("source", {"weight": source_info})}
    target_groups = {"target": ParameterGroup("target", {"weight": target_info})}
    strategy = MappingStrategy(
        source_params={"source.weight": source_info},
        target_params={"target.weight": target_info},
        source_groups=source_groups,
        target_groups=target_groups,
        scorer=SimilarityScorer(),
        hierarchy_analyzer=HierarchyAnalyzer(),
    )

    results = strategy.suggest_group_mapping(threshold=0.52, strategy="greedy")

    assert results[0].matched is False


def test_raw_state_dict_filters_custom_named_buffers() -> None:
    """Test that target module buffer names classify source raw state dict entries."""

    class BufferModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("custom_buffer", torch.ones(3))

        def forward(self, dummy_input: torch.Tensor) -> torch.Tensor:
            return dummy_input

    mapper = WeightMapper(
        source_params={"custom_buffer": torch.ones(3)},
        target_module=BufferModel(),
    )

    assert "custom_buffer" not in mapper.source_params
    assert "custom_buffer" not in mapper.target_params


def test_filter_by_score_preserves_source_parameter_order() -> None:
    """Test that score filtering preserves original parameter match order."""
    weights = {"shape": 0.4, "name": 0.1, "hierarchy": 0.5}
    score_low = ScoreBreakdown(1.0, 1.0, 1.0, 0.4, weights)
    score_high = ScoreBreakdown(1.0, 1.0, 1.0, 0.8, weights)

    low_match = ParameterMatchResult(
        source_name="b",
        target_name="b",
        score_breakdown=score_low,
        final_score=0.4,
        matched=True,
        unmatch_reason=None,
        match_type="individual",
        transformation=None,
        source_module_path="",
        target_module_path="",
    )
    high_match = ParameterMatchResult(
        source_name="a",
        target_name="a",
        score_breakdown=score_high,
        final_score=0.8,
        matched=True,
        unmatch_reason=None,
        match_type="individual",
        transformation=None,
        source_module_path="",
        target_module_path="",
    )
    result = MappingResult(
        parameter_matches={"b": low_match, "a": high_match},
        group_matches={},
        matched_params=[low_match, high_match],
        unmatched_params=[],
        unmatched_targets=[],
    )

    filtered = result.filter_by_score(0.5)

    assert list(filtered.parameter_matches) == ["b", "a"]


def test_from_checkpoint_factory(simple_model: nn.Module, renamed_model: nn.Module, tmp_path: Path) -> None:
    """Test loading a checkpoint through the public factory."""
    checkpoint_path = tmp_path / "weights.pth"
    torch.save(simple_model.state_dict(), checkpoint_path)

    mapper = WeightMapper.from_checkpoint(checkpoint_path, renamed_model)

    assert len(mapper.source_params) == 12
