from difflib import SequenceMatcher
from functools import lru_cache
from typing import Any, Literal, NamedTuple

from lit_wsl.mapper.parameter_group import ParameterGroup
from lit_wsl.mapper.parameter_info import ParameterInfo
from lit_wsl.mapper.result_types import ScoreBreakdown, TransformationInfo


class NameScoreComponents(NamedTuple):
    """Components of name similarity score."""

    token_score: float
    edit_score: float
    lcs_score: float
    combined: float


class HierarchyScoreComponents(NamedTuple):
    """Components of hierarchy similarity score."""

    depth_score: float
    path_score: float
    order_score: float
    combined: float


class SimilarityScorer:
    """Computes similarity scores between parameters for weight mapping.

    This class implements multiple scoring strategies:
    - Shape similarity (exact match, transpose, reshape with tolerance)
    - Name similarity (edit distance, token overlap, common substrings)
    - Hierarchical position similarity (depth, module path, execution order)
    - Composite scoring with customizable weights
    """

    def __init__(
        self, shape_tolerance: float = 0.0, buffer_matching_mode: Literal["strict", "lenient", "exclude"] = "exclude"
    ) -> None:
        """Initialize the SimilarityScorer.

        Args:
            shape_tolerance: Relative tolerance for shape matching (0.0 = exact match only)
            buffer_matching_mode: How to handle buffer mismatches
                - 'strict': Buffer shape mismatches cause complete failure
                - 'lenient': Buffer shape mismatches get soft penalty
                - 'exclude': Buffers are not scored at all (DEFAULT)
        """
        self.shape_tolerance = shape_tolerance
        self.buffer_matching_mode = buffer_matching_mode

    def compute_shape_score_with_transform(
        self, source_info: ParameterInfo, target_info: ParameterInfo
    ) -> tuple[float, TransformationInfo | None]:
        """Compute shape similarity score and determine if transformation is needed.

        Args:
            source_info: Source parameter info
            target_info: Target parameter info

        Returns:
            Tuple of (score, transformation_info) where transformation_info is None
            if no transformation needed, or a TransformationInfo dataclass
        """
        if source_info.dtype != target_info.dtype:
            return 0.0, None

        if source_info.shape == target_info.shape:
            return 1.0, None

        # Check whether target shape is a concrete dimension permutation.
        if len(source_info.shape) == len(target_info.shape):
            from itertools import permutations

            permutation = next(
                (
                    dims
                    for dims in permutations(range(len(source_info.shape)))
                    if tuple(source_info.shape[d] for d in dims) == target_info.shape
                ),
                None,
            )
            if permutation is not None:
                transform_info = TransformationInfo(
                    type="transpose",
                    note="Shapes are permutations of each other",
                    source_shape=source_info.shape,
                    target_shape=target_info.shape,
                    permutation=permutation,
                )
                return 0.7, transform_info

        # Reshape is valid only when source and target contain equal elements.
        if self.shape_tolerance > 0 and source_info.numel == target_info.numel:
            transform_info = TransformationInfo(
                type="reshape",
                note="Shapes have the same number of elements",
                source_shape=source_info.shape,
                target_shape=target_info.shape,
            )
            return 0.5, transform_info

        return 0.0, None

    def compute_shape_score(self, source_info: ParameterInfo, target_info: ParameterInfo) -> float:
        """Compute shape similarity score.

        Args:
            source_info: Source parameter info
            target_info: Target parameter info

        Returns:
            Score between 0.0 and 1.0
        """
        score, _ = self.compute_shape_score_with_transform(source_info, target_info)
        return score

    def _compute_name_similarity(self, source_info: ParameterInfo, target_info: ParameterInfo) -> NameScoreComponents:
        """Compute name similarity score using multiple metrics.

        Args:
            source_info: Source parameter info
            target_info: Target parameter info

        Returns:
            NameScoreComponents with individual and combined scores
        """
        if source_info.param_name != target_info.param_name:
            return NameScoreComponents(0.0, 0.0, 0.0, 0.0)

        if source_info.name == target_info.name:
            return NameScoreComponents(1.0, 1.0, 1.0, 1.0)

        intersection = len(source_info.tokens & target_info.tokens)
        union = len(source_info.tokens | target_info.tokens)
        token_score = intersection / union if union > 0 else 0.0

        edit_distance = self._levenshtein_distance(source_info.name, target_info.name)
        max_len = max(len(source_info.name), len(target_info.name))
        edit_score = 1.0 - (edit_distance / max_len) if max_len > 0 else 0.0

        lcs_len = self._longest_common_substring_length(source_info.name, target_info.name)
        lcs_score = lcs_len / max_len if max_len > 0 else 0.0

        combined = 0.4 * token_score + 0.3 * edit_score + 0.3 * lcs_score
        return NameScoreComponents(token_score, edit_score, lcs_score, combined)

    def compute_hierarchy_similarity(
        self,
        source_info: ParameterInfo,
        target_info: ParameterInfo,
        group_mapping: dict[str, str] | None = None,
        hierarchy_analyzer: Any = None,
    ) -> HierarchyScoreComponents:
        """Compute hierarchical position similarity.

        Args:
            source_info: Source parameter info
            target_info: Target parameter info
            group_mapping: Existing group mappings for ordering validation
            hierarchy_analyzer: HierarchyAnalyzer instance for validation checks

        Returns:
            HierarchyScoreComponents with individual and combined scores
        """
        max_depth = max(source_info.depth, target_info.depth)
        depth_score = 1.0 - abs(source_info.depth - target_info.depth) / max_depth if max_depth > 0 else 1.0

        if source_info.module_path and target_info.module_path:
            source_parts = source_info.parts[:-1]
            target_parts = target_info.parts[:-1]

            if hierarchy_analyzer is not None and not hierarchy_analyzer.check_numeric_index_compatibility(
                source_info.module_path, target_info.module_path, group_mapping
            ):
                return HierarchyScoreComponents(0.0, 0.0, 0.0, 0.0)
            semantic_penalty = 1.0
            semantic_boost = 1.0
            if len(source_parts) > 0 and len(target_parts) > 0:
                # Check first level (e.g., 'backbone', 'neck', 'yolo_head' vs 'head')
                if hierarchy_analyzer is not None:
                    if not hierarchy_analyzer.are_modules_semantically_equivalent(source_parts[0], target_parts[0]):
                        semantic_penalty = 0.5
                    else:
                        source_metadata = hierarchy_analyzer.extract_hierarchy_metadata(source_info.module_path)
                        target_metadata = hierarchy_analyzer.extract_hierarchy_metadata(target_info.module_path)
                        semantic_boost = hierarchy_analyzer.compute_semantic_similarity_boost(
                            source_metadata.chunks, target_metadata.chunks
                        )

                # Check second level for important structural components
                if len(source_parts) > 1 and len(target_parts) > 1:
                    if source_parts[1] != target_parts[1]:
                        path_score = 0.1
                    else:
                        matching_levels = 0
                        for s, t in zip(source_parts, target_parts, strict=False):
                            if s == t:
                                matching_levels += 1
                            else:
                                break

                        max_levels = max(len(source_parts), len(target_parts))
                        # Give high score for deep matches
                        path_score = (matching_levels / max_levels) ** 0.5 if max_levels > 0 else 0.0
                else:
                    # Only one level deep
                    matching_levels = 1
                    max_levels = max(len(source_parts), len(target_parts))
                    path_score = matching_levels / max_levels if max_levels > 0 else 0.0
            else:
                # Count matching parts from the beginning
                matching_levels = 0
                for s, t in zip(source_parts, target_parts, strict=False):
                    if s == t:
                        matching_levels += 1
                    else:
                        break

                max_levels = max(len(source_parts), len(target_parts))
                path_score = matching_levels / max_levels if max_levels > 0 else 0.0

            # Apply semantic penalty and boost to path score, capped at 1.0
            path_score = min(1.0, path_score * semantic_penalty * semantic_boost)
        else:
            path_score = 0.5 if source_info.module_path == target_info.module_path else 0.0

        # Execution order similarity (if available)
        order_score = 0.5  # default neutral score
        if source_info.execution_order is not None and target_info.execution_order is not None:
            # Normalize by the max order to get a score between 0 and 1
            max_order = max(source_info.execution_order, target_info.execution_order)
            if max_order > 0:
                order_diff = abs(source_info.execution_order - target_info.execution_order)
                order_score = 1.0 - (order_diff / max_order)

        # Weighted combination with increased weight on execution order
        combined = 0.2 * depth_score + 0.4 * path_score + 0.4 * order_score
        return HierarchyScoreComponents(depth_score, path_score, order_score, combined)

    def compute_composite_score(
        self,
        source_info: ParameterInfo,
        target_info: ParameterInfo,
        weights: dict[str, float] | None = None,
        group_mapping: dict[str, str] | None = None,
        hierarchy_analyzer: Any = None,
    ) -> ScoreBreakdown:
        """Compute composite similarity score with full breakdown.

        Args:
            source_info: Source parameter info
            target_info: Target parameter info
            weights: Custom weights for scoring components
                     Default: {'shape': 0.4, 'name': 0.1, 'hierarchy': 0.5}
            group_mapping: Existing group mappings for ordering validation
            hierarchy_analyzer: HierarchyAnalyzer instance for validation checks

        Returns:
            ScoreBreakdown with all component scores and composite score
        """
        if weights is None:
            weights = {"shape": 0.4, "name": 0.1, "hierarchy": 0.5}

        if source_info.param_name != target_info.param_name or source_info.dtype != target_info.dtype:
            return ScoreBreakdown(
                shape_score=0.0,
                name_score=0.0,
                hierarchy_score=0.0,
                composite_score=0.0,
                weights_used=weights,
                token_score=0.0,
                edit_score=0.0,
                lcs_score=0.0,
                depth_score=0.0,
                path_score=0.0,
                order_score=0.0,
            )

        shape_score = self.compute_shape_score(source_info, target_info)

        # Handle shape mismatch based on buffer mode
        if shape_score == 0.0:
            # Check if this is a buffer-only mismatch that can be lenient
            if self.buffer_matching_mode == "lenient":
                # Give statistical buffers a soft penalty instead of hard reject
                if source_info.is_statistical_buffer and target_info.is_statistical_buffer:
                    # Buffers with mismatched shapes get low but non-zero score
                    # This allows name/hierarchy to still contribute
                    shape_score = 0.2
                else:
                    # Non-buffer shape mismatch is still a hard fail
                    return ScoreBreakdown(
                        shape_score=0.0,
                        name_score=0.0,
                        hierarchy_score=0.0,
                        composite_score=0.0,
                        weights_used=weights,
                        token_score=0.0,
                        edit_score=0.0,
                        lcs_score=0.0,
                        depth_score=0.0,
                        path_score=0.0,
                        order_score=0.0,
                    )
            elif self.buffer_matching_mode == "exclude":
                # If excluding buffers, skip buffer-to-buffer comparisons entirely.
                if source_info.is_buffer or target_info.is_buffer:
                    return ScoreBreakdown(
                        shape_score=0.0,
                        name_score=0.0,
                        hierarchy_score=0.0,
                        composite_score=0.0,
                        weights_used=weights,
                        token_score=0.0,
                        edit_score=0.0,
                        lcs_score=0.0,
                        depth_score=0.0,
                        path_score=0.0,
                        order_score=0.0,
                    )
                # Non-buffer shape mismatches are never matched, even if names/hierarchy agree.
                return ScoreBreakdown(
                    shape_score=0.0,
                    name_score=0.0,
                    hierarchy_score=0.0,
                    composite_score=0.0,
                    weights_used=weights,
                    token_score=0.0,
                    edit_score=0.0,
                    lcs_score=0.0,
                    depth_score=0.0,
                    path_score=0.0,
                    order_score=0.0,
                )
            else:  # strict mode
                # Strict mode: hard fail on any shape mismatch
                return ScoreBreakdown(
                    shape_score=0.0,
                    name_score=0.0,
                    hierarchy_score=0.0,
                    composite_score=0.0,
                    weights_used=weights,
                    token_score=0.0,
                    edit_score=0.0,
                    lcs_score=0.0,
                    depth_score=0.0,
                    path_score=0.0,
                    order_score=0.0,
                )

        # Continue with normal scoring if shape_score > 0
        name_components = self._compute_name_similarity(source_info, target_info)
        hierarchy_components = self.compute_hierarchy_similarity(
            source_info, target_info, group_mapping, hierarchy_analyzer
        )

        composite_score = (
            weights["shape"] * shape_score
            + weights["name"] * name_components.combined
            + weights["hierarchy"] * hierarchy_components.combined
        )

        return ScoreBreakdown(
            shape_score=shape_score,
            name_score=name_components.combined,
            hierarchy_score=hierarchy_components.combined,
            composite_score=composite_score,
            weights_used=weights,
            token_score=name_components.token_score,
            edit_score=name_components.edit_score,
            lcs_score=name_components.lcs_score,
            depth_score=hierarchy_components.depth_score,
            path_score=hierarchy_components.path_score,
            order_score=hierarchy_components.order_score,
        )

    def compute_group_similarity(
        self,
        source_group: ParameterGroup,
        target_group: ParameterGroup,
        weights: dict[str, float] | None = None,
        group_mapping: dict[str, str] | None = None,
        hierarchy_analyzer: Any = None,
    ) -> float:
        """Compute similarity score between two parameter groups.

        Args:
            source_group: Source parameter group
            target_group: Target parameter group
            weights: Custom weights for scoring components
            group_mapping: Existing group mappings for ordering validation
            hierarchy_analyzer: HierarchyAnalyzer instance for validation checks

        Returns:
            Composite score between 0.0 and 1.0
        """
        # Groups must be compatible (same param types and shapes)
        if not source_group.is_compatible_with(target_group):
            return 0.0

        # Compute average score across all parameters in the group
        total_score = 0.0
        num_params = len(source_group.param_types)

        for param_type in source_group.param_types:
            source_info = source_group.params.get(param_type)
            target_info = target_group.params.get(param_type)
            if source_info is not None and target_info is not None:
                score_breakdown = self.compute_composite_score(
                    source_info, target_info, weights, group_mapping, hierarchy_analyzer
                )
                total_score += score_breakdown.composite_score

        return total_score / num_params if num_params > 0 else 0.0

    @staticmethod
    @lru_cache(maxsize=8192)
    def _levenshtein_distance(s1: str, s2: str) -> int:
        """Compute exact Levenshtein distance via Myers' bit-parallel algorithm.

        Args:
            s1: First string
            s2: Second string

        Returns:
            Edit distance
        """
        if s1 == s2:
            return 0
        if len(s1) < len(s2):
            s1, s2 = s2, s1
        n = len(s2)
        if n == 0:
            return len(s1)

        start = 0
        while start < n and s1[start] == s2[start]:
            start += 1
        end1, end2 = len(s1), n
        while end2 > start and s1[end1 - 1] == s2[end2 - 1]:
            end1 -= 1
            end2 -= 1

        s1 = s1[start:end1]
        s2 = s2[start:end2]
        m, n = len(s1), len(s2)
        if n == 0:
            return m

        peq: dict[str, int] = {}
        for i, ch in enumerate(s1):
            peq[ch] = peq.get(ch, 0) | (1 << i)

        mask = (1 << m) - 1
        high_bit = 1 << (m - 1)
        pv = mask
        mv = 0
        score = m

        for ch in s2:
            eq = peq.get(ch, 0)
            xv = eq | mv
            xh = (((eq & pv) + pv) ^ pv) | eq
            ph = mv | (~(xh | pv) & mask)
            mh = pv & xh
            if ph & high_bit:
                score += 1
            elif mh & high_bit:
                score -= 1
            ph = ((ph << 1) | 1) & mask
            mh = (mh << 1) & mask
            pv = mh | (~(xv | ph) & mask)
            mv = ph & xv

        return score

    @staticmethod
    @lru_cache(maxsize=8192)
    def _longest_common_substring_length(s1: str, s2: str) -> int:
        """Find the length of the longest common substring.

        Args:
            s1: First string
            s2: Second string

        Returns:
            Length of longest common substring
        """
        if not s1 or not s2:
            return 0
        if s1 == s2:
            return len(s1)
        return SequenceMatcher(None, s1, s2, autojunk=False).find_longest_match(0, len(s1), 0, len(s2)).size
