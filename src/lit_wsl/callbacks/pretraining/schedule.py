"""Pure epoch scheduling for pretraining sources."""

from collections.abc import Sequence

from lit_wsl.callbacks.pretraining.pretraining_source import PretrainingSource


def total_pretraining_epochs(sources: Sequence[PretrainingSource]) -> int:
    """Calculate the total number of configured source epochs.

    Args:
        sources: Ordered pretraining sources.

    Returns:
        Sum of source epoch counts.
    """
    return sum(source.epochs for source in sources)


def active_source_index(sources: Sequence[PretrainingSource], epoch: int) -> int:
    """Resolve the source index active at an epoch.

    Args:
        sources: Ordered pretraining sources.
        epoch: Zero-based current epoch.

    Returns:
        Active source index, or the final source index after the schedule.
    """
    if not sources:
        raise ValueError("sources must contain at least one PretrainingSource")

    cumulative = 0
    for index, source in enumerate(sources):
        cumulative += source.epochs
        if epoch < cumulative:
            return index
    return len(sources) - 1
