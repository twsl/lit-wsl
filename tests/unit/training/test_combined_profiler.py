from pathlib import Path

import pytest

from lit_wsl.training.profilers import CombinedProfiler, LineProfileRecord


def profiled_work() -> int:
    total = 0
    for number in range(100):
        total += number
    return total


def test_combined_profiler_instantiates_with_public_defaults() -> None:
    profiler = CombinedProfiler(functions_to_profile=[profiled_work], export_to_chrome=False)

    assert profiler.print_summary
    assert profiler.print_line_stats
    assert profiler.functions_to_profile == [profiled_work]


def test_combined_profiler_rejects_duplicate_and_unmatched_actions() -> None:
    profiler = CombinedProfiler(export_to_chrome=False)

    with pytest.raises(ValueError, match="never started"):
        profiler.stop("missing_action")

    profiler.start("custom_action")
    with pytest.raises(ValueError, match="already active"):
        profiler.start("custom_action")
    profiler.stop("custom_action")


def test_combined_profiler_profiles_expensive_lines() -> None:
    profiler = CombinedProfiler(
        functions_to_profile=[profiled_work],
        export_to_chrome=False,
        print_summary=False,
        print_line_stats=False,
    )

    profiler.setup("fit")
    with profiler.profile("custom_action"):
        profiled_work()

    records = profiler.get_expensive_lines(1)

    assert len(records) == 1
    assert isinstance(records[0], LineProfileRecord)
    assert records[0].hits > 0
    assert records[0].seconds >= 0
    profiler.teardown("fit")


def test_combined_profiler_torch_profile_yields_active_profiler() -> None:
    profiler = CombinedProfiler(
        functions_to_profile=[profiled_work],
        export_to_chrome=False,
        print_summary=False,
        print_line_stats=False,
    )
    profiler.setup("fit")

    with profiler.torch_profile("custom_action") as first_profiler:
        assert first_profiler is profiler.profiler
        profiled_work()

    first_profiler_reference = first_profiler
    with profiler.torch_profile("custom_action") as second_profiler:
        assert second_profiler is profiler.profiler
        assert second_profiler is not first_profiler_reference
        profiled_work()

    assert len(profiler._recorded_durations["custom_action"]) == 2
    assert profiler.profiler is None
    profiler.teardown("fit")


def test_combined_profiler_torch_profile_cleans_up_after_error() -> None:
    profiler = CombinedProfiler(
        functions_to_profile=[profiled_work],
        export_to_chrome=False,
        print_summary=False,
        print_line_stats=False,
        log_metrics=False,
    )
    profiler.setup("fit")

    with pytest.raises(RuntimeError, match="profiled failure"), profiler.torch_profile("custom_action"):
        profiled_work()
        raise RuntimeError("profiled failure")

    assert not profiler._active_actions
    assert "custom_action" in profiler._recorded_durations
    assert profiler.profiler is None
    profiler.teardown("fit")


def test_combined_profiler_torch_profile_prints_summary(capsys: pytest.CaptureFixture[str]) -> None:
    profiler = CombinedProfiler(
        functions_to_profile=[profiled_work],
        export_to_chrome=False,
        print_summary=False,
        print_line_stats=True,
        log_metrics=False,
    )

    with profiler.torch_profile():
        profiled_work()

    output = capsys.readouterr().out
    assert "profiled_work" in output
    assert "Expensive source lines" in output
    assert profiler.profiler is None
    profiler.teardown()


def test_combined_profiler_profile_keeps_lightning_yield_contract() -> None:
    profiler = CombinedProfiler(export_to_chrome=False, print_summary=False, print_line_stats=False)
    profiler.setup("fit")

    with profiler.profile("custom_action") as action_name:
        assert action_name == "custom_action"

    profiler.teardown("fit")


def test_combined_profiler_accepts_deprecated_output_dir(tmp_path: Path) -> None:
    with pytest.deprecated_call():
        profiler = CombinedProfiler(output_dir=tmp_path, export_to_chrome=False)

    assert profiler.dirpath == tmp_path
