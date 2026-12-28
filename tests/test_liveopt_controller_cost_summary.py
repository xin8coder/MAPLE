import pytest

from scripts.analysis.export_liveopt_controller_cost_summary import CALL_STAGES, summarize_calls


def response(system, tokens=100):
    return {
        "event": "api_response",
        "payload": {"messages": [{"role": "system", "content": system}]},
        "usage": {
            "prompt_tokens": tokens - 20,
            "completion_tokens": 20,
            "total_tokens": tokens,
            "prompt_cache_hit_tokens": 30,
        },
        "latency_seconds": 1.0,
    }


def test_separates_code_from_localization_and_data_patches():
    result = summarize_calls([response(system) for system in CALL_STAGES])
    assert result["calls"] == 6
    assert result["code_calls"] == 4
    assert result["code_tokens"] == 400
    assert result["total_tokens"] == 600
    assert result["by_stage"]["localization"]["total_tokens"] == 100
    assert result["by_stage"]["data_patch"]["total_tokens"] == 100
    assert sum(stage["total_tokens"] for stage in result["by_stage"].values()) == 600


def test_includes_repeated_repair_calls_without_double_counting_cache_tokens():
    system = next(system for system, stage in CALL_STAGES.items() if stage == "code_patch")
    result = summarize_calls([response(system), response(system)])
    assert result["code_calls"] == 2
    assert result["code_tokens"] == 200
    assert result["prompt_cache_hit_tokens"] == 60
    assert result["prompt_tokens"] + result["completion_tokens"] == result["total_tokens"]


def test_excludes_local_cache_events_from_new_provider_cost():
    system = next(iter(CALL_STAGES))
    cached = response(system)
    cached["event"] = "local_cache_hit"
    result = summarize_calls([cached, response(system)])
    assert result["calls"] == 1
    assert result["total_tokens"] == 100


@pytest.mark.parametrize("trace, message", [
    ([], "no provider responses"),
    ([response("A different workflow")], "unclassified provider call"),
    ([{"event": "api_error", "error": "timeout"}], "provider error"),
])
def test_rejects_incomplete_or_unclassified_costs(trace, message):
    with pytest.raises(ValueError, match=message):
        summarize_calls(trace)
