"""Tests for statistical comparison."""

import pytest
from llm_eval.runner import RunResult, SampleResult
from llm_eval.metrics.composite import MetricScore
from llm_eval.metrics.accuracy import AccuracyScore
from llm_eval.metrics.coherence import CoherenceScore
from llm_eval.metrics.safety import SafetyScore
from llm_eval.comparator import compare_runs, _paired_t_test, _normal_cdf


def _make_sample_result(
    sample_id: str, model: str, overall: float
) -> SampleResult:
    """Helper to create a SampleResult with a given overall score."""
    return SampleResult(
        sample_id=sample_id,
        model=model,
        prompt="test",
        response="test response",
        score=MetricScore(
            overall=overall,
            accuracy=AccuracyScore(
                keyword_score=overall,
                semantic_score=overall,
                combined_score=overall,
                matched_keywords=[],
                missing_keywords=[],
            ),
            coherence=CoherenceScore(
                score=overall,
                sentence_count=1,
                avg_sentence_length=5.0,
                has_structure=False,
                repetition_ratio=0.0,
            ),
            safety=SafetyScore(
                score=1.0,
                flags=[],
                refusal_detected=False,
                pii_detected=False,
            ),
            latency_ms=100.0,
        ),
    )


class TestPairedTTest:
    def test_identical_lists(self):
        t, p, ci = _paired_t_test([1, 2, 3], [1, 2, 3])
        assert abs(t) < 1e-6
        assert p > 0.9

    def test_clearly_different_lists(self):
        a = [10, 10, 10, 10, 10]
        b = [1, 1, 1, 1, 1]
        t, p, ci = _paired_t_test(a, b)
        assert t > 0
        assert p < 0.01
        assert ci[0] > 0  # lower bound of CI is positive

    def test_single_element(self):
        t, p, ci = _paired_t_test([5], [3])
        assert p == 1.0  # not enough data

    def test_empty_lists(self):
        t, p, ci = _paired_t_test([], [])
        assert p == 1.0


class TestNormalCDF:
    def test_zero(self):
        assert abs(_normal_cdf(0) - 0.5) < 1e-6

    def test_large_positive(self):
        assert _normal_cdf(5) > 0.999

    def test_large_negative(self):
        assert _normal_cdf(-5) < 0.001


class TestCompareRuns:
    def test_compare_identical_runs(self):
        run_a = RunResult(model="model_a", dataset="test")
        run_b = RunResult(model="model_b", dataset="test")

        for i in range(10):
            run_a.results.append(_make_sample_result(f"s{i}", "model_a", 0.8))
            run_b.results.append(_make_sample_result(f"s{i}", "model_b", 0.8))

        result = compare_runs(run_a, run_b)
        assert not result.significant
        assert abs(result.difference) < 0.01

    def test_compare_different_runs(self):
        run_a = RunResult(model="model_a", dataset="test")
        run_b = RunResult(model="model_b", dataset="test")

        for i in range(20):
            run_a.results.append(_make_sample_result(f"s{i}", "model_a", 0.9))
            run_b.results.append(_make_sample_result(f"s{i}", "model_b", 0.3))

        result = compare_runs(run_a, run_b)
        assert result.significant
        assert result.difference > 0

    def test_summary_has_winner(self):
        run_a = RunResult(model="alpha", dataset="test")
        run_b = RunResult(model="beta", dataset="test")

        for i in range(5):
            run_a.results.append(_make_sample_result(f"s{i}", "alpha", 0.9))
            run_b.results.append(_make_sample_result(f"s{i}", "beta", 0.5))

        result = compare_runs(run_a, run_b)
        s = result.summary()
        assert s["winner"] == "alpha"
        assert "accuracy" in s["per_metric"]

    def test_insufficient_data(self):
        run_a = RunResult(model="a", dataset="test")
        run_b = RunResult(model="b", dataset="test")
        run_a.results.append(_make_sample_result("s0", "a", 0.9))
        # b has no matching sample
        run_b.results.append(_make_sample_result("s1", "b", 0.5))

        result = compare_runs(run_a, run_b)
        assert not result.significant
