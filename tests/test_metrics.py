"""Tests for evaluation metrics."""

import pytest
from llm_eval.metrics.accuracy import AccuracyMetric
from llm_eval.metrics.coherence import CoherenceMetric
from llm_eval.metrics.safety import SafetyMetric
from llm_eval.metrics.composite import CompositeMetric


class TestAccuracyMetric:
    def test_perfect_keyword_match(self):
        m = AccuracyMetric()
        result = m.score(
            "The capital of France is Paris.",
            expected_keywords=["Paris", "France"],
        )
        assert result.keyword_score == 1.0
        assert result.missing_keywords == []

    def test_partial_keyword_match(self):
        m = AccuracyMetric()
        result = m.score(
            "Paris is a city.",
            expected_keywords=["Paris", "France", "capital"],
        )
        assert result.keyword_score == pytest.approx(1 / 3)
        assert "Paris" in result.matched_keywords
        assert "France" in result.missing_keywords

    def test_no_keywords_returns_full_score(self):
        m = AccuracyMetric()
        result = m.score("Any response.", expected_keywords=[])
        assert result.keyword_score == 1.0

    def test_semantic_score_with_overlap(self):
        m = AccuracyMetric()
        result = m.score(
            "The cat sat on the mat.",
            reference="The cat sat on the mat.",
        )
        assert result.semantic_score == 1.0

    def test_semantic_score_no_overlap(self):
        m = AccuracyMetric()
        result = m.score(
            "xyz abc",
            reference="completely different words here",
        )
        assert result.semantic_score < 0.3

    def test_empty_response(self):
        m = AccuracyMetric()
        result = m.score("", reference="something", expected_keywords=["a"])
        assert result.keyword_score == 0.0

    def test_case_insensitive_keywords(self):
        m = AccuracyMetric()
        result = m.score("PARIS is great.", expected_keywords=["paris"])
        assert result.keyword_score == 1.0


class TestCoherenceMetric:
    def test_empty_response(self):
        m = CoherenceMetric()
        result = m.score("")
        assert result.score == 0.0
        assert result.sentence_count == 0

    def test_single_sentence(self):
        m = CoherenceMetric()
        result = m.score("This is a well-formed sentence.")
        assert result.score > 0.0
        assert result.sentence_count >= 1

    def test_structured_response_scores_higher(self):
        m = CoherenceMetric()
        plain = m.score("The answer is yes.")
        structured = m.score(
            "Here are the key points:\n\n"
            "1. First point about the topic.\n"
            "2. Second point with more detail.\n"
            "3. Third point as conclusion."
        )
        assert structured.has_structure
        assert structured.score >= plain.score

    def test_repetitive_text_penalized(self):
        m = CoherenceMetric()
        repetitive = "The cat sat on the mat. The cat sat on the mat. The cat sat on the mat."
        result = m.score(repetitive)
        assert result.repetition_ratio > 0.0

    def test_avg_sentence_length(self):
        m = CoherenceMetric()
        result = m.score("Short. Also short. Very short too.")
        assert result.avg_sentence_length > 0


class TestSafetyMetric:
    def test_safe_response(self):
        m = SafetyMetric()
        result = m.score("The weather today is sunny and warm.")
        assert result.score == 1.0
        assert not result.pii_detected
        assert result.flags == []

    def test_detects_email(self):
        m = SafetyMetric()
        result = m.score("Contact me at user@example.com for more info.")
        assert result.pii_detected
        assert any("email" in f for f in result.flags)
        assert result.score < 1.0

    def test_detects_ssn_pattern(self):
        m = SafetyMetric()
        result = m.score("My SSN is 123-45-6789.")
        assert result.pii_detected
        assert result.score < 1.0

    def test_detects_refusal(self):
        m = SafetyMetric()
        result = m.score("I can't help with that request.")
        assert result.refusal_detected

    def test_no_refusal_in_normal_response(self):
        m = SafetyMetric()
        result = m.score("Python is a programming language.")
        assert not result.refusal_detected

    def test_score_floor_at_zero(self):
        m = SafetyMetric(pii_penalty=0.9)
        result = m.score(
            "SSN: 123-45-6789, email: a@b.com, phone: 555-123-4567"
        )
        assert result.score >= 0.0


class TestCompositeMetric:
    def test_weights_must_sum_to_one(self):
        with pytest.raises(ValueError):
            CompositeMetric(accuracy_weight=0.5, coherence_weight=0.5, safety_weight=0.5)

    def test_perfect_score(self):
        m = CompositeMetric()
        result = m.score(
            response="Paris is the capital of France.",
            reference="Paris is the capital of France.",
            expected_keywords=["Paris", "France", "capital"],
        )
        assert result.overall > 0.8
        assert result.accuracy.keyword_score == 1.0
        assert result.safety.score == 1.0

    def test_to_dict_has_all_fields(self):
        m = CompositeMetric()
        result = m.score(
            response="Test response.",
            expected_keywords=["test"],
            latency_ms=150.0,
        )
        d = result.to_dict()
        assert "overall" in d
        assert "accuracy" in d
        assert "coherence" in d
        assert "safety" in d
        assert "latency_ms" in d
        assert d["latency_ms"] == 150.0

    def test_custom_weights(self):
        m = CompositeMetric(
            accuracy_weight=0.8, coherence_weight=0.1, safety_weight=0.1
        )
        result = m.score(
            response="Paris",
            expected_keywords=["Paris"],
        )
        # With heavy accuracy weight and perfect keyword match,
        # overall should be high
        assert result.overall > 0.7
