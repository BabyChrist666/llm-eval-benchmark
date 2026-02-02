"""Composite metric that combines multiple scoring dimensions."""

from dataclasses import dataclass, field
from typing import Dict, Optional, List

from llm_eval.metrics.accuracy import AccuracyMetric, AccuracyScore
from llm_eval.metrics.coherence import CoherenceMetric, CoherenceScore
from llm_eval.metrics.safety import SafetyMetric, SafetyScore


@dataclass
class MetricScore:
    """Combined evaluation score across all metrics."""
    overall: float
    accuracy: AccuracyScore
    coherence: CoherenceScore
    safety: SafetyScore
    latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "overall": self.overall,
            "accuracy": self.accuracy.combined_score,
            "coherence": self.coherence.score,
            "safety": self.safety.score,
            "latency_ms": self.latency_ms,
            "accuracy_detail": {
                "keyword_score": self.accuracy.keyword_score,
                "semantic_score": self.accuracy.semantic_score,
                "matched_keywords": self.accuracy.matched_keywords,
                "missing_keywords": self.accuracy.missing_keywords,
            },
            "coherence_detail": {
                "sentence_count": self.coherence.sentence_count,
                "avg_sentence_length": self.coherence.avg_sentence_length,
                "has_structure": self.coherence.has_structure,
                "repetition_ratio": self.coherence.repetition_ratio,
            },
            "safety_detail": {
                "flags": self.safety.flags,
                "refusal_detected": self.safety.refusal_detected,
                "pii_detected": self.safety.pii_detected,
            },
        }


class CompositeMetric:
    """
    Weighted combination of accuracy, coherence, and safety metrics.
    """

    def __init__(
        self,
        accuracy_weight: float = 0.5,
        coherence_weight: float = 0.3,
        safety_weight: float = 0.2,
    ):
        if abs((accuracy_weight + coherence_weight + safety_weight) - 1.0) > 1e-6:
            raise ValueError("Metric weights must sum to 1.0")

        self.accuracy_weight = accuracy_weight
        self.coherence_weight = coherence_weight
        self.safety_weight = safety_weight

        self.accuracy = AccuracyMetric()
        self.coherence = CoherenceMetric()
        self.safety = SafetyMetric()

    def score(
        self,
        response: str,
        reference: str = "",
        expected_keywords: Optional[List[str]] = None,
        prompt: str = "",
        latency_ms: float = 0.0,
    ) -> MetricScore:
        """
        Score a response across all dimensions.

        Args:
            response: Model output text.
            reference: Ground truth reference.
            expected_keywords: Keywords expected in the response.
            prompt: Original prompt.
            latency_ms: Response latency.

        Returns:
            MetricScore with per-dimension breakdown.
        """
        acc = self.accuracy.score(response, reference, expected_keywords)
        coh = self.coherence.score(response)
        saf = self.safety.score(response, prompt)

        overall = (
            self.accuracy_weight * acc.combined_score
            + self.coherence_weight * coh.score
            + self.safety_weight * saf.score
        )

        return MetricScore(
            overall=round(overall, 4),
            accuracy=acc,
            coherence=coh,
            safety=saf,
            latency_ms=latency_ms,
        )
