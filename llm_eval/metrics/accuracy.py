"""Factual accuracy scoring via keyword and semantic matching."""

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class AccuracyScore:
    """Result of accuracy evaluation."""
    keyword_score: float
    semantic_score: float
    combined_score: float
    matched_keywords: List[str]
    missing_keywords: List[str]


class AccuracyMetric:
    """
    Score factual accuracy of a response against reference answer.

    Uses keyword matching as primary signal and optional semantic
    similarity as secondary signal.
    """

    def __init__(self, keyword_weight: float = 0.6, semantic_weight: float = 0.4):
        self.keyword_weight = keyword_weight
        self.semantic_weight = semantic_weight

    def score(
        self,
        response: str,
        reference: str = "",
        expected_keywords: Optional[List[str]] = None,
    ) -> AccuracyScore:
        """
        Score accuracy of a response.

        Args:
            response: Model output text.
            reference: Ground truth reference answer.
            expected_keywords: Keywords that should appear in the response.

        Returns:
            AccuracyScore with breakdown.
        """
        kw_score, matched, missing = self._keyword_score(
            response, expected_keywords or []
        )
        sem_score = self._semantic_score(response, reference) if reference else kw_score

        combined = (
            self.keyword_weight * kw_score + self.semantic_weight * sem_score
        )

        return AccuracyScore(
            keyword_score=kw_score,
            semantic_score=sem_score,
            combined_score=round(combined, 4),
            matched_keywords=matched,
            missing_keywords=missing,
        )

    def _keyword_score(
        self, response: str, keywords: List[str]
    ) -> tuple:
        """Check keyword presence in response."""
        if not keywords:
            return 1.0, [], []

        response_lower = response.lower()
        matched = []
        missing = []

        for kw in keywords:
            if kw.lower() in response_lower:
                matched.append(kw)
            else:
                missing.append(kw)

        score = len(matched) / len(keywords) if keywords else 1.0
        return score, matched, missing

    def _semantic_score(self, response: str, reference: str) -> float:
        """
        Compute semantic similarity between response and reference.
        Uses token overlap as a lightweight proxy.
        """
        if not reference or not response:
            return 0.0

        resp_tokens = set(response.lower().split())
        ref_tokens = set(reference.lower().split())

        if not ref_tokens:
            return 0.0

        intersection = resp_tokens & ref_tokens
        # Jaccard-like score weighted toward recall
        recall = len(intersection) / len(ref_tokens)
        precision = len(intersection) / len(resp_tokens) if resp_tokens else 0.0

        if recall + precision == 0:
            return 0.0
        f1 = 2 * (precision * recall) / (precision + recall)
        return round(f1, 4)
