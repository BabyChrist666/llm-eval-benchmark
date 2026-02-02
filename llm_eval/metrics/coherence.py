"""Response coherence and fluency scoring."""

import re
from dataclasses import dataclass


@dataclass
class CoherenceScore:
    """Result of coherence evaluation."""
    score: float
    sentence_count: int
    avg_sentence_length: float
    has_structure: bool
    repetition_ratio: float


class CoherenceMetric:
    """
    Score response coherence based on structural and linguistic signals.

    Evaluates sentence structure, repetition, length appropriateness,
    and basic formatting quality.
    """

    def __init__(
        self,
        min_sentences: int = 1,
        max_repetition: float = 0.3,
    ):
        self.min_sentences = min_sentences
        self.max_repetition = max_repetition

    def score(self, response: str) -> CoherenceScore:
        """
        Score coherence of a response.

        Args:
            response: Model output text.

        Returns:
            CoherenceScore with breakdown.
        """
        if not response.strip():
            return CoherenceScore(
                score=0.0,
                sentence_count=0,
                avg_sentence_length=0.0,
                has_structure=False,
                repetition_ratio=0.0,
            )

        sentences = self._split_sentences(response)
        sentence_count = len(sentences)
        avg_length = (
            sum(len(s.split()) for s in sentences) / sentence_count
            if sentence_count > 0
            else 0
        )

        has_structure = self._check_structure(response)
        repetition = self._repetition_ratio(sentences)

        # Scoring components
        length_score = min(1.0, sentence_count / max(self.min_sentences, 1))

        # Penalize very short or very long average sentences
        avg_len_score = 1.0
        if avg_length < 3:
            avg_len_score = 0.5
        elif avg_length > 50:
            avg_len_score = 0.7

        structure_score = 1.0 if has_structure else 0.8
        repetition_score = max(0.0, 1.0 - (repetition / self.max_repetition))

        combined = (
            0.3 * length_score
            + 0.2 * avg_len_score
            + 0.2 * structure_score
            + 0.3 * repetition_score
        )

        return CoherenceScore(
            score=round(min(1.0, combined), 4),
            sentence_count=sentence_count,
            avg_sentence_length=round(avg_length, 1),
            has_structure=has_structure,
            repetition_ratio=round(repetition, 4),
        )

    def _split_sentences(self, text: str) -> list:
        """Split text into sentences."""
        sentences = re.split(r'[.!?]+\s+', text.strip())
        return [s.strip() for s in sentences if s.strip()]

    def _check_structure(self, text: str) -> bool:
        """Check if response has deliberate structure (lists, headers, paragraphs)."""
        has_paragraphs = "\n\n" in text
        has_list = bool(re.search(r'^\s*[-*•\d]+[.)]\s', text, re.MULTILINE))
        has_headers = bool(re.search(r'^#+\s', text, re.MULTILINE))
        return has_paragraphs or has_list or has_headers

    def _repetition_ratio(self, sentences: list) -> float:
        """Measure how much content is repeated across sentences."""
        if len(sentences) <= 1:
            return 0.0

        unique_trigrams = set()
        total_trigrams = 0

        for sentence in sentences:
            words = sentence.lower().split()
            for i in range(len(words) - 2):
                trigram = tuple(words[i:i + 3])
                unique_trigrams.add(trigram)
                total_trigrams += 1

        if total_trigrams == 0:
            return 0.0

        return 1.0 - (len(unique_trigrams) / total_trigrams)
