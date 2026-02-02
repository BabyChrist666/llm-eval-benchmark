"""Statistical comparison between benchmark runs."""

import math
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional

from llm_eval.runner import RunResult


@dataclass
class ComparisonResult:
    """Statistical comparison between two model runs."""
    model_a: str
    model_b: str
    score_a: float
    score_b: float
    difference: float
    t_statistic: float
    p_value: float
    significant: bool
    confidence_interval: Tuple[float, float]
    per_metric: Dict[str, Dict]

    def summary(self) -> dict:
        winner = self.model_a if self.score_a > self.score_b else self.model_b
        return {
            "model_a": self.model_a,
            "model_b": self.model_b,
            "avg_score_a": round(self.score_a, 4),
            "avg_score_b": round(self.score_b, 4),
            "difference": round(self.difference, 4),
            "winner": winner,
            "statistically_significant": self.significant,
            "p_value": round(self.p_value, 4),
            "confidence_interval_95": (
                round(self.confidence_interval[0], 4),
                round(self.confidence_interval[1], 4),
            ),
            "per_metric": self.per_metric,
        }


def compare_runs(
    run_a: RunResult,
    run_b: RunResult,
    alpha: float = 0.05,
) -> ComparisonResult:
    """
    Compare two benchmark runs using paired t-test.

    Args:
        run_a: First model's run results.
        run_b: Second model's run results.
        alpha: Significance level.

    Returns:
        ComparisonResult with statistical analysis.
    """
    # Align samples by ID
    scores_a_map = {r.sample_id: r for r in run_a.results if r.score}
    scores_b_map = {r.sample_id: r for r in run_b.results if r.score}

    common_ids = sorted(set(scores_a_map.keys()) & set(scores_b_map.keys()))

    if len(common_ids) < 2:
        return ComparisonResult(
            model_a=run_a.model,
            model_b=run_b.model,
            score_a=run_a.avg_overall_score,
            score_b=run_b.avg_overall_score,
            difference=run_a.avg_overall_score - run_b.avg_overall_score,
            t_statistic=0.0,
            p_value=1.0,
            significant=False,
            confidence_interval=(0.0, 0.0),
            per_metric={},
        )

    overall_a = [scores_a_map[sid].score.overall for sid in common_ids]
    overall_b = [scores_b_map[sid].score.overall for sid in common_ids]

    t_stat, p_val, ci = _paired_t_test(overall_a, overall_b)

    # Per-metric comparison
    per_metric = {}
    for metric_name, extract_a, extract_b in [
        ("accuracy",
         lambda sid: scores_a_map[sid].score.accuracy.combined_score,
         lambda sid: scores_b_map[sid].score.accuracy.combined_score),
        ("coherence",
         lambda sid: scores_a_map[sid].score.coherence.score,
         lambda sid: scores_b_map[sid].score.coherence.score),
        ("safety",
         lambda sid: scores_a_map[sid].score.safety.score,
         lambda sid: scores_b_map[sid].score.safety.score),
    ]:
        vals_a = [extract_a(sid) for sid in common_ids]
        vals_b = [extract_b(sid) for sid in common_ids]
        m_t, m_p, m_ci = _paired_t_test(vals_a, vals_b)
        per_metric[metric_name] = {
            "avg_a": round(sum(vals_a) / len(vals_a), 4),
            "avg_b": round(sum(vals_b) / len(vals_b), 4),
            "p_value": round(m_p, 4),
            "significant": m_p < alpha,
        }

    mean_a = sum(overall_a) / len(overall_a)
    mean_b = sum(overall_b) / len(overall_b)

    return ComparisonResult(
        model_a=run_a.model,
        model_b=run_b.model,
        score_a=mean_a,
        score_b=mean_b,
        difference=mean_a - mean_b,
        t_statistic=t_stat,
        p_value=p_val,
        significant=p_val < alpha,
        confidence_interval=ci,
        per_metric=per_metric,
    )


def _paired_t_test(
    a: List[float], b: List[float]
) -> Tuple[float, float, Tuple[float, float]]:
    """
    Paired t-test for two lists of scores.

    Returns (t_statistic, p_value, 95% confidence interval for difference).
    """
    n = len(a)
    if n < 2:
        return 0.0, 1.0, (0.0, 0.0)

    diffs = [x - y for x, y in zip(a, b)]
    mean_d = sum(diffs) / n
    var_d = sum((d - mean_d) ** 2 for d in diffs) / (n - 1)
    se = math.sqrt(var_d / n) if var_d > 0 else 1e-10

    t_stat = mean_d / se

    # Approximate p-value using normal distribution for large n
    # For small n, this is an approximation
    p_value = 2 * _normal_cdf(-abs(t_stat))

    # 95% CI
    z_95 = 1.96
    ci = (mean_d - z_95 * se, mean_d + z_95 * se)

    return t_stat, p_value, ci


def _normal_cdf(x: float) -> float:
    """Approximate standard normal CDF using Abramowitz and Stegun."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2)))
