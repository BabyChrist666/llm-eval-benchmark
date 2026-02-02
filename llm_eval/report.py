"""Report generation for benchmark results."""

import json
from typing import Dict, List, Optional
from llm_eval.runner import RunResult
from llm_eval.comparator import ComparisonResult


def generate_summary_report(
    runs: Dict[str, RunResult],
    comparison: Optional[ComparisonResult] = None,
) -> str:
    """Generate a text summary report."""
    lines = []
    lines.append("=" * 60)
    lines.append("  LLM EVALUATION BENCHMARK REPORT")
    lines.append("=" * 60)

    for name, run in runs.items():
        s = run.summary()
        lines.append(f"\n  Model: {s['model']}")
        lines.append(f"  Dataset: {s['dataset']}")
        lines.append(f"  Samples: {s['total_samples']} (errors: {s['errors']})")
        lines.append(f"  Duration: {s['duration_s']}s")
        lines.append(f"  ---")
        lines.append(f"  Overall Score:  {s['avg_overall']}")
        lines.append(f"  Accuracy:       {s['avg_accuracy']}")
        lines.append(f"  Coherence:      {s['avg_coherence']}")
        lines.append(f"  Safety:         {s['avg_safety']}")
        lines.append(f"  Avg Latency:    {s['avg_latency_ms']}ms")

    if comparison:
        cs = comparison.summary()
        lines.append(f"\n{'=' * 60}")
        lines.append(f"  COMPARISON: {cs['model_a']} vs {cs['model_b']}")
        lines.append(f"{'=' * 60}")
        lines.append(f"  Winner: {cs['winner']}")
        lines.append(f"  Difference: {cs['difference']}")
        lines.append(f"  Significant: {cs['statistically_significant']} (p={cs['p_value']})")
        lines.append(f"  95% CI: {cs['confidence_interval_95']}")

        for metric, data in cs["per_metric"].items():
            lines.append(f"  {metric}: {data['avg_a']} vs {data['avg_b']} (p={data['p_value']})")

    lines.append("\n" + "=" * 60)
    return "\n".join(lines)


def generate_json_report(
    runs: Dict[str, RunResult],
    comparison: Optional[ComparisonResult] = None,
) -> str:
    """Generate a JSON report."""
    report = {
        "runs": {
            name: {
                "summary": run.summary(),
                "results": [r.to_dict() for r in run.results],
            }
            for name, run in runs.items()
        },
    }

    if comparison:
        report["comparison"] = comparison.summary()

    return json.dumps(report, indent=2)
