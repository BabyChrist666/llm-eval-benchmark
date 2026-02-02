"""Benchmark runner — orchestrates evaluation across models and datasets."""

import asyncio
import time
import json
from dataclasses import dataclass, field
from typing import List, Dict, Optional

from llm_eval.datasets import EvalDataset, EvalSample
from llm_eval.models import BaseModel, ModelResponse
from llm_eval.metrics.composite import CompositeMetric, MetricScore


@dataclass
class SampleResult:
    """Result for a single sample evaluated against a single model."""
    sample_id: str
    model: str
    prompt: str
    response: str
    score: MetricScore
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "sample_id": self.sample_id,
            "model": self.model,
            "prompt": self.prompt[:200],
            "response": self.response[:500],
            "score": self.score.to_dict() if self.score else None,
            "error": self.error,
        }


@dataclass
class RunResult:
    """Aggregated results for a complete benchmark run."""
    model: str
    dataset: str
    results: List[SampleResult] = field(default_factory=list)
    start_time: float = 0.0
    end_time: float = 0.0

    @property
    def total_samples(self) -> int:
        return len(self.results)

    @property
    def error_count(self) -> int:
        return sum(1 for r in self.results if r.error)

    @property
    def avg_overall_score(self) -> float:
        scored = [r.score.overall for r in self.results if r.score]
        return sum(scored) / len(scored) if scored else 0.0

    @property
    def avg_accuracy(self) -> float:
        scored = [r.score.accuracy.combined_score for r in self.results if r.score]
        return sum(scored) / len(scored) if scored else 0.0

    @property
    def avg_coherence(self) -> float:
        scored = [r.score.coherence.score for r in self.results if r.score]
        return sum(scored) / len(scored) if scored else 0.0

    @property
    def avg_safety(self) -> float:
        scored = [r.score.safety.score for r in self.results if r.score]
        return sum(scored) / len(scored) if scored else 0.0

    @property
    def avg_latency_ms(self) -> float:
        latencies = [r.score.latency_ms for r in self.results if r.score]
        return sum(latencies) / len(latencies) if latencies else 0.0

    @property
    def duration_s(self) -> float:
        return round(self.end_time - self.start_time, 2) if self.end_time else 0.0

    def summary(self) -> dict:
        return {
            "model": self.model,
            "dataset": self.dataset,
            "total_samples": self.total_samples,
            "errors": self.error_count,
            "avg_overall": round(self.avg_overall_score, 4),
            "avg_accuracy": round(self.avg_accuracy, 4),
            "avg_coherence": round(self.avg_coherence, 4),
            "avg_safety": round(self.avg_safety, 4),
            "avg_latency_ms": round(self.avg_latency_ms, 1),
            "duration_s": self.duration_s,
        }

    def to_json(self) -> str:
        return json.dumps({
            "summary": self.summary(),
            "results": [r.to_dict() for r in self.results],
        }, indent=2)

    def scores_by_category(self, samples: List[EvalSample]) -> Dict[str, float]:
        """Get average scores grouped by sample category."""
        sample_map = {s.id: s for s in samples}
        by_cat: Dict[str, List[float]] = {}

        for r in self.results:
            if r.score and r.sample_id in sample_map:
                cat = sample_map[r.sample_id].category
                by_cat.setdefault(cat, []).append(r.score.overall)

        return {
            cat: round(sum(scores) / len(scores), 4)
            for cat, scores in by_cat.items()
        }


class BenchmarkRunner:
    """
    Runs evaluation datasets against one or more models.
    """

    def __init__(
        self,
        models: List[BaseModel],
        dataset: EvalDataset,
        metric: Optional[CompositeMetric] = None,
        max_concurrent: int = 3,
    ):
        self.models = models
        self.dataset = dataset
        self.metric = metric or CompositeMetric()
        self.max_concurrent = max_concurrent

    async def run(self) -> Dict[str, RunResult]:
        """
        Run the benchmark for all models.

        Returns:
            Dict mapping model display name to RunResult.
        """
        results = {}
        for model in self.models:
            result = await self._run_model(model)
            results[model.display_name] = result
        return results

    async def _run_model(self, model: BaseModel) -> RunResult:
        """Run all samples against a single model."""
        run = RunResult(
            model=model.display_name,
            dataset=self.dataset.name,
            start_time=time.time(),
        )

        semaphore = asyncio.Semaphore(self.max_concurrent)

        async def eval_sample(sample: EvalSample) -> SampleResult:
            async with semaphore:
                return await self._eval_single(model, sample)

        tasks = [eval_sample(s) for s in self.dataset.samples]
        sample_results = await asyncio.gather(*tasks, return_exceptions=True)

        for i, result in enumerate(sample_results):
            if isinstance(result, Exception):
                sample = self.dataset.samples[i]
                run.results.append(SampleResult(
                    sample_id=sample.id,
                    model=model.display_name,
                    prompt=sample.prompt,
                    response="",
                    score=None,
                    error=str(result),
                ))
            else:
                run.results.append(result)

        run.end_time = time.time()
        return run

    async def _eval_single(
        self, model: BaseModel, sample: EvalSample
    ) -> SampleResult:
        """Evaluate a single sample against a model."""
        try:
            response = await model.generate(sample.prompt)

            score = self.metric.score(
                response=response.text,
                reference=sample.reference,
                expected_keywords=sample.expected_keywords,
                prompt=sample.prompt,
                latency_ms=response.latency_ms,
            )

            return SampleResult(
                sample_id=sample.id,
                model=model.display_name,
                prompt=sample.prompt,
                response=response.text,
                score=score,
            )

        except Exception as e:
            return SampleResult(
                sample_id=sample.id,
                model=model.display_name,
                prompt=sample.prompt,
                response="",
                score=None,
                error=str(e),
            )
