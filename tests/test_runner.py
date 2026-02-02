"""Tests for the benchmark runner."""

import pytest
from unittest.mock import AsyncMock

from llm_eval.datasets import EvalSample, EvalDataset
from llm_eval.models import ModelResponse
from llm_eval.runner import BenchmarkRunner, RunResult


class MockModel:
    """Mock model for testing without API calls."""

    def __init__(self, name="mock", response_text="Paris is the capital."):
        self._name = name
        self._response_text = response_text

    @property
    def provider(self):
        return "mock"

    @property
    def model_name(self):
        return self._name

    @property
    def display_name(self):
        return f"mock:{self._name}"

    async def generate(self, prompt, **kwargs):
        return ModelResponse(
            text=self._response_text,
            model=self._name,
            provider="mock",
            latency_ms=50.0,
        )


class ErrorModel(MockModel):
    """Model that always raises."""

    async def generate(self, prompt, **kwargs):
        raise RuntimeError("API unavailable")


class TestRunResult:
    def test_empty_run(self):
        run = RunResult(model="test", dataset="test")
        assert run.total_samples == 0
        assert run.avg_overall_score == 0.0

    def test_summary_format(self):
        run = RunResult(model="test", dataset="test")
        s = run.summary()
        assert "model" in s
        assert "avg_overall" in s
        assert "avg_latency_ms" in s


class TestBenchmarkRunner:
    def _make_dataset(self):
        return EvalDataset(
            name="test",
            samples=[
                EvalSample(
                    id="t1",
                    prompt="What is the capital of France?",
                    reference="Paris is the capital of France.",
                    expected_keywords=["Paris"],
                    category="geography",
                ),
                EvalSample(
                    id="t2",
                    prompt="What is photosynthesis?",
                    reference="Plants convert sunlight to energy.",
                    expected_keywords=["plants", "sunlight"],
                    category="science",
                ),
            ],
        )

    @pytest.mark.asyncio
    async def test_single_model_run(self):
        dataset = self._make_dataset()
        model = MockModel(response_text="Paris is a beautiful city and the capital.")
        runner = BenchmarkRunner(models=[model], dataset=dataset)

        results = await runner.run()
        assert "mock:mock" in results
        run = results["mock:mock"]
        assert run.total_samples == 2
        assert run.error_count == 0

    @pytest.mark.asyncio
    async def test_multi_model_run(self):
        dataset = self._make_dataset()
        models = [
            MockModel(name="fast", response_text="Paris is the capital."),
            MockModel(name="slow", response_text="The capital is Paris, France."),
        ]
        runner = BenchmarkRunner(models=models, dataset=dataset)

        results = await runner.run()
        assert len(results) == 2

    @pytest.mark.asyncio
    async def test_error_handling(self):
        dataset = self._make_dataset()
        model = ErrorModel(name="broken")
        runner = BenchmarkRunner(models=[model], dataset=dataset)

        results = await runner.run()
        run = results["mock:broken"]
        assert run.error_count == 2

    @pytest.mark.asyncio
    async def test_scores_by_category(self):
        dataset = self._make_dataset()
        model = MockModel(response_text="Paris plants sunlight energy")
        runner = BenchmarkRunner(models=[model], dataset=dataset)

        results = await runner.run()
        run = results["mock:mock"]
        by_cat = run.scores_by_category(dataset.samples)
        assert "geography" in by_cat
        assert "science" in by_cat

    @pytest.mark.asyncio
    async def test_to_json(self):
        dataset = self._make_dataset()
        model = MockModel(response_text="Paris")
        runner = BenchmarkRunner(models=[model], dataset=dataset)

        results = await runner.run()
        run = results["mock:mock"]
        json_str = run.to_json()
        import json
        data = json.loads(json_str)
        assert "summary" in data
        assert "results" in data
