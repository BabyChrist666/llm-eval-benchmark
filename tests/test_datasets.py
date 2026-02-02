"""Tests for dataset management."""

import os
import json
import tempfile
import pytest

from llm_eval.datasets import EvalSample, EvalDataset, load_dataset, save_dataset


class TestEvalDataset:
    def _make_dataset(self, n=5) -> EvalDataset:
        samples = [
            EvalSample(
                id=f"s_{i}",
                prompt=f"Question {i}",
                reference=f"Answer {i}",
                category="science" if i % 2 == 0 else "math",
                expected_keywords=[f"kw{i}"],
            )
            for i in range(n)
        ]
        return EvalDataset(name="test", samples=samples)

    def test_len(self):
        ds = self._make_dataset(10)
        assert len(ds) == 10

    def test_categories(self):
        ds = self._make_dataset(6)
        cats = ds.categories
        assert "science" in cats
        assert "math" in cats

    def test_filter_by_category(self):
        ds = self._make_dataset(10)
        science = ds.filter_by_category("science")
        for s in science.samples:
            assert s.category == "science"

    def test_filter_returns_subset(self):
        ds = self._make_dataset(10)
        filtered = ds.filter_by_category("math")
        assert len(filtered) < len(ds)

    def test_sample_respects_n(self):
        ds = self._make_dataset(20)
        sampled = ds.sample(5)
        assert len(sampled) == 5

    def test_sample_with_seed_deterministic(self):
        ds = self._make_dataset(20)
        a = ds.sample(5, seed=42)
        b = ds.sample(5, seed=42)
        assert [s.id for s in a.samples] == [s.id for s in b.samples]

    def test_sample_caps_at_dataset_size(self):
        ds = self._make_dataset(3)
        sampled = ds.sample(100)
        assert len(sampled) == 3


class TestLoadSaveDataset:
    def test_round_trip(self):
        ds = EvalDataset(
            name="test",
            samples=[
                EvalSample(
                    id="t1",
                    prompt="What is 2+2?",
                    reference="4",
                    category="math",
                    expected_keywords=["4", "four"],
                ),
                EvalSample(
                    id="t2",
                    prompt="Capital of Japan?",
                    reference="Tokyo",
                    category="geography",
                    expected_keywords=["Tokyo"],
                ),
            ],
        )

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonl", delete=False
        ) as f:
            save_dataset(ds, f.name)
            loaded = load_dataset(f.name)

        assert len(loaded) == 2
        assert loaded.samples[0].id == "t1"
        assert loaded.samples[1].expected_keywords == ["Tokyo"]
        os.unlink(f.name)

    def test_load_nonexistent_raises(self):
        with pytest.raises(FileNotFoundError):
            load_dataset("/nonexistent/path.jsonl")

    def test_load_sample_dataset(self):
        path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "benchmarks",
            "factual_qa.jsonl",
        )
        if os.path.exists(path):
            ds = load_dataset(path)
            assert len(ds) == 10
            assert ds.samples[0].id == "fq_001"
