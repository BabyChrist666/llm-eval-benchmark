"""Benchmark dataset management."""

import json
from dataclasses import dataclass, field
from typing import List, Optional
from pathlib import Path


@dataclass
class EvalSample:
    """A single evaluation sample."""
    id: str
    prompt: str
    reference: str = ""
    category: str = "general"
    expected_keywords: List[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


@dataclass
class EvalDataset:
    """Collection of evaluation samples."""
    name: str
    samples: List[EvalSample]
    description: str = ""

    def filter_by_category(self, category: str) -> "EvalDataset":
        filtered = [s for s in self.samples if s.category == category]
        return EvalDataset(
            name=f"{self.name}_{category}",
            samples=filtered,
            description=f"{self.description} (filtered: {category})",
        )

    def sample(self, n: int, seed: int = 42) -> "EvalDataset":
        import random
        rng = random.Random(seed)
        sampled = rng.sample(self.samples, min(n, len(self.samples)))
        return EvalDataset(
            name=f"{self.name}_sample{n}",
            samples=sampled,
            description=f"{self.description} (sampled: {n})",
        )

    @property
    def categories(self) -> List[str]:
        return sorted(set(s.category for s in self.samples))

    def __len__(self) -> int:
        return len(self.samples)


def load_dataset(path: str) -> EvalDataset:
    """Load a dataset from a JSONL file."""
    filepath = Path(path)
    if not filepath.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    samples = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            samples.append(EvalSample(
                id=data["id"],
                prompt=data["prompt"],
                reference=data.get("reference", ""),
                category=data.get("category", "general"),
                expected_keywords=data.get("expected_keywords", []),
                metadata=data.get("metadata", {}),
            ))

    return EvalDataset(
        name=filepath.stem,
        samples=samples,
        description=f"Loaded from {filepath.name}",
    )


def save_dataset(dataset: EvalDataset, path: str) -> None:
    """Save a dataset to JSONL format."""
    with open(path, "w", encoding="utf-8") as f:
        for sample in dataset.samples:
            data = {
                "id": sample.id,
                "prompt": sample.prompt,
                "reference": sample.reference,
                "category": sample.category,
                "expected_keywords": sample.expected_keywords,
                "metadata": sample.metadata,
            }
            f.write(json.dumps(data) + "\n")
