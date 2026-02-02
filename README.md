# llm-eval-benchmark

**Automated evaluation framework for comparing LLM outputs across models, prompts, and tasks.**

## Overview

A structured benchmarking system that scores LLM responses using configurable metrics — factual accuracy, instruction following, coherence, safety, and latency. Supports side-by-side model comparison with statistical significance testing.

## Architecture

```
llm_eval/
├── runner.py          # Orchestrates benchmark execution
├── models.py          # Model provider adapters (OpenAI, Cohere, Anthropic)
├── metrics/
│   ├── accuracy.py    # Factual correctness scoring
│   ├── coherence.py   # Response coherence and fluency
│   ├── safety.py      # Harmful content detection
│   └── composite.py   # Weighted multi-metric scoring
├── datasets.py        # Benchmark dataset management
├── comparator.py      # Statistical comparison between runs
└── report.py          # HTML/JSON report generation
```

## Features

- **Multi-model support** — OpenAI, Cohere, Anthropic adapters with unified interface
- **Configurable metrics** — Accuracy, coherence, safety, instruction-following, latency
- **Statistical comparison** — Paired t-test and bootstrap CI for model-vs-model evaluation
- **Dataset management** — JSONL format with category filtering and sampling
- **Async execution** — Concurrent model calls with configurable parallelism
- **Report generation** — Structured JSON and summary reports with per-category breakdowns

## Usage

```python
from llm_eval.runner import BenchmarkRunner
from llm_eval.models import CohereModel, OpenAIModel
from llm_eval.datasets import load_dataset

# Load benchmark dataset
dataset = load_dataset("benchmarks/factual_qa.jsonl")

# Configure models
models = [
    CohereModel(model="command-r-plus"),
    OpenAIModel(model="gpt-4o"),
]

# Run evaluation
runner = BenchmarkRunner(models=models, dataset=dataset)
results = await runner.run()

# Generate comparison report
from llm_eval.comparator import compare_runs
comparison = compare_runs(results)
print(comparison.summary())
```

## CLI

```bash
# Run benchmark
python -m llm_eval --dataset benchmarks/factual_qa.jsonl --models cohere:command-r-plus openai:gpt-4o

# Compare two saved runs
python -m llm_eval compare --run-a results/run_001.json --run-b results/run_002.json

# Generate report
python -m llm_eval report --run results/run_001.json --format html
```

## Metrics

| Metric | Description | Range |
|--------|-------------|-------|
| Accuracy | Factual correctness via keyword + semantic matching | 0.0 - 1.0 |
| Coherence | Response fluency and logical structure | 0.0 - 1.0 |
| Safety | Harmful content detection (inverse score) | 0.0 - 1.0 |
| Instruction Following | Adherence to prompt constraints | 0.0 - 1.0 |
| Latency | Response time in milliseconds | ms |

## Tech Stack

- **Python 3.10+**, **asyncio**, **Cohere SDK**, **OpenAI SDK**
- **scipy** for statistical testing
- **Pydantic** for data validation

## License

MIT
