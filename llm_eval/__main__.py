"""CLI entrypoint for llm-eval-benchmark."""

import asyncio
import argparse
import json
import sys

from llm_eval.datasets import load_dataset
from llm_eval.runner import BenchmarkRunner
from llm_eval.comparator import compare_runs
from llm_eval.report import generate_summary_report, generate_json_report


def parse_model_spec(spec: str):
    """Parse a model spec like 'cohere:command-r-plus' into a model instance."""
    provider, model_name = spec.split(":", 1)

    if provider == "cohere":
        from llm_eval.models import CohereModel
        return CohereModel(model=model_name)
    elif provider == "openai":
        from llm_eval.models import OpenAIModel
        return OpenAIModel(model=model_name)
    elif provider == "anthropic":
        from llm_eval.models import AnthropicModel
        return AnthropicModel(model=model_name)
    else:
        raise ValueError(f"Unknown provider: {provider}")


async def run_benchmark(args):
    dataset = load_dataset(args.dataset)
    models = [parse_model_spec(s) for s in args.models]

    runner = BenchmarkRunner(
        models=models,
        dataset=dataset,
        max_concurrent=args.concurrent,
    )
    results = await runner.run()

    comparison = None
    if len(results) == 2:
        runs = list(results.values())
        comparison = compare_runs(runs[0], runs[1])

    report = generate_summary_report(results, comparison)
    print(report)

    if args.output:
        json_report = generate_json_report(results, comparison)
        with open(args.output, "w") as f:
            f.write(json_report)
        print(f"\nJSON report written to {args.output}")


async def run_compare(args):
    with open(args.run_a) as f:
        data_a = json.load(f)
    with open(args.run_b) as f:
        data_b = json.load(f)
    print("Comparison from saved runs not yet implemented.")
    print(f"Run A: {args.run_a}")
    print(f"Run B: {args.run_b}")


def main():
    parser = argparse.ArgumentParser(description="LLM Evaluation Benchmark")
    subparsers = parser.add_subparsers(dest="command")

    # Run subcommand
    run_parser = subparsers.add_parser("run", help="Run a benchmark")
    run_parser.add_argument("--dataset", required=True, help="Path to JSONL dataset")
    run_parser.add_argument(
        "--models", nargs="+", required=True,
        help="Model specs (e.g. cohere:command-r-plus openai:gpt-4o)",
    )
    run_parser.add_argument("--concurrent", type=int, default=3)
    run_parser.add_argument("--output", type=str, default=None)

    # Compare subcommand
    cmp_parser = subparsers.add_parser("compare", help="Compare saved runs")
    cmp_parser.add_argument("--run-a", required=True)
    cmp_parser.add_argument("--run-b", required=True)

    args = parser.parse_args()

    if args.command == "run":
        asyncio.run(run_benchmark(args))
    elif args.command == "compare":
        asyncio.run(run_compare(args))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
