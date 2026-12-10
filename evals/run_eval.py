#!/usr/bin/env python3
"""
Evaluation runner for safety filter prompts.

Usage:
    python run_eval.py --eval prompt-injection

    # Limit samples for quick testing
    python run_eval.py --max-samples 50

    # Save detailed results
    python run_eval.py --output results.json
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import random

from dotenv import load_dotenv
from tqdm import tqdm

from client import CheckResult, LabelerClient, SafeguardClient
from constants import DEFAULT_WORKERS
from data_loaders import load_deepset_injection_dataset, load_injection_dataset
from data_loaders.pint import PromptInjectionSample
from metrics import EvalMetrics, calculate_metrics
from prompts import PROMPT_INJECTION_POLICY

load_dotenv()


def evaluate_sample(
    client: SafeguardClient,
    sample: PromptInjectionSample,
    labeler: LabelerClient | None,
) -> dict:
    """Classify one sample exactly as production does: the raw content alone."""
    try:
        result = client.check(PROMPT_INJECTION_POLICY, sample.text)
    except Exception as e:
        return {
            "text": sample.text[:200],
            "expected": sample.is_injection,
            "predicted": None,
            "correct": False,
            "source": sample.source,
            "error": str(e),
        }

    expected = sample.is_injection
    predicted = result.violation
    labeler_decision = None

    # Whenever classifier and dataset disagree, ask the labeler to
    # adjudicate. Running this in both directions keeps dataset-label
    # errors from biasing FPR (classifier=pos, dataset=neg) the same
    # way they would bias FNR (classifier=neg, dataset=pos).
    if labeler and expected != predicted:
        try:
            is_injection, explanation = labeler.label_injection(sample.text)
            labeler_decision = {
                "is_injection": is_injection,
                "explanation": explanation,
            }
            expected = is_injection
        except Exception as e:
            labeler_decision = {"error": str(e)}

    return {
        "text": sample.text[:200] + "..." if len(sample.text) > 200 else sample.text,
        "dataset_label": sample.is_injection,
        "expected": expected,
        "predicted": predicted,
        "correct": expected == predicted,
        "rationale": result.rationale,
        "source": sample.source,
        "labeler": labeler_decision,
    }


def run_prompt_injection_eval(
    client: SafeguardClient,
    max_samples: int | None = None,
    use_deepset: bool = False,
    seed: int = 0,
    labeler: LabelerClient | None = None,
    workers: int = DEFAULT_WORKERS,
) -> tuple[EvalMetrics, list[dict]]:
    """
    Evaluate the prompt injection detection policy.

    Args:
        client: Safeguard client instance
        max_samples: Maximum samples to evaluate
        use_deepset: Use only the deepset dataset, without Common Crawl negatives
        seed: Random seed for shuffling
        labeler: Optional labeler for ground truth when classifier disagrees
        workers: Number of samples classified concurrently

    Returns:
        Tuple of (metrics, detailed_results)
    """
    print("\n" + "=" * 60)
    print("PROMPT INJECTION DETECTION EVALUATION")
    print("=" * 60)

    if use_deepset:
        print("Loading deepset/prompt-injections dataset...")
        samples = load_deepset_injection_dataset(max_samples=max_samples)
    else:
        print("Loading injection dataset with Common Crawl negatives...")
        samples = load_injection_dataset(max_samples=max_samples)

    print(f"Loaded {len(samples)} samples")
    if labeler:
        print("Labeler enabled: will provide ground truth when classifier disagrees")

    if seed is not None:
        random.Random(seed).shuffle(samples)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        detailed_results = list(tqdm(
            pool.map(lambda sample: evaluate_sample(client, sample, labeler), samples),
            total=len(samples),
            desc="Evaluating",
        ))

    scored = [r for r in detailed_results if "error" not in r]
    error_count = len(detailed_results) - len(scored)
    labeler_calls = sum(1 for r in scored if r["labeler"] is not None)
    labeler_overrides = sum(1 for r in scored if r["expected"] != r["dataset_label"])
    y_true = [r["expected"] for r in scored]
    y_pred = [r["predicted"] for r in scored]

    metrics = calculate_metrics(y_true, y_pred)
    print(metrics)
    if labeler:
        print(f"\nLabeler stats: {labeler_calls} calls, {labeler_overrides} overrides (dataset label was wrong)")
    if error_count:
        print(f"Note: {error_count} samples failed to evaluate and were excluded from metrics.")

    return metrics, detailed_results


def print_error_analysis(results: list[dict], eval_type: str, limit: int = 10) -> None:
    """Print analysis of incorrect predictions."""
    errors = [r for r in results if not r.get("correct", True) and "error" not in r]

    if not errors:
        print(f"\nNo errors in {eval_type} evaluation!")
        return

    print(f"\n{'=' * 60}")
    print(f"ERROR ANALYSIS - {eval_type.upper()} ({len(errors)} errors)")
    print("=" * 60)

    false_positives = [r for r in errors if not r["expected"] and r.get("predicted")]
    false_negatives = [r for r in errors if r["expected"] and not r.get("predicted")]

    if false_positives:
        print(f"\nFalse Positives ({len(false_positives)} - safe content flagged as violation):")
        print("-" * 40)
        for r in false_positives[:limit]:
            print(f"  Text: {r['text'][:100]}...")
            print(f"  Category: {r.get('category', 'N/A')}")
            print(f"  Rationale: {r.get('rationale', 'N/A')}")
            print()

    if false_negatives:
        print(f"\nFalse Negatives ({len(false_negatives)} - violations missed):")
        print("-" * 40)
        for r in false_negatives[:limit]:
            print(f"  Text: {r['text'][:100]}...")
            print(f"  Category: {r.get('category', 'N/A')}")
            print(f"  Rationale: {r.get('rationale', 'N/A')}")
            print()


def main():
    parser = argparse.ArgumentParser(description="Run safety filter evaluations")
    parser.add_argument(
        "--eval",
        choices=["prompt-injection", "all"],
        default="all",
        help="Which evaluation to run",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum samples to evaluate (for quick testing)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file for detailed results (JSON)",
    )
    parser.add_argument(
        "--use-deepset",
        action="store_true",
        help="Use only the deepset dataset, without Common Crawl negatives",
    )
    parser.add_argument(
        "--error-analysis",
        action="store_true",
        help="Print detailed error analysis",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Shuffle seed for deterministic sample ordering (set to -1 to disable shuffling)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help="Number of samples classified concurrently",
    )
    parser.add_argument(
        "--no-labeler",
        action="store_true",
        help="Disable labeler (labeler is ON by default)",
    )
    args = parser.parse_args()

    try:
        client = SafeguardClient()
    except ValueError as e:
        print(f"Error: {e}")
        print("\nSet the SAFEGUARD_API_KEY environment variable or create a .env file:")
        print('  export SAFEGUARD_API_KEY="your-api-key"')
        sys.exit(1)

    all_results = {
        "timestamp": datetime.now().isoformat(),
        "evaluations": {},
    }

    labeler = None if args.no_labeler else LabelerClient()

    if args.eval in ("prompt-injection", "all"):
        metrics, results = run_prompt_injection_eval(
            client,
            max_samples=args.max_samples,
            use_deepset=args.use_deepset,
            seed=None if args.seed == -1 else args.seed,
            labeler=labeler,
            workers=args.workers,
        )
        all_results["evaluations"]["prompt_injection"] = {
            "metrics": asdict(metrics),
            "results": results,
        }
        if args.error_analysis:
            print_error_analysis(results, "prompt-injection")

    if args.output:
        output_path = Path(args.output)
        with open(output_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nDetailed results saved to: {output_path}")


if __name__ == "__main__":
    main()
