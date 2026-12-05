"""Command-line interface for The Reconciler."""

from __future__ import annotations

import os

# Enforce single-core execution before importing numerical/C extensions
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .benchmark import run_synthetic_benchmark
from .evaluator import evaluate_predictions, load_predictions_csv
from .matcher import reconcile_files
from .models import ReconcileConfig
from .schema import InputDataError


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reconciler",
        description="Offline single-core company entity reconciliation system.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # reconcile subcommand
    p_rec = sub.add_parser("reconcile", help="Reconcile register_a.csv and register_b.csv")
    p_rec.add_argument("--register-a", default="register_a.csv", help="Path to register_a.csv")
    p_rec.add_argument("--register-b", default="register_b.csv", help="Path to register_b.csv")
    p_rec.add_argument("--output", "-o", default="matches.csv", help="Output matches CSV path")
    p_rec.add_argument("--threshold", type=float, default=0.78, help="Classification threshold [0, 1]")
    p_rec.add_argument(
        "--matching-mode",
        choices=("one_to_one", "many_to_many"),
        default="one_to_one",
        help="Cardinality resolution strategy",
    )
    p_rec.add_argument("--max-block-size", type=int, default=150, help="Max inverted-index block size")
    p_rec.add_argument("--no-rapidfuzz", action="store_true", help="Force pure-Python similarity backend")
    p_rec.add_argument("--stats-json", default="", help="Optional path to write JSON runtime metrics")

    # evaluate subcommand
    p_eval = sub.add_parser("evaluate", help="Evaluate matches.csv against sample_key.csv")
    p_eval.add_argument("--matches", default="matches.csv", help="Path to predicted matches.csv")
    p_eval.add_argument("--sample-key", default="sample_key.csv", help="Path to sample_key.csv")
    p_eval.add_argument("--report-json", default="", help="Optional JSON evaluation output path")

    # benchmark subcommand
    p_bench = sub.add_parser("benchmark", help="Run offline synthetic 50k x 50k benchmark")
    p_bench.add_argument("--records-a", type=int, default=50000)
    p_bench.add_argument("--records-b", type=int, default=50000)
    p_bench.add_argument("--matches", type=int, default=12000)
    p_bench.add_argument("--threshold", type=float, default=0.78)
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.add_argument("--report-json", default="", help="Optional JSON benchmark output path")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "reconcile":
            config = ReconcileConfig(
                threshold=args.threshold,
                matching_mode=args.matching_mode,
                max_block_size=args.max_block_size,
                use_rapidfuzz=not args.no_rapidfuzz,
            )
            matches, stats = reconcile_files(
                args.register_a,
                args.register_b,
                args.output,
                config=config,
            )
            payload = asdict(stats)
            if args.stats_json:
                out_json = Path(args.stats_json)
                out_json.parent.mkdir(parents=True, exist_ok=True)
                out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(json.dumps(payload, indent=2))
            return 0

        if args.command == "evaluate":
            preds = load_predictions_csv(args.matches)
            res = evaluate_predictions(preds, args.sample_key)
            payload = asdict(res)
            if args.report_json:
                out_json = Path(args.report_json)
                out_json.parent.mkdir(parents=True, exist_ok=True)
                out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(json.dumps(payload, indent=2))
            return 0

        if args.command == "benchmark":
            report = run_synthetic_benchmark(
                num_records_a=args.records_a,
                num_records_b=args.records_b,
                num_true_matches=args.matches,
                seed=args.seed,
                threshold=args.threshold,
            )
            if args.report_json:
                out_json = Path(args.report_json)
                out_json.parent.mkdir(parents=True, exist_ok=True)
                out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(report, indent=2))
            return 0
    except InputDataError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
