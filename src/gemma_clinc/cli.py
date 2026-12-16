"""Command-line interface for reproducible experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

from gemma_clinc.config import load_config
from gemma_clinc.distillation import run as run_teacher_extraction
from gemma_clinc.distillation import verify_run
from gemma_clinc.experiment import run_zero_shot
from gemma_clinc.training import run_adapter_evaluation, run_kd, run_sft


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gemma-clinc")
    subparsers = parser.add_subparsers(dest="command", required=True)

    baseline = subparsers.add_parser("baseline", help="Run the Phase 1 zero-shot baseline")
    baseline.add_argument("--config", required=True, help="Path to experiment YAML")
    baseline.add_argument("--split", choices=("val", "test"), default=None)
    baseline.add_argument("--limit", type=int, default=None, help="Evaluate only the first N rows")
    baseline.add_argument(
        "--fallback-invalid-to-oos",
        action="store_true",
        help="Map unparsed/OOV generations to out_of_scope when computing metrics",
    )

    train = subparsers.add_parser("train-sft", help="Run Phase 2 supervised QLoRA")
    train.add_argument("--config", required=True, help="Path to experiment YAML")
    train.add_argument("--train-limit", type=int, default=None)
    train.add_argument("--eval-limit", type=int, default=None)
    train.add_argument("--max-steps", type=int, default=None)

    train_kd = subparsers.add_parser("train-kd", help="Run Phase 3 offline KD QLoRA")
    train_kd.add_argument("--config", required=True, help="Path to experiment YAML")
    train_kd.add_argument("--train-limit", type=int, default=None)
    train_kd.add_argument("--eval-limit", type=int, default=None)
    train_kd.add_argument("--max-steps", type=int, default=None)

    evaluate = subparsers.add_parser("evaluate-adapter", help="Evaluate a saved Phase 2 adapter")
    evaluate.add_argument("--config", required=True, help="Path to experiment YAML")
    evaluate.add_argument("--adapter", required=True, help="Saved PEFT adapter directory")
    evaluate.add_argument("--split", choices=("val", "test"), default="val")
    evaluate.add_argument("--limit", type=int, default=None)
    evaluate.add_argument(
        "--fallback-invalid-to-oos",
        action="store_true",
        help="Map unparsed/OOV generations to out_of_scope when computing metrics",
    )

    extract = subparsers.add_parser(
        "extract-teacher", help="Extract or verify offline sparse teacher logits"
    )
    extract.add_argument("--config", type=Path, default=Path("configs/teacher_logits_modal.yaml"))
    extract.add_argument("--limit", type=int, default=None)
    extract.add_argument(
        "--prepare-only", action="store_true", help="Download data/tokenizers, no weights"
    )
    extract.add_argument("--verify", type=Path, default=None, help="Verify an extracted directory")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "baseline":
        run_dir = run_zero_shot(
            load_config(args.config),
            split=args.split,
            limit=args.limit,
            fallback_invalid_to_oos=args.fallback_invalid_to_oos,
        )
        print(f"Artifacts written to {run_dir}")
    elif args.command == "train-sft":
        run_dir = run_sft(
            load_config(args.config),
            train_limit=args.train_limit,
            eval_limit=args.eval_limit,
            max_steps=args.max_steps,
        )
        print(f"Artifacts written to {run_dir}")
    elif args.command == "train-kd":
        run_dir = run_kd(
            load_config(args.config),
            train_limit=args.train_limit,
            eval_limit=args.eval_limit,
            max_steps=args.max_steps,
        )
        print(f"Artifacts written to {run_dir}")
    elif args.command == "evaluate-adapter":
        run_dir = run_adapter_evaluation(
            load_config(args.config),
            args.adapter,
            split=args.split,
            limit=args.limit,
            fallback_invalid_to_oos=args.fallback_invalid_to_oos,
        )
        print(f"Artifacts written to {run_dir}")
    elif args.command == "extract-teacher":
        if args.verify is not None:
            verify_run(args.verify)
        else:
            run_teacher_extraction(args.config, args.limit, args.prepare_only)


if __name__ == "__main__":
    main()
