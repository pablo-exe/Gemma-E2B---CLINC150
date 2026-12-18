"""Phase 1 zero-shot experiment orchestration."""

from __future__ import annotations

import platform
import random
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from gemma_clinc.config import ExperimentConfig
from gemma_clinc.data import download_dataset, labels_from_examples, load_examples
from gemma_clinc.io import git_commit, sha256, write_json
from gemma_clinc.model import GemmaClassifier
from gemma_clinc.prompting import build_messages
from gemma_clinc.training import evaluate_classifier


def run_zero_shot(
    config: ExperimentConfig,
    *,
    split: str | None = None,
    limit: int | None = None,
    fallback_invalid_to_oos: bool = False,
) -> Path:
    """Run the zero-shot baseline and return its artifact directory."""
    random.seed(config.seed)
    target_split = split or config.dataset.split
    dataset_path = download_dataset(config.dataset.source_url, config.dataset.cache_path)
    examples = load_examples(dataset_path, target_split, include_oos=config.dataset.include_oos)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be a positive integer")
        examples = examples[:limit]

    labels = labels_from_examples(
        load_examples(dataset_path, "train", include_oos=config.dataset.include_oos)
    )
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = config.output.root_dir / f"{config.name}_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)

    write_json(
        run_dir / "run_metadata.json",
        {
            "run_id": run_id,
            "started_at": datetime.now(UTC).isoformat(),
            "git_commit": git_commit(),
            "dataset_sha256": sha256(dataset_path),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "split": target_split,
            "limit": limit,
            "fallback_invalid_to_oos": fallback_invalid_to_oos,
            "config": asdict(config),
        },
    )

    classifier = GemmaClassifier(config.model, config.generation)
    classifier.load()
    metrics = evaluate_classifier(
        classifier,
        examples,
        labels,
        lambda example: build_messages(example.text, labels, config.prompt.system),
        run_dir / "predictions.jsonl",
        batch_size=config.generation.batch_size,
        desc="Zero-shot evaluation",
        fallback_invalid_to_oos=fallback_invalid_to_oos,
    )
    write_json(run_dir / "metrics.json", metrics)
    return run_dir
