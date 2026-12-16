"""Unified QLoRA training (SFT and offline KD) and adapter evaluation."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import random
import subprocess
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from gemma_clinc.config import ExperimentConfig, TrainingConfig
from gemma_clinc.data import Example, download_dataset, labels_from_examples, load_examples
from gemma_clinc.distillation import digest, grouped_kd_loss, json_hash, load_targets
from gemma_clinc.metrics import compute_metrics
from gemma_clinc.model import GemmaClassifier
from gemma_clinc.prompting import build_sft_messages, encode_gold, parse_prediction


def optimizer_step_count(n_examples: int, epochs: int, accumulation_steps: int) -> int:
    """Return the number of optimizer updates for micro-batch size one."""
    if n_examples < 1 or epochs < 1 or accumulation_steps < 1:
        raise ValueError("examples, epochs and accumulation steps must be positive")
    return math.ceil(n_examples / accumulation_steps) * epochs


def select_lora_target_names(
    named_modules: Iterable[tuple[str, Any]],
    linear_type: type,
    requested_suffixes: tuple[str, ...],
) -> list[str]:
    """Select quantized language-layer projections without touching multimodal towers."""
    names = [
        name
        for name, module in named_modules
        if isinstance(module, linear_type)
        and ".language_model.layers." in name
        and name.rsplit(".", 1)[-1] in requested_suffixes
    ]
    if not names:
        raise ValueError(f"no quantized LoRA targets matched {requested_suffixes!r}")
    return names


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _sha256(path: Path) -> str:
    digest_hash = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest_hash.update(chunk)
    return digest_hash.hexdigest()


def stratified_limit(
    examples: list[Example], limit: int | None, name: str = "limit"
) -> list[Example]:
    """Return a deterministic round-robin subset across all labels."""
    if limit is None:
        return examples
    if limit < 1:
        raise ValueError(f"{name} must be a positive integer")
    if limit >= len(examples):
        return examples

    buckets: dict[str, list[Example]] = {}
    for example in examples:
        buckets.setdefault(example.label, []).append(example)
    offsets = dict.fromkeys(buckets, 0)
    selected: list[Example] = []
    while len(selected) < limit:
        added = False
        for label, bucket in buckets.items():
            offset = offsets[label]
            if offset < len(bucket):
                selected.append(bucket[offset])
                offsets[label] += 1
                added = True
                if len(selected) == limit:
                    break
        if not added:
            break
    return selected


def _text_config(model: Any) -> Any:
    config = model.config
    if hasattr(config, "get_text_config"):
        return config.get_text_config()
    return config


def prepare_qlora_model(classifier: GemmaClassifier, config: TrainingConfig) -> Any:
    """Freeze base weights and inject 4-bit LoRA adapters into language layers."""
    from bitsandbytes.nn import Linear4bit
    from peft import LoraConfig, get_peft_model

    model = classifier.model
    targets = select_lora_target_names(model.named_modules(), Linear4bit, config.target_modules)
    for parameter in model.parameters():
        parameter.requires_grad = False
    _text_config(model).use_cache = False
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=targets,
            bias="none",
            task_type="CAUSAL_LM",
            revision=classifier.model_config.revision,
        ),
    )
    if not any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("LoRA injection produced no trainable parameters")
    return model


def _encode_training_example(
    processor: Any, example: Example, system_prompt: str, device: Any
) -> tuple[dict[str, Any], Any, Any]:
    import torch

    tokenizer = getattr(processor, "tokenizer", processor)
    messages = build_sft_messages(example.text, system_prompt)
    full_ids, target_start = encode_gold(tokenizer, messages, example.label)
    input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
    batch = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
    }
    targets = input_ids[:, target_start:]
    logit_indices = torch.arange(target_start - 1, len(full_ids) - 1, device=device)
    return batch, targets, logit_indices


def evaluate_classifier(
    classifier: GemmaClassifier,
    examples: list[Example],
    labels: list[str],
    system_prompt: str,
    predictions_path: Path,
    *,
    fallback_invalid_to_oos: bool = False,
) -> dict[str, Any]:
    """Generate predictions with KV-cache enabled and compute classification metrics."""
    model = classifier.model
    was_training = model.training
    model.eval()
    text_config = _text_config(model)
    previous_cache = text_config.use_cache
    text_config.use_cache = True
    y_true: list[str] = []
    y_pred: list[str | None] = []
    try:
        for example in tqdm(examples, desc="Validation", unit="example"):
            messages = build_sft_messages(example.text, system_prompt)
            raw_output = classifier.predict(messages)
            prediction = parse_prediction(raw_output, labels)
            _append_jsonl(
                predictions_path,
                {
                    "id": example.id,
                    "text": example.text,
                    "expected": example.label,
                    "predicted": prediction,
                    "raw_output": raw_output,
                    "correct": prediction == example.label,
                },
            )
            y_true.append(example.label)
            y_pred.append(prediction)
    finally:
        text_config.use_cache = previous_cache
        model.train(was_training)
    return compute_metrics(y_true, y_pred, fallback_invalid_to_oos=fallback_invalid_to_oos)


def run_adapter_evaluation(
    config: ExperimentConfig,
    adapter_path: str | Path,
    *,
    split: str = "val",
    limit: int | None = None,
    fallback_invalid_to_oos: bool = False,
) -> Path:
    """Evaluate a saved LoRA adapter (SFT or KD) on validation or test."""
    if split not in {"val", "test"}:
        raise ValueError("adapter evaluation split must be 'val' or 'test'")

    dataset_path = download_dataset(config.dataset.source_url, config.dataset.cache_path)
    train_examples = load_examples(dataset_path, "train", include_oos=config.dataset.include_oos)
    examples = stratified_limit(
        load_examples(dataset_path, split, include_oos=config.dataset.include_oos),
        limit,
        "limit",
    )
    labels = labels_from_examples(train_examples)
    adapter = Path(adapter_path)
    if not adapter.exists():
        raise FileNotFoundError(f"adapter not found: {adapter}")

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = config.output.root_dir / f"{config.name}_{split}_evaluation_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    classifier = GemmaClassifier(config.model, config.generation)
    classifier.load()
    classifier.load_adapter(str(adapter))
    predictions_path = run_dir / "predictions.jsonl"
    metrics = evaluate_classifier(
        classifier,
        examples,
        labels,
        config.prompt.system,
        predictions_path,
        fallback_invalid_to_oos=fallback_invalid_to_oos,
    )
    _write_json(run_dir / "metrics.json", metrics)
    _write_json(
        run_dir / "run_metadata.json",
        {
            "run_id": run_id,
            "evaluated_at": datetime.now(UTC).isoformat(),
            "git_commit": _git_commit(),
            "dataset_sha256": _sha256(dataset_path),
            "adapter": str(adapter.resolve()),
            "split": split,
            "limit": limit,
            "fallback_invalid_to_oos": fallback_invalid_to_oos,
            "n_examples": len(examples),
            "config": asdict(config),
        },
    )
    return run_dir


def _cuda_peak_mib() -> dict[str, float]:
    import torch

    if not torch.cuda.is_available():
        return {}
    return {
        "cuda_peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "cuda_peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
    }


def _linear_schedule_with_warmup(optimizer: Any, warmup_steps: int, total_steps: int) -> Any:
    """Linear warmup followed by linear decay to zero (native PyTorch LambdaLR)."""
    import torch

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        return max(0.0, float(total_steps - step) / float(max(1, total_steps - warmup_steps)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _train_loop(
    config: ExperimentConfig,
    classifier: GemmaClassifier,
    train_items: Sequence[Any],
    validation_examples: list[Example],
    labels: list[str],
    step_fn: Callable[[Any, Any], tuple[Any, dict[str, float]]],
    *,
    max_steps: int | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Shared QLoRA training loop parameterized by the per-example loss function."""
    import torch

    training = config.training
    if training is None:
        raise ValueError("Training requires a training section in the configuration")
    if config.dataset.split != "val":
        raise ValueError("Model selection must use the validation split")
    if max_steps is not None and max_steps < 1:
        raise ValueError("max_steps must be a positive integer")

    random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = config.output.root_dir / f"{config.name}_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    history_path = run_dir / "training_history.jsonl"
    _write_json(run_dir / "label_vocabulary.json", labels)

    model = classifier.model
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    trainable_parameters = sum(parameter.numel() for parameter in parameters)

    metadata: dict[str, Any] = {
        "run_id": run_id,
        "started_at": datetime.now(UTC).isoformat(),
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "train_examples": len(train_items),
        "validation_examples": len(validation_examples),
        "max_steps": max_steps,
        "trainable_parameters": trainable_parameters,
        "config": asdict(config),
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    _write_json(run_dir / "run_metadata.json", metadata)

    optimizer = torch.optim.AdamW(
        parameters,
        lr=training.learning_rate,
        weight_decay=training.weight_decay,
    )
    planned_steps = optimizer_step_count(
        len(train_items), training.epochs, training.gradient_accumulation_steps
    )
    total_steps = min(planned_steps, max_steps) if max_steps is not None else planned_steps
    warmup_steps = round(total_steps * training.warmup_ratio)
    scheduler = _linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    optimizer.zero_grad(set_to_none=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    global_step = 0
    best_macro_f1 = -1.0
    best_adapter: str | None = None
    stop_training = False
    started = time.perf_counter()

    for epoch in range(1, training.epochs + 1):
        order = list(range(len(train_items)))
        random.Random(config.seed + epoch).shuffle(order)
        epoch_loss = 0.0
        epoch_examples = 0
        group_metrics: list[dict[str, float]] = []
        model.train()
        progress = tqdm(order, desc=f"Train epoch {epoch}", unit="example")
        for position, index in enumerate(progress, start=1):
            loss, step_metrics = step_fn(model, train_items[index])
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}, position {position}")

            group_start = ((position - 1) // training.gradient_accumulation_steps) * (
                training.gradient_accumulation_steps
            )
            group_size = min(training.gradient_accumulation_steps, len(order) - group_start)
            (loss / group_size).backward()

            epoch_loss += float(loss.detach())
            epoch_examples += 1
            group_metrics.append(step_metrics)

            should_update = position % training.gradient_accumulation_steps == 0 or position == len(
                order
            )
            if should_update:
                learning_rate_used = optimizer.param_groups[0]["lr"]
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    parameters,
                    training.max_grad_norm,
                    error_if_nonfinite=True,
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % training.log_every == 0 or global_step == 1:
                    mean_group = {
                        key: float(np.mean([item[key] for item in group_metrics]))
                        for key in group_metrics[0]
                    }
                    record = {
                        "event": "optimizer_step",
                        "epoch": epoch,
                        "global_step": global_step,
                        "mean_epoch_loss": epoch_loss / epoch_examples,
                        **mean_group,
                        "grad_norm": float(grad_norm),
                        "learning_rate_used": learning_rate_used,
                        "next_learning_rate": scheduler.get_last_lr()[0],
                        "elapsed_seconds": time.perf_counter() - started,
                        **_cuda_peak_mib(),
                    }
                    _append_jsonl(history_path, record)
                    progress.set_postfix(loss=f"{record['mean_epoch_loss']:.4f}")
                group_metrics.clear()
                if max_steps is not None and global_step >= max_steps:
                    stop_training = True
                    break

        adapter_dir = run_dir / f"adapter_epoch_{epoch:03d}_step_{global_step:06d}"
        model.save_pretrained(adapter_dir)
        epoch_record: dict[str, Any] = {
            "event": "epoch_end",
            "epoch": epoch,
            "global_step": global_step,
            "mean_loss": epoch_loss / max(epoch_examples, 1),
            "adapter": str(adapter_dir),
        }
        should_evaluate = epoch % training.eval_every_epochs == 0 or stop_training
        if should_evaluate:
            predictions_path = run_dir / f"validation_epoch_{epoch:03d}.jsonl"
            validation_metrics = evaluate_classifier(
                classifier,
                validation_examples,
                labels,
                config.prompt.system,
                predictions_path,
            )
            _write_json(run_dir / f"validation_metrics_epoch_{epoch:03d}.json", validation_metrics)
            epoch_record["validation"] = validation_metrics
            if validation_metrics["macro_f1"] > best_macro_f1:
                best_macro_f1 = validation_metrics["macro_f1"]
                best_adapter = str(adapter_dir)
        _append_jsonl(history_path, epoch_record)
        if stop_training:
            break

    summary = {
        "completed_at": datetime.now(UTC).isoformat(),
        "optimizer_steps": global_step,
        "trainable_parameters": trainable_parameters,
        "best_macro_f1": best_macro_f1,
        "best_adapter": best_adapter,
        **_cuda_peak_mib(),
        "elapsed_seconds": time.perf_counter() - started,
    }
    _write_json(run_dir / "training_summary.json", summary)
    return run_dir


def run_sft(
    config: ExperimentConfig,
    *,
    train_limit: int | None = None,
    eval_limit: int | None = None,
    max_steps: int | None = None,
) -> Path:
    """Train a QLoRA adapter with response-only cross-entropy (Phase 2 SFT)."""
    import torch.nn.functional as functional

    if config.training is None:
        raise ValueError("SFT requires a training section in the configuration")

    dataset_path = download_dataset(config.dataset.source_url, config.dataset.cache_path)
    all_train = load_examples(dataset_path, "train", include_oos=config.dataset.include_oos)
    train_examples = stratified_limit(all_train, train_limit, "train_limit")
    validation_examples = stratified_limit(
        load_examples(dataset_path, "val", include_oos=config.dataset.include_oos),
        eval_limit,
        "eval_limit",
    )
    labels = labels_from_examples(all_train)

    classifier = GemmaClassifier(config.model, config.generation)
    classifier.load()
    classifier.model = prepare_qlora_model(classifier, config.training)

    def sft_step(model: Any, example: Example) -> tuple[Any, dict[str, float]]:
        batch, targets, logit_indices = _encode_training_example(
            classifier.processor, example, config.prompt.system, model.device
        )
        output = model(**batch, logits_to_keep=logit_indices, use_cache=False)
        loss = functional.cross_entropy(
            output.logits.float().reshape(-1, output.logits.shape[-1]),
            targets.reshape(-1),
        )
        return loss, {"loss": float(loss.detach())}

    return _train_loop(
        config,
        classifier,
        train_examples,
        validation_examples,
        labels,
        sft_step,
        max_steps=max_steps,
        extra_metadata={
            "mode": "sft",
            "train_limit": train_limit,
            "eval_limit": eval_limit,
            "dataset_sha256": _sha256(dataset_path),
        },
    )


def run_kd(
    config: ExperimentConfig,
    *,
    train_limit: int | None = None,
    eval_limit: int | None = None,
    max_steps: int | None = None,
) -> Path:
    """Train a QLoRA adapter with sparse teacher KD + gold CE (Phase 3 KD)."""
    import torch
    import torch.nn.functional as functional

    if config.training is None:
        raise ValueError("KD requires a training section in the configuration")
    if config.distillation is None:
        raise ValueError("KD requires a distillation section in the configuration")

    kd = config.distillation
    samples, manifest = load_targets(kd.teacher_data_dir, train_limit)
    if manifest["config"]["temperature"] != kd.temperature:
        raise ValueError("Temperature differs from the fixed teacher export")
    if manifest["config"]["student"]["id"] != config.model.id:
        raise ValueError("Student model differs from exported targets")
    if manifest["revisions"]["student"] != config.model.revision:
        raise ValueError("Student revision differs from exported targets")
    if manifest["config"]["student_system"] != config.prompt.system:
        raise ValueError("Student prompt differs from exported targets")

    dataset_path = download_dataset(config.dataset.source_url, config.dataset.cache_path)
    if digest(dataset_path) != manifest["dataset_sha256"]:
        raise ValueError("CLINC dataset differs from teacher export")
    all_train = load_examples(dataset_path, "train", include_oos=config.dataset.include_oos)
    by_id = {example.id: example for example in all_train}
    if any(by_id.get(sample["example"].id) != sample["example"] for sample in samples):
        raise ValueError("Teacher sample text/gold label differs from official train")
    validation_examples = stratified_limit(
        load_examples(dataset_path, "val", include_oos=config.dataset.include_oos),
        eval_limit,
        "eval_limit",
    )
    labels = labels_from_examples(all_train)

    classifier = GemmaClassifier(config.model, config.generation)
    classifier.load()
    if json_hash(classifier.processor.tokenizer.get_vocab()) != manifest["vocab_sha256"]:
        raise ValueError("Loaded student vocabulary differs from teacher targets")
    classifier.model = prepare_qlora_model(classifier, config.training)

    alpha, temperature = kd.alpha, kd.temperature

    def kd_step(model: Any, sample: dict[str, Any]) -> tuple[Any, dict[str, float]]:
        device = model.device
        ids = torch.tensor(sample["student_input_ids"].astype(np.int64), device=device)[None]
        positions = torch.tensor(
            sample["student_target_positions"].astype(np.int64) - 1, device=device
        )
        targets = torch.tensor(sample["target_ids"].astype(np.int64), device=device)
        top_ids = torch.tensor(sample["topk_ids"].astype(np.int64), device=device)
        top_logp = torch.tensor(sample["topk_log_probs"], device=device)
        tail_logp = torch.tensor(sample["tail_log_prob"], device=device)

        output = model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            logits_to_keep=positions,
            use_cache=False,
        )
        logits = output.logits[0]
        ce = functional.cross_entropy(logits.float(), targets)
        kl = grouped_kd_loss(logits, top_ids, top_logp, tail_logp, temperature)
        loss = (1 - alpha) * ce + alpha * temperature**2 * kl
        return loss, {
            "ce": float(ce.detach()),
            "kd": float(kl.detach()),
            "loss": float(loss.detach()),
        }

    return _train_loop(
        config,
        classifier,
        samples,
        validation_examples,
        labels,
        kd_step,
        max_steps=max_steps,
        extra_metadata={
            "mode": "kd",
            "train_limit": train_limit,
            "eval_limit": eval_limit,
            "dataset_sha256": manifest["dataset_sha256"],
            "teacher_manifest_sha256": digest(kd.teacher_data_dir / "manifest.json"),
        },
    )
