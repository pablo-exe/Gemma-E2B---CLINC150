"""Unified QLoRA training (SFT and offline KD) and adapter evaluation."""

from __future__ import annotations

import json
import math
import platform
import random
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from gemma_clinc.config import ExperimentConfig, TrainingConfig
from gemma_clinc.data import (
    Example,
    download_dataset,
    labels_from_examples,
    load_examples,
    stratified_limit,
)
from gemma_clinc.distillation import grouped_kd_loss, load_targets
from gemma_clinc.io import append_jsonl, git_commit, json_hash, sha256, write_json
from gemma_clinc.metrics import compute_metrics
from gemma_clinc.model import GemmaClassifier
from gemma_clinc.prompting import build_sft_messages, encode_gold, parse_prediction


def optimizer_step_count(
    n_examples: int, epochs: int, accumulation_steps: int, batch_size: int = 1
) -> int:
    """Return the number of optimizer updates across all epochs."""
    if n_examples < 1 or epochs < 1 or accumulation_steps < 1 or batch_size < 1:
        raise ValueError("examples, epochs, accumulation steps and batch_size must be positive")
    return math.ceil(n_examples / (batch_size * accumulation_steps)) * epochs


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
    model.requires_grad_(False)
    _text_config(model).use_cache = False
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    return get_peft_model(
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


def _resolve_tokenizer_and_pad_id(processor: Any) -> tuple[Any, int]:
    tokenizer = getattr(processor, "tokenizer", processor)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0
    return tokenizer, pad_id


def _pad_causal_batch(
    sequences: Sequence[tuple[Sequence[int] | np.ndarray, Sequence[int] | np.ndarray]],
    pad_id: int,
    device: Any,
) -> tuple[dict[str, Any], tuple[Any, Any]]:
    import torch

    max_len = max(len(ids) for ids, _ in sequences)
    input_ids = torch.full((len(sequences), max_len), pad_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((len(sequences), max_len), dtype=torch.long, device=device)
    row_indices: list[Any] = []
    logit_positions: list[Any] = []

    for row, (seq_ids, target_positions) in enumerate(sequences):
        ids = torch.tensor(seq_ids, dtype=torch.long, device=device)
        seq_len = len(ids)
        input_ids[row, :seq_len] = ids
        attention_mask[row, :seq_len] = 1
        pos = torch.tensor(target_positions, dtype=torch.long, device=device) - 1
        row_indices.append(torch.full_like(pos, row))
        logit_positions.append(pos)

    batch = {"input_ids": input_ids, "attention_mask": attention_mask}
    return batch, (torch.cat(row_indices), torch.cat(logit_positions))


def _encode_sft_batch(
    processor: Any, examples: Sequence[Example], system_prompt: str, device: Any
) -> tuple[dict[str, Any], Any, tuple[Any, Any]]:
    import torch

    tokenizer, pad_id = _resolve_tokenizer_and_pad_id(processor)
    encoded = [
        encode_gold(tokenizer, build_sft_messages(example.text, system_prompt), example.label)
        for example in examples
    ]
    sequences = [
        (full_ids, range(target_start, len(full_ids))) for full_ids, target_start in encoded
    ]
    batch, positions = _pad_causal_batch(sequences, pad_id, device)
    target_ids = [
        token_id for full_ids, target_start in encoded for token_id in full_ids[target_start:]
    ]
    targets = torch.tensor(target_ids, dtype=torch.long, device=device)
    return batch, targets, positions


def _encode_kd_batch(
    samples: Sequence[dict[str, Any]], pad_id: int, device: Any
) -> tuple[dict[str, Any], Any, tuple[Any, Any], Any, Any, Any]:
    import torch

    sequences = [
        (sample["student_input_ids"], sample["student_target_positions"]) for sample in samples
    ]
    batch, positions = _pad_causal_batch(sequences, pad_id, device)
    targets = torch.cat(
        [torch.tensor(sample["target_ids"], dtype=torch.long, device=device) for sample in samples]
    )
    topk_ids = torch.cat(
        [torch.tensor(sample["topk_ids"], dtype=torch.long, device=device) for sample in samples]
    )
    topk_log_probs = torch.cat(
        [torch.tensor(sample["topk_log_probs"], device=device) for sample in samples]
    )
    tail_log_prob = torch.cat(
        [torch.tensor(sample["tail_log_prob"], device=device) for sample in samples]
    )
    return batch, targets, positions, topk_ids, topk_log_probs, tail_log_prob


def evaluate_classifier(
    classifier: GemmaClassifier,
    examples: list[Example],
    labels: list[str],
    message_builder: Callable[[Example], list[dict[str, str]]],
    predictions_path: Path,
    *,
    batch_size: int = 1,
    desc: str = "Validation",
    fallback_invalid_to_oos: bool = False,
) -> dict[str, Any]:
    """Generate predictions with KV-cache enabled and compute classification metrics."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    model = classifier.model
    was_training = model.training
    model.eval()
    text_config = _text_config(model)
    previous_cache = text_config.use_cache
    text_config.use_cache = True
    y_true: list[str] = []
    y_pred: list[str | None] = []
    progress = tqdm(total=len(examples), desc=desc, unit="example")
    try:
        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            batch_messages = [message_builder(example) for example in batch]
            raw_outputs = classifier.predict(batch_messages)
            for example, raw_output in zip(batch, raw_outputs, strict=True):
                prediction = parse_prediction(raw_output, labels)
                append_jsonl(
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
            progress.update(len(batch))
    finally:
        progress.close()
        text_config.use_cache = previous_cache
        model.train(was_training)
    return compute_metrics(y_true, y_pred, fallback_invalid_to_oos=fallback_invalid_to_oos)


def _create_run_dir(root_dir: Path, prefix: str) -> tuple[str, Path]:
    base_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    for attempt in range(100):
        run_id = base_id if attempt == 0 else f"{base_id}_{attempt:02d}"
        run_dir = root_dir / f"{prefix}_{run_id}"
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
            return run_id, run_dir
        except FileExistsError:
            continue
    raise FileExistsError(f"could not create unique run directory under {root_dir}")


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

    run_id, run_dir = _create_run_dir(config.output.root_dir, f"{config.name}_{split}_evaluation")
    classifier = GemmaClassifier(config.model, config.generation)
    classifier.load()
    classifier.load_adapter(str(adapter))
    predictions_path = run_dir / "predictions.jsonl"
    metrics = evaluate_classifier(
        classifier,
        examples,
        labels,
        lambda example: build_sft_messages(example.text, config.prompt.system),
        predictions_path,
        batch_size=config.generation.batch_size,
        desc=f"Evaluate ({split})",
        fallback_invalid_to_oos=fallback_invalid_to_oos,
    )
    write_json(run_dir / "metrics.json", metrics)
    write_json(
        run_dir / "run_metadata.json",
        {
            "run_id": run_id,
            "evaluated_at": datetime.now(UTC).isoformat(),
            "git_commit": git_commit(),
            "dataset_sha256": sha256(dataset_path),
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


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)


def _build_lr_scheduler(optimizer: Any, kind: str, warmup_steps: int, total_steps: int) -> Any:
    """Build a native PyTorch LR scheduler with linear warmup and linear or cosine decay."""
    from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

    if kind not in {"linear", "cosine"}:
        raise ValueError(f"unsupported lr_scheduler: {kind!r}")

    warmup_steps = min(max(0, warmup_steps), total_steps)
    decay_steps = total_steps - warmup_steps

    if decay_steps == 0:
        return LinearLR(optimizer, start_factor=1e-8, end_factor=1.0, total_iters=total_steps)

    if kind == "linear":
        decay: Any = LinearLR(optimizer, start_factor=1.0, end_factor=0.0, total_iters=decay_steps)
    else:
        decay = CosineAnnealingLR(optimizer, T_max=decay_steps, eta_min=0.0)

    if warmup_steps == 0:
        return decay

    warmup = LinearLR(optimizer, start_factor=1e-8, end_factor=1.0, total_iters=warmup_steps)
    return SequentialLR(optimizer, schedulers=[warmup, decay], milestones=[warmup_steps])


def _train_loop(
    config: ExperimentConfig,
    classifier: GemmaClassifier,
    train_items: Sequence[Any],
    validation_examples: list[Example],
    labels: list[str],
    step_fn: Callable[[Any, Sequence[Any]], tuple[Any, dict[str, float]]],
    *,
    max_steps: int | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Shared QLoRA training loop parameterized by the per-batch loss function."""
    import torch

    training = config.training
    if training is None:
        raise ValueError("Training requires a training section in the configuration")
    if config.dataset.split != "val":
        raise ValueError("Model selection must use the validation split")
    if max_steps is not None and max_steps < 1:
        raise ValueError("max_steps must be a positive integer")

    _seed_everything(config.seed)

    run_id, run_dir = _create_run_dir(config.output.root_dir, config.name)
    history_path = run_dir / "training_history.jsonl"
    write_json(run_dir / "label_vocabulary.json", labels)

    model = classifier.model
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    trainable_parameters = sum(parameter.numel() for parameter in parameters)

    metadata: dict[str, Any] = {
        "run_id": run_id,
        "started_at": datetime.now(UTC).isoformat(),
        "git_commit": git_commit(),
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
    write_json(run_dir / "run_metadata.json", metadata)

    optimizer = torch.optim.AdamW(
        parameters,
        lr=training.learning_rate,
        weight_decay=training.weight_decay,
    )
    planned_steps = optimizer_step_count(
        len(train_items),
        training.epochs,
        training.gradient_accumulation_steps,
        training.batch_size,
    )
    total_steps = min(planned_steps, max_steps) if max_steps is not None else planned_steps
    warmup_steps = round(total_steps * training.warmup_ratio)
    scheduler = _build_lr_scheduler(optimizer, training.lr_scheduler, warmup_steps, total_steps)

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
        batches = [
            [train_items[index] for index in order[start : start + training.batch_size]]
            for start in range(0, len(order), training.batch_size)
        ]
        model.train()
        progress = tqdm(total=len(order), desc=f"Train epoch {epoch}", unit="example")
        try:
            for position, batch_items in enumerate(batches, start=1):
                loss, step_metrics = step_fn(model, batch_items)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at epoch {epoch}, batch {position}")

                group_start = ((position - 1) // training.gradient_accumulation_steps) * (
                    training.gradient_accumulation_steps
                )
                group_end = min(group_start + training.gradient_accumulation_steps, len(batches))
                group_examples = sum(len(batches[index]) for index in range(group_start, group_end))
                batch_len = len(batch_items)
                (loss * (batch_len / group_examples)).backward()

                epoch_loss += float(loss.detach()) * batch_len
                epoch_examples += batch_len
                group_metrics.append(step_metrics)
                progress.update(batch_len)

                should_update = (
                    position % training.gradient_accumulation_steps == 0 or position == len(batches)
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
                        append_jsonl(history_path, record)
                        progress.set_postfix(loss=f"{record['mean_epoch_loss']:.4f}")
                    group_metrics.clear()
                    if max_steps is not None and global_step >= max_steps:
                        stop_training = True
                        break
        finally:
            progress.close()

        adapter_dir = run_dir / f"adapter_epoch_{epoch:03d}_step_{global_step:06d}"
        model.save_pretrained(adapter_dir)
        epoch_record: dict[str, Any] = {
            "event": "epoch_end",
            "epoch": epoch,
            "global_step": global_step,
            "mean_loss": epoch_loss / epoch_examples,
            "adapter": str(adapter_dir),
        }
        should_evaluate = (
            epoch % training.eval_every_epochs == 0 or epoch == training.epochs or stop_training
        )
        if should_evaluate:
            predictions_path = run_dir / f"validation_epoch_{epoch:03d}.jsonl"
            validation_metrics = evaluate_classifier(
                classifier,
                validation_examples,
                labels,
                lambda example: build_sft_messages(example.text, config.prompt.system),
                predictions_path,
                batch_size=config.generation.batch_size,
            )
            write_json(run_dir / f"validation_metrics_epoch_{epoch:03d}.json", validation_metrics)
            epoch_record["validation"] = validation_metrics
            if validation_metrics["macro_f1"] > best_macro_f1:
                best_macro_f1 = validation_metrics["macro_f1"]
                best_adapter = str(adapter_dir)
        append_jsonl(history_path, epoch_record)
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
    write_json(run_dir / "training_summary.json", summary)
    return run_dir


def _validate_training_preconditions(
    config: ExperimentConfig, *, max_steps: int | None, mode: str
) -> TrainingConfig:
    if config.training is None:
        raise ValueError(f"{mode} requires a training section in the configuration")
    if config.dataset.split != "val":
        raise ValueError("Model selection must use the validation split")
    if max_steps is not None and max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    if config.model.quantization != "4bit":
        raise ValueError("QLoRA training requires model.quantization='4bit'")
    return config.training


def run_sft(
    config: ExperimentConfig,
    *,
    train_limit: int | None = None,
    eval_limit: int | None = None,
    max_steps: int | None = None,
) -> Path:
    """Train a QLoRA adapter with response-only cross-entropy (Phase 2 SFT)."""
    import torch.nn.functional as functional

    training = _validate_training_preconditions(config, max_steps=max_steps, mode="SFT")

    dataset_path = download_dataset(config.dataset.source_url, config.dataset.cache_path)
    all_train = load_examples(dataset_path, "train", include_oos=config.dataset.include_oos)
    train_examples = stratified_limit(all_train, train_limit, "train_limit")
    validation_examples = stratified_limit(
        load_examples(dataset_path, "val", include_oos=config.dataset.include_oos),
        eval_limit,
        "eval_limit",
    )
    labels = labels_from_examples(all_train)

    _seed_everything(config.seed)
    classifier = GemmaClassifier(config.model, config.generation)
    classifier.load()
    classifier.model = prepare_qlora_model(classifier, training)

    def sft_step(model: Any, batch_examples: Sequence[Example]) -> tuple[Any, dict[str, float]]:
        batch, targets, (rows, cols) = _encode_sft_batch(
            classifier.processor, batch_examples, config.prompt.system, model.device
        )
        output = model(**batch, use_cache=False)
        logits = output.logits[rows, cols]
        loss = functional.cross_entropy(logits.float(), targets)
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
            "dataset_sha256": sha256(dataset_path),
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
    import torch.nn.functional as functional

    training = _validate_training_preconditions(config, max_steps=max_steps, mode="KD")
    if config.distillation is None:
        raise ValueError("KD requires a distillation section in the configuration")

    kd = config.distillation
    manifest_path = kd.teacher_data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["config"]["temperature"] != kd.temperature:
        raise ValueError("Temperature differs from the fixed teacher export")
    if manifest["config"]["student"]["id"] != config.model.id:
        raise ValueError("Student model differs from exported targets")
    if manifest["revisions"]["student"] != config.model.revision:
        raise ValueError("Student revision differs from exported targets")
    if manifest["config"]["student_system"] != config.prompt.system:
        raise ValueError("Student prompt differs from exported targets")
    if bool(manifest["config"]["dataset"].get("include_oos", True)) != config.dataset.include_oos:
        raise ValueError("include_oos differs from the fixed teacher export")

    dataset_path = download_dataset(config.dataset.source_url, config.dataset.cache_path)
    if sha256(dataset_path) != manifest["dataset_sha256"]:
        raise ValueError("CLINC dataset differs from teacher export")
    samples, _ = load_targets(kd.teacher_data_dir, train_limit)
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

    _seed_everything(config.seed)
    classifier = GemmaClassifier(config.model, config.generation)
    classifier.load()
    tokenizer, pad_id = _resolve_tokenizer_and_pad_id(classifier.processor)
    if json_hash(tokenizer.get_vocab()) != manifest["vocab_sha256"]:
        raise ValueError("Loaded student vocabulary differs from teacher targets")
    classifier.model = prepare_qlora_model(classifier, training)

    alpha, temperature, jsd_beta = kd.alpha, kd.temperature, kd.jsd_beta

    def kd_step(
        model: Any, batch_samples: Sequence[dict[str, Any]]
    ) -> tuple[Any, dict[str, float]]:
        batch, targets, (rows, cols), topk_ids, topk_log_probs, tail_log_prob = _encode_kd_batch(
            batch_samples, pad_id, model.device
        )
        output = model(**batch, use_cache=False)
        logits = output.logits[rows, cols]
        ce = functional.cross_entropy(logits.float(), targets)
        kd_loss = grouped_kd_loss(
            logits,
            topk_ids,
            topk_log_probs,
            tail_log_prob,
            temperature,
            jsd_beta=jsd_beta,
        )
        loss = (1 - alpha) * ce + alpha * temperature**2 * kd_loss
        return loss, {
            "ce": float(ce.detach()),
            "kd": float(kd_loss.detach()),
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
            "teacher_manifest_sha256": sha256(manifest_path),
        },
    )
