"""Typed experiment configuration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DatasetConfig:
    source_url: str
    cache_path: Path
    split: str = "test"
    include_oos: bool = True


@dataclass(frozen=True)
class ModelConfig:
    id: str
    revision: str | None = None
    quantization: str = "4bit"
    dtype: str = "float16"
    device_map: str | dict[str, str | int] = "auto"
    offload_per_layer_embeddings: bool = False
    text_only: bool = False


@dataclass(frozen=True)
class PromptConfig:
    system: str


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int = 16
    do_sample: bool = False
    batch_size: int = 1

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError("generation.batch_size must be at least 1")


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 3
    learning_rate: float = 2e-4
    lr_scheduler: str = "linear"
    weight_decay: float = 0.01
    batch_size: int = 1
    gradient_accumulation_steps: int = 16
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.03
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    gradient_checkpointing: bool = False
    log_every: int = 25
    eval_every_epochs: int = 1

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError("training.epochs must be at least 1")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("training.learning_rate must be finite and positive")
        if self.lr_scheduler not in {"linear", "cosine"}:
            raise ValueError("training.lr_scheduler must be 'linear' or 'cosine'")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("training.weight_decay must be finite and non-negative")
        if self.batch_size < 1:
            raise ValueError("training.batch_size must be at least 1")
        if self.gradient_accumulation_steps < 1:
            raise ValueError("training.gradient_accumulation_steps must be at least 1")
        if not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0:
            raise ValueError("training.max_grad_norm must be finite and positive")
        if not math.isfinite(self.warmup_ratio) or not 0 <= self.warmup_ratio <= 1:
            raise ValueError("training.warmup_ratio must be finite and in [0, 1]")
        if self.lora_rank < 1 or self.lora_alpha < 1:
            raise ValueError("LoRA rank and alpha must be positive")
        if not math.isfinite(self.lora_dropout) or not 0 <= self.lora_dropout < 1:
            raise ValueError("training.lora_dropout must be finite and in [0, 1)")
        if not self.target_modules:
            raise ValueError("training.target_modules cannot be empty")
        if self.log_every < 1:
            raise ValueError("training.log_every must be at least 1")
        if self.eval_every_epochs < 1:
            raise ValueError("training.eval_every_epochs must be at least 1")


@dataclass(frozen=True)
class DistillationConfig:
    teacher_data_dir: Path
    alpha: float = 0.5
    temperature: float = 2.0
    jsd_beta: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.alpha) or not 0 <= self.alpha <= 1:
            raise ValueError("distillation.alpha must be finite and in [0, 1]")
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("distillation.temperature must be finite and positive")
        if not math.isfinite(self.jsd_beta) or not 0 <= self.jsd_beta <= 1:
            raise ValueError("distillation.jsd_beta must be finite and in [0, 1]")


@dataclass(frozen=True)
class OutputConfig:
    root_dir: Path


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    seed: int
    dataset: DatasetConfig
    model: ModelConfig
    prompt: PromptConfig
    generation: GenerationConfig
    output: OutputConfig
    training: TrainingConfig | None = None
    distillation: DistillationConfig | None = None


def load_config(path: str | Path) -> ExperimentConfig:
    """Load an experiment configuration from YAML."""
    config_path = Path(path)
    with config_path.open(encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle)

    experiment = raw["experiment"]
    training_raw = raw.get("training")
    training = None
    if training_raw is not None:
        training_values = dict(training_raw)
        if "target_modules" in training_values:
            training_values["target_modules"] = tuple(training_values["target_modules"])
        training = TrainingConfig(**training_values)

    distillation_raw = raw.get("distillation")
    distillation = None
    if distillation_raw is not None:
        distillation = DistillationConfig(
            teacher_data_dir=Path(distillation_raw["teacher_data_dir"]),
            alpha=float(distillation_raw.get("alpha", 0.5)),
            temperature=float(distillation_raw.get("temperature", 2.0)),
            jsd_beta=float(distillation_raw.get("jsd_beta", 1.0)),
        )

    return ExperimentConfig(
        name=experiment["name"],
        seed=int(experiment["seed"]),
        dataset=DatasetConfig(
            source_url=raw["dataset"]["source_url"],
            cache_path=Path(raw["dataset"]["cache_path"]),
            split=raw["dataset"].get("split", "test"),
            include_oos=bool(raw["dataset"].get("include_oos", True)),
        ),
        model=ModelConfig(**raw["model"]),
        prompt=PromptConfig(**raw["prompt"]),
        generation=GenerationConfig(**raw["generation"]),
        output=OutputConfig(root_dir=Path(raw["output"]["root_dir"])),
        training=training,
        distillation=distillation,
    )
