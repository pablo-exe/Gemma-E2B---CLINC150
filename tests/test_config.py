from pathlib import Path

import pytest

from gemma_clinc.config import DistillationConfig, TrainingConfig, load_config


def test_phase1_config_loads():
    config = load_config("configs/phase1_zero_shot.yaml")

    assert config.name == "phase1_zero_shot"
    assert config.model.id == "google/gemma-4-E2B-it"
    assert config.model.quantization == "4bit"
    assert config.model.device_map == {"": 0}
    assert config.model.offload_per_layer_embeddings is True
    assert config.model.text_only is True
    assert config.dataset.split == "test"
    assert config.dataset.include_oos is True
    assert config.generation.do_sample is False
    assert config.training is None


def test_phase2_training_config_loads():
    config = load_config("configs/phase2_qlora_sft.yaml")

    assert config.name == "phase2_qlora_sft"
    assert config.dataset.split == "val"
    assert config.model.revision == "3e22461f65e89153144f8adb70e3b8c2cc9845a7"
    assert config.training is not None
    assert config.training.epochs == 3
    assert config.training.gradient_accumulation_steps == 16
    assert config.training.target_modules == ("q_proj", "v_proj")
    assert config.training.gradient_checkpointing is False
    assert config.distillation is None


def test_distillation_config_loads():
    config = load_config("configs/distillation_qlora_gpu.yaml")

    assert config.training is not None
    assert config.distillation is not None
    assert config.distillation.alpha == 0.5
    assert config.distillation.temperature == 2.0
    assert config.distillation.jsd_beta == 1.0


def test_phase2_v2_config_loads():
    config = load_config("configs/phase2_qlora_sft_v2.yaml")

    assert config.name == "phase2_qlora_sft_v2"
    assert config.model.dtype == "bfloat16"
    assert config.model.offload_per_layer_embeddings is False
    assert config.generation.batch_size == 32
    assert config.training is not None
    assert config.training.batch_size == 16
    assert config.training.gradient_accumulation_steps == 1
    assert config.training.lr_scheduler == "cosine"
    assert config.training.lora_rank == 16
    assert config.training.lora_alpha == 32
    assert len(config.training.target_modules) == 7


def test_distillation_v2_config_loads():
    config = load_config("configs/distillation_qlora_v2.yaml")

    assert config.name == "distillation_qlora_v2"
    assert config.model.dtype == "bfloat16"
    assert config.model.offload_per_layer_embeddings is False
    assert config.generation.batch_size == 32
    assert config.training is not None
    assert config.training.batch_size == 16
    assert config.training.gradient_accumulation_steps == 1
    assert config.training.lr_scheduler == "cosine"
    assert config.training.lora_rank == 16
    assert config.training.lora_alpha == 32
    assert len(config.training.target_modules) == 7
    assert config.distillation is not None
    assert config.distillation.alpha == 0.5
    assert config.distillation.temperature == 2.0
    assert config.distillation.jsd_beta == 0.5


def test_training_config_rejects_unknown_lr_scheduler():
    with pytest.raises(ValueError, match="lr_scheduler must be 'linear' or 'cosine'"):
        TrainingConfig(lr_scheduler="constant")


def test_training_config_rejects_non_positive_batch_size():
    with pytest.raises(ValueError, match="training.batch_size must be at least 1"):
        TrainingConfig(batch_size=0)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"log_every": 0}, "training.log_every"),
        ({"learning_rate": float("nan")}, "training.learning_rate"),
        ({"weight_decay": -0.01}, "training.weight_decay"),
        ({"max_grad_norm": 0.0}, "training.max_grad_norm"),
        ({"warmup_ratio": -0.1}, "training.warmup_ratio"),
        ({"warmup_ratio": 1.1}, "training.warmup_ratio"),
        ({"lora_dropout": -0.1}, "training.lora_dropout"),
        ({"lora_dropout": 1.0}, "training.lora_dropout"),
    ],
)
def test_training_config_rejects_invalid_hyperparameters(kwargs, match):
    with pytest.raises(ValueError, match=match):
        TrainingConfig(**kwargs)


@pytest.mark.parametrize("bad_beta", [-0.1, 1.1, float("nan"), float("inf")])
def test_distillation_config_rejects_invalid_jsd_beta(bad_beta):
    with pytest.raises(ValueError, match="distillation.jsd_beta"):
        DistillationConfig(teacher_data_dir=Path("artifacts/teacher"), jsd_beta=bad_beta)
