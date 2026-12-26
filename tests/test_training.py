import json
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import gemma_clinc.training as training_module
from gemma_clinc.config import (
    DatasetConfig,
    DistillationConfig,
    ExperimentConfig,
    GenerationConfig,
    ModelConfig,
    OutputConfig,
    PromptConfig,
    TrainingConfig,
)
from gemma_clinc.data import Example
from gemma_clinc.distillation import save_example
from gemma_clinc.io import json_hash, sha256, write_json
from gemma_clinc.prompting import build_sft_messages, encode_gold
from gemma_clinc.training import (
    _build_lr_scheduler,
    _create_run_dir,
    _encode_kd_batch,
    _encode_sft_batch,
    _train_loop,
    evaluate_classifier,
    optimizer_step_count,
    run_adapter_evaluation,
    run_kd,
    run_sft,
    select_lora_target_names,
)


class QuantizedLinear:
    pass


class OtherModule:
    pass


class FakeTokenizer:
    def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
        if add_generation_prompt:
            return "abc"
        return "ab" + messages[-1]["content"] + "!"

    def __call__(self, text, **kwargs):
        return {"input_ids": list(text.encode())}

    def get_vocab(self):
        return {chr(i): i for i in range(128)}


class FakeProcessor:
    def __init__(self):
        self.tokenizer = FakeTokenizer()


def _make_config(
    tmp_path: Path,
    *,
    split: str = "val",
    include_oos: bool = True,
    quantization: str = "4bit",
    training: TrainingConfig | None = None,
    distillation: DistillationConfig | None = None,
) -> ExperimentConfig:
    return ExperimentConfig(
        name="unit_test",
        seed=42,
        dataset=DatasetConfig(
            source_url="https://example.invalid/clinc.json",
            cache_path=tmp_path / "clinc.json",
            split=split,
            include_oos=include_oos,
        ),
        model=ModelConfig(
            id="google/gemma-4-E2B-it",
            revision="rev-123",
            quantization=quantization,
        ),
        prompt=PromptConfig(system="Classify"),
        generation=GenerationConfig(max_new_tokens=8, do_sample=False, batch_size=2),
        output=OutputConfig(root_dir=tmp_path / "out"),
        training=training,
        distillation=distillation,
    )


def _write_mini_clinc(path: Path) -> Path:
    payload = {
        "train": [["hello", "a"], ["world", "b"]],
        "oos_train": [["random", "oos"]],
        "val": [["check", "a"]],
        "oos_val": [["unknown", "oos"]],
        "test": [["t", "a"]],
        "oos_test": [["u", "oos"]],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class TinyCausalLM(torch.nn.Module):
    def __init__(self, vocab_size: int = 128):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab_size, vocab_size)
        self.config = SimpleNamespace(use_cache=False)
        self.device = torch.device("cpu")
        self.saved_dirs: list[Path] = []

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        return SimpleNamespace(logits=self.embed(input_ids))

    def save_pretrained(self, path: Path):
        path.mkdir(parents=True, exist_ok=True)
        self.saved_dirs.append(path)


def test_optimizer_step_count_rounds_each_epoch_up():
    assert optimizer_step_count(101, epochs=3, accumulation_steps=16) == 21
    assert optimizer_step_count(101, epochs=3, accumulation_steps=2, batch_size=8) == 21


@pytest.mark.parametrize("value", [0, -1])
def test_optimizer_step_count_rejects_invalid_examples(value):
    with pytest.raises(ValueError):
        optimizer_step_count(value, epochs=1, accumulation_steps=1)


def test_select_lora_targets_only_uses_requested_language_projections():
    modules = [
        ("model.language_model.layers.0.self_attn.q_proj", QuantizedLinear()),
        ("model.language_model.layers.0.self_attn.k_proj", QuantizedLinear()),
        ("model.vision_tower.layers.0.self_attn.q_proj", QuantizedLinear()),
        ("model.language_model.layers.0.self_attn.v_proj", OtherModule()),
    ]

    assert select_lora_target_names(modules, QuantizedLinear, ("q_proj", "v_proj")) == [
        "model.language_model.layers.0.self_attn.q_proj"
    ]


def test_select_lora_targets_requires_at_least_one_match():
    with pytest.raises(ValueError, match="no quantized LoRA targets"):
        select_lora_target_names([], QuantizedLinear, ("q_proj",))


def test_encode_sft_batch_aligns_padded_logits_with_assistant_tokens():
    examples = [
        Example(id="train-1", text="hello", label="hi", split="train"),
        Example(id="train-2", text="hello", label="long", split="train"),
    ]

    batch, targets, (rows, cols) = _encode_sft_batch(
        FakeProcessor(), examples, "Classify", torch.device("cpu")
    )

    assert batch["input_ids"].tolist() == [
        list(b"abchi!") + [0, 0],
        list(b"abclong!"),
    ]
    assert batch["attention_mask"].tolist() == [
        [1, 1, 1, 1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1, 1, 1, 1],
    ]
    assert targets.tolist() == list(b"hi!") + list(b"long!")
    assert rows.tolist() == [0, 0, 0, 1, 1, 1, 1, 1]
    assert cols.tolist() == [2, 3, 4, 2, 3, 4, 5, 6]


def test_encode_kd_batch_aligns_padded_logits_and_sparse_teacher_targets():
    samples = [
        {
            "student_input_ids": np.array([10, 11, 12, 13], dtype=np.int32),
            "student_target_positions": np.array([2, 3], dtype=np.int32),
            "target_ids": np.array([12, 13], dtype=np.int32),
            "topk_ids": np.array([[12, 1], [13, 2]], dtype=np.int32),
            "topk_log_probs": np.log(np.array([[0.6, 0.2], [0.5, 0.3]], dtype=np.float32)),
            "tail_log_prob": np.log(np.array([0.2, 0.2], dtype=np.float32)),
        },
        {
            "student_input_ids": np.array([20, 21, 22, 23, 24, 25], dtype=np.int32),
            "student_target_positions": np.array([5], dtype=np.int32),
            "target_ids": np.array([25], dtype=np.int32),
            "topk_ids": np.array([[25, 3]], dtype=np.int32),
            "topk_log_probs": np.log(np.array([[0.7, 0.1]], dtype=np.float32)),
            "tail_log_prob": np.log(np.array([0.2], dtype=np.float32)),
        },
    ]

    batch, targets, (rows, cols), topk_ids, topk_log_probs, tail_log_prob = _encode_kd_batch(
        samples, pad_id=9, device=torch.device("cpu")
    )

    assert batch["input_ids"].tolist() == [
        [10, 11, 12, 13, 9, 9],
        [20, 21, 22, 23, 24, 25],
    ]
    assert batch["attention_mask"].tolist() == [
        [1, 1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1, 1],
    ]
    assert targets.tolist() == [12, 13, 25]
    assert rows.tolist() == [0, 0, 1]
    assert cols.tolist() == [1, 2, 4]
    assert topk_ids.tolist() == [[12, 1], [13, 2], [25, 3]]
    assert topk_log_probs.shape == (3, 2)
    assert tail_log_prob.shape == (3,)


def test_adapter_evaluation_rejects_training_split_before_loading_model(tmp_path):
    with pytest.raises(ValueError, match="must be 'val' or 'test'"):
        run_adapter_evaluation(_make_config(tmp_path), "adapter", split="train")


def test_unified_train_loop_runs_steps_and_saves_summary(tmp_path):
    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([1.0]))
            self.config = SimpleNamespace(use_cache=False)
            self.saved_dirs = []

        def save_pretrained(self, path):
            path.mkdir(parents=True, exist_ok=True)
            self.saved_dirs.append(path)

    class DummyClassifier:
        def __init__(self):
            self.model = DummyModel()

        def predict(self, batch_messages):
            return ["a"] * len(batch_messages)

    config = _make_config(
        tmp_path,
        training=TrainingConfig(
            epochs=1,
            batch_size=2,
            gradient_accumulation_steps=1,
            log_every=1,
            eval_every_epochs=1,
        ),
    )
    classifier = DummyClassifier()
    val_examples = [Example(id="v-0", text="hi", label="a", split="val")]
    seen_batch_sizes = []

    def step_fn(model, batch_values):
        seen_batch_sizes.append(len(batch_values))
        target = torch.tensor(batch_values, dtype=torch.float32)
        loss = (model.weight - target).pow(2).mean()
        return loss, {"loss": float(loss.detach())}

    run_dir = _train_loop(config, classifier, [2.0, 3.0, 4.0], val_examples, ["a"], step_fn)

    assert seen_batch_sizes == [2, 1]
    assert len(classifier.model.saved_dirs) == 1
    assert classifier.model.weight.item() > 1.0

    summary = json.loads((run_dir / "training_summary.json").read_text(encoding="utf-8"))
    assert summary["optimizer_steps"] == 2
    assert summary["trainable_parameters"] == 1
    assert summary["best_macro_f1"] == 1.0
    assert summary["best_adapter"] == str(classifier.model.saved_dirs[0])

    events = [
        json.loads(line)
        for line in (run_dir / "training_history.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [event["event"] for event in events] == ["optimizer_step", "optimizer_step", "epoch_end"]
    assert events[-1]["validation"]["macro_f1"] == 1.0


def test_train_loop_evaluates_final_epoch_when_not_multiple_of_eval_every(tmp_path):
    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([1.0]))
            self.config = SimpleNamespace(use_cache=False)

        def save_pretrained(self, path):
            path.mkdir(parents=True, exist_ok=True)

    class DummyClassifier:
        def __init__(self):
            self.model = DummyModel()

        def predict(self, batch_messages):
            return ["a"] * len(batch_messages)

    config = _make_config(
        tmp_path,
        training=TrainingConfig(
            epochs=3,
            batch_size=1,
            gradient_accumulation_steps=1,
            eval_every_epochs=2,
        ),
    )

    def step_fn(model, batch_values):
        target = torch.tensor(batch_values, dtype=torch.float32)
        loss = (model.weight - target).pow(2).mean()
        return loss, {"loss": float(loss.detach())}

    run_dir = _train_loop(
        config,
        DummyClassifier(),
        [2.0],
        [Example(id="v-0", text="hi", label="a", split="val")],
        ["a"],
        step_fn,
    )

    events = [
        json.loads(line)
        for line in (run_dir / "training_history.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    evaluated_epochs = [
        e["epoch"] for e in events if e["event"] == "epoch_end" and "validation" in e
    ]
    assert evaluated_epochs == [2, 3]
    summary = json.loads((run_dir / "training_summary.json").read_text(encoding="utf-8"))
    assert summary["best_macro_f1"] == 1.0
    assert summary["best_adapter"] is not None


def test_train_loop_weights_uneven_microbatches_by_example_count(tmp_path):
    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([0.0]))
            self.config = SimpleNamespace(use_cache=False)

        def save_pretrained(self, path):
            path.mkdir(parents=True, exist_ok=True)

    class DummyClassifier:
        def __init__(self):
            self.model = DummyModel()

        def predict(self, batch_messages):
            return ["a"] * len(batch_messages)

    config = _make_config(
        tmp_path,
        training=TrainingConfig(
            epochs=1,
            batch_size=2,
            gradient_accumulation_steps=2,
            max_grad_norm=100.0,
            log_every=1,
        ),
    )

    def step_fn(model, batch_values):
        target = torch.tensor(batch_values, dtype=torch.float32)
        loss = (model.weight - target).pow(2).mean()
        return loss, {"loss": float(loss.detach())}

    run_dir = _train_loop(
        config,
        DummyClassifier(),
        [1.0, 1.0, 4.0],
        [Example(id="v-0", text="hi", label="a", split="val")],
        ["a"],
        step_fn,
    )

    events = [
        json.loads(line)
        for line in (run_dir / "training_history.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    step_event = next(e for e in events if e["event"] == "optimizer_step")
    # Mean gradient over {1, 1, 4} at w=0 is mean(-2, -2, -8) = -4 regardless of shuffle order.
    assert step_event["grad_norm"] == pytest.approx(4.0, abs=1e-6)


def test_create_run_dir_avoids_same_second_collision(tmp_path):
    first_id, first_dir = _create_run_dir(tmp_path, "exp")
    second_id, second_dir = _create_run_dir(tmp_path, "exp")

    assert first_dir.is_dir()
    assert second_dir.is_dir()
    assert first_dir != second_dir
    assert first_id != second_id


def test_evaluate_classifier_batches_predictions_and_handles_remainder(tmp_path):
    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(use_cache=False)

    class DummyClassifier:
        def __init__(self):
            self.model = DummyModel()
            self.seen_batch_sizes = []

        def predict(self, batch_messages):
            self.seen_batch_sizes.append(len(batch_messages))
            return [messages[-1]["content"] for messages in batch_messages]

    classifier = DummyClassifier()
    examples = [
        Example(id="v-0", text="a", label="a", split="val"),
        Example(id="v-1", text="b", label="b", split="val"),
        Example(id="v-2", text="a", label="a", split="val"),
    ]
    predictions_path = tmp_path / "predictions.jsonl"

    metrics = evaluate_classifier(
        classifier,
        examples,
        ["a", "b"],
        lambda example: [{"role": "user", "content": example.text}],
        predictions_path,
        batch_size=2,
    )

    assert classifier.seen_batch_sizes == [2, 1]
    assert metrics["accuracy"] == 1.0
    assert len(predictions_path.read_text(encoding="utf-8").splitlines()) == 3


def test_evaluate_classifier_rejects_non_positive_batch_size(tmp_path):
    class DummyClassifier:
        model = None

    with pytest.raises(ValueError, match="batch_size must be at least 1"):
        evaluate_classifier(
            DummyClassifier(),
            [],
            ["a"],
            lambda example: [],
            tmp_path / "predictions.jsonl",
            batch_size=0,
        )


@pytest.mark.parametrize(
    ("kind", "expected_quarter_lr"),
    [
        ("linear", 0.75e-3),
        ("cosine", 0.5 * (1.0 + math.cos(math.pi / 4.0)) * 1e-3),
    ],
)
def test_build_lr_scheduler_warms_up_and_decays_to_zero(kind, expected_quarter_lr):
    param = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.AdamW([param], lr=1e-3)
    scheduler = _build_lr_scheduler(optimizer, kind, warmup_steps=2, total_steps=10)

    lrs = []
    for _ in range(11):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()

    assert lrs[0] < lrs[1] < lrs[2]
    assert lrs[2] == pytest.approx(1e-3)
    assert lrs[4] == pytest.approx(expected_quarter_lr, rel=1e-5)
    assert lrs[10] == pytest.approx(0.0, abs=1e-9)


def test_build_lr_scheduler_handles_zero_warmup():
    param = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.AdamW([param], lr=1e-3)
    scheduler = _build_lr_scheduler(optimizer, "cosine", warmup_steps=0, total_steps=4)

    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-3)
    for _ in range(4):
        optimizer.step()
        scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0, abs=1e-9)


def test_build_lr_scheduler_rejects_unknown_kind_even_without_decay():
    param = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.AdamW([param], lr=1e-3)
    with pytest.raises(ValueError, match="unsupported lr_scheduler"):
        _build_lr_scheduler(optimizer, "constant", warmup_steps=4, total_steps=4)


@pytest.mark.parametrize(
    ("config_kwargs", "call_kwargs", "match"),
    [
        ({"training": None}, {}, "requires a training section"),
        ({"training": TrainingConfig(), "split": "test"}, {}, "validation split"),
        ({"training": TrainingConfig()}, {"max_steps": 0}, "max_steps"),
        ({"training": TrainingConfig(), "quantization": "none"}, {}, "4bit"),
    ],
)
def test_run_sft_fails_fast_before_downloading_or_loading(
    tmp_path, monkeypatch, config_kwargs, call_kwargs, match
):
    def fail(*args, **kwargs):
        raise AssertionError("should have failed fast before I/O or model load")

    monkeypatch.setattr(training_module, "download_dataset", fail)
    monkeypatch.setattr(training_module, "GemmaClassifier", fail)

    with pytest.raises(ValueError, match=match):
        run_sft(_make_config(tmp_path, **config_kwargs), **call_kwargs)


def test_run_sft_executes_end_to_end_with_fake_classifier(tmp_path, monkeypatch):
    _write_mini_clinc(tmp_path / "clinc.json")
    model = TinyCausalLM()
    initial_weight = model.embed.weight.detach().clone()

    class FakeClassifier:
        def __init__(self, model_config, generation_config):
            self.model_config = model_config
            self.generation_config = generation_config
            self.processor = FakeProcessor()
            self.model = model

        def load(self):
            pass

        def predict(self, batch_messages):
            return ["a"] * len(batch_messages)

    monkeypatch.setattr(training_module, "GemmaClassifier", FakeClassifier)
    monkeypatch.setattr(training_module, "prepare_qlora_model", lambda clf, cfg: clf.model)

    config = _make_config(
        tmp_path,
        training=TrainingConfig(
            epochs=1,
            learning_rate=1e-2,
            batch_size=2,
            gradient_accumulation_steps=1,
            warmup_ratio=0.0,
            log_every=1,
        ),
    )

    run_dir = run_sft(config)

    metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "training_summary.json").read_text(encoding="utf-8"))
    assert metadata["mode"] == "sft"
    assert summary["optimizer_steps"] == 2
    assert not torch.equal(model.embed.weight.detach(), initial_weight)


def _create_teacher_archive(
    teacher_dir: Path,
    dataset_path: Path,
    config: ExperimentConfig,
    tokenizer: FakeTokenizer,
    *,
    omit_include_oos_key: bool = False,
) -> None:
    samples_dir = teacher_dir / "samples"
    samples_dir.mkdir(parents=True)
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    rows = list(raw["train"]) + (list(raw["oos_train"]) if config.dataset.include_oos else [])
    examples = [
        Example(
            id=f"train-{idx:05d}",
            text=text,
            label="out_of_scope" if label == "oos" else label,
            split="train",
        )
        for idx, (text, label) in enumerate(rows)
    ]

    dataset_cfg: dict[str, object] = {"split": "train"}
    if not omit_include_oos_key:
        dataset_cfg["include_oos"] = config.dataset.include_oos
    manifest = {
        "format_version": 1,
        "config": {
            "dataset": dataset_cfg,
            "student": {"id": config.model.id},
            "student_system": config.prompt.system,
            "temperature": config.distillation.temperature,
        },
        "revisions": {"student": config.model.revision},
        "dataset_sha256": sha256(dataset_path),
        "vocab_sha256": json_hash(tokenizer.get_vocab()),
        "expected_examples": len(examples),
    }
    write_json(teacher_dir / "manifest.json", manifest)
    write_json(
        teacher_dir / "summary.json",
        {"complete": True, "completed": len(examples)},
    )

    records = []
    for example in examples:
        ids, start = encode_gold(
            tokenizer, build_sft_messages(example.text, config.prompt.system), example.label
        )
        n_targets = len(ids) - start
        target_ids = np.array(ids[start:], dtype=np.int32)
        topk_ids = np.stack([target_ids, np.zeros(n_targets, dtype=np.int32)], axis=-1)
        topk_log_probs = np.log(np.full((n_targets, 2), [0.6, 0.2], dtype=np.float32))
        tail_log_prob = np.log(np.full((n_targets,), 0.2, dtype=np.float32))
        arrays = {
            "teacher_input_ids": np.array(ids, dtype=np.int32),
            "student_input_ids": np.array(ids, dtype=np.int32),
            "teacher_target_positions": np.arange(start, len(ids), dtype=np.int32),
            "student_target_positions": np.arange(start, len(ids), dtype=np.int32),
            "target_ids": target_ids,
            "topk_ids": topk_ids,
            "topk_log_probs": topk_log_probs,
            "tail_log_prob": tail_log_prob,
        }
        sample_path = samples_dir / f"{example.id}.npz"
        save_example(sample_path, arrays, {"example": {"id": example.id}})
        records.append(
            {
                "id": example.id,
                "text": example.text,
                "label": example.label,
                "split": example.split,
                "sha256": sha256(sample_path),
            }
        )
    (teacher_dir / "examples.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )


def test_run_kd_fails_fast_on_manifest_and_include_oos_before_loading_targets(
    tmp_path, monkeypatch
):
    dataset_path = _write_mini_clinc(tmp_path / "clinc.json")
    teacher_dir = tmp_path / "teacher"
    base = _make_config(
        tmp_path,
        include_oos=True,
        training=TrainingConfig(epochs=1),
        distillation=DistillationConfig(teacher_data_dir=teacher_dir, temperature=2.0),
    )
    _create_teacher_archive(
        teacher_dir, dataset_path, base, FakeTokenizer(), omit_include_oos_key=True
    )

    def fail_load_targets(*args, **kwargs):
        raise AssertionError("should have failed fast before load_targets")

    monkeypatch.setattr(training_module, "load_targets", fail_load_targets)

    with pytest.raises(ValueError, match="Temperature differs"):
        run_kd(replace(base, distillation=replace(base.distillation, temperature=3.0)))

    with pytest.raises(ValueError, match="include_oos differs"):
        run_kd(replace(base, dataset=replace(base.dataset, include_oos=False)))

    with pytest.raises(ValueError, match="validation split"):
        run_kd(replace(base, dataset=replace(base.dataset, split="test")))


def test_run_kd_executes_end_to_end_with_bare_tokenizer_processor(tmp_path, monkeypatch):
    dataset_path = _write_mini_clinc(tmp_path / "clinc.json")
    teacher_dir = tmp_path / "teacher"
    tokenizer = FakeTokenizer()
    config = _make_config(
        tmp_path,
        training=TrainingConfig(
            epochs=1,
            learning_rate=1e-2,
            batch_size=2,
            gradient_accumulation_steps=1,
            warmup_ratio=0.0,
            log_every=1,
        ),
        distillation=DistillationConfig(
            teacher_data_dir=teacher_dir,
            alpha=0.5,
            temperature=2.0,
            jsd_beta=0.5,
        ),
    )
    _create_teacher_archive(teacher_dir, dataset_path, config, tokenizer, omit_include_oos_key=True)

    model = TinyCausalLM()
    initial_weight = model.embed.weight.detach().clone()

    class FakeClassifier:
        def __init__(self, model_config, generation_config):
            self.model_config = model_config
            self.generation_config = generation_config
            # Deliberately expose a bare tokenizer (no .tokenizer attr) to exercise resolution.
            self.processor = tokenizer
            self.model = model

        def load(self):
            pass

        def predict(self, batch_messages):
            return ["a"] * len(batch_messages)

    monkeypatch.setattr(training_module, "GemmaClassifier", FakeClassifier)
    monkeypatch.setattr(training_module, "prepare_qlora_model", lambda clf, cfg: clf.model)

    run_dir = run_kd(config)

    metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "training_summary.json").read_text(encoding="utf-8"))
    events = [
        json.loads(line)
        for line in (run_dir / "training_history.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    step_event = next(e for e in events if e["event"] == "optimizer_step")

    assert metadata["mode"] == "kd"
    assert summary["optimizer_steps"] == 2
    assert {"ce", "kd", "loss"} <= step_event.keys()
    assert not torch.equal(model.embed.weight.detach(), initial_weight)
