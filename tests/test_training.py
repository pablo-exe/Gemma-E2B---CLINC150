import pytest
import torch

from gemma_clinc.config import load_config
from gemma_clinc.data import Example
from gemma_clinc.training import (
    _build_lr_scheduler,
    _encode_training_batch,
    _train_loop,
    evaluate_classifier,
    optimizer_step_count,
    run_adapter_evaluation,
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


class FakeProcessor:
    def __init__(self):
        self.tokenizer = FakeTokenizer()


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


def test_encode_training_batch_aligns_padded_logits_with_assistant_tokens():
    examples = [
        Example(id="train-1", text="hello", label="hi", split="train"),
        Example(id="train-2", text="hello", label="long", split="train"),
    ]

    batch, targets, (rows, cols) = _encode_training_batch(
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


def test_adapter_evaluation_rejects_training_split_before_loading_model():
    with pytest.raises(ValueError, match="must be 'val' or 'test'"):
        run_adapter_evaluation(
            load_config("configs/phase2_qlora_sft.yaml"),
            "adapter",
            split="train",
        )


def test_unified_train_loop_runs_steps_and_saves_summary(tmp_path):
    from dataclasses import replace

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([1.0]))
            self.config = type("Cfg", (), {"use_cache": False})()
            self.saved_dirs = []

        def save_pretrained(self, path):
            path.mkdir(parents=True, exist_ok=True)
            self.saved_dirs.append(path)

    class DummyClassifier:
        def __init__(self):
            self.model = DummyModel()

        def predict(self, batch_messages):
            return ["a"] * len(batch_messages)

    base = load_config("configs/phase2_qlora_sft.yaml")
    config = replace(
        base,
        training=replace(
            base.training,
            epochs=1,
            batch_size=2,
            gradient_accumulation_steps=1,
            log_every=1,
            eval_every_epochs=1,
        ),
        output=replace(base.output, root_dir=tmp_path),
    )
    classifier = DummyClassifier()
    val_examples = [Example(id="v-0", text="hi", label="a", split="val")]
    seen_batch_sizes = []

    def step_fn(model, batch_values):
        seen_batch_sizes.append(len(batch_values))
        target = torch.tensor(batch_values, dtype=torch.float32)
        loss = (model.weight - target).pow(2).mean()
        return loss, {"loss": float(loss.detach())}

    run_dir = _train_loop(
        config,
        classifier,
        [2.0, 3.0, 4.0],
        val_examples,
        ["a"],
        step_fn,
    )

    assert seen_batch_sizes == [2, 1]
    assert (run_dir / "training_summary.json").exists()
    assert (run_dir / "training_history.jsonl").exists()
    assert len(classifier.model.saved_dirs) == 1
    assert classifier.model.weight.item() != 1.0


def test_evaluate_classifier_batches_predictions_and_handles_remainder(tmp_path):
    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("Cfg", (), {"use_cache": False})()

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


@pytest.mark.parametrize("kind", ["linear", "cosine"])
def test_build_lr_scheduler_warms_up_and_decays_to_zero(kind):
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
    assert lrs[6] < lrs[2]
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
