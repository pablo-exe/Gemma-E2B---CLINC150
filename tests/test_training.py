import pytest
import torch

from gemma_clinc.config import load_config
from gemma_clinc.data import Example
from gemma_clinc.training import (
    _encode_training_example,
    _train_loop,
    optimizer_step_count,
    run_adapter_evaluation,
    select_lora_target_names,
    stratified_limit,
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


def test_encode_training_example_aligns_logits_with_only_assistant_tokens():
    example = Example(id="train-1", text="hello", label="hi", split="train")

    batch, targets, logit_indices = _encode_training_example(
        FakeProcessor(), example, "Classify", torch.device("cpu")
    )

    assert batch["input_ids"].tolist() == [list(b"abchi!")]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 1, 1, 1]]
    assert targets.tolist() == [list(b"hi!")]
    assert logit_indices.tolist() == [2, 3, 4]


def test_adapter_evaluation_rejects_training_split_before_loading_model():
    with pytest.raises(ValueError, match="must be 'val' or 'test'"):
        run_adapter_evaluation(
            load_config("configs/phase2_qlora_sft.yaml"),
            "adapter",
            split="train",
        )


def test_stratified_limit_round_robins_labels_deterministically():
    examples = [
        Example(id=f"a-{index}", text="a", label="a", split="train") for index in range(3)
    ] + [Example(id=f"b-{index}", text="b", label="b", split="train") for index in range(3)]

    selected = stratified_limit(examples, 4)

    assert [example.id for example in selected] == ["a-0", "b-0", "a-1", "b-1"]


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

        def predict(self, messages):
            return "a"

    base = load_config("configs/phase2_qlora_sft.yaml")
    config = replace(
        base,
        training=replace(
            base.training, epochs=1, gradient_accumulation_steps=2, log_every=1, eval_every_epochs=1
        ),
        output=replace(base.output, root_dir=tmp_path),
    )
    classifier = DummyClassifier()
    val_examples = [Example(id="v-0", text="hi", label="a", split="val")]

    def step_fn(model, value):
        loss = (model.weight - value).pow(2).mean()
        return loss, {"loss": float(loss.detach())}

    run_dir = _train_loop(
        config,
        classifier,
        [2.0, 3.0, 4.0],
        val_examples,
        ["a"],
        step_fn,
    )

    assert (run_dir / "training_summary.json").exists()
    assert (run_dir / "training_history.jsonl").exists()
    assert len(classifier.model.saved_dirs) == 1
    assert classifier.model.weight.item() != 1.0
