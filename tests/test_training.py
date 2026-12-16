import pytest
import torch

from gemma_clinc.config import load_config
from gemma_clinc.data import Example
from gemma_clinc.training import (
    _encode_training_example,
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
