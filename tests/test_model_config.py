import pytest
import torch

from gemma_clinc.config import GenerationConfig, ModelConfig
from gemma_clinc.model import GemmaClassifier


def test_embedding_offload_adds_cpu_override_without_mutating_config():
    configured_map = {"": 0}
    classifier = GemmaClassifier(
        ModelConfig(
            id="test/model",
            device_map=configured_map,
            offload_per_layer_embeddings=True,
        ),
        GenerationConfig(),
    )

    assert classifier._device_map() == {
        "": 0,
        "model.language_model.embed_tokens_per_layer": "cpu",
    }
    assert configured_map == {"": 0}


def test_embedding_offload_rejects_unquantized_loading():
    classifier = GemmaClassifier(
        ModelConfig(
            id="test/model",
            quantization="none",
            offload_per_layer_embeddings=True,
        ),
        GenerationConfig(),
    )

    with pytest.raises(ValueError, match="requires 4-bit"):
        classifier._device_map()


def test_adapter_requires_loaded_base_model():
    classifier = GemmaClassifier(ModelConfig(id="test/model"), GenerationConfig())

    with pytest.raises(RuntimeError, match=r"load\(\) must be called"):
        classifier.load_adapter("adapter")


def test_generation_config_rejects_non_positive_batch_size():
    with pytest.raises(ValueError, match="generation.batch_size must be at least 1"):
        GenerationConfig(batch_size=0)


def test_predict_batches_with_left_padding_and_slices_generated_tokens():
    class FakeBatch(dict):
        def to(self, device):
            return self

    class FakeTokenizer:
        pad_token_id = None
        eos_token_id = 1
        padding_side = "right"

    class FakeProcessor:
        def __init__(self):
            self.tokenizer = FakeTokenizer()
            self.template_kwargs = None
            self.decoded_tokens = None

        def apply_chat_template(self, messages, **kwargs):
            self.template_kwargs = (messages, kwargs)
            return FakeBatch(
                input_ids=torch.tensor([[1, 2, 3], [4, 5, 6]]),
                attention_mask=torch.tensor([[0, 1, 1], [1, 1, 1]]),
            )

        def batch_decode(self, tokens, **kwargs):
            self.decoded_tokens = tokens.tolist()
            return ["label_a", "label_b"]

    class FakeModel:
        device = torch.device("cpu")

        def generate(self, **kwargs):
            return torch.tensor([[1, 2, 3, 10, 11], [4, 5, 6, 12, 13]])

    classifier = GemmaClassifier(ModelConfig(id="test/model"), GenerationConfig(batch_size=2))
    classifier.processor = FakeProcessor()
    classifier.model = FakeModel()

    batch = [
        [{"role": "user", "content": "hi"}],
        [{"role": "user", "content": "hello world"}],
    ]
    assert classifier.predict(batch) == ["label_a", "label_b"]
    assert classifier.processor.tokenizer.pad_token_id == 1
    assert classifier.processor.tokenizer.padding_side == "left"
    assert classifier.processor.template_kwargs[1]["padding"] is True
    assert classifier.processor.decoded_tokens == [[10, 11], [12, 13]]
    assert classifier.predict([]) == []
