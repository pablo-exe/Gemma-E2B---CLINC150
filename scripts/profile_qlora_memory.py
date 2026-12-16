"""Run one measured QLoRA optimizer step on the configured student model."""

from __future__ import annotations

import argparse
import gc
import os
import subprocess

import psutil
import torch
import torch.nn.functional as functional

from gemma_clinc.config import TrainingConfig, load_config
from gemma_clinc.data import download_dataset, labels_from_examples, load_examples
from gemma_clinc.model import GemmaClassifier
from gemma_clinc.prompting import build_sft_messages, encode_gold
from gemma_clinc.training import _encode_training_example, prepare_qlora_model


def _gpu_used_mib() -> int:
    output = subprocess.check_output(  # noqa: S603
        [
            "nvidia-smi",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return int(output.strip().splitlines()[0])


def _mib(value: int) -> float:
    return round(value / 2**20, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase2_qlora_sft.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    training = config.training or TrainingConfig()
    process = psutil.Process(os.getpid())
    baseline_rss = process.memory_info().rss
    baseline_mib = _gpu_used_mib()
    classifier = GemmaClassifier(config.model, config.generation)
    classifier.load()
    model = classifier.model
    ple = model.model.language_model.embed_tokens_per_layer
    if config.model.offload_per_layer_embeddings and ple.weight.device.type != "cpu":
        raise RuntimeError("PLE offload is not active: embedding weight is not on CPU")
    load_rss = process.memory_info().rss
    load_gpu_mib = _gpu_used_mib()
    system_available_after_load = psutil.virtual_memory().available

    model = prepare_qlora_model(classifier, training)

    dataset_path = download_dataset(config.dataset.source_url, config.dataset.cache_path)
    train_examples = load_examples(dataset_path, "train", include_oos=config.dataset.include_oos)
    known_labels = labels_from_examples(train_examples)
    system_prompt = config.prompt.system
    tokenizer = getattr(classifier.processor, "tokenizer", classifier.processor)

    def token_length(item: object) -> int:
        messages = build_sft_messages(item.text, system_prompt)
        return len(encode_gold(tokenizer, messages, item.label)[0])

    example = max(train_examples, key=token_length)
    if example.label not in known_labels:
        raise RuntimeError("training example has an unknown label")
    batch, targets, logit_indices = _encode_training_example(
        classifier.processor, example, system_prompt, model.device
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=training.learning_rate,
    )

    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    output = model(**batch, logits_to_keep=logit_indices)
    loss = functional.cross_entropy(
        output.logits.float().reshape(-1, output.logits.shape[-1]), targets.reshape(-1)
    )
    loss.backward()
    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]
    finite_gradients = all(bool(torch.isfinite(gradient).all()) for gradient in gradients)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()

    print(
        {
            "sequence_tokens": batch["input_ids"].shape[-1],
            "supervised_tokens": targets.shape[-1],
            "example_id": example.id,
            "ple_device": ple.weight.device.type,
            "ple_mib": _mib(ple.weight.numel() * ple.weight.element_size()),
            "model_load_rss_delta_mib": _mib(load_rss - baseline_rss),
            "model_load_gpu_delta_mib": load_gpu_mib - baseline_mib,
            "system_available_mib_after_load": _mib(system_available_after_load),
            "loss": float(loss.detach()),
            "finite_loss": bool(torch.isfinite(loss)),
            "finite_gradients": finite_gradients,
            "gradient_tensors": len(gradients),
            "peak_allocated_mib": _mib(torch.cuda.max_memory_allocated()),
            "peak_reserved_mib": _mib(torch.cuda.max_memory_reserved()),
            "nvidia_smi_delta_mib": _gpu_used_mib() - baseline_mib,
        }
    )


if __name__ == "__main__":
    main()
