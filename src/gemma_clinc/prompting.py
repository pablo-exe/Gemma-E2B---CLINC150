"""Prompt construction and strict prediction parsing."""

from __future__ import annotations

import re
from typing import Any


def build_messages(text: str, labels: list[str], system_prompt: str) -> list[dict[str, str]]:
    """Build a deterministic zero-shot classification conversation."""
    label_block = "\n".join(f"- {label}" for label in labels)
    user_prompt = f"Allowed labels:\n{label_block}\n\nUser query:\n{text}"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_sft_messages(text: str, system_prompt: str) -> list[dict[str, str]]:
    """Build the compact Phase 2 classification conversation."""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": text},
    ]


def response_token_span(prompt_ids: list[int], full_ids: list[int]) -> tuple[int, int]:
    """Return the target-token half-open span after validating the prompt prefix."""
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("assistant response does not follow the tokenized prompt prefix")
    if len(full_ids) <= len(prompt_ids):
        raise ValueError("supervised conversation has no assistant target tokens")
    return len(prompt_ids), len(full_ids)


def encode_gold(
    tokenizer: Any, messages: list[dict[str, str]], gold: str
) -> tuple[list[int], int]:
    """Tokenize a prompt plus gold assistant answer while preserving the generation prefix."""
    kwargs = {"tokenize": False, "enable_thinking": False}
    prompt_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, **kwargs)
    rendered = tokenizer.apply_chat_template(
        [*messages, {"role": "assistant", "content": gold}],
        add_generation_prompt=False,
        **kwargs,
    )
    # Gemma's generation prefix may include an empty thought channel, while its
    # rendered gold conversation omits that channel. Preserve the actual inference
    # prefix and append the gold answer plus the template's turn terminator.
    before, answer, terminator = rendered.rpartition(gold)
    if not answer or not before or not terminator:
        raise ValueError("Could not locate gold response and turn terminator in chat template")
    prompt = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full = tokenizer(prompt_text + answer + terminator, add_special_tokens=False)["input_ids"]
    start, _ = response_token_span(prompt, full)
    return full, start


def parse_prediction(raw_output: str, labels: list[str]) -> str | None:
    """Extract one known label while rejecting ambiguous or malformed output."""
    cleaned = raw_output.strip().lower()
    exact = cleaned.replace("-", "_").replace(" ", "_").strip("`'\".,:;!()[]{}")
    label_set = set(labels)
    if exact in label_set:
        return exact

    hyphen_normalized = cleaned.replace("-", "_")
    found = {
        label
        for label in labels
        if re.search(rf"(?<![a-z0-9_]){re.escape(label)}(?![a-z0-9_])", hyphen_normalized)
    }
    if len(found) == 1:
        return next(iter(found))
    if len(found) > 1:
        return None

    labelled = re.search(r"(?:intent|label)\s*[:=]\s*([a-z0-9_ ]+)", hyphen_normalized)
    if labelled:
        candidate = "_".join(labelled.group(1).split())
        if candidate in label_set:
            return candidate
    return None
