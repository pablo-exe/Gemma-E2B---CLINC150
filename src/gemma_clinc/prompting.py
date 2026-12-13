"""Prompt construction and strict prediction parsing."""

from __future__ import annotations

import re

from gemma_clinc.data import Example


def build_messages(text: str, labels: list[str], system_prompt: str) -> list[dict[str, str]]:
    """Build a deterministic zero-shot classification conversation."""
    label_block = "\n".join(f"- {label}" for label in labels)
    user_prompt = f"Allowed labels:\n{label_block}\n\nUser query:\n{text}"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_sft_messages(
    example: Example, system_prompt: str, *, include_answer: bool
) -> list[dict[str, str]]:
    """Build the compact Phase 2 conversation, optionally including its target."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": example.text},
    ]
    if include_answer:
        messages.append({"role": "assistant", "content": example.label})
    return messages


def response_token_span(prompt_ids: list[int], full_ids: list[int]) -> tuple[int, int]:
    """Return the target-token half-open span after validating the prompt prefix."""
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("assistant response does not follow the tokenized prompt prefix")
    if len(full_ids) <= len(prompt_ids):
        raise ValueError("supervised conversation has no assistant target tokens")
    return len(prompt_ids), len(full_ids)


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
