"""CPU-only unit tests for scripts/eval_gemini_api.py helpers."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from gemma_clinc.data import OOS_LABEL, Example

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "eval_gemini_api.py"
_SPEC = importlib.util.spec_from_file_location("eval_gemini_api", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
eval_gemini_api = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(eval_gemini_api)


def test_select_balanced_subset_preserves_oos_ratio_and_distinct_classes():
    examples = [
        Example(id=f"in-{i}", text=f"text {i}", label=f"intent_{i % 6}", split="val")
        for i in range(12)
    ] + [
        Example(id=f"oos-{i}", text=f"oos {i}", label=OOS_LABEL, split="val")
        for i in range(5)
    ]

    subset = eval_gemini_api._select_balanced_subset(examples, limit=10)
    assert len(subset) == 10
    oos = [ex for ex in subset if ex.label == OOS_LABEL]
    in_scope = [ex for ex in subset if ex.label != OOS_LABEL]
    assert len(oos) == 2
    assert len({ex.label for ex in in_scope}) == 6
    assert eval_gemini_api._select_balanced_subset(examples, limit=50) == examples


def test_extract_response_fields_ignores_thought_parts_and_reads_usage():
    resp = {
        "candidates": [
            {
                "finishReason": "STOP",
                "content": {
                    "parts": [
                        {"text": "internal reasoning", "thought": True},
                        {"text": "balance"},
                    ]
                },
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 850,
            "cachedContentTokenCount": 0,
            "thoughtsTokenCount": 42,
            "candidatesTokenCount": 3,
            "totalTokenCount": 895,
        },
    }

    text, finish_reason, usage = eval_gemini_api._extract_response_fields(resp)
    assert text == "balance"
    assert finish_reason == "STOP"
    assert usage == {
        "prompt_tokens": 850,
        "cached_tokens": 0,
        "thoughts_tokens": 42,
        "candidates_tokens": 3,
        "total_tokens": 895,
    }


def test_estimate_cost_standard_and_batch_discount():
    std = eval_gemini_api._estimate_cost("gemini-helium", 1_000_000, 1_000_000, batch=False)
    batch = eval_gemini_api._estimate_cost("gemini-helium", 1_000_000, 1_000_000, batch=True)
    assert std == pytest.approx(9.0)
    assert batch == pytest.approx(4.5)
    assert eval_gemini_api._estimate_cost("unknown-model", 1000, 100) is None


def test_parse_gcs_uri_validates_scheme():
    assert eval_gemini_api._parse_gcs_uri("gs://my-bucket/path/to/out") == (
        "my-bucket",
        "path/to/out",
    )
    with pytest.raises(ValueError, match="gs://"):
        eval_gemini_api._parse_gcs_uri("https://storage.googleapis.com/my-bucket/out")


def test_finalize_and_write_persists_metrics_and_usage(tmp_path: Path):
    records = [
        {
            "id": "test-0",
            "text": "check balance",
            "expected": "balance",
            "predicted": "balance",
            "raw_output": "balance",
            "correct": True,
            "finish_reason": "STOP",
            "usage": {
                "prompt_tokens": 800,
                "cached_tokens": 0,
                "thoughts_tokens": 0,
                "candidates_tokens": 2,
                "total_tokens": 802,
            },
        },
        {
            "id": "test-1",
            "text": "tell me a joke",
            "expected": OOS_LABEL,
            "predicted": None,
            "raw_output": "joke_request",
            "correct": False,
            "finish_reason": "STOP",
            "usage": {
                "prompt_tokens": 810,
                "cached_tokens": 0,
                "thoughts_tokens": 10,
                "candidates_tokens": 4,
                "total_tokens": 824,
            },
        },
    ]

    eval_gemini_api._finalize_and_write(
        tmp_path,
        records,
        model="gemini-helium",
        split="test",
        batch=True,
        extra_metadata={"run_id": "unit", "mode": "vertex_batch"},
    )

    raw = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    fb = json.loads((tmp_path / "metrics_fallback_oos.json").read_text(encoding="utf-8"))
    meta = json.loads((tmp_path / "run_metadata.json").read_text(encoding="utf-8"))

    assert raw["accuracy"] == pytest.approx(0.5)
    assert raw["oos_recall"] == pytest.approx(0.0)
    assert fb["accuracy"] == pytest.approx(1.0)
    assert fb["oos_recall"] == pytest.approx(1.0)
    assert meta["finish_reason_counts"] == {"STOP": 2}
    assert meta["usage_summary"]["totals"]["prompt_tokens"] == 1610
    assert meta["usage_summary"]["billed_output_tokens"] == 16
    assert meta["usage_summary"]["batch_discount_applied"] is True
