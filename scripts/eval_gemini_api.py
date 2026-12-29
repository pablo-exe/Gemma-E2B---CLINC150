"""Evaluate Gemini API / Vertex AI models on CLINC150 (Phase 1 zero-shot protocol)."""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tqdm import tqdm

from gemma_clinc.config import load_config
from gemma_clinc.data import (
    OOS_LABEL,
    Example,
    download_dataset,
    labels_from_examples,
    load_examples,
)
from gemma_clinc.io import append_jsonl, git_commit, sha256, write_json
from gemma_clinc.metrics import compute_metrics
from gemma_clinc.prompting import build_messages, parse_prediction

DEFAULT_CONFIG = Path("configs/phase1_zero_shot.yaml")
DEFAULT_OUT_ROOT = Path("artifacts/api")

# Standard USD per 1M tokens (Global, Dec 2026); Vertex Batch is 50% off.
STANDARD_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-helium": (1.50, 7.50),
    "gemini-4-helium": (1.50, 7.50),
    "gemini-4-neon": (3.00, 15.00),
    "gemini-4-carbon": (4.00, 20.00),
}

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
TERMINAL_BATCH_STATES = {
    "JOB_STATE_SUCCEEDED",
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
    "JOB_STATE_PARTIALLY_SUCCEEDED",
}


def _resolve_api_key(api_key_file: Path | None) -> str:
    if api_key_file is not None:
        key = api_key_file.read_text(encoding="utf-8").strip()
    else:
        key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise ValueError("Provide an API key via GEMINI_API_KEY or --api-key-file")
    return key


def _make_client(
    *,
    api_key_file: Path | None = None,
    vertexai: bool = False,
    project: str | None = None,
    location: str = "global",
) -> Any:
    from google import genai

    if project is not None:
        return genai.Client(vertexai=True, project=project, location=location)
    return genai.Client(api_key=_resolve_api_key(api_key_file), vertexai=vertexai)


def _load_split(config_path: Path, split: str) -> tuple[Path, list[Example], list[str], str]:
    config = load_config(config_path)
    dataset_path = download_dataset(config.dataset.source_url, config.dataset.cache_path)
    train_examples = load_examples(dataset_path, "train", include_oos=config.dataset.include_oos)
    examples = load_examples(dataset_path, split, include_oos=config.dataset.include_oos)
    labels = labels_from_examples(train_examples)
    return dataset_path, examples, labels, config.prompt.system


def _select_balanced_subset(examples: list[Example], limit: int) -> list[Example]:
    """Deterministically pick ~20% OOS and ~80% distinct in-scope classes."""
    if limit >= len(examples):
        return examples
    oos = [ex for ex in examples if ex.label == OOS_LABEL]
    in_scope = [ex for ex in examples if ex.label != OOS_LABEL]
    n_oos = min(len(oos), max(1, round(limit * 0.2))) if oos else 0
    n_in = limit - n_oos

    selected_in: list[Example] = []
    seen_labels: set[str] = set()
    for ex in in_scope:
        if ex.label not in seen_labels:
            selected_in.append(ex)
            seen_labels.add(ex.label)
            if len(selected_in) == n_in:
                break
    if len(selected_in) < n_in:
        selected_ids = {ex.id for ex in selected_in}
        for ex in in_scope:
            if ex.id not in selected_ids:
                selected_in.append(ex)
                if len(selected_in) == n_in:
                    break
    return selected_in + oos[:n_oos]


def _estimate_cost(
    model: str, prompt_tokens: int, output_tokens: int, *, batch: bool = False
) -> float | None:
    rates = STANDARD_PRICING_PER_1M.get(model)
    if rates is None:
        return None
    in_rate, out_rate = rates
    factor = 0.5 if batch else 1.0
    return factor * ((prompt_tokens / 1e6) * in_rate + (output_tokens / 1e6) * out_rate)


def _extract_response_fields(resp: dict[str, Any]) -> tuple[str, str, dict[str, int]]:
    candidates = resp.get("candidates") or []
    text = ""
    finish_reason = "UNKNOWN"
    if candidates:
        cand = candidates[0]
        finish_reason = str(cand.get("finishReason") or "UNKNOWN")
        parts = (cand.get("content") or {}).get("parts") or []
        text = "".join(
            part.get("text", "")
            for part in parts
            if isinstance(part, dict) and not part.get("thought")
        )
    usage_raw = resp.get("usageMetadata") or {}
    usage = {
        "prompt_tokens": int(usage_raw.get("promptTokenCount") or 0),
        "cached_tokens": int(usage_raw.get("cachedContentTokenCount") or 0),
        "thoughts_tokens": int(usage_raw.get("thoughtsTokenCount") or 0),
        "candidates_tokens": int(usage_raw.get("candidatesTokenCount") or 0),
        "total_tokens": int(usage_raw.get("totalTokenCount") or 0),
    }
    return text, finish_reason, usage


def _create_run_dir(root: Path, prefix: str) -> tuple[str, Path]:
    base_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    for attempt in range(100):
        run_id = base_id if attempt == 0 else f"{base_id}_{attempt:02d}"
        path = root / f"{prefix}_{run_id}"
        try:
            path.mkdir(parents=True, exist_ok=False)
            return run_id, path
        except FileExistsError:
            continue
    raise FileExistsError(f"Could not create unique run directory under {root}")


def _call_with_retry(
    client: Any,
    model: str,
    user_content: str,
    gen_cfg: Any,
    *,
    max_retries: int = 6,
) -> dict[str, Any]:
    for attempt in range(max_retries + 1):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=user_content,
                config=gen_cfg,
            )
            return resp.model_dump(mode="json", by_alias=True)
        except Exception as exc:
            code = getattr(exc, "code", None)
            retryable = code in RETRYABLE_STATUS_CODES or code is None
            if not retryable or attempt == max_retries:
                raise
            sleep_s = min(60.0, (2.0**attempt) + random.uniform(0.1, 0.8))
            time.sleep(sleep_s)
    raise RuntimeError("Unreachable retry state")


def _load_existing_records(preds_path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not preds_path.exists():
        return records
    with preds_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            records[item["id"]] = item
    return records


def _finalize_and_write(
    run_dir: Path,
    ordered_records: list[dict[str, Any]],
    *,
    model: str,
    split: str,
    batch: bool,
    extra_metadata: dict[str, Any],
) -> None:
    preds_path = run_dir / "predictions.jsonl"
    with preds_path.open("w", encoding="utf-8") as handle:
        for rec in ordered_records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

    y_true = [rec["expected"] for rec in ordered_records]
    y_pred = [rec["predicted"] for rec in ordered_records]
    raw_metrics = compute_metrics(y_true, y_pred, fallback_invalid_to_oos=False)
    fallback_metrics = compute_metrics(y_true, y_pred, fallback_invalid_to_oos=True)

    totals = {
        "prompt_tokens": 0,
        "cached_tokens": 0,
        "thoughts_tokens": 0,
        "candidates_tokens": 0,
        "total_tokens": 0,
    }
    finish_counts: dict[str, int] = {}
    for rec in ordered_records:
        usage = rec.get("usage") or {}
        for k in totals:
            totals[k] += int(usage.get(k) or 0)
        fr = str(rec.get("finish_reason") or "UNKNOWN")
        finish_counts[fr] = finish_counts.get(fr, 0) + 1

    n = len(ordered_records)
    billed_out = totals["thoughts_tokens"] + totals["candidates_tokens"]
    est_usd = _estimate_cost(model, totals["prompt_tokens"], billed_out, batch=batch)

    write_json(run_dir / "metrics.json", raw_metrics)
    write_json(run_dir / "metrics_fallback_oos.json", fallback_metrics)
    write_json(
        run_dir / "run_metadata.json",
        {
            **extra_metadata,
            "n_examples": n,
            "finish_reason_counts": finish_counts,
            "usage_summary": {
                "totals": totals,
                "billed_output_tokens": billed_out,
                "avg_per_example": {
                    k: round(v / n, 2) if n else 0.0 for k, v in totals.items()
                },
                "estimated_usd": round(est_usd, 6) if est_usd is not None else None,
                "batch_discount_applied": batch,
            },
        },
    )

    print(
        f"\n[RAW]      {model} ({split}, n={n}, batch={batch}): "
        f"macro_f1={raw_metrics['macro_f1']:.4f} acc={raw_metrics['accuracy']:.4f} "
        f"in_scope_acc={raw_metrics['in_scope_accuracy']:.4f} "
        f"oos_p={raw_metrics['oos_precision']:.4f} oos_r={raw_metrics['oos_recall']:.4f} "
        f"oos_f1={raw_metrics['oos_f1']:.4f} "
        f"raw_invalid={raw_metrics['raw_invalid_output_rate']:.4f}"
    )
    print(
        f"[FALLBACK] macro_f1={fallback_metrics['macro_f1']:.4f} "
        f"acc={fallback_metrics['accuracy']:.4f} oos_f1={fallback_metrics['oos_f1']:.4f}"
    )
    print(
        f"[USAGE]    prompt={totals['prompt_tokens']:,} cached={totals['cached_tokens']:,} "
        f"thoughts={totals['thoughts_tokens']:,} cand={totals['candidates_tokens']:,} "
        f"| est_usd=${est_usd:.4f}"
        if est_usd is not None
        else f"[USAGE] {totals}"
    )
    print(f"Artifacts: {run_dir}")


def cmd_run(args: argparse.Namespace) -> Path:
    from google.genai import types

    dataset_path, all_examples, labels, system_prompt = _load_split(args.config, args.split)
    if args.limit is not None:
        examples = (
            _select_balanced_subset(all_examples, args.limit)
            if args.balanced_limit
            else all_examples[: args.limit]
        )
    else:
        examples = all_examples

    if args.resume_dir is not None:
        run_dir = args.resume_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        run_id = run_dir.name
    else:
        safe_model = args.model.replace("/", "_")
        suffix = f"n{len(examples)}" if args.limit is not None else "full"
        run_id, run_dir = _create_run_dir(args.out_dir, f"{safe_model}_{args.split}_{suffix}")

    preds_path = run_dir / "predictions.jsonl"
    existing = _load_existing_records(preds_path)
    pending = [ex for ex in examples if ex.id not in existing]

    client = _make_client(
        api_key_file=args.api_key_file,
        vertexai=args.vertexai,
        project=args.project,
        location=args.location,
    )
    gen_cfg = types.GenerateContentConfig(
        system_instruction=system_prompt,
        max_output_tokens=args.max_output_tokens,
        thinking_config=types.ThinkingConfig(thinking_level=args.thinking_level.upper()),
    )

    started_at = datetime.now(UTC)
    t0 = time.monotonic()
    write_lock = threading.Lock()
    n_errors = 0

    def process_one(ex: Example) -> dict[str, Any]:
        msgs = build_messages(ex.text, labels, system_prompt)
        raw_dict = _call_with_retry(
            client, args.model, msgs[1]["content"], gen_cfg, max_retries=args.max_retries
        )
        raw_text, finish_reason, usage = _extract_response_fields(raw_dict)
        pred = parse_prediction(raw_text, labels)
        return {
            "id": ex.id,
            "text": ex.text,
            "expected": ex.label,
            "predicted": pred,
            "raw_output": raw_text,
            "correct": pred == ex.label,
            "finish_reason": finish_reason,
            "usage": usage,
        }

    print(
        f"Evaluating {args.model} | split={args.split} | total={len(examples)} "
        f"| cached_resume={len(existing)} | pending={len(pending)} "
        f"| workers={args.workers} | thinking={args.thinking_level}"
    )

    if pending:
        progress = tqdm(total=len(pending), desc=f"{args.model} ({args.split})", unit="ex")
        try:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = {pool.submit(process_one, ex): ex for ex in pending}
                for future in as_completed(futures):
                    ex = futures[future]
                    try:
                        record = future.result()
                    except Exception as exc:
                        n_errors += 1
                        record = {
                            "id": ex.id,
                            "text": ex.text,
                            "expected": ex.label,
                            "predicted": None,
                            "raw_output": "",
                            "correct": False,
                            "finish_reason": f"ERROR:{type(exc).__name__}:{str(exc)[:180]}",
                            "usage": {
                                "prompt_tokens": 0,
                                "cached_tokens": 0,
                                "thoughts_tokens": 0,
                                "candidates_tokens": 0,
                                "total_tokens": 0,
                            },
                        }
                    with write_lock:
                        append_jsonl(preds_path, record)
                        existing[ex.id] = record
                    progress.update(1)
        finally:
            progress.close()

    elapsed_s = time.monotonic() - t0
    ordered_records = [existing[ex.id] for ex in examples if ex.id in existing]
    _finalize_and_write(
        run_dir,
        ordered_records,
        model=args.model,
        split=args.split,
        batch=False,
        extra_metadata={
            "run_id": run_id,
            "mode": "sync",
            "started_at": started_at.isoformat(),
            "finished_at": datetime.now(UTC).isoformat(),
            "elapsed_seconds": round(elapsed_s, 2),
            "git_commit": git_commit(),
            "dataset_sha256": sha256(dataset_path),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "vertexai": bool(args.vertexai or args.project),
            "project": args.project,
            "location": args.location if args.project else None,
            "model": args.model,
            "thinking_level": args.thinking_level.upper(),
            "max_output_tokens": args.max_output_tokens,
            "workers": args.workers,
            "split": args.split,
            "n_api_errors": n_errors,
            "config_path": str(args.config),
        },
    )
    return run_dir


def cmd_batch_submit(args: argparse.Namespace) -> Path:
    from google.cloud import storage

    dataset_path, all_examples, labels, system_prompt = _load_split(args.config, args.split)
    examples = (
        _select_balanced_subset(all_examples, args.limit)
        if args.limit is not None and args.balanced_limit
        else (all_examples[: args.limit] if args.limit is not None else all_examples)
    )

    safe_model = args.model.replace("/", "_")
    suffix = f"n{len(examples)}" if args.limit is not None else "full"
    run_id, run_dir = _create_run_dir(args.out_dir, f"{safe_model}_{args.split}_batch_{suffix}")

    local_jsonl = run_dir / "requests.jsonl"
    with local_jsonl.open("w", encoding="utf-8") as handle:
        for ex in examples:
            msgs = build_messages(ex.text, labels, system_prompt)
            line = {
                "key": ex.id,
                "request": {
                    "systemInstruction": {"parts": [{"text": msgs[0]["content"]}]},
                    "contents": [{"role": "user", "parts": [{"text": msgs[1]["content"]}]}],
                    "generationConfig": {
                        "maxOutputTokens": args.max_output_tokens,
                        "thinkingConfig": {"thinkingLevel": args.thinking_level.upper()},
                    },
                },
            }
            handle.write(json.dumps(line, ensure_ascii=False) + "\n")

    sc = storage.Client(project=args.project)
    bucket = sc.bucket(args.bucket)
    gcs_prefix = f"clinc150/{run_dir.name}"
    in_blob_name = f"{gcs_prefix}/requests.jsonl"
    bucket.blob(in_blob_name).upload_from_filename(str(local_jsonl))
    gcs_input_uri = f"gs://{args.bucket}/{in_blob_name}"
    gcs_output_uri = f"gs://{args.bucket}/{gcs_prefix}/output"

    client = _make_client(project=args.project, location=args.location)
    job = client.batches.create(
        model=args.model,
        src=gcs_input_uri,
        config={
            "display_name": f"clinc150-{safe_model}-{args.split}-{suffix}",
            "dest": gcs_output_uri,
        },
    )

    state_str = job.state.value if hasattr(job.state, "value") else str(job.state)
    write_json(
        run_dir / "batch_state.json",
        {
            "run_id": run_id,
            "project": args.project,
            "location": args.location,
            "bucket": args.bucket,
            "model": args.model,
            "thinking_level": args.thinking_level.upper(),
            "max_output_tokens": args.max_output_tokens,
            "split": args.split,
            "example_ids": [ex.id for ex in examples],
            "config_path": str(args.config),
            "dataset_sha256": sha256(dataset_path),
            "git_commit": git_commit(),
            "gcs_input_uri": gcs_input_uri,
            "gcs_output_uri": gcs_output_uri,
            "job_name": job.name,
            "initial_state": state_str,
            "submitted_at": datetime.now(UTC).isoformat(),
        },
    )
    print(f"Uploaded {len(examples)} requests -> {gcs_input_uri}")
    print(f"Batch job created: {job.name} (state={state_str})")
    print(f"Run dir: {run_dir}")
    return run_dir


def _parse_gcs_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("gs://"):
        raise ValueError(f"Expected gs:// URI, got {uri!r}")
    rest = uri.removeprefix("gs://")
    bucket, _, prefix = rest.partition("/")
    return bucket, prefix


def cmd_batch_collect(args: argparse.Namespace) -> None:
    from google.cloud import storage

    run_dir: Path = args.run_dir
    state = json.loads((run_dir / "batch_state.json").read_text(encoding="utf-8"))
    client = _make_client(project=state["project"], location=state["location"])

    while True:
        job = client.batches.get(name=state["job_name"])
        state_str = job.state.value if hasattr(job.state, "value") else str(job.state)
        print(f"Job {job.name} | state={state_str}")
        if state_str in TERMINAL_BATCH_STATES or not args.wait:
            break
        time.sleep(args.poll_seconds)

    if state_str not in TERMINAL_BATCH_STATES:
        print("Batch job still running. Re-run batch-collect later (or pass --wait).")
        return
    if state_str != "JOB_STATE_SUCCEEDED":
        raise RuntimeError(f"Batch job ended in {state_str}: {job.error}")

    dest_uri = (
        job.dest.gcs_uri
        if job.dest is not None and getattr(job.dest, "gcs_uri", None)
        else state["gcs_output_uri"]
    )
    bucket_name, prefix = _parse_gcs_uri(dest_uri)
    sc = storage.Client(project=state["project"])
    blobs = sorted(
        (b for b in sc.list_blobs(bucket_name, prefix=prefix) if b.name.endswith(".jsonl")),
        key=lambda b: b.name,
    )
    if not blobs:
        raise FileNotFoundError(f"No .jsonl output files found under gs://{bucket_name}/{prefix}")

    dataset_path, all_examples, labels, system_prompt = _load_split(
        Path(state["config_path"]), state["split"]
    )
    wanted_ids = set(state["example_ids"])
    examples = [ex for ex in all_examples if ex.id in wanted_ids]
    prompt_to_ids: dict[str, deque[str]] = {}
    for ex in examples:
        user_text = build_messages(ex.text, labels, system_prompt)[1]["content"]
        prompt_to_ids.setdefault(user_text, deque()).append(ex.id)

    raw_out_dir = run_dir / "batch_outputs"
    raw_out_dir.mkdir(exist_ok=True)
    responses_by_id: dict[str, dict[str, Any]] = {}

    for blob in blobs:
        local_file = raw_out_dir / Path(blob.name).name
        blob.download_to_filename(str(local_file))
        with local_file.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                ex_id = item.get("key")
                if ex_id is None:
                    req_contents = (item.get("request") or {}).get("contents") or []
                    parts = (req_contents[0].get("parts") or []) if req_contents else []
                    user_text = parts[0].get("text", "") if parts else ""
                    queue = prompt_to_ids.get(user_text)
                    if queue:
                        ex_id = queue.popleft()
                if ex_id is not None:
                    responses_by_id[ex_id] = item

    ordered_records: list[dict[str, Any]] = []
    n_errors = 0
    for ex in examples:
        item = responses_by_id.get(ex.id)
        if item and item.get("response"):
            raw_text, finish_reason, usage = _extract_response_fields(item["response"])
        else:
            n_errors += 1
            raw_text = ""
            status = (item or {}).get("status") or "MISSING"
            finish_reason = f"ERROR:{status}"
            usage = {
                "prompt_tokens": 0,
                "cached_tokens": 0,
                "thoughts_tokens": 0,
                "candidates_tokens": 0,
                "total_tokens": 0,
            }
        pred = parse_prediction(raw_text, labels)
        ordered_records.append(
            {
                "id": ex.id,
                "text": ex.text,
                "expected": ex.label,
                "predicted": pred,
                "raw_output": raw_text,
                "correct": pred == ex.label,
                "finish_reason": finish_reason,
                "usage": usage,
            }
        )

    _finalize_and_write(
        run_dir,
        ordered_records,
        model=state["model"],
        split=state["split"],
        batch=True,
        extra_metadata={
            "run_id": state["run_id"],
            "mode": "vertex_batch",
            "submitted_at": state["submitted_at"],
            "collected_at": datetime.now(UTC).isoformat(),
            "git_commit": git_commit(),
            "dataset_sha256": sha256(dataset_path),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "vertexai": True,
            "project": state["project"],
            "location": state["location"],
            "model": state["model"],
            "thinking_level": state["thinking_level"],
            "max_output_tokens": state["max_output_tokens"],
            "split": state["split"],
            "n_api_errors": n_errors,
            "job_name": state["job_name"],
            "gcs_input_uri": state["gcs_input_uri"],
            "gcs_output_uri": dest_uri,
            "config_path": state["config_path"],
        },
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate Gemini API / Vertex AI on CLINC150")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Evaluate synchronously with concurrent workers")
    p_run.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p_run.add_argument("--api-key-file", type=Path, default=None)
    p_run.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_ROOT)
    p_run.add_argument("--vertexai", action="store_true", help="Use Vertex AI Express Mode")
    p_run.add_argument("--project", default=None, help="GCP project (uses ADC)")
    p_run.add_argument("--location", default="global")
    p_run.add_argument("--model", required=True)
    p_run.add_argument("--split", choices=("val", "test"), default="test")
    p_run.add_argument("--limit", type=int, default=None)
    p_run.add_argument("--balanced-limit", action="store_true")
    p_run.add_argument("--thinking-level", default="minimal")
    p_run.add_argument("--max-output-tokens", type=int, default=256)
    p_run.add_argument("--workers", type=int, default=16)
    p_run.add_argument("--max-retries", type=int, default=6)
    p_run.add_argument("--resume-dir", type=Path, default=None)

    p_sub = sub.add_parser("batch-submit", help="Submit a Vertex AI Batch job via GCS (-50%)")
    p_sub.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p_sub.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_ROOT)
    p_sub.add_argument("--project", required=True)
    p_sub.add_argument("--location", default="global")
    p_sub.add_argument("--bucket", required=True)
    p_sub.add_argument("--model", required=True)
    p_sub.add_argument("--split", choices=("val", "test"), default="test")
    p_sub.add_argument("--limit", type=int, default=None)
    p_sub.add_argument("--balanced-limit", action="store_true")
    p_sub.add_argument("--thinking-level", default="low")
    p_sub.add_argument("--max-output-tokens", type=int, default=512)

    p_col = sub.add_parser("batch-collect", help="Check/download a completed Vertex AI Batch job")
    p_col.add_argument("--run-dir", type=Path, required=True)
    p_col.add_argument("--wait", action="store_true")
    p_col.add_argument("--poll-seconds", type=int, default=20)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "run":
        cmd_run(args)
    elif args.command == "batch-submit":
        cmd_batch_submit(args)
    elif args.command == "batch-collect":
        cmd_batch_collect(args)


if __name__ == "__main__":
    main()
