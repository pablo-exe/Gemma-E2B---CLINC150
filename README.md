# Gemma 4 E2B × CLINC150

[![CI](https://github.com/pablo-exe/Gemma-E2B---CLINC150/actions/workflows/ci.yml/badge.svg)](https://github.com/pablo-exe/Gemma-E2B---CLINC150/actions/workflows/ci.yml)

I built this repo to test how far a ~2B generative model (Gemma 4 E2B IT) can be pushed on a structured classification task using two post-training approaches — QLoRA SFT and offline teacher–student knowledge distillation (KD) — and how close it gets to frontier models.

> **Scope note:** CLINC150 is used here as an objective testbed to compare generative post-training methods. For a closed-set intent classifier in production, a lightweight encoder (e.g., DeBERTa/BERT) with confidence thresholding would be the first baseline.

---

## Results

| Setup | Accuracy ↑ | In-scope Acc ↑ | OOS F1 *(P / R)* ↑ | Raw Invalid ↓ | Input tok/q |
|---|---:|---:|---:|---:|---:|
| Gemma 4 E2B — Zero-shot | 61.49 | 72.24 | 23.04 *(95.6 / 13.1)* | 3.84% | ~810 |
| Gemini 3.5 Flash-Lite | 88.67 | 91.49 | 83.06 *(91.6 / 76.0)* | 0.07% | 811 |
| **Gemma 4 E2B — QLoRA SFT** | 88.38 | 96.07 | 69.69 *(**98.9** / 53.8)* | 6.09% | **~35** |
| **Gemma 4 E2B — Teacher–student KD** | 89.80 | 95.20 | 78.58 *(98.2 / 65.5)* | 4.42% | **~35** |
| Gemini Helium | **96.53** | **97.44** | **93.85** *(95.4 / **92.4**)* | **0.00%** | 850 |

> Evaluated on the CLINC150 test split (4,500 in-scope + 1,000 OOS). Post-hoc closed-set fallback (`--fallback-invalid-to-oos`) raises 2B accuracy by +3.1–4.8 pp (to 92.9–93.2%) and OOS F1 to 85.3–86.6, leaving API baselines unchanged — full tables and error analysis in [docs/results/test_evaluation.md](docs/results/test_evaluation.md).

### Key findings

- **Specialized 2B vs. frontier APIs:** Fine-tuning absorbs the 151-label schema into weights, cutting prompt length by **~23×** (`~35` vs. `811–850` tokens/query) and running the full 5,500-example test split in `~4m` on a single L4 (`$0` marginal cost). Both 2B models beat `Gemini 3.5 Flash-Lite` on in-scope accuracy (`+3.7` to `+4.6` pp), and QLoRA SFT closes the in-scope gap to `Gemini Helium` down to **`1.37` pp** (`96.07%` vs. `97.44%`).
- **Why raw OOS recall is the main gap:** On the 1,000 test OOS queries, QLoRA SFT achieves `98.9%` raw OOS precision (only `6` false positives out of `4,500` in-scope queries), but hallucinates `263` plausible out-of-vocabulary `snake_case` labels instead of emitting `out_of_scope` due to unconstrained generation and the `train → test` OOS prior shift (`0.66% → 18.18%`).
- **What offline JSD KD changes:** Distilling from zero-shot Gemma 4 31B with symmetric Jensen–Shannon divergence (`T = 2, alpha = 0.5, jsd_beta = 0.5`) cuts OOS hallucinations by **34.6%** (`263 → 172`) and `OOS → in-scope` confusions by **13.1%** (`199 → 173`), raising raw OOS F1 by **`+8.9` pts** (`69.69 → 78.58`) and raw accuracy by **`+1.42` pp** (`88.38% → 89.80%`) over SFT with only `-0.87` pp in-scope trade-off.

---

## Post-Training Pipelines

### 1. QLoRA SFT (Matched 4-bit BF16, NVIDIA L4)
Response-only supervised fine-tuning on the 15,100 official training examples (loss masked on prompt tokens, computed only on the target label and turn terminator), using all-linear QLoRA (`r = 16, alpha = 32`, `24.16 M` trainable parameters, cosine LR `1e-4`, 3 epochs, `~37 min` on L4) with checkpoints selected by validation Macro-F1. An 8 GB RTX 4070 Laptop profile is also supported via PLE CPU offload and `text_only` loading.

- Config: [`configs/phase2_qlora_sft_v2.yaml`](configs/phase2_qlora_sft_v2.yaml) · Memory profile: [docs/hardware_memory_profile.md](docs/hardware_memory_profile.md)

### 2. Offline Teacher–Student KD (Modal A100 → L4)
To avoid holding a 31B teacher in VRAM alongside the student, distillation is split into two offline stages using the exact same L4 BF16 QLoRA setup as SFT:

```mermaid
flowchart LR
    T["Gemma 4 31B Teacher\nBF16, Modal A100 80 GB"] -->|"15,100 train examples"| L["Sparse Logit Archive\ntop-128 log-probs + tail mass, T=2"]
    L -->|"CE + grouped JSD (response-only)"| S["Gemma 4 E2B Student\nQLoRA BF16, L4, 3 epochs"]
```

- Configs: [`configs/teacher_logits_modal.yaml`](configs/teacher_logits_modal.yaml) · [`configs/distillation_qlora_v2.yaml`](configs/distillation_qlora_v2.yaml)
- Full metrics & provenance: [docs/results/test_evaluation.md](docs/results/test_evaluation.md)

---

## Evaluation Protocol & Reproducibility

- Official CLINC150 train / validation / test splits are never reshuffled; test examples are never used for prompt tuning, checkpoint selection, or teacher logit extraction.
- Every local run is driven by a committed YAML config under `configs/`, with dependencies locked in `uv.lock`; external Gemini baselines use the exact same prompt builder, parser, and metric computation via [`scripts/eval_gemini_api.py`](scripts/eval_gemini_api.py).
- Raw predictions and run metadata are persisted before aggregate metrics are computed ([docs/experiment_protocol.md](docs/experiment_protocol.md)).

---

## Repository Layout

```text
.
├── configs/           # YAML configs for zero-shot, QLoRA SFT, teacher logits, and KD
├── docs/              # Experiment protocol, VRAM profile, and test evaluation
├── scripts/           # Teacher logit extraction, Gemini API/Vertex Batch eval, VRAM profiler
├── src/gemma_clinc/   # Core package (data, prompting, modeling, SFT/KD training, eval)
├── tests/             # CPU-only unit tests (no model downloads required)
└── .github/           # GitHub Actions CI
```

---

## Quick Start

Requires Python 3.11, an NVIDIA CUDA GPU, and Hugging Face access to [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it). *(On Windows, `uv` is pinned to PyTorch's `cu128` index.)*

```bash
# Install GPU dependencies and authenticate with Hugging Face
uv sync --extra gpu
uv run hf auth login

# Zero-shot smoke run (remove --limit for the full split)
uv run gemma-clinc baseline --config configs/phase1_zero_shot.yaml --limit 25

# QLoRA SFT pilot (remove limit flags for the full 3-epoch run)
uv sync --extra gpu --extra train
uv run gemma-clinc train-sft \
  --config configs/phase2_qlora_sft_v2.yaml \
  --train-limit 1510 \
  --eval-limit 302 \
  --max-steps 95

# Evaluate a saved adapter (add --fallback-invalid-to-oos for closed-set post-hoc eval)
uv run gemma-clinc evaluate-adapter \
  --config configs/phase2_qlora_sft_v2.yaml \
  --adapter <path-to-adapter> \
  --split test

# Evaluate a Gemini baseline via Vertex AI / Gemini API (or batch-submit / batch-collect)
uv run --with google-genai python scripts/eval_gemini_api.py run \
  --vertexai --model gemini-3.5-flash-lite --split test --limit 25
```

CPU-only tests and linting:

```bash
uv sync --group dev
uv run pytest
uv run ruff check .
```

---

## Next Steps

- **Constrained decoding & OOS calibration:** Enforce the 151-label vocabulary via trie/FSM decoding (removing OOV hallucinations) and calibrate OOS rejection thresholds for `train → test` prior shift.
- **Hard-negative OOS / DPO:** Target the remaining `OOS → in-scope` confusions (`199` SFT / `173` KD) with near-domain hard-negative OOS pairs.
- **Fine-tuned teacher audit:** Measure zero-shot vs. fine-tuned 31B teacher accuracy on `val` to separate teacher error from distillation loss.

## Data & Model Access

Dataset from the [official CLINC150 repository](https://github.com/clinc/oos-eval); model weights are pulled from [Hugging Face](https://huggingface.co/google/gemma-4-E2B-it).
