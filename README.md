# Gemma 4 E2B × CLINC150

[![CI](https://github.com/pablo-exe/Gemma-E2B---CLINC150/actions/workflows/ci.yml/badge.svg)](https://github.com/pablo-exe/Gemma-E2B---CLINC150/actions/workflows/ci.yml)

Empirical comparison of two generative post-training methods on **Gemma 4 E2B IT** (~2.3B effective parameters) over CLINC150 (150 in-scope intents + out-of-scope): **QLoRA SFT** and **offline teacher–student knowledge distillation (KD)** from Gemma 4 31B.

> **Scope note:** CLINC150 is used here as an objective testbed to compare generative post-training methods. For a closed-set intent classifier in production, a lightweight encoder (e.g., DeBERTa/BERT) with confidence thresholding would be the first baseline.

---

## Results

Evaluated on the frozen official CLINC150 **test split** (5,500 examples: 4,500 in-scope + 1,000 OOS) using matched 4-bit FP16 greedy inference.

### Raw protocol (unparsed generations counted as errors)

| Setup | Macro-F1 ↑ | Accuracy ↑ | In-scope Acc ↑ | OOS F1 ↑ | Raw Invalid ↓ |
|---|---:|---:|---:|---:|---:|
| Gemma 4 E2B — Zero-shot | 66.95 | 61.49 | 72.24 | 23.04 | **3.84%** |
| Gemma 4 E2B — QLoRA SFT | **94.31** | 85.36 | **95.38** | 57.12 | 9.05% |
| Gemma 4 E2B — Teacher–student KD | 92.24 | **86.51** | 92.02 | **71.25** | 5.84% |

### Post-hoc closed-set fallback (`__invalid__ → out_of_scope`)

| Setup | Macro-F1 ↑ | Accuracy ↑ | In-scope Acc ↑ | OOS F1 ↑ | Raw Invalid ↓ |
|---|---:|---:|---:|---:|---:|
| Gemma 4 E2B — Zero-shot | 67.07 | 64.24 | 72.24 | 41.84 | **3.84%** |
| Gemma 4 E2B — QLoRA SFT | **94.50** | **92.85** | **95.38** | **85.39** | 9.05% |
| Gemma 4 E2B — Teacher–student KD | 92.32 | 91.04 | 92.02 | 84.36 | 5.84% |

**Validation progression, error breakdown & caveats →** [docs/results/test_evaluation.md](docs/results/test_evaluation.md)

### Key findings

- **Why SFT's raw OOS recall drops:** On the 1,000 test OOS queries, raw SFT misclassifies only `185` as in-scope intents (`98.05%` raw OOS precision), but invents `412` plausible out-of-vocabulary `snake_case` labels (e.g., `meaning_of_dream`, `cat_food`). Mapping unparsed outputs to `out_of_scope` (`--fallback-invalid-to-oos`) recovers that signal without retraining (`57.12 → 85.39` OOS F1), at the cost of also routing `86` invalid in-scope outputs to `out_of_scope`.
- **What 31B → 2B KD actually changes:** Distilling from zero-shot Gemma 4 31B cuts `OOS → in-scope` confusions by **27.6%** (`185 → 134`) and lowers hallucinations (`9.05% → 5.84%`), outperforming raw SFT on OOS F1 (`71.25` vs. `57.12`). However, the unfine-tuned teacher over-triggers `out_of_scope` on in-scope queries (`115` false positives vs. `8` in SFT), trading `-2.07` raw Macro-F1 (`-3.36` in-scope accuracy) for higher OOS recall.
- **OOS prior shift & open-set boundary:** CLINC150 shifts OOS prevalence from `0.66%` (`train`, 100/15,100) to `18.18%` (`test`, 1,000/5,500). Enforcing the 151-label vocabulary via constrained decoding and calibrating OOS rejection at inference time addresses this more cleanly than unconstrained generation.

---

## Post-Training Pipelines

### 1. QLoRA SFT (Local GPU, ~2.3 GiB peak VRAM)
Response-only supervised fine-tuning on the 15,100 official training examples (loss masked on prompt tokens, computed only on the target label and turn terminator), with checkpoints selected by validation Macro-F1 over 3 epochs. Fits on an 8 GB RTX 4070 Laptop GPU by offloading Gemma 4's 4.38 GiB per-layer embedding (PLE) table to system RAM and dropping unused vision/audio towers.

- Memory profile: [docs/hardware_memory_profile.md](docs/hardware_memory_profile.md)

### 2. Offline Teacher–Student KD (Modal A100 → L4)
To avoid holding a 31B teacher in VRAM alongside the student, distillation is split into two offline stages:

```mermaid
flowchart LR
    T["Gemma 4 31B Teacher\nBF16, Modal A100 80 GB"] -->|"15,100 train examples"| L["Sparse Logit Archive\ntop-128 log-probs + tail mass, T=2"]
    L -->|"CE + grouped KL (response-only)"| S["Gemma 4 E2B Student\nQLoRA BF16, Modal L4, 3 epochs"]
```

- Configs: [`configs/teacher_logits_modal.yaml`](configs/teacher_logits_modal.yaml) · [`configs/distillation_qlora_gpu.yaml`](configs/distillation_qlora_gpu.yaml)
- Full metrics & provenance: [docs/results/test_evaluation.md](docs/results/test_evaluation.md)

---

## Evaluation Protocol & Reproducibility

- Official CLINC150 train / validation / test splits are never reshuffled; test examples are never used for prompt tuning, checkpoint selection, or teacher logit extraction.
- Every run is driven by a committed YAML config under `configs/`, with dependencies locked in `uv.lock`.
- Raw predictions and run metadata are persisted before aggregate metrics are computed ([docs/experiment_protocol.md](docs/experiment_protocol.md)).

---

## Repository Layout

```text
.
├── configs/           # YAML configs for zero-shot, QLoRA SFT, teacher logits, and KD
├── docs/              # Experiment protocol, VRAM profile, and test evaluation
├── scripts/           # Modal A100/L4 jobs, teacher logit extraction, and VRAM profiler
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
  --config configs/phase2_qlora_sft.yaml \
  --train-limit 1510 \
  --eval-limit 302 \
  --max-steps 95

# Evaluate a saved adapter (add --fallback-invalid-to-oos for closed-set post-hoc eval)
uv run gemma-clinc evaluate-adapter \
  --config configs/phase2_qlora_sft.yaml \
  --adapter <path-to-adapter> \
  --split test
```

CPU-only tests and linting:

```bash
uv sync --group dev
uv run pytest
uv run ruff check .
```

---

## Next Steps

- **Constrained decoding & calibration:** Enforce the 151-label vocabulary via trie/FSM decoding and tune OOS probability thresholding with prior-shift adjustment.
- **Controlled BF16 SFT & teacher audit:** Re-run QLoRA SFT in BF16 (matching KD's training precision and eval dtype) and measure zero-shot 31B teacher accuracy on `val` to isolate the distillation objective cleanly.
- **Hard-negative OOS / DPO:** Target the remaining `OOS → in-scope` confusions (`185` SFT / `134` KD) with near-domain hard-negative OOS pairs.

## Data & Model Access

Dataset from the [official CLINC150 repository](https://github.com/clinc/oos-eval); model weights are pulled from [Hugging Face](https://huggingface.co/google/gemma-4-E2B-it).
