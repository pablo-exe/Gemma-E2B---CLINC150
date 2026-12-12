# Gemma 4 E2B × CLINC150

[![CI](https://github.com/pablo-exe/Gemma-E2B---CLINC150/actions/workflows/ci.yml/badge.svg)](https://github.com/pablo-exe/Gemma-E2B---CLINC150/actions/workflows/ci.yml)

I built this repo to test how far a ~2B generative model (**Gemma 4 E2B IT**) can be pushed on a structured classification task using two post-training approaches — **QLoRA SFT** and **offline teacher–student knowledge distillation (KD)** — and how close it gets to frontier models.

CLINC150 contains 150 in-scope intents across 10 domains plus out-of-scope (OOS) queries. The primary metric is macro-F1 across all 151 labels; accuracy, in-scope accuracy, OOS precision/recall/F1 and invalid-output rate expose different failure modes.

> **Scope note:** CLINC150 is used here as a clean, objective testbed to compare generative post-training methods (QLoRA SFT and offline teacher–student distillation). For a pure closed-set intent classifier in production, a lightweight encoder (e.g., BERT/DeBERTa) would be the first baseline.

## Results

| Setup | Split | Macro-F1 ↑ | Accuracy ↑ | In-scope acc ↑ | OOS F1 ↑ | Invalid outputs ↓ |
|---|---|---:|---:|---:|---:|---:|
| Gemma 4 E2B — Zero-shot | Val (3,100) | 72.05 | 72.42 | 74.33 | 23.08 | 1.52% |
| Gemma 4 E2B — QLoRA SFT | Val (3,100) | **96.96** | 95.13 | 96.63 | 62.89 | 2.52% |
| Gemma 4 E2B — Teacher–student KD | Val (3,100) | 93.93 | 92.77 | 93.43 | 68.22 | 1.90% |
| Luna low *(frontier ref.)* | Test subset (1,000) | 52.45 | 56.70 | 48.64 | 48.60 | **0.00%** |
| Luna max *(frontier ref.)* | Test subset (1,000) | 89.78 | 93.20 | 93.32 | 91.05 | **0.00%** |
| Sol 6.1 low *(frontier ref.)* | Test subset (1,000) | 96.11 | **97.10** | 97.65 | 95.04 | **0.00%** |

*Gemma runs are evaluated on the full official validation split; the three frontier references come from a separate 1,000-example test subset, so treat them as a reference point rather than a shared leaderboard.*

### Error analysis & next steps

- **QLoRA SFT** closes most of the gap on overall classification (+24.9 Macro-F1 over zero-shot, matching `Sol 6.1 low` on Macro-F1), but **out-of-scope (OOS) rejection on hard negatives** remains the main bottleneck (62.89 OOS F1).
- **Why OOS lags:** in CLINC150, `oos` is small and heterogeneous in train (100 examples vs. 15,000 in-scope). Standard response-only cross-entropy against one-hot targets pushes predictions toward overconfidence, mapping near-domain OOS queries onto the closest in-scope intent.
- **Offline KD** from Gemma 4 31B (`T = 2` soft targets) supports this hypothesis: softening the target distribution lifts OOS F1 (`62.89` → `68.22`) and lowers invalid outputs (`2.52%` → `1.90%`), though at the cost of lower overall Macro-F1 (`93.93`).

Planned work for the next iteration:

- **Matched-precision & held-out test evaluation:** SFT ran in FP16 while KD ran in BF16, so these two runs do not cleanly isolate distillation on their own. Re-running QLoRA SFT in BF16 on the same hardware and running a single final pass of all three Gemma setups on the frozen official test split will close that gap.
- **Synthetic hard-negative OOS data:** Generate and filter near-domain OOS queries targeting the most confused intents to address the train-set imbalance directly.
- **Preference / reward optimization on OOS errors:** Mine SFT failure cases as `(prompt, chosen="oos", rejected=confused_intent)` pairs for DPO (or asymmetric reward shaping in GRPO) to penalize false in-scope predictions explicitly.
- **Inference-time calibration:** Evaluate sequence-probability thresholding and temperature scaling as a low-cost way to improve OOS F1 without retraining.

## Post-training setups

### 1. QLoRA SFT
Response-only supervised fine-tuning on the 15,100 official training examples (loss is masked on the prompt tokens and computed only on the target label). Checkpoints are selected by validation Macro-F1 over 3 epochs. The run fits on a consumer laptop GPU (2.3 GB peak VRAM on an RTX 4070 Laptop by keeping per-layer embeddings in RAM and dropping unused vision/audio towers; see [hardware_memory_profile.md](docs/hardware_memory_profile.md)). Full runbook: [phase2_sft.md](docs/phase2_sft.md).

### 2. Offline teacher–student KD
Instead of keeping a 31B teacher in memory during student training, the pipeline splits distillation into two stages:
1. **Teacher logit extraction:** run **Gemma 4 31B** (BF16, Modal A100 80 GB) over the 15,100 training examples and save the top-128 log-probabilities plus residual mass at temperature `T = 2`.
2. **Student training:** train the Gemma 4 E2B adapter (BF16, Modal L4, 3 epochs) with a combined response-only cross-entropy + KL divergence loss against the sparse teacher distribution.

Validation progression across epochs (detailed report in [distillation_20261012.md](docs/results/distillation_20261012.md)):

| Epoch | Macro-F1 | Accuracy | OOS F1 | Invalid outputs |
|---|---:|---:|---:|---:|
| 1 | 92.41 | 90.10 | 59.89 | 4.45% |
| 2 | 92.09 | 90.06 | 50.51 | 2.00% |
| **3 (selected)** | **93.93** | **92.77** | **68.22** | **1.90%** |

Runbooks: [modal_teacher_logits.md](docs/modal_teacher_logits.md), [modal_student_training.md](docs/modal_student_training.md), and [distillation_training.md](docs/distillation_training.md).

## Evaluation protocol

- Official CLINC150 train / validation / test splits are never reshuffled.
- Test examples are never used for prompt tuning, model selection, or teacher logit extraction.
- Every run is driven by a committed YAML config under `configs/`, with dependencies locked in `uv.lock`.
- Raw predictions and run metadata are written before aggregate metrics are computed (see [experiment_protocol.md](docs/experiment_protocol.md)).

## Repository layout

```text
.
├── configs/           # YAML configs for zero-shot, QLoRA SFT, teacher logits, and KD
├── docs/              # Experiment protocol, memory profile, runbooks, and KD report
├── notebooks/         # Step-by-step walkthroughs for baseline and QLoRA SFT
├── src/gemma_clinc/   # Core package (data, prompting, modeling, SFT/KD training, eval)
├── tests/             # Unit tests (CPU-only, no model downloads needed)
└── .github/           # GitHub Actions CI
```

See [notebooks/README.md](notebooks/README.md) if you want to walk through zero-shot and QLoRA SFT cell by cell.

## Quick start

Requires Python 3.11, an NVIDIA CUDA GPU, and Hugging Face access to [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it). *(On Windows, `uv` is pinned to PyTorch's `cu128` index so it installs the CUDA build instead of CPU wheels.)*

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
```

For CPU-only development and tests:

```bash
uv sync --group dev
uv run pytest
uv run ruff check .
```

## Data & model access

Dataset from the [official CLINC150 repository](https://github.com/clinc/oos-eval); model weights are pulled from [Hugging Face](https://huggingface.co/google/gemma-4-E2B-it) and never committed here. Dataset and model licenses remain with their respective owners.
