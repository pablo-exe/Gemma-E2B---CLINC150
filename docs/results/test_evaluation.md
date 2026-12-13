# Evaluation Results & Error Analysis

All **Gemma 4 E2B** setups were selected on the official CLINC150 **validation split** (3,100 examples: 3,000 in-scope + 100 OOS) and evaluated once on the **frozen official test split** (5,500 examples: 4,500 in-scope + 1,000 OOS) using matched 4-bit FP16 greedy inference.

## 1. Validation selection (`val`, n = 3,100)

Checkpoints were selected by validation Macro-F1 without consulting `test`.

| Setup | Epoch | Macro-F1 ↑ | Accuracy ↑ | In-scope acc ↑ | OOS F1 ↑ | Raw invalid ↓ |
|---|---|---:|---:|---:|---:|---:|
| Gemma 4 E2B — Zero-shot | — | 72.05 | 72.42 | 74.33 | 23.08 | **1.52%** |
| Gemma 4 E2B — QLoRA SFT | 3 *(selected)* | **96.96** | **95.13** | **96.63** | 62.89 | 2.52% |
| Gemma 4 E2B — Teacher–student KD | 1 | 92.41 | 90.10 | 91.23 | 59.89 | 4.45% |
| Gemma 4 E2B — Teacher–student KD | 2 | 92.09 | 90.06 | 90.60 | 50.51 | 2.00% |
| Gemma 4 E2B — Teacher–student KD | 3 *(selected)* | 93.93 | 92.77 | 93.43 | **68.22** | 1.90% |

*KD epoch 3 validation OOS precision was `64.04%` and OOS recall was `73.00%`. Note the dip at epoch 2 followed by a jump at epoch 3 as the linear learning rate decayed toward zero.*

## 2. Frozen test metrics — raw protocol (`test`, n = 5,500)

Under the [experiment protocol](../experiment_protocol.md), unparsed or out-of-vocabulary generations are counted as errors (`__invalid__`).

| Setup | Macro-F1 ↑ | Accuracy ↑ | In-scope acc ↑ | OOS P ↑ | OOS R ↑ | OOS F1 ↑ | Raw invalid ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma 4 E2B — Zero-shot | 66.95 | 61.49 | 72.24 | 95.62 | 13.10 | 23.04 | **3.84%** |
| Gemma 4 E2B — QLoRA SFT | **94.31** | 85.36 | **95.38** | **98.05** | 40.30 | 57.12 | 9.05% |
| Gemma 4 E2B — Teacher–student KD | 92.24 | **86.51** | 92.02 | 84.29 | **61.70** | **71.25** | 5.84% |

## 3. Post-hoc closed-set fallback (`__invalid__ → out_of_scope`)

Error analysis on `test` showed that most invalid SFT generations occur on OOS queries (`412 / 498`). As a post-hoc inference sensitivity check (`--fallback-invalid-to-oos`), mapping unparsed outputs to `out_of_scope` closes the 151-label output space while still reporting `Raw invalid`.

> **Metric note:** Mapping `__invalid__ → out_of_scope` leaves all 150 in-scope class F1 scores identical. It converts OOS hallucinations (`412` SFT / `249` KD) into `out_of_scope` true positives and in-scope hallucinations (`86` SFT / `72` KD) into `out_of_scope` false positives — lowering raw OOS Precision (`98.05% → 89.66%` for SFT) while raising OOS F1 (`57.12 → 85.39`) and Macro-F1 (`+0.19` for SFT, `+0.08` for KD). Because this rule was added after inspecting `test` errors, treat Table 2 as the primary protocol result and Table 3 as post-hoc analysis.

| Setup | Macro-F1 ↑ | Accuracy ↑ | In-scope acc ↑ | OOS P ↑ | OOS R ↑ | OOS F1 ↑ | Raw invalid ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma 4 E2B — Zero-shot | 67.07 | 64.24 | 72.24 | 81.03 | 28.20 | 41.84 | **3.84%** |
| Gemma 4 E2B — QLoRA SFT | **94.50** | **92.85** | **95.38** | **89.66** | 81.50 | **85.39** | 9.05% |
| Gemma 4 E2B — Teacher–student KD | 92.32 | 91.04 | 92.02 | 82.24 | **86.60** | 84.36 | 5.84% |

## 4. OOS error analysis (raw outputs on `test`)

| Outcome on OOS queries (n = 1,000) | QLoRA SFT | Teacher–student KD |
|---|---:|---:|
| Predicted `out_of_scope` (TP) | 403 | 617 |
| Misclassified as an in-scope intent (FN) | 185 | 134 |
| Out-of-vocabulary `snake_case` hallucination | 412 | 249 |
| *In-scope queries misclassified as `out_of_scope` (FP, out of 4,500)* | *8* | *115* |
| *In-scope queries producing invalid output (out of 4,500)* | *86* | *72* |

### Diagnosis

- **Why SFT's raw OOS recall is low (and why `Raw invalid` triples from `val` to `test`):** On in-scope queries, SFT hallucinates only `1.91%` of the time (`86 / 4,500`). On OOS queries, it hallucinates `41.2%` of the time (`412 / 1,000`), inventing plausible new `snake_case` labels (`meaning_of_dream`, `how_to_play_blackjack`, `cat_food`) instead of emitting `out_of_scope`. Because OOS prevalence jumps 5.6× from `val` (`3.23%`) to `test` (`18.18%`), overall `Raw invalid` rises mechanically from `2.52%` to `9.05%`.
- **What offline KD changes:** Distilling from zero-shot Gemma 4 31B (`T = 2, alpha = 0.5`) reduces `OOS → in-scope` confusions by **27.6%** (`185 → 134`) and cuts raw hallucinations (`9.05% → 5.84%`). However, the unfine-tuned teacher also pushes probability mass toward `out_of_scope` on ambiguous in-scope queries (`115` FPs vs. `8` in SFT), costing `3.36` points of in-scope accuracy (`95.38% → 92.02%`) and `2.07` points of raw Macro-F1.
- **Why KD's raw OOS F1 rises from `val` (`68.22`) to `test` (`71.25`):** At a fixed ~2.5% in-scope FP rate, increasing the OOS-to-in-scope ratio from 1:30 (`val`) to 1:4.5 (`test`) raises OOS precision from `64.04%` to `84.29%` by Bayes' rule, offsetting the drop in OOS recall (`73.0% → 61.7%`).

## 5. Provenance & known caveats

| Run | Config | Model & revision | Training hardware / dtype | Test eval dtype | Split n |
|---|---|---|---|---|---:|
| Zero-shot | `configs/phase1_zero_shot.yaml` | `google/gemma-4-E2B-it` (`3e22461f...`) | None | 4-bit FP16 | 5,500 |
| QLoRA SFT | `configs/phase2_qlora_sft.yaml` | `google/gemma-4-E2B-it` (`3e22461f...`) | RTX 4070 Laptop / 4-bit FP16 | 4-bit FP16 | 5,500 |
| Teacher targets | `configs/teacher_logits_modal.yaml` | `google/gemma-4-31B-it` (`842da379...`) | Modal A100 80 GB / BF16 | — | 15,100 *(train)* |
| Teacher–student KD | `configs/distillation_qlora_gpu.yaml` + `configs/distillation_qlora_fp16_eval.yaml` | `google/gemma-4-E2B-it` (`3e22461f...`) | Modal L4 / 4-bit BF16 *(resumed from step 50)* | 4-bit FP16 | 5,500 |

### Known caveats

- **Precision & eval asymmetry:** SFT trained and evaluated in FP16; KD trained in BF16 (GPU-resident PLE) and evaluated in FP16 (CPU-offloaded PLE) to match SFT's test runtime. Re-running SFT in BF16 and evaluating both adapters in BF16 would cleanly isolate the loss objective.
- **Unfine-tuned teacher:** Gemma 4 31B was used zero-shot (with the full 151-label prompt) without measuring its standalone `val` accuracy. Its in-scope errors and OOS bias propagate into the student via the `0.5 * T² * KL` term.
- **Single hyperparameter point & adapter scope:** Both runs use `seed = 42`, `lr = 2e-4`, 3 epochs, and LoRA `r = 8` on `q_proj`/`v_proj` only (50 projections / 100 tensors on Gemma 4 E2B due to KV-shared layers). No `alpha`/`T`/LR sweep or all-linear LoRA ablation was run.
- **Constrained decoding & calibration:** Enforcing the 151-label vocabulary via trie/FSM decoding and calibrating OOS thresholding for prior shift remain the highest-leverage next steps.

See also: [experiment_protocol.md](../experiment_protocol.md) and [hardware_memory_profile.md](../hardware_memory_profile.md).
