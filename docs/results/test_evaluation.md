# Frozen Test Split Evaluation & Error Analysis

All three **Gemma 4 E2B** setups are evaluated on the **frozen official CLINC150 test split** (5,500 examples: 4,500 in-scope + 1,000 OOS) using matched 4-bit FP16 inference.

## 1. Closed-set evaluation (`__invalid__ → out_of_scope`)

Mapping out-of-vocabulary generations to `out_of_scope` closes the 151-class label set (preventing `__invalid__` predictions from artificially inflating Macro-F1 by omitting false positives) while preserving `Raw invalid` to expose unparsed label hallucinations.

| Setup | Split | Macro-F1 ↑ | Accuracy ↑ | In-scope acc ↑ | OOS P ↑ | OOS R ↑ | OOS F1 ↑ | Raw invalid ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma 4 E2B — Zero-shot | Test (5,500) | 67.07 | 64.24 | 72.24 | 81.03 | 28.20 | 41.84 | 3.84% |
| Gemma 4 E2B — QLoRA SFT | Test (5,500) | **94.50** | **92.85** | **95.38** | **89.66** | 81.50 | **85.39** | 9.05% |
| Gemma 4 E2B — Teacher–student KD | Test (5,500) | 92.32 | 91.04 | 92.02 | 82.24 | **86.60** | 84.36 | **5.84%** |
| Luna low *(frontier ref.)* | Test subset (1,000) | 52.45 | 56.70 | 48.64 | — | — | 48.60 | **0.00%** |
| Luna max *(frontier ref.)* | Test subset (1,000) | 89.78 | 93.20 | 93.32 | — | — | 91.05 | **0.00%** |
| Sol 6.1 low *(frontier ref.)* | Test subset (1,000) | 96.11 | **97.10** | 97.65 | 95.29 | 94.79 | 95.04 | **0.00%** |

*The three frontier references come from a separate 1,000-example test subset (19.2% OOS vs. 18.2% in full test), so treat them as a reference point rather than a shared leaderboard.*

## 2. Raw test metrics (before `__invalid__ → out_of_scope` fallback)

| Setup | Split | Macro-F1 ↑ | Accuracy ↑ | In-scope acc ↑ | OOS P ↑ | OOS R ↑ | OOS F1 ↑ | Raw invalid ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma 4 E2B — Zero-shot | Test (5,500) | 66.95 | 61.49 | 72.24 | 95.62 | 13.10 | 23.04 | 3.84% |
| Gemma 4 E2B — QLoRA SFT | Test (5,500) | **94.31** | 85.36 | **95.38** | **98.05** | 40.30 | 57.12 | 9.05% |
| Gemma 4 E2B — Teacher–student KD | Test (5,500) | 92.24 | **86.51** | 92.02 | 84.29 | **61.70** | **71.25** | **5.84%** |

## 3. OOS error analysis

### Breakdown on the 1,000 test OOS queries (raw outputs)

| Outcome on OOS queries (n = 1,000) | QLoRA SFT | Teacher–student KD |
|---|---:|---:|
| Predicted `out_of_scope` (correct) | 403 | 617 |
| Misclassified as an in-scope intent | 185 | 134 |
| Out-of-vocabulary `snake_case` hallucination | 412 | 249 |
| *In-scope queries misclassified as `out_of_scope` (FP)* | *8* | *115* |

### Diagnosis

- **What actually causes SFT's raw OOS gap:** On the 1,000 test OOS queries, raw QLoRA SFT gets `403` right, maps only `185` to an in-scope intent, and produces **`412` out-of-vocabulary `snake_case` hallucinations** (e.g., `meaning_of_dream`, `how_to_play_blackjack`, `cat_food`) — while producing only `8` in-scope false positives (`98.05%` OOS precision). Because `out_of_scope` is only 0.66% of train (100/15,100) and decoding is unconstrained, SFT invents plausible new intent names instead of emitting `out_of_scope`. Mapping invalid outputs to `out_of_scope` recovers that signal with zero retraining (`57.12` → `85.39` OOS F1, `85.36%` → `92.85%` accuracy), approaching `Luna max` (`93.20%` accuracy).
- **What offline KD actually changes:** Distilling from Gemma 4 31B (`T = 2, alpha = 0.5`) genuinely reduces `OOS → in-scope` overconfidence by **27.6%** (`185` → `134`), cuts raw label hallucinations (`9.05%` → `5.84%`), and achieves the highest OOS recall (`61.7%` raw / `86.6%` with fallback). However, the softer objective over-triggers `out_of_scope` on in-scope queries (`115` false positives vs. `8` in SFT), costing `3.36` points of in-scope accuracy (`95.38%` → `92.02%`) and `2.18` points of Macro-F1.
- **Handling CLINC150's OOS prior shift:** CLINC150 intentionally shifts OOS prevalence across splits (`0.66%` train → `3.23%` val → `18.18%` test). Training on the balanced 151-class split keeps optimization stable; compensating for the test/production prior shift is best done post-training via inference-time calibration rather than distorting the training set.

## 4. Known caveats & planned next iteration

- **Constrained decoding & inference-time calibration:** Restrict decoding to the 151 valid labels (trie/FSM) and tune sequence-probability thresholding / logit adjustment on validation to address the OOS prior shift directly without retraining.
- **Matched training precision:** SFT trained in FP16 while KD trained in BF16 (both were evaluated in matched FP16 on `test`). Re-running QLoRA SFT in BF16 on the same hardware will cleanly isolate distillation during training.
- **Synthetic hard-negative OOS data & preference optimization:** Target the remaining `185` (SFT) / `134` (KD) `OOS → in-scope` confusions via near-domain hard-negative OOS generation or DPO pairs `(prompt, chosen="out_of_scope", rejected=confused_intent)`.

See also: [experiment_protocol.md](../experiment_protocol.md) for the evaluation contract and [hardware_memory_profile.md](../hardware_memory_profile.md) for the QLoRA VRAM profile.
