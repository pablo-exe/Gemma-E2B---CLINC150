# Evaluation Results & Error Analysis

Both fine-tuned **Gemma 4 E2B** setups (QLoRA SFT and offline Teacher–student KD) were trained with matched 4-bit BF16 all-linear QLoRA (`r = 16, alpha = 32`) on an NVIDIA L4, selected on the official CLINC150 **validation split** (3,100 examples: 3,000 in-scope + 100 OOS), and evaluated once on the **frozen official test split** (5,500 examples: 4,500 in-scope + 1,000 OOS). External Gemini baselines were evaluated zero-shot on the exact same frozen `test` split using the Phase 1 151-label prompt (`scripts/eval_gemini_api.py`).

## 1. Validation selection (`val`, n = 3,100)

Checkpoints were selected by validation Macro-F1 without consulting `test`.

| Setup | Epoch | Macro-F1 ↑ | Accuracy ↑ | In-scope Acc ↑ | OOS F1 ↑ | Raw Invalid ↓ |
|---|---|---:|---:|---:|---:|---:|
| Gemma 4 E2B — Zero-shot | — | 72.05 | 72.42 | 74.33 | 23.08 | 1.52% |
| Gemma 4 E2B — QLoRA SFT | 1 | 96.53 | 95.42 | 96.53 | 74.70 | 1.74% |
| Gemma 4 E2B — QLoRA SFT | 2 | 95.99 | 94.94 | 95.77 | 80.92 | 2.97% |
| Gemma 4 E2B — QLoRA SFT | 3 *(selected)* | **97.54** | **96.48** | **97.53** | 77.84 | 1.61% |
| Gemma 4 E2B — Teacher–student KD | 1 *(selected)* | 96.68 | 95.68 | 96.53 | 78.21 | **1.39%** |
| Gemma 4 E2B — Teacher–student KD | 2 | 95.92 | 94.97 | 95.70 | 80.66 | 2.71% |
| Gemma 4 E2B — Teacher–student KD | 3 | 96.19 | 95.29 | 95.77 | **82.23** | 2.65% |

*KD uses bounded Jensen–Shannon divergence (`jsd_beta = 0.5, alpha = 0.5, T = 2.0`) against cached Gemma 4 31B top-128 logits. Epoch 1 maximized validation Macro-F1 (`96.68`) and minimized invalid outputs (`1.39%`); later epochs traded in-scope precision for higher OOS recall (`81.0%` by epoch 3).*

## 2. Frozen test metrics — raw protocol (`test`, n = 5,500)

Under the [experiment protocol](../experiment_protocol.md), unparsed or out-of-vocabulary generations are counted as errors (`__invalid__`).

| Setup | Accuracy ↑ | In-scope Acc ↑ | Macro-F1 ↑ | OOS P ↑ | OOS R ↑ | OOS F1 ↑ | Raw Invalid ↓ | Input tok/q | Cost / 5.5k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gemma 4 E2B — Zero-shot | 61.49 | 72.24 | 66.95 | 95.62 | 13.10 | 23.04 | 3.84% | ~810 | $0 *(local)* |
| Gemini 3.5 Flash-Lite *(`minimal`)* | 88.67 | 91.49 | 89.90 | 91.57 | 76.00 | 83.06 | 0.07% | 811 | $1.38 *(std)* |
| Gemma 4 E2B — QLoRA SFT | 88.38 | 96.07 | 94.50 | **98.90** | 53.80 | 69.69 | 6.09% | **~35** | $0 *(local)* |
| Gemma 4 E2B — Teacher–student KD | 89.80 | 95.20 | 94.04 | 98.20 | 65.50 | 78.58 | 4.42% | **~35** | $0 *(local)* |
| Gemini 4 Hydrogen *(`low`, Batch)* | 95.25 | 95.76 | 95.86 | 90.64 | **93.00** | 91.81 | 0.02% | 849 *(+71 th)* | $5.05 *(batch)* |
| Gemini Helium *(`minimal`, Batch)* | **96.53** | **97.44** | **97.09** | 95.36 | 92.40 | **93.85** | **0.00%** | 850 | $3.59 *(batch)* |

*Local L4 test inference took `4m 08s` (`22.1 ex/s`) for SFT and `4m 01s` (`22.8 ex/s`) for KD. Online `Gemini 3.5 Flash-Lite` took `9m 03s` (`10.1 ex/s`, 16 concurrent workers). Batch runtimes (`5m 14s` Helium, `6m 47s` Hydrogen) reflect Vertex queue latency rather than online throughput.*

## 3. Post-hoc closed-set fallback (`--fallback-invalid-to-oos`)

Most invalid 2B outputs occur on OOS queries (`263 / 335` for SFT, `172 / 243` for KD). As a post-hoc sensitivity check, mapping unparsed outputs to `out_of_scope` closes the 151-label output space across all models while keeping `Raw Invalid` visible.

> **Metric note:** Mapping `__invalid__ → out_of_scope` leaves `In-scope Acc` identical for every model. It converts OOS hallucinations into `out_of_scope` true positives and in-scope hallucinations into `out_of_scope` false positives — lowering raw OOS precision (`98.90% → 91.13%` for SFT; `98.20% → 90.88%` for KD) while raising Accuracy (`+4.78` / `+3.13` pp) and OOS F1 (`+15.57` / `+8.02` pts). API baselines are unchanged (`0–4` invalid outputs). Because this rule was motivated by inspecting error patterns, Table 2 remains the primary protocol result and Table 3 is post-hoc analysis.

| Setup | Accuracy ↑ | In-scope Acc ↑ | Macro-F1 ↑ | OOS P ↑ | OOS R ↑ | OOS F1 ↑ | Raw Invalid ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma 4 E2B — Zero-shot | 64.24 | 72.24 | 67.07 | 81.03 | 28.20 | 41.84 | 3.84% |
| Gemini 3.5 Flash-Lite *(`minimal`)* | 88.67 | 91.49 | 89.90 | 91.13 | 76.00 | 82.88 | 0.07% |
| Gemma 4 E2B — QLoRA SFT | 93.16 | 96.07 | 94.61 | 91.13 | 80.10 | 85.26 | 6.09% |
| Gemma 4 E2B — Teacher–student KD | 92.93 | 95.20 | 94.09 | 90.88 | 82.70 | 86.60 | 4.42% |
| Gemini 4 Hydrogen *(`low`, Batch)* | 95.27 | 95.76 | 95.86 | 90.64 | **93.10** | 91.86 | 0.02% |
| Gemini Helium *(`minimal`, Batch)* | **96.53** | **97.44** | **97.09** | **95.36** | 92.40 | **93.85** | **0.00%** |

## 4. OOS error analysis (raw outputs on `test`)

| Outcome on `test` (n = 5,500) | QLoRA SFT | Teacher–student KD | Flash-Lite | Hydrogen | Helium |
|---|---:|---:|---:|---:|---:|
| OOS predicted `out_of_scope` (TP, /1,000) | 538 | 655 | 760 | **930** | 924 |
| OOS misclassified as in-scope (FN, /1,000) | 199 | 173 | 240 | **69** | 76 |
| OOS hallucinated OOV label (`/1,000`) | 263 | 172 | **0** | 1 | **0** |
| *In-scope misclassified as `out_of_scope` (FP, /4,500)* | ***6*** | *12* | *70* | *96* | *45* |
| *In-scope hallucinated OOV label (`/4,500`)* | *72* | *71* | *4* | ***0*** | ***0*** |

### Diagnosis

- **Why 2B SFT lags on raw OOS recall despite 98.9% precision:** On in-scope queries, SFT hallucinates only `1.60%` of the time (`72 / 4,500`). On OOS queries, it invents plausible `snake_case` labels `26.3%` of the time (`263 / 1,000`) instead of emitting `out_of_scope`. Because OOS prevalence jumps 5.6× from `val` (`3.23%`) to `test` (`18.18%`) — and 27.5× from `train` (`0.66%`) — raw invalid rate climbs mechanically from `1.61%` (`val`) to `6.09%` (`test`).
- **What bounded JSD KD fixes over SFT:** Switching from forward KL to symmetric JSD (`jsd_beta = 0.5, alpha = 0.5`) cuts OOS hallucinations by **34.6%** (`263 → 172`) and `OOS → in-scope` confusions by **13.1%** (`199 → 173`), raising raw OOS F1 by **`+8.89` pts** (`69.69 → 78.58`) and raw overall accuracy by **`+1.42` pp** (`88.38% → 89.80%`) while keeping in-scope false positives near zero (`12` vs `6` in SFT).
- **Reading the SOTA frontier (`Flash-Lite` / `Hydrogen` / `Helium`):** Passing all 151 labels in the prompt eliminates OOV hallucinations (`0.00–0.07%` invalid) at the cost of ~23–24× more input tokens per query (`811–850` vs `~35`). `Gemini 4 Hydrogen` (`thinking=LOW`, `71` avg thought tokens) over-triggers `out_of_scope` on valid intents (`96` FPs, `90.64%` OOS precision), leaving its in-scope accuracy (`95.76%`) slightly below 2B SFT (`96.07%`). `Gemini Helium` (`thinking=MINIMAL`, `0` thought tokens) dominates both quality and cost (`97.44%` in-scope, `93.85` OOS F1, `$3.59` Batch).
- **What closes the remaining 2B → Helium gap:** Enforcing the 151-label vocabulary via trie/FSM constrained decoding eliminates the `72` in-scope and `263` OOS hallucinations directly, putting SFT near `~97%` in-scope. Closing the remaining `173–199` `OOS → in-scope` confusions requires OOS threshold calibration (trading part of the `98.2–98.9%` OOS precision surplus for recall under prior shift).

## 5. Provenance & known caveats

| Run | Config / Script | Model & revision | Hardware / Mode | Dtype / Thinking | Split n |
|---|---|---|---|---|---:|
| Zero-shot | `configs/phase1_zero_shot.yaml` | `google/gemma-4-E2B-it` (`3e22461f...`) | Local GPU | 4-bit FP16 | 5,500 |
| QLoRA SFT | `configs/phase2_qlora_sft_v2.yaml` | `google/gemma-4-E2B-it` (`3e22461f...`) | Colab NVIDIA L4 (`36m 48s`) | 4-bit BF16, all-linear `r=16` | 5,500 |
| Teacher targets | `configs/teacher_logits_modal.yaml` | `google/gemma-4-31B-it` (`842da379...`) | Modal A100 80 GB | BF16, top-128, `T=2` | 15,100 *(train)* |
| Teacher–student KD | `configs/distillation_qlora_v2.yaml` | `google/gemma-4-E2B-it` (`3e22461f...`) | Colab NVIDIA L4 (`37m 25s`) | 4-bit BF16, all-linear `r=16`, `JSD_0.5` | 5,500 |
| Gemini 3.5 Flash-Lite | `scripts/eval_gemini_api.py run` | `gemini-3.5-flash-lite` | Vertex Express (`16` workers) | `thinking=MINIMAL`, `max_out=256` | 5,500 |
| Gemini 4 Hydrogen | `scripts/eval_gemini_api.py batch-submit` | `gemini-4-hydrogen` | Vertex Batch (`global`, -50%) | `thinking=LOW`, `max_out=512` | 5,500 |
| Gemini Helium | `scripts/eval_gemini_api.py batch-submit` | `gemini-helium` | Vertex Batch (`global`, -50%) | `thinking=MINIMAL`, `max_out=256` | 5,500 |

### Known caveats

- **Unfine-tuned teacher:** Gemma 4 31B logits were extracted zero-shot (with the 151-label prompt) without fine-tuning the teacher on CLINC150; JSD prevents the teacher's OOS over-triggering from hurting in-scope precision, but a fine-tuned teacher would likely raise the KD ceiling further.
- **Single seed & hyperparameter point:** Both L4 runs use `seed = 42`, `lr = 1e-4` (cosine), `batch_size = 16`, 3 epochs, and all-linear LoRA (`24.16 M` trainable params). No multi-seed variance or `alpha`/`T` sweep was run.
- **Prompt asymmetry between 2B fine-tuned and API zero-shot:** Fine-tuned 2B models absorb the 151-label schema into weights (`~35` input tokens/query) and generate freely without constrained decoding; Gemini baselines receive the full 151-label list in every prompt (`811–850` input tokens/query, below Gemini 3+'s 4,096-token context caching minimum).

See also: [experiment_protocol.md](../experiment_protocol.md) and [hardware_memory_profile.md](../hardware_memory_profile.md).
