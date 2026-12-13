# Experiment protocol

This document is the evaluation contract for the project. Changes to it require explicit justification in a pull request.

## Research question

Can response-based knowledge distillation improve Gemma 4 E2B on fine-grained intent classification and out-of-scope detection beyond ordinary supervised fine-tuning?

## Dataset partitions

The official CLINC150 full split is used without modification:

| Partition | In-scope | OOS | Permitted use |
|---|---:|---:|---|
| Train | 15,000 | 100 | Training and synthetic-data seeding |
| Validation | 3,000 | 100 | Model selection and prompt development |
| Test | 4,500 | 1,000 | Final evaluation only |

No test utterance may be included in a teacher prompt, synthetic-data prompt, training set or few-shot demonstration. The original order and labels are retained.

## Phase 1: zero-shot baseline

The instruction-tuned student receives:

1. A fixed system instruction.
2. The complete alphabetically sorted label vocabulary.
3. One user utterance.

Generation is greedy with thinking disabled. The parser accepts an exact known label, an `intent:`/`label:` wrapper, or a single unambiguous label match. Unknown, empty and multi-label generations are counted as invalid predictions and therefore as errors.

The baseline uses no CLINC150 demonstrations, descriptions or teacher outputs.

## Phase 2: supervised QLoRA baseline

The student is trained only on the official train partition. Each example uses a
compact system instruction, the original utterance and the gold intent as the
assistant response. The complete label list is not repeated in every training
prompt; learning that mapping is the purpose of supervised adaptation.

The loss covers only assistant response tokens, including the turn terminator.
Prompt and user tokens are context and never targets. The selected configuration
uses NF4 double quantization, LoRA rank 8 on text-language `q_proj` and `v_proj`,
micro-batch size 1, gradient accumulation 16, learning rate 2e-4, linear decay
with 3% warmup and three epochs. The PLE remains in system RAM and unused audio
and vision towers are removed.

An adapter is saved after each epoch. Checkpoint selection uses validation
macro-F1; validation predictions and raw generations are retained. The test split
must not be evaluated until the Phase 2 configuration and best checkpoint are
frozen. Pilot limits are deterministic and stratified across labels.

## Metrics

The primary metric is macro-F1 over the 151 expected classes. Secondary metrics are:

- Overall accuracy.
- In-scope accuracy over the 150 known intents.
- Binary OOS precision, recall and F1.
- Invalid-output rate.
- Top 20 ordered confusion pairs.

Raw metrics (counting unparsed generations as errors) are primary. Optional closed-set evaluation (`--fallback-invalid-to-oos`, mapping unparsed outputs to `out_of_scope`) is reported only as a secondary diagnostic alongside the raw invalid-output rate.

Every reported score must identify the Git commit, configuration file, model revision when available, and number of evaluated examples.

## Phase 3: offline teacher–student distillation

The student (`google/gemma-4-E2B-it`, fresh QLoRA adapter) is trained on the official train partition using offline sparse teacher targets extracted from `google/gemma-4-31B-it` (BF16, top-128 log-probabilities + residual tail mass at temperature `T = 2`). The response-only objective combines gold cross-entropy and grouped forward KL divergence (`0.5 * CE + 0.5 * T² * KL`), with checkpoint selection on validation macro-F1. Test examples are excluded from teacher extraction and training.
