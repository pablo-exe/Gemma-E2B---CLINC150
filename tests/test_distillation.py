import json

import numpy as np
import pytest
import torch

from gemma_clinc.distillation import (
    assert_tokenizers_match,
    grouped_kd_loss,
    save_example,
    sparse_distribution,
    validate_config,
    verify_example,
    verify_run,
)
from gemma_clinc.io import sha256, write_json


def test_sparse_distribution_preserves_tail_and_temperature():
    logits = torch.tensor([[4.0, 2.0, 1.0, -1.0], [50.0, 1.0, 0.0, -20.0]])
    result = sparse_distribution(logits, 2, 2.0)
    full = (logits.double() / 2).softmax(-1).numpy()
    ids = result["topk_ids"]
    top = np.take_along_axis(full, ids, axis=-1)
    np.testing.assert_allclose(np.exp(result["topk_log_probs"]), top, rtol=2e-6)
    mask = np.ones_like(full, dtype=bool)
    np.put_along_axis(mask, ids, False, axis=-1)
    np.testing.assert_allclose(np.exp(result["tail_log_prob"]), (full * mask).sum(-1), rtol=3e-6)


def test_test_split_is_rejected():
    with pytest.raises(ValueError, match="train split"):
        validate_config({"dataset": {"split": "test"}})


def test_token_id_mismatch_is_rejected():
    class Tokenizer:
        all_special_tokens = ["eos"]

        def __init__(self, vocab):
            self.vocab = vocab

        def get_vocab(self):
            return self.vocab

    with pytest.raises(ValueError, match="vocabularies differ"):
        assert_tokenizers_match(Tokenizer({"a": 1}), Tokenizer({"a": 2}))


def test_atomic_artifact_verification_and_corruption(tmp_path):
    samples = tmp_path / "samples"
    samples.mkdir()
    path = samples / "train-00000.npz"
    metadata = {"example": {"id": "train-00000"}, "run_hash": "abc"}
    arrays = {
        "teacher_input_ids": np.array([1, 2, 3]),
        "student_input_ids": np.array([4, 3]),
        "teacher_target_positions": np.array([2]),
        "student_target_positions": np.array([1]),
        "target_ids": np.array([3]),
        "topk_ids": np.array([[3, 4]]),
        "topk_log_probs": np.log(np.array([[0.5, 0.3]], dtype=np.float32)),
        "tail_log_prob": np.log(np.array([0.2], dtype=np.float32)),
    }
    save_example(path, arrays, metadata)
    assert verify_example(path, metadata) == metadata
    assert not path.with_suffix(".npz.tmp").exists()
    with pytest.raises(ValueError, match="metadata mismatch"):
        verify_example(path, {"other": 1})
    write_json(tmp_path / "manifest.json", {"expected_examples": 1})
    write_json(tmp_path / "summary.json", {"complete": True, "completed": 1})
    (tmp_path / "examples.jsonl").write_text(
        json.dumps({"id": "train-00000", "sha256": sha256(path)}) + "\n"
    )
    verify_run(tmp_path)
    with path.open("ab") as handle:
        handle.write(b"corruption")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        verify_run(tmp_path)


def test_wrong_causal_alignment_is_rejected(tmp_path):
    arrays = {
        "teacher_input_ids": np.array([1, 2]),
        "student_input_ids": np.array([1, 2]),
        "teacher_target_positions": np.array([0]),
        "student_target_positions": np.array([1]),
        "target_ids": np.array([2]),
        "topk_ids": np.array([[2]]),
        "topk_log_probs": np.log(np.array([[0.8]])),
        "tail_log_prob": np.log(np.array([0.2])),
    }
    path = tmp_path / "bad.npz"
    save_example(path, arrays, {})
    with pytest.raises(ValueError, match="alignment mismatch"):
        verify_example(path)


def test_grouped_kl_matches_analytic_distribution_and_has_gradients():
    student = torch.tensor([[0.4, 0.3, 0.2, 0.1]], dtype=torch.float32)
    logits = student.log().requires_grad_()
    ids = torch.tensor([[0, 2]])
    teacher_top = torch.tensor([[0.6, 0.1]])
    teacher_tail = torch.tensor([0.3])
    loss = grouped_kd_loss(logits, ids, teacher_top.log(), teacher_tail.log(), 1)
    expected = 0.6 * np.log(0.6 / 0.4) + 0.1 * np.log(0.1 / 0.2) + 0.3 * np.log(0.3 / 0.4)
    assert loss.item() == pytest.approx(expected, abs=1e-6)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0


def test_grouped_reverse_kl_matches_analytic_distribution_and_has_gradients():
    student = torch.tensor([[0.4, 0.3, 0.2, 0.1]], dtype=torch.float32)
    logits = student.log().requires_grad_()
    ids = torch.tensor([[0, 2]])
    teacher_top = torch.tensor([[0.6, 0.1]])
    teacher_tail = torch.tensor([0.3])
    loss = grouped_kd_loss(logits, ids, teacher_top.log(), teacher_tail.log(), 1, jsd_beta=0.0)
    expected = 0.4 * np.log(0.4 / 0.6) + 0.2 * np.log(0.2 / 0.1) + 0.4 * np.log(0.4 / 0.3)
    assert loss.item() == pytest.approx(expected, abs=1e-6)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0


def test_grouped_jsd_matches_analytic_distribution_and_is_symmetric():
    p = np.array([0.6, 0.1, 0.3], dtype=np.float64)
    q = np.array([0.4, 0.2, 0.4], dtype=np.float64)
    m = 0.5 * p + 0.5 * q
    expected = float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))

    student = torch.tensor([[0.4, 0.3, 0.2, 0.1]], dtype=torch.float32)
    logits = student.log().requires_grad_()
    ids = torch.tensor([[0, 2]])
    loss = grouped_kd_loss(
        logits,
        ids,
        torch.tensor([[0.6, 0.1]]).log(),
        torch.tensor([0.3]).log(),
        1,
        jsd_beta=0.5,
    )
    assert loss.item() == pytest.approx(expected, abs=1e-6)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0

    swapped_logits = torch.tensor([[0.6, 0.2, 0.1, 0.1]], dtype=torch.float32).log()
    swapped_loss = grouped_kd_loss(
        swapped_logits,
        ids,
        torch.tensor([[0.4, 0.2]]).log(),
        torch.tensor([0.4]).log(),
        1,
        jsd_beta=0.5,
    )
    assert swapped_loss.item() == pytest.approx(loss.item(), abs=1e-6)


@pytest.mark.parametrize("jsd_beta", [1.0, 0.5, 0.0])
def test_matching_distributions_have_zero_divergence_at_temperature_two(jsd_beta):
    logits = torch.tensor([[6.0, 3.0, 1.0, -2.0]], requires_grad=True)
    probabilities = (logits.detach() / 2).softmax(-1)
    ids = torch.tensor([[0, 1]])
    top = probabilities[:, :2]
    tail = probabilities[:, 2:].sum(-1)
    loss = grouped_kd_loss(logits, ids, top.log(), tail.log(), 2, jsd_beta=jsd_beta)
    assert loss.item() == pytest.approx(0, abs=1e-6)
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits), atol=1e-6, rtol=0)


@pytest.mark.parametrize("jsd_beta", [1.0, 0.5, 0.0])
def test_tail_remains_finite_when_top_probability_rounds_to_one(jsd_beta):
    logits = torch.tensor([[50.0, 0.0, -1.0]], requires_grad=True)
    loss = grouped_kd_loss(
        logits,
        torch.tensor([[0]]),
        torch.tensor([[0.8]]).log(),
        torch.tensor([0.2]).log(),
        1,
        jsd_beta=jsd_beta,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_rejects_temperature_or_alignment_mismatch():
    with pytest.raises(ValueError, match="temperature"):
        grouped_kd_loss(
            torch.ones(1, 4),
            torch.zeros(1, 1, dtype=torch.long),
            torch.zeros(1, 1),
            torch.zeros(1),
            0,
        )
    with pytest.raises(ValueError, match="positions differ"):
        grouped_kd_loss(
            torch.ones(2, 4),
            torch.zeros(1, 1, dtype=torch.long),
            torch.zeros(1, 1),
            torch.zeros(1),
            2,
        )


@pytest.mark.parametrize("bad_beta", [-0.1, 1.1, float("nan"), float("inf")])
def test_rejects_invalid_jsd_beta(bad_beta):
    with pytest.raises(ValueError, match="jsd_beta"):
        grouped_kd_loss(
            torch.ones(1, 4),
            torch.zeros(1, 1, dtype=torch.long),
            torch.zeros(1, 1),
            torch.zeros(1),
            2,
            jsd_beta=bad_beta,
        )
