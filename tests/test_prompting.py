import pytest

from gemma_clinc.prompting import (
    build_messages,
    build_sft_messages,
    encode_gold,
    parse_prediction,
    response_token_span,
)

LABELS = ["card_arrival", "cash_withdrawal", "out_of_scope"]


def test_build_messages_contains_query_and_every_label():
    messages = build_messages("Where is my card?", LABELS, "Choose one label.")

    assert messages[0] == {"role": "system", "content": "Choose one label."}
    assert "Where is my card?" in messages[1]["content"]
    assert all(label in messages[1]["content"] for label in LABELS)


def test_parse_prediction_accepts_exact_and_normalized_label():
    assert parse_prediction("card_arrival", LABELS) == "card_arrival"
    assert parse_prediction(" `Card-Arrival`. ", LABELS) == "card_arrival"
    assert parse_prediction("cash withdrawal", LABELS) == "cash_withdrawal"


def test_parse_prediction_rejects_unknown_wrappers_or_prose():
    assert parse_prediction("something_else", LABELS) is None
    assert parse_prediction("Intent: cash_withdrawal.", LABELS) is None
    assert parse_prediction("card_arrival or cash_withdrawal", LABELS) is None
    assert parse_prediction("please check card_arrival now", LABELS) is None


def test_build_sft_messages_contains_system_and_raw_query():
    messages = build_sft_messages("where is my card", "Classify")

    assert messages == [
        {"role": "system", "content": "Classify"},
        {"role": "user", "content": "where is my card"},
    ]


def test_encode_gold_preserves_actual_generation_prefix():
    class Tokenizer:
        def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
            if add_generation_prompt:
                return "user<prompt><empty_thought>"
            return "user<prompt>" + messages[-1]["content"] + "<end>"

        def __call__(self, text, **kwargs):
            return {"input_ids": list(text.encode())}

    ids, start = encode_gold(Tokenizer(), [{"role": "user", "content": "user"}], "gold")
    assert bytes(ids[:start]).decode() == "user<prompt><empty_thought>"
    assert bytes(ids[start:]).decode() == "gold<end>"


def test_response_token_span_accepts_exact_prompt_prefix():
    assert response_token_span([1, 2, 3], [1, 2, 3, 7, 8]) == (3, 5)


@pytest.mark.parametrize("full_ids", [[1, 9, 3, 7], [1, 2, 3]])
def test_response_token_span_rejects_invalid_training_sequence(full_ids):
    with pytest.raises(ValueError):
        response_token_span([1, 2, 3], full_ids)
