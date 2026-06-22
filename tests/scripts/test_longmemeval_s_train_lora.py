from scripts.longmemeval_s_train_lora import encode_example_ids


class FakeChatTokenizer:
    def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=False):
        assert tokenize is False
        rendered = ""
        for message in messages:
            rendered += f"<{message['role']}>{message['content']}</{message['role']}>"
        if add_generation_prompt:
            rendered += "<assistant>"
        return rendered

    def __call__(self, text, *, add_special_tokens=False):
        assert add_special_tokens is False
        return {"input_ids": [ord(char) for char in text]}


def _decode(ids):
    return "".join(chr(item) for item in ids)


def test_encode_example_ids_preserves_answer_when_prompt_is_truncated():
    tokenizer = FakeChatTokenizer()
    row = {
        "question_id": "q-long",
        "messages": [
            {"role": "system", "content": "SYSTEM-PREFIX"},
            {"role": "user", "content": "A" * 300 + " PROMPT-TAIL"},
            {"role": "assistant", "content": "TARGET-ANSWER"},
        ],
    }

    encoded = encode_example_ids(
        tokenizer,
        row,
        max_seq_len=80,
        prompt_head_tokens=40,
    )

    input_text = _decode(encoded["input_ids"])
    target_text = _decode([item for item in encoded["labels"] if item != -100])

    assert "SYSTEM-PREFIX" in input_text
    assert "TAIL" in input_text
    assert "TARGET-ANSWER" in input_text
    assert "TARGET-ANSWER" in target_text
    assert encoded["labels"][-len(target_text) :] == [ord(char) for char in target_text]
    assert all(label == -100 for label in encoded["labels"][: -len(target_text)])


def test_encode_example_ids_keeps_target_tail_if_answer_exceeds_budget():
    tokenizer = FakeChatTokenizer()
    row = {
        "question_id": "q-long-answer",
        "messages": [
            {"role": "system", "content": "SYSTEM"},
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "ANSWER-" + "B" * 120},
        ],
    }

    encoded = encode_example_ids(
        tokenizer,
        row,
        max_seq_len=32,
        prompt_head_tokens=8,
    )

    assert len(encoded["input_ids"]) == 32
    assert encoded["labels"] == encoded["input_ids"]
    assert _decode(encoded["input_ids"]).endswith("</assistant>")
