"""Regression tests for common.chat_completion_anthropic.

These tests mock the anthropic client entirely — no real API calls are made,
no API key is required, and nothing here costs money.
"""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import anthropic

import common
from conversation import get_conv_template


def _make_conv(system_message="Você é um assistente útil.", user_message="Olá, tudo bem?"):
    conv = get_conv_template("chatgpt")
    conv.set_system_message(system_message)
    conv.append_message(conv.roles[0], user_message)
    conv.append_message(conv.roles[1], None)
    return conv


def _mock_response(text="resposta gerada", input_tokens=10, output_tokens=5):
    text_block = SimpleNamespace(type="text", text=text)
    usage_dict = {"input_tokens": input_tokens, "output_tokens": output_tokens}
    # Mimics the real anthropic.types.Usage pydantic object, which exposes
    # model_dump() — the code path this exercises.
    usage = SimpleNamespace(**usage_dict, model_dump=lambda: usage_dict)
    return SimpleNamespace(content=[text_block], usage=usage)


def test_system_message_extracted_to_top_level_param():
    conv = _make_conv(system_message="Você é um assistente jurídico.")

    client = MagicMock()
    client.messages.create.return_value = _mock_response()

    content, usage = common.chat_completion_anthropic(
        "claude-haiku-4-5", conv, temperature=0.7, max_tokens=100, client=client
    )

    assert content == "resposta gerada"
    _, kwargs = client.messages.create.call_args
    assert kwargs["system"] == "Você é um assistente jurídico."
    # The system message must not leak into the messages array.
    assert all(m["role"] != "system" for m in kwargs["messages"])
    assert kwargs["messages"] == [{"role": "user", "content": "Olá, tudo bem?"}]


def test_returns_content_usage_tuple_like_openai_path():
    conv = _make_conv()
    client = MagicMock()
    client.messages.create.return_value = _mock_response(
        text="ola", input_tokens=42, output_tokens=7
    )

    content, usage = common.chat_completion_anthropic(
        "claude-haiku-4-5", conv, temperature=0.5, max_tokens=100, client=client
    )

    assert content == "ola"
    assert usage == {"input_tokens": 42, "output_tokens": 7}


@pytest.mark.parametrize(
    "model",
    ["claude-opus-5", "claude-sonnet-5", "claude-opus-4-8", "claude-opus-4-7"],
)
def test_temperature_not_sent_for_models_that_reject_it(model):
    conv = _make_conv()
    client = MagicMock()
    client.messages.create.return_value = _mock_response()

    common.chat_completion_anthropic(
        model, conv, temperature=0.7, max_tokens=100, client=client
    )

    _, kwargs = client.messages.create.call_args
    assert "temperature" not in kwargs


@pytest.mark.parametrize(
    "model", ["claude-opus-4-6", "claude-sonnet-4-6", "claude-haiku-4-5"]
)
def test_temperature_sent_for_models_that_accept_it(model):
    conv = _make_conv()
    client = MagicMock()
    client.messages.create.return_value = _mock_response()

    common.chat_completion_anthropic(
        model, conv, temperature=0.7, max_tokens=100, client=client
    )

    _, kwargs = client.messages.create.call_args
    assert kwargs["temperature"] == 0.7


def test_thinking_and_effort_are_forwarded():
    conv = _make_conv()
    client = MagicMock()
    client.messages.create.return_value = _mock_response()

    common.chat_completion_anthropic(
        "claude-opus-5",
        conv,
        temperature=0.7,
        max_tokens=100,
        client=client,
        thinking="adaptive",
        effort="high",
    )

    _, kwargs = client.messages.create.call_args
    assert kwargs["thinking"] == {"type": "adaptive"}
    assert kwargs["output_config"] == {"effort": "high"}
    # budget_tokens must never be sent: it was removed and returns a 400.
    assert "budget_tokens" not in kwargs["thinking"]


def test_streaming_used_above_threshold_and_final_message_used():
    conv = _make_conv()
    client = MagicMock()

    stream_manager = MagicMock()
    stream_manager.__enter__.return_value.get_final_message.return_value = _mock_response(
        text="long answer"
    )
    client.messages.stream.return_value = stream_manager

    content, usage = common.chat_completion_anthropic(
        "claude-haiku-4-5",
        conv,
        temperature=0.7,
        max_tokens=common.ANTHROPIC_STREAMING_THRESHOLD + 1,
        client=client,
    )

    assert content == "long answer"
    client.messages.stream.assert_called_once()
    client.messages.create.assert_not_called()


def test_timeout_returns_api_timeout_output(monkeypatch):
    conv = _make_conv()
    client = MagicMock()
    client.messages.create.side_effect = anthropic.APITimeoutError(request=MagicMock())

    # Avoid sleeping through API_MAX_RETRY * API_RETRY_SLEEP seconds in a test.
    monkeypatch.setattr(common.time, "sleep", lambda _: None)

    content, usage = common.chat_completion_anthropic(
        "claude-haiku-4-5", conv, temperature=0.7, max_tokens=100, client=client
    )

    assert content == common.API_TIMEOUT_OUTPUT
    assert usage is None


def test_api_error_returns_api_error_output(monkeypatch):
    conv = _make_conv()
    client = MagicMock()
    mock_request = MagicMock()
    mock_response = MagicMock(status_code=429)
    client.messages.create.side_effect = anthropic.RateLimitError(
        message="rate limited", response=mock_response, body=None
    )

    monkeypatch.setattr(common.time, "sleep", lambda _: None)

    content, usage = common.chat_completion_anthropic(
        "claude-haiku-4-5", conv, temperature=0.7, max_tokens=100, client=client
    )

    assert content == common.API_ERROR_OUTPUT
    assert usage is None
