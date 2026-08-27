"""Regression tests for common.chat_completion_anthropic.

These tests mock the anthropic client entirely — no real API calls are made,
no API key is required, and nothing here costs money.
"""
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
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


def _status_error(cls, status_code, message="error"):
    """Build a real anthropic status-error instance (not a mock) so
    error.status_code reflects the actual SDK behavior we depend on."""
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(status_code, request=request)
    return cls(message, response=response, body=None)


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


def test_rate_limit_retries_then_fails_with_api_error_output(monkeypatch):
    """429 is transient and should be retried API_MAX_RETRY times, unlike a
    deterministic 4xx (see test_bad_request_fails_fast_without_retry)."""
    conv = _make_conv()
    client = MagicMock()
    client.messages.create.side_effect = _status_error(anthropic.RateLimitError, 429)

    monkeypatch.setattr(common.time, "sleep", lambda _: None)

    content, usage = common.chat_completion_anthropic(
        "claude-haiku-4-5", conv, temperature=0.7, max_tokens=100, client=client
    )

    assert content == common.API_ERROR_OUTPUT
    assert usage is None
    assert client.messages.create.call_count == common.API_MAX_RETRY


def test_temperature_not_sent_for_unknown_future_model():
    """A model id this harness doesn't recognize yet must default to NOT
    sending temperature — the opposite default silently 400s every future
    Claude release until someone updates an allowlist (regression for finding
    #1: closed allowlist defeats the purpose of adding new models)."""
    conv = _make_conv()
    client = MagicMock()
    client.messages.create.return_value = _mock_response()

    common.chat_completion_anthropic(
        "claude-some-future-model-9", conv, temperature=0.7, max_tokens=100, client=client
    )

    _, kwargs = client.messages.create.call_args
    assert "temperature" not in kwargs


def test_bad_request_fails_fast_without_retry(monkeypatch):
    """A 400 is deterministic: retrying API_MAX_RETRY times with
    API_RETRY_SLEEP between attempts would burn ~160s per question for
    nothing. This is the test that proves the fix for finding #1 — without
    it, a BadRequestError (subclass of APIStatusError) would silently be
    caught by a broad except and retried 16 times."""
    conv = _make_conv()
    client = MagicMock()
    client.messages.create.side_effect = _status_error(anthropic.BadRequestError, 400)

    sleep_calls = []
    monkeypatch.setattr(common.time, "sleep", lambda s: sleep_calls.append(s))

    content, usage = common.chat_completion_anthropic(
        "claude-haiku-4-5", conv, temperature=0.7, max_tokens=100, client=client
    )

    assert content == common.API_ERROR_OUTPUT
    assert usage is None
    assert client.messages.create.call_count == 1
    assert sleep_calls == []


def test_no_system_message_omits_system_param():
    """A conversation without a system message must not send `system` at
    all (regression for finding #3)."""
    conv = get_conv_template("chatgpt")
    conv.set_system_message("")
    conv.append_message(conv.roles[0], "Olá")
    conv.append_message(conv.roles[1], None)

    client = MagicMock()
    client.messages.create.return_value = _mock_response()

    common.chat_completion_anthropic(
        "claude-haiku-4-5", conv, temperature=0.7, max_tokens=100, client=client
    )

    _, kwargs = client.messages.create.call_args
    assert "system" not in kwargs
    assert kwargs["messages"] == [{"role": "user", "content": "Olá"}]


def test_api_dict_overrides_shared_client():
    """Passing both a shared client and api_dict must actually apply the
    override instead of silently ignoring api_dict (regression for finding
    #2)."""
    conv = _make_conv()
    client = MagicMock()
    client.messages.create.return_value = _mock_response()

    common.chat_completion_anthropic(
        "claude-haiku-4-5",
        conv,
        temperature=0.7,
        max_tokens=100,
        api_dict={"api_base": "https://proxy.example.com", "api_key": "override-key"},
        client=client,
    )

    assert client.base_url == "https://proxy.example.com"
    assert client.api_key == "override-key"
