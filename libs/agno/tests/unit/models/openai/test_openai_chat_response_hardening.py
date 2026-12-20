"""Regression tests for vendor-neutral HTTP-200 error and empty-choices handling in OpenAIChat / OpenAILike."""

import json
from typing import Any, Dict

import httpx
import pytest
from openai import AsyncOpenAI, OpenAI
from openai.types.chat import ChatCompletionChunk

from agno.exceptions import (
    ContextWindowExceededError,
    ModelAuthenticationError,
    ModelProviderError,
    ModelRateLimitError,
)
from agno.models.message import Message
from agno.models.openai.chat import OpenAIChat
from agno.models.openai.like import OpenAILike


def _make_json_transport(payload: Dict[str, Any]) -> httpx.MockTransport:
    def handle(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    return httpx.MockTransport(handle)


def _make_sse_transport(*events: Dict[str, Any]) -> httpx.MockTransport:
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"

    def handle(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    return httpx.MockTransport(handle)


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("model_class", [OpenAIChat, OpenAILike])
async def test_http_200_error_dict_raises_model_provider_error(mode, model_class):
    transport = _make_json_transport({"error": {"message": "Upstream bad gateway", "code": 502}})
    messages = [Message(role="user", content="Hello")]

    with OpenAI(api_key="test", http_client=httpx.Client(transport=transport)) as client:
        async with AsyncOpenAI(api_key="test", http_client=httpx.AsyncClient(transport=transport)) as async_client:
            model = model_class(id="gpt-5.4-mini", client=client, async_client=async_client)
            with pytest.raises(ModelProviderError) as exc_info:
                if mode == "sync":
                    model.invoke(messages, Message(role="assistant"))
                else:
                    await model.ainvoke(messages, Message(role="assistant"))

    assert exc_info.value.message == "Upstream bad gateway"
    assert exc_info.value.status_code == 502


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_http_200_error_string_raises_model_provider_error(mode):
    transport = _make_json_transport({"error": "Service temporarily overloaded"})
    messages = [Message(role="user", content="Hello")]

    with OpenAI(api_key="test", http_client=httpx.Client(transport=transport)) as client:
        async with AsyncOpenAI(api_key="test", http_client=httpx.AsyncClient(transport=transport)) as async_client:
            model = OpenAILike(id="gpt-5.4-mini", client=client, async_client=async_client)
            with pytest.raises(ModelProviderError) as exc_info:
                if mode == "sync":
                    model.invoke(messages, Message(role="assistant"))
                else:
                    await model.ainvoke(messages, Message(role="assistant"))

    assert exc_info.value.message == "Service temporarily overloaded"


@pytest.mark.parametrize(
    "payload, expected_status",
    [
        ({"error": {"message": "Invalid API key", "code": 401}}, 401),
        ({"error": {"message": "Access denied", "status": 403}}, 403),
        ({"error": {"message": "Key rejected", "code": "invalid_api_key"}}, 401),
        ({"success": False, "message": "Unauthorized token", "code": 401}, 401),
    ],
)
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_http_200_auth_error_payload_raises_authentication_error(payload, expected_status, mode):
    transport = _make_json_transport(payload)
    messages = [Message(role="user", content="Hello")]

    with OpenAI(api_key="test", http_client=httpx.Client(transport=transport)) as client:
        async with AsyncOpenAI(api_key="test", http_client=httpx.AsyncClient(transport=transport)) as async_client:
            model = OpenAILike(id="gpt-5.4-mini", client=client, async_client=async_client)
            with pytest.raises(ModelAuthenticationError) as exc_info:
                if mode == "sync":
                    model.invoke(messages, Message(role="assistant"))
                else:
                    await model.ainvoke(messages, Message(role="assistant"))

    assert exc_info.value.status_code == expected_status


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_http_200_success_false_rate_limit_preserves_classified_subclass(mode):
    transport = _make_json_transport({"success": False, "message": "Quota exceeded", "code": 429})
    messages = [Message(role="user", content="Hello")]

    with OpenAI(api_key="test", http_client=httpx.Client(transport=transport)) as client:
        async with AsyncOpenAI(api_key="test", http_client=httpx.AsyncClient(transport=transport)) as async_client:
            model = OpenAILike(id="gpt-5.4-mini", client=client, async_client=async_client)
            with pytest.raises(ModelRateLimitError) as exc_info:
                if mode == "sync":
                    model.invoke(messages, Message(role="assistant"))
                else:
                    await model.ainvoke(messages, Message(role="assistant"))

    assert exc_info.value.message == "Quota exceeded"
    assert exc_info.value.status_code == 429


def test_http_200_context_length_exceeded_raises_context_window_error():
    transport = _make_json_transport(
        {"error": {"message": "Prompt exceeds context limit", "code": "context_length_exceeded"}}
    )
    with OpenAI(api_key="test", http_client=httpx.Client(transport=transport)) as client:
        model = OpenAIChat(id="gpt-5.4-mini", client=client)
        with pytest.raises(ContextWindowExceededError) as exc_info:
            model.invoke([Message(role="user", content="Hello")], Message(role="assistant"))

    assert exc_info.value.status_code == 400


@pytest.mark.parametrize(
    "payload",
    [
        {"id": "chatcmpl_1", "object": "chat.completion", "created": 0, "model": "gpt-5.4-mini", "choices": []},
        {"id": "chatcmpl_1", "object": "chat.completion", "created": 0, "model": "gpt-5.4-mini", "choices": None},
        {
            "id": "chatcmpl_1",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-5.4-mini",
            "choices": [{"index": 0, "finish_reason": "stop", "message": None}],
        },
    ],
)
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_empty_or_null_choices_raises_model_provider_error(payload, mode):
    transport = _make_json_transport(payload)
    messages = [Message(role="user", content="Hello")]

    with OpenAI(api_key="test", http_client=httpx.Client(transport=transport)) as client:
        async with AsyncOpenAI(api_key="test", http_client=httpx.AsyncClient(transport=transport)) as async_client:
            model = OpenAIChat(id="gpt-5.4-mini", client=client, async_client=async_client)
            with pytest.raises(ModelProviderError) as exc_info:
                if mode == "sync":
                    model.invoke(messages, Message(role="assistant"))
                else:
                    await model.ainvoke(messages, Message(role="assistant"))

    assert "choice" in exc_info.value.message.lower()


def test_benign_null_error_field_with_valid_choices_succeeds():
    transport = _make_json_transport(
        {
            "id": "chatcmpl_1",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-5.4-mini",
            "error": None,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}],
        }
    )
    with OpenAI(api_key="test", http_client=httpx.Client(transport=transport)) as client:
        model = OpenAILike(id="gpt-5.4-mini", client=client)
        result = model.invoke([Message(role="user", content="Hello")], Message(role="assistant"))

    assert result.content == "OK"


@pytest.mark.parametrize("mode", ["sync_stream", "async_stream"])
async def test_streaming_preserves_empty_choices_usage_only_chunk(mode):
    transport = _make_sse_transport(
        {
            "id": "chatcmpl_1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "gpt-5.4-mini",
            "choices": [{"index": 0, "finish_reason": None, "delta": {"role": "assistant", "content": "Hello"}}],
        },
        {
            "id": "chatcmpl_1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "gpt-5.4-mini",
            "choices": [],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
        },
    )
    messages = [Message(role="user", content="Hi")]

    with OpenAI(api_key="test", http_client=httpx.Client(transport=transport)) as client:
        async with AsyncOpenAI(api_key="test", http_client=httpx.AsyncClient(transport=transport)) as async_client:
            model = OpenAIChat(id="gpt-5.4-mini", client=client, async_client=async_client)
            if mode == "sync_stream":
                chunks = list(model.invoke_stream(messages, Message(role="assistant")))
            else:
                chunks = [c async for c in model.ainvoke_stream(messages, Message(role="assistant"))]

    assert chunks[0].content == "Hello"
    assert chunks[1].response_usage is not None
    assert chunks[1].response_usage.input_tokens == 12
    assert chunks[1].response_usage.output_tokens == 3
    assert chunks[1].response_usage.total_tokens == 15


@pytest.mark.parametrize("mode", ["sync_stream", "async_stream"])
async def test_streaming_success_false_error_chunk_raises(mode):
    transport = _make_sse_transport({"success": False, "message": "Invalid token", "code": 401})
    messages = [Message(role="user", content="Hi")]

    with OpenAI(api_key="test", http_client=httpx.Client(transport=transport)) as client:
        async with AsyncOpenAI(api_key="test", http_client=httpx.AsyncClient(transport=transport)) as async_client:
            model = OpenAILike(id="gpt-5.4-mini", client=client, async_client=async_client)
            with pytest.raises(ModelAuthenticationError) as exc_info:
                if mode == "sync_stream":
                    list(model.invoke_stream(messages, Message(role="assistant")))
                else:
                    [c async for c in model.ainvoke_stream(messages, Message(role="assistant"))]

    assert exc_info.value.message == "Invalid token"
    assert exc_info.value.status_code == 401


def test_parse_response_delta_with_error_dict_in_model_extra_raises():
    chunk = ChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl_1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "gpt-5.4-mini",
            "choices": [],
            "error": {"message": "Mid-stream upstream error", "code": 503},
        }
    )
    model = OpenAIChat(id="gpt-5.4-mini", api_key="test")
    with pytest.raises(ModelProviderError) as exc_info:
        model._parse_provider_response_delta(chunk)

    assert exc_info.value.message == "Mid-stream upstream error"
    assert exc_info.value.status_code == 503
