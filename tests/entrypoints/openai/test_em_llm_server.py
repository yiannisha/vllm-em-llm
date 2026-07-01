# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
from dataclasses import dataclass
from typing import Any

import pytest
from fastapi.testclient import TestClient

from vllm.entrypoints.openai.em_llm_server import EMLLMServerArgs, build_app


@dataclass
class FakeFunction:
    name: str
    arguments: str


@dataclass
class FakeToolCall:
    id: str
    function: FakeFunction
    type: str = "function"


@dataclass
class FakeMessage:
    role: str = "assistant"
    content: str | None = "ok"
    tool_calls: list[FakeToolCall] | None = None


@dataclass
class FakeChoice:
    index: int
    message: FakeMessage
    finish_reason: str = "stop"


@dataclass
class FakeUsage:
    prompt_tokens: int = 3
    completion_tokens: int = 2
    total_tokens: int = 5


@dataclass
class FakeResponse:
    id: str
    object: str
    created: int
    model: str
    choices: list[FakeChoice]
    usage: FakeUsage
    raw: dict[str, Any]


class FakeBackend:
    def __init__(self, *, delay: float = 0.0) -> None:
        self.calls: list[dict[str, Any]] = []
        self.delay = delay
        self.active_calls = 0
        self.max_active_calls = 0

    def chat(self, *, messages, tools=None, sampling_params=None):
        self.active_calls += 1
        self.max_active_calls = max(self.max_active_calls, self.active_calls)
        try:
            if self.delay:
                import time

                time.sleep(self.delay)
            self.calls.append(
                {
                    "messages": messages,
                    "tools": tools,
                    "sampling_params": sampling_params,
                }
            )
            message = FakeMessage(content="hello from em-llm")
            finish_reason = "stop"
            if tools:
                message = FakeMessage(
                    content=None,
                    tool_calls=[
                        FakeToolCall(
                            id="call_0",
                            function=FakeFunction(
                                name="read",
                                arguments='{"file_path": "x.docx"}',
                            ),
                        )
                    ],
                )
                finish_reason = "tool_calls"
            return FakeResponse(
                id="chatcmpl-test",
                object="chat.completion",
                created=123,
                model="backend-model",
                choices=[
                    FakeChoice(
                        index=0,
                        message=message,
                        finish_reason=finish_reason,
                    )
                ],
                usage=FakeUsage(),
                raw={},
            )
        finally:
            self.active_calls -= 1


def make_client(backend: FakeBackend) -> TestClient:
    args = EMLLMServerArgs(
        model="/models/qwen",
        served_model_name="em-llm",
        em_llm_path=None,
    )
    app = build_app(args, backend_factory=lambda _model, _kwargs: backend)
    return TestClient(app)


def test_chat_completion_returns_content_and_usage():
    backend = FakeBackend()
    client = make_client(backend)

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "em-llm",
            "messages": [{"role": "user", "content": "hello"}],
            "max_completion_tokens": 7,
            "temperature": 0,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["id"] == "chatcmpl-test"
    assert payload["model"] == "backend-model"
    assert payload["choices"][0]["message"]["content"] == "hello from em-llm"
    assert payload["choices"][0]["finish_reason"] == "stop"
    assert payload["usage"]["prompt_tokens"] == 3
    assert payload["usage"]["completion_tokens"] == 2
    assert payload["usage"]["total_tokens"] == 5
    assert backend.calls[0]["messages"] == [{"role": "user", "content": "hello"}]
    assert backend.calls[0]["sampling_params"]["max_new_tokens"] == 7
    assert backend.calls[0]["sampling_params"]["temperature"] == 0


def test_chat_completion_converts_tool_calls():
    backend = FakeBackend()
    client = make_client(backend)

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "em-llm",
            "messages": [{"role": "user", "content": "read x.docx"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "read",
                        "description": "Read a file",
                        "parameters": {"type": "object"},
                    },
                }
            ],
        },
    )

    assert response.status_code == 200
    payload = response.json()
    message = payload["choices"][0]["message"]
    assert payload["choices"][0]["finish_reason"] == "tool_calls"
    assert message["content"] is None
    assert message["tool_calls"][0]["id"] == "call_0"
    assert message["tool_calls"][0]["function"] == {
        "name": "read",
        "arguments": '{"file_path": "x.docx"}',
    }
    assert backend.calls[0]["tools"] == [
        {
            "name": "read",
            "description": "Read a file",
            "parameters": {"type": "object"},
        }
    ]


def test_models_endpoint_returns_served_model():
    backend = FakeBackend()
    client = make_client(backend)

    response = client.get("/v1/models")

    assert response.status_code == 200
    payload = response.json()
    assert payload["object"] == "list"
    assert payload["data"][0]["id"] == "em-llm"
    assert payload["data"][0]["root"] == "/models/qwen"


@pytest.mark.parametrize(
    ("request_payload", "message"),
    [
        ({"stream": True}, "does not support streaming"),
        ({"n": 2}, "only supports n=1"),
        ({"use_beam_search": True}, "does not support beam search"),
        ({"logprobs": True}, "does not support logprobs"),
    ],
)
def test_unsupported_options_return_openai_error(request_payload, message):
    backend = FakeBackend()
    client = make_client(backend)

    payload = {
        "model": "em-llm",
        "messages": [{"role": "user", "content": "hello"}],
    }
    payload.update(request_payload)
    response = client.post("/v1/chat/completions", json=payload)

    assert response.status_code == 400
    assert message in response.json()["error"]["message"]
    assert backend.calls == []


def test_unknown_model_returns_not_found():
    backend = FakeBackend()
    client = make_client(backend)

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "not-served",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert response.status_code == 404
    assert response.json()["error"]["type"] == "NotFoundError"
    assert backend.calls == []


@pytest.mark.asyncio
async def test_backend_calls_are_serialized():
    backend = FakeBackend(delay=0.05)
    args = EMLLMServerArgs(
        model="/models/qwen",
        served_model_name="em-llm",
        em_llm_path=None,
    )
    app = build_app(args, backend_factory=lambda _model, _kwargs: backend)
    serving = app.state.openai_serving_chat

    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
    )

    request = ChatCompletionRequest(
        model="em-llm",
        messages=[{"role": "user", "content": "hello"}],
    )

    await asyncio.gather(
        serving.create_chat_completion(request),
        serving.create_chat_completion(request),
    )

    assert len(backend.calls) == 2
    assert backend.max_active_calls == 1
