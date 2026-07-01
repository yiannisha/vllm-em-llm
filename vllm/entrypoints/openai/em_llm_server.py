# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""OpenAI-compatible chat server backed by EM-LLM.

This entrypoint intentionally bypasses the vLLM engine. It reuses vLLM's
OpenAI protocol and route handling while delegating inference to
``EMLLMBackend.chat``.
"""

import argparse
import asyncio
import hashlib
import json
import os
import secrets
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from pydantic import BaseModel
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send

from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
)
from vllm.entrypoints.openai.engine.protocol import (
    FunctionCall,
    ModelCard,
    ModelList,
    ModelPermission,
    ToolCall,
    UsageInfo,
)
from vllm.entrypoints.serve.utils.error_response import create_error_response
from vllm.logger import init_logger

logger = init_logger(__name__)


BackendFactory = Callable[[str, dict[str, Any]], Any]
GUARDED_PREFIX = ("/v1", "/v2", "/inference")


@dataclass
class EMLLMServerArgs:
    host: str = "0.0.0.0"
    port: int = 8000
    model: str = ""
    served_model_name: str | None = None
    api_key: str | None = None
    em_llm_path: str | None = "em-llm-harvey-demo"
    em_llm_backend_kwargs_json: str = "{}"


class EMLLMOpenAIModelRegistry:
    """Minimal model registry for the EM-LLM-backed server."""

    def __init__(self, served_model_name: str, model_path: str) -> None:
        self.served_model_name = served_model_name
        self.model_path = model_path

    async def check_model(self, model_name: str | None):
        if not model_name or model_name == self.served_model_name:
            return None
        return create_error_response(
            message=f"The model `{model_name}` does not exist.",
            err_type="NotFoundError",
            status_code=HTTPStatus.NOT_FOUND,
            param="model",
        )

    async def show_available_models(self) -> ModelList:
        return ModelList(
            data=[
                ModelCard(
                    id=self.served_model_name,
                    root=self.model_path,
                    permission=[ModelPermission()],
                )
            ]
        )


class EMLLMAuthenticationMiddleware:
    """Bearer-token auth for OpenAI-compatible endpoints."""

    def __init__(self, app: ASGIApp, token: str) -> None:
        self.app = app
        self.token_hash = hashlib.sha256(token.encode("utf-8")).digest()

    def _verify_token(self, headers: Headers) -> bool:
        authorization = headers.get("Authorization")
        if not authorization:
            return False
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer":
            return False
        token_hash = hashlib.sha256(token.encode("utf-8")).digest()
        return secrets.compare_digest(token_hash, self.token_hash)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] not in ("http", "websocket")
            or scope.get("method") == "OPTIONS"
        ):
            await self.app(scope, receive, send)
            return

        root_path = scope.get("root_path", "")
        url_path = scope["path"].removeprefix(root_path)
        if url_path.startswith(GUARDED_PREFIX) and not self._verify_token(
            Headers(scope=scope)
        ):
            from fastapi.responses import JSONResponse

            response = JSONResponse(content={"error": "Unauthorized"}, status_code=401)
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


class EMLLMOpenAIServingChat:
    """Adapter from vLLM chat requests to ``EMLLMBackend.chat``."""

    def __init__(
        self,
        backend: Any,
        models: EMLLMOpenAIModelRegistry,
    ) -> None:
        self.backend = backend
        self.models = models
        self._lock = asyncio.Lock()

    async def create_chat_completion(
        self,
        request: ChatCompletionRequest,
        raw_request: Request | None = None,
    ) -> ChatCompletionResponse:
        error = await self._validate_request(request)
        if error is not None:
            return error

        messages = [_to_plain(message) for message in request.messages]
        tools = None
        if request.tools:
            tools = [_tool_to_backend(tool) for tool in request.tools]

        sampling_params = _request_to_sampling_params(request)

        try:
            async with self._lock:
                response = await asyncio.to_thread(
                    self.backend.chat,
                    messages=messages,
                    tools=tools,
                    sampling_params=sampling_params,
                )
        except Exception as exc:
            logger.exception("EM-LLM chat request failed.")
            return create_error_response(exc)

        return _em_llm_response_to_vllm_response(
            response,
            fallback_model=self.models.served_model_name,
        )

    async def _validate_request(self, request: ChatCompletionRequest):
        model_error = await self.models.check_model(request.model)
        if model_error is not None:
            return model_error

        if request.stream:
            return _bad_request("EM-LLM OpenAI server does not support streaming.")
        if request.n not in (None, 1):
            return _bad_request("EM-LLM OpenAI server only supports n=1.", param="n")
        if request.use_beam_search:
            return _bad_request("EM-LLM OpenAI server does not support beam search.")
        if request.logprobs or (request.top_logprobs or 0) > 0:
            return _bad_request("EM-LLM OpenAI server does not support logprobs.")
        if request.prompt_logprobs is not None:
            return _bad_request(
                "EM-LLM OpenAI server does not support prompt_logprobs.",
                param="prompt_logprobs",
            )
        return None


def _bad_request(message: str, param: str | None = None):
    return create_error_response(
        message=message,
        err_type="BadRequestError",
        status_code=HTTPStatus.BAD_REQUEST,
        param=param,
    )


def _to_plain(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(exclude_none=True)
    if isinstance(value, dict):
        return {k: _to_plain(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_to_plain(item) for item in value]
    return value


def _tool_to_backend(tool: Any) -> dict[str, Any]:
    tool_dict = _to_plain(tool)
    function = tool_dict.get("function", tool_dict)
    return {
        "name": function["name"],
        "description": function.get("description", ""),
        "parameters": function.get("parameters", {}),
    }


def _request_to_sampling_params(request: ChatCompletionRequest) -> dict[str, Any]:
    params: dict[str, Any] = {}
    max_new_tokens = request.max_completion_tokens
    if max_new_tokens is None:
        max_new_tokens = request.max_tokens
    if max_new_tokens is not None:
        params["max_new_tokens"] = max_new_tokens

    for field_name in (
        "temperature",
        "top_p",
        "top_k",
        "repetition_penalty",
        "seed",
        "stop_token_ids",
    ):
        value = getattr(request, field_name)
        if value not in (None, []):
            params[field_name] = value

    if request.min_tokens:
        params["min_new_tokens"] = request.min_tokens
    if request.stop not in (None, []):
        params["stop"] = request.stop
    return params


def _em_llm_response_to_vllm_response(
    response: Any,
    *,
    fallback_model: str,
) -> ChatCompletionResponse:
    choices = []
    for choice in getattr(response, "choices", []):
        message = choice.message
        tool_calls = [
            ToolCall(
                id=getattr(tool_call, "id", None) or f"call_{idx}",
                type=getattr(tool_call, "type", "function"),
                function=FunctionCall(
                    name=tool_call.function.name,
                    arguments=tool_call.function.arguments,
                ),
            )
            for idx, tool_call in enumerate(getattr(message, "tool_calls", None) or [])
        ]
        choices.append(
            ChatCompletionResponseChoice(
                index=getattr(choice, "index", len(choices)),
                message=ChatMessage(
                    role=getattr(message, "role", "assistant"),
                    content=getattr(message, "content", None),
                    tool_calls=tool_calls,
                ),
                finish_reason=getattr(choice, "finish_reason", "stop"),
            )
        )

    usage = getattr(response, "usage", None)
    return ChatCompletionResponse(
        id=getattr(response, "id", f"chatcmpl-emllm-{int(time.time() * 1000)}"),
        created=getattr(response, "created", int(time.time())),
        model=getattr(response, "model", None) or fallback_model,
        choices=choices,
        usage=UsageInfo(
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            total_tokens=int(getattr(usage, "total_tokens", 0) or 0),
        ),
    )


def _load_backend_factory(em_llm_path: str | None) -> BackendFactory:
    if em_llm_path:
        path = str(Path(em_llm_path).expanduser().resolve())
        if path not in sys.path:
            sys.path.insert(0, path)

    from em_llm import EMLLMBackend

    def factory(model: str, kwargs: dict[str, Any]) -> Any:
        return EMLLMBackend(model_name_or_path=model, **kwargs)

    return factory


def _parse_backend_kwargs(raw: str) -> dict[str, Any]:
    try:
        value = json.loads(raw or "{}")
    except json.JSONDecodeError as exc:
        raise ValueError("--em-llm-backend-kwargs-json must be valid JSON.") from exc
    if not isinstance(value, dict):
        raise ValueError("--em-llm-backend-kwargs-json must decode to a JSON object.")
    return value


def build_app(
    args: EMLLMServerArgs,
    *,
    backend_factory: BackendFactory | None = None,
) -> FastAPI:
    app = FastAPI()
    served_model_name = args.served_model_name or args.model
    backend_kwargs = _parse_backend_kwargs(args.em_llm_backend_kwargs_json)
    backend_factory = backend_factory or _load_backend_factory(args.em_llm_path)
    backend = backend_factory(args.model, backend_kwargs)

    app.state.openai_serving_models = EMLLMOpenAIModelRegistry(
        served_model_name=served_model_name,
        model_path=args.model,
    )
    app.state.openai_serving_chat = EMLLMOpenAIServingChat(
        backend=backend,
        models=app.state.openai_serving_models,
    )
    app.state.openai_serving_chat_batch = None
    app.state.enable_server_load_tracking = False
    app.state.server_load_metrics = 0

    from vllm.entrypoints.openai.chat_completion.api_router import (
        attach_router as attach_chat_router,
    )
    from vllm.entrypoints.openai.models.api_router import (
        attach_router as attach_models_router,
    )

    attach_chat_router(app)
    attach_models_router(app)

    token = args.api_key or os.environ.get("VLLM_API_KEY")
    if token:
        app.add_middleware(EMLLMAuthenticationMiddleware, token=token)

    return app


def make_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="OpenAI-compatible chat server backed by EM-LLM."
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", required=True)
    parser.add_argument("--served-model-name")
    parser.add_argument("--api-key")
    parser.add_argument("--em-llm-path", default="em-llm-harvey-demo")
    parser.add_argument("--em-llm-backend-kwargs-json", default="{}")
    return parser


def parse_args(argv: list[str] | None = None) -> EMLLMServerArgs:
    namespace = make_arg_parser().parse_args(argv)
    return EMLLMServerArgs(**vars(namespace))


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    app = build_app(args)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
