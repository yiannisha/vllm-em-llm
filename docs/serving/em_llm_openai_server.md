# EM-LLM OpenAI Server

This fork includes a small OpenAI-compatible chat server that uses vLLM's HTTP
and protocol layer while delegating inference to `EMLLMBackend.chat`.

It is intentionally separate from the normal vLLM engine path. It does not
create an `AsyncLLM`, scheduler, workers, vLLM tokenizer renderer, or vLLM
decoder. EM-LLM owns model loading, Hugging Face patching, generation, chat
templating, and tool-call parsing.

## Run

```bash
.venv/bin/python -m vllm.entrypoints.openai.em_llm_server \
  --model /path/to/hf-model-or-local-model \
  --served-model-name em-llm \
  --em-llm-path ./em-llm-harvey-demo
```

`--model` is passed directly to:

```python
EMLLMBackend(model_name_or_path=args.model, ...)
```

Use `--served-model-name` for the public model name clients send to the OpenAI
API. If omitted, the server uses `--model` as the served model name.

Pass EM-LLM-specific backend options as JSON:

```bash
.venv/bin/python -m vllm.entrypoints.openai.em_llm_server \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --served-model-name em-llm \
  --em-llm-path ./em-llm-harvey-demo \
  --em-llm-backend-kwargs-json '{"device_map":"auto","n_local":4096,"n_mem":4096}'
```

## Endpoints

- `GET /v1/models`
- `POST /v1/chat/completions` with `stream=false`

The first version supports non-streaming chat only. Requests with streaming,
`n != 1`, beam search, or logprobs are rejected with OpenAI-style error
responses.

Example request:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "em-llm",
    "messages": [{"role": "user", "content": "hello"}],
    "max_completion_tokens": 128,
    "temperature": 0
  }'
```

## Supported Models

The EM-LLM submodule currently includes active example configs for:

| Config | Model path |
| --- | --- |
| `config/llama3.yaml` | `meta-llama/Meta-Llama-3-8B` |
| `config/llama31.yaml` | `meta-llama/Llama-3.1-8B-Instruct` |
| `config/mistral.yaml` | `mistralai/Mistral-7B-Instruct-v0.2` |
| `config/phi3_mini.yaml` | `microsoft/Phi-3-mini-4k-instruct` |
| `config/phi35_mini.yaml` | `microsoft/Phi-3.5-mini-instruct` |
| `config/qwen3_4b_instruct_2507.yaml` | `Qwen/Qwen3-4B-Instruct-2507` |

The cleaned EM-LLM adapter layer also has broader family support for:

- Llama
- Mistral
- Qwen2
- Qwen3
- Qwen3-MoE
- Phi-3

Tool-call parsing is available for model outputs matching these families or
formats:

- Hermes / Qwen XML
- Qwen3 Coder
- Mistral
- Llama 3 JSON
- Llama 4 JSON and Pythonic calls
- Gemma 4

The active config list is the best starting point for this server. The broader
adapter-family list means EM-LLM may patch related models when the attention
module and model metadata match an adapter, but those should be validated on
the target hardware before relying on them.

## Limitations

- EM-LLM currently requires CUDA.
- The server uses one backend instance and serializes chat requests with an
  async lock because `EMLLMBackend` is stateful.
- Backend inference is effectively single-prompt / batch-size 1.
- Streaming chat is not implemented.
- The normal `vllm serve` command is unchanged and still uses vLLM's engine.
- Dependency compatibility between vLLM and EM-LLM is handled by the demo
  environment; this server does not add EM-LLM dependencies to vLLM package
  metadata.
