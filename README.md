# Multi-agent customer support example

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB)](https://www.python.org/)
[![LangGraph 1.x](https://img.shields.io/badge/LangGraph-1.x-1C3C3C)](https://docs.langchain.com/oss/python/langgraph/overview)
[![Hugging Face Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers%205.x-FFD21E)](https://huggingface.co/docs/transformers)
[![Qwen3.5 0.8B](https://img.shields.io/badge/Qwen-3.5--0.8B-615CED)](https://huggingface.co/Qwen/Qwen3.5-0.8B)

> A.I. assisted development in prep for various interviews, courses, exams.

## References

- Multi-agent orchestration: [Thoughtscript/multi_agent_orchestration_2026](https://github.com/Thoughtscript/multi_agent_orchestration_2026) — the LangGraph supervisor, WebSocket agents, and support API this project extends.
- Tiny LLM: [Thoughtscript/Hugging_Face_LLM_2025](https://github.com/Thoughtscript/Hugging_Face_LLM_2025) — the Hugging Face Transformers approach used for the Qwen3.5 service.

An example using a LangGraph supervisor, two specialist agents, an MCP-style tool server, Hugging Face Qwen3.5, and a REST API with fictional customer-support data. The supervisor communicates with agents over WebSockets; the agents retrieve support data through MCP.

```text
                          Qwen3.5
                         /       \
Request -> Supervisor -> specialists -> MCP tools -> Support API
              WebSockets     |                         (fixtures)
                             -> Qwen3.5
```

Qwen routes the customer prompt to the relevant specialists. Each selected agent
retrieves support data, then uses Qwen to answer its portion of the prompt.
Progress events and errors are streamed over WebSockets. The model can make
mistakes; this is a demonstration, not a production support system.

## Run

From the repository root:

```bash
docker compose up --build -d
docker compose logs -f supervisor
```

On startup the supervisor runs the example prompts and logs their answers, then
keeps serving a small UI at <http://localhost:8080> (`UI_PORT` overrides the host
port). Pick a predefined prompt and select **Ask**; the server only accepts
prompts from its predefined list. A failed example is logged without stopping
the server. Stop everything with `docker compose down`.

Set `HF_MODEL_ID` to override the default `Qwen/Qwen3.5-0.8B` model. The
Hugging Face `transformers serve` process loads and serves the model, and the
application calls its chat-completions API directly. The image includes CPU-only
PyTorch as the Transformers runtime, and `HF_DEVICE` defaults to `cpu`.

The `llm-init` service downloads the model into the cache (with retries) before
the `transformers` service starts; it then loads the model with
`HF_HUB_OFFLINE=1`. On slow
connections, download the model once up front:

```bash
docker compose run --rm llm-init
```

The containers bind-mount the standard host Hugging Face cache,
`$HOME/.cache/huggingface`, as `HF_HOME` (`/root/.cache/huggingface`). Hub
downloads (models and raw datasets) go to `hub/` and processed datasets to
`datasets/`, so the cache is shared with local `transformers`,
`huggingface_hub`, and `datasets` usage. Set `HF_CACHE_DIR` to use a different
directory. Use only a trusted cache directory: it may also contain Hugging Face
credentials, which become readable by the LLM containers.

The cache is outside the Git workspace by default; `.gitignore` also excludes
common local cache directories and model weight formats. Git's forced add can
override ignore rules. Delete a model with `hf cache delete` or by removing its
`hub/models--*` directory.

Set `PROMPT` to run one customer request at startup instead of the predefined
examples. An `ORD-` ID in the prompt is used for order lookup; otherwise
`ORDER_ID` defaults to `ORD-1001`. Only one order per request is supported.

```bash
PROMPT="Where is order ORD-1002?" docker compose up --build -d
```

For a one-shot run that exits with the supervisor's status code:

```bash
PROMPT="What is your return policy?" docker compose run --build --rm supervisor python main.py
docker compose down
```

Avoid `--abort-on-container-exit`: it stops the stack as soon as the one-shot
`llm-init` service completes.

The API implements `GET /api/orders?order_id=ORD-1001` and `GET /api/return-policy`. It uses local fixtures; no API key or published port is required.

## Layout

- [`docker-compose.yml`](docker-compose.yml): service definitions.
- [`supervisor/`](supervisor/): LangGraph routing, example prompts, and the web UI.
- [`agents/`](agents/): WebSocket server used by the order and policy services.
- [`api/`](api/): REST service and fictional data.
- [`mcp/`](mcp/): MCP-style JSON-RPC 2.0 tool server.
- [`common/`](common/): shared Transformers API client.
- [`llm/`](llm/): Hugging Face Transformers server configuration.
- [`tests/`](tests/): workflow and failure-path tests.

## Run tests locally

With Python 3.12:

```bash
python3 -m venv .venv
.venv/bin/pip install -r supervisor/requirements.txt -r agents/requirements.txt -r api/requirements.txt -r mcp/requirements.txt
.venv/bin/python -m unittest discover -s tests -v
```

Tests use fake LLM servers and temporary local HTTP and WebSocket servers; Docker is not required. Install `llm/requirements.txt` separately to run the real model service locally.
