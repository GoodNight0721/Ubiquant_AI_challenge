# Ubiquant AI Challenge Contestant Client

This repository contains a vLLM-based contestant service for the Ubiquant AI Challenge. It starts a local OpenAI-compatible vLLM inference backend and runs an asynchronous client that queries tasks, decides whether to accept them, executes inference, and submits results to the competition platform.

The project is designed for high-throughput online evaluation under strict SLA constraints, with client-side admission control, task prioritization, backend load awareness, and support for multiple official request types.

## Features

- Direct vLLM OpenAI-compatible backend via `vllm.entrypoints.openai.api_server`
- Async contestant client using `aiohttp`
- Supports official task types:
  - `generate_until`
  - `loglikelihood`
  - `loglikelihood_rolling`
- EV-style admission and bidding logic
- Backend load polling through vLLM `/metrics`
- Online latency/statistics tracking with EWMA and recent timeout windows
- Execution buffering and priority dispatch
- Concurrent processing of messages within a task
- Safe handling of `generate_until` sampling parameters:
  - `temperature`
  - `top_p`
  - `top_k`
  - `repetition_penalty`
  - `frequency_penalty`
  - `presence_penalty`
  - `max_gen_toks`
  - `until`
- Local trailing stop-string stripping for `generate_until`
- Configurable model path, tensor parallelism, GPU memory usage, and client concurrency

## Repository Structure

```text
.
├── client.py          # Async contestant client and scheduling logic
├── run.sh            # Launches vLLM backend and contestant client
├── setup.sh          # Creates virtualenv and installs dependencies
├── requirements.txt  # Python dependencies not covered by vLLM install
└── README.md
```

## Runtime Architecture

The runtime flow is:

```text
Competition Platform
        |
        | /query, /ask, /submit
        v
    client.py
        |
        | /v1/completions, /v1/models, /metrics
        v
vLLM OpenAI API Server
        |
        v
Qwen/Qwen3-32B or compatible local model
```

`run.sh` starts the vLLM server first, waits for `/v1/models` to become available, and then starts `client.py`.

## Requirements

The current setup targets a Linux GPU environment with:

- Python 3.12
- CUDA 12.8-compatible PyTorch stack
- vLLM `0.19.0`
- Transformers `4.55.4`
- A local model path such as `/mnt/model/Qwen3-32B`

The default runtime assumes tensor parallelism across 4 GPUs.

## Installation

Run:

```bash
chmod +x setup.sh run.sh
./setup.sh
```

`setup.sh` creates or reuses a virtual environment at:

```bash
/tmp/contestant_env
```

It installs:

- `vllm==0.19.0`
- `transformers==4.55.4`
- `aiohttp`
- `uvloop` on non-Windows platforms

To force reinstall the environment:

```bash
FORCE_REINSTALL=1 ./setup.sh
```

## Running

Start the contestant service:

```bash
./run.sh
```

By default, this launches:

- vLLM server on `CONTESTANT_PORT=9000`
- contestant client connected to `PLATFORM_URL=http://10.0.0.1:8003`
- model path `/mnt/model/Qwen3-32B`

## Important Environment Variables

### Platform and Model

| Variable | Default | Description |
|---|---:|---|
| `CONTESTANT_PORT` | `9000` | Local vLLM server port |
| `PLATFORM_URL` | `http://10.0.0.1:8003` | Competition platform URL |
| `MODEL_PATH` | `/mnt/model/Qwen3-32B` | Local model path |
| `MODEL_NAME` | `$MODEL_PATH` | Model name sent to vLLM API |
| `CONFIG_PATH` | `/mnt/config/contest.json` | Runtime contest config path |

### vLLM Backend

| Variable | Default | Description |
|---|---:|---|
| `TENSOR_PARALLEL_SIZE` | `4` | vLLM tensor parallel size |
| `GPU_MEMORY_UTILIZATION` | `0.55` | vLLM GPU memory utilization target |
| `MAX_MODEL_LEN` | `4096` | Maximum model context length |
| `ATTENTION_BACKEND` | `TRITON_ATTN` | vLLM attention backend |

### Client Scheduling

| Variable | Default | Description |
|---|---:|---|
| `CLIENT_MAX_INFLIGHT` | `4` | Maximum accepted/in-flight task inventory |
| `CLIENT_EXECUTION_SLOTS` | `4` | Maximum concurrent task execution slots |
| `CLIENT_MAX_QUEUE_BACKLOG` | `0` | Local queue backlog cap |
| `CLIENT_QUERY_INTERVAL` | `0.03125` | Base query polling interval |
| `CLIENT_MAX_QUERY_INTERVAL` | `0.03125` | Max query interval |
| `CLIENT_SKIP_BACKOFF_FACTOR` | `1.0` | Query backoff factor after skips |
| `CLIENT_BACKEND_POLL_INTERVAL` | `0.5` | vLLM metrics polling interval |
| `CLIENT_BACKEND_METRICS_URL` | `http://127.0.0.1:${CONTESTANT_PORT}/metrics` | vLLM metrics endpoint |

## Run Modes

`run.sh` supports:

```bash
RUN_MODE=all ./run.sh
```

Starts both vLLM and the contestant client.

```bash
RUN_MODE=model ./run.sh
```

Starts only the vLLM inference backend and keeps it alive.

## Logs

Runtime logs are written to:

```text
server.log   # vLLM server output
client.log   # contestant client output
```

The script also stores process IDs in:

```text
.server.pid
.client.pid
```

These are used for cleanup across restarts.

## Client Behavior

`client.py` uses an asynchronous pipeline with separate phases for:

- task discovery
- admission / bidding
- execution buffering
- inference
- submission
- online statistics update

The scheduler tracks latency, timeout, protocol failures, submit success, and backend queue pressure. It uses this information to decide which tasks to bid for and when to dispatch accepted tasks to the vLLM backend.

## Supported Evaluation Requests

### `generate_until`

Uses `/v1/completions` and forwards official generation parameters from `eval_gen_kwargs`, including sampling penalties and stop strings.

The client also performs a final local safeguard to remove a matched trailing stop string before submission.

### `loglikelihood`

Uses `/v1/completions` with `echo=True` and `logprobs=1`, then sums continuation token log probabilities.

### `loglikelihood_rolling`

Splits long text into rolling windows and accumulates log probabilities over the target span.

## Notes for Open Source Use

Before publishing or deploying publicly, review `run.sh` and replace any private team credentials with environment variables or placeholders. In particular, avoid committing real competition tokens or team-specific secrets.

Recommended pattern:

```bash
TEAM_NAME="your-team-name" TEAM_TOKEN="your-token" ./run.sh
```

## Disclaimer

This repository is an experimental contestant implementation for competition-style online LLM evaluation. The scheduling heuristics are workload-dependent and should be tuned for the target model, hardware, task distribution, and SLA rules.
