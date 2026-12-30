<div align="center">

# llm-serve-bench

Load tester and benchmark for OpenAI-compatible LLM servers: vLLM, llama.cpp server and Ollama.

[![CI](https://github.com/Junaidjameel773/llm-serve-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Junaidjameel773/llm-serve-bench/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
![Status: active development](https://img.shields.io/badge/status-active%20development-orange)

</div>

## Introduction

How many concurrent users can one GPU serve, how long do they wait for the first token, and what does
a million tokens cost? llm-serve-bench aims to answer these questions for any server that speaks the
OpenAI chat completions API. It is being built to sweep concurrency and prompt/output lengths, then
compare runs such as 4-bit, 8-bit and fp16 versions of the same model.

Today it can time a single streaming request, run a load test at a fixed concurrency with chosen
prompt and output lengths, sweep a grid of these settings, and compare saved runs in tables
and charts. Planned work is tracked in the [issues](https://github.com/Junaidjameel773/llm-serve-bench/issues). Development and CI need no GPU: tests
run against a fake streaming server.

## Results

Qwen2.5-0.5B-Instruct in fp16 on one RTX 3060 Ti (8 GB), with prompts of about 128 tokens and up to 128 output tokens.
Each cell shows two rounds:

| Server | Concurrency | Output speed (tokens/s) | p95 TTFT (ms) |
| --- | ---: | ---: | ---: |
| vLLM | 1 | 305.6 / 305.4 | 11.7 / 11.8 |
| vLLM | 4 | 1067.2 / 1064.8 | 28.6 / 28.6 |
| vLLM | 8 | 1960.4 / 1952.6 | 48.9 / 49.3 |
| llama.cpp | 1 | 255.4 / 255.0 | 13.3 / 13.3 |
| llama.cpp | 4 | 920.7 / 917.1 | 46.5 / 40.8 |
| llama.cpp | 8 | 1433.3 / 1430.0 | 73.7 / 69.4 |
| Ollama | 1 | 257.7 / 254.3 | 13.4 / 14.8 |
| Ollama | 4 | 822.4 / 723.1 | 34.7 / 36.6 |
| Ollama | 8 | 907.4 / 957.7 | 59.3 / 78.8 |

Ollama ignored the request for a fixed output length and gave shorter answers, so its numbers cannot be compared
directly with the other two.

![Output speed against concurrency for vLLM, llama.cpp server and Ollama](docs/benchmarks/servers/throughput.png)

- [Server benchmark](docs/benchmarks/servers/README.md): hardware, versions, settings, how to reproduce it, and the
  [raw data](docs/benchmarks/servers)
- [Quantization benchmark](docs/benchmarks/quantization/README.md): Qwen2.5-1.5B at 4-bit, 8-bit and fp16 with
  llama.cpp server
- [Methodology](docs/methodology.md): what the numbers mean, and their limits

## Features

| Feature | Description | Status |
| --- | --- | --- |
| Single-request probe | TTFT, total time and decode speed for one streaming request | Available |
| Concurrent load | Async client holding a fixed number of requests in flight | Available |
| Controlled lengths | Target prompt and output token counts | Available |
| Latency statistics | p50/p95/p99 for TTFT and inter-token latency, throughput, error rate | Available |
| Saved runs | JSON result files with run metadata | Available |
| Sweeps | Grid over concurrency, prompt length and output length | Available |
| Cost estimate | Cost per 1M output tokens from the GPU hourly price | Available |
| Run comparison | Markdown table across runs, e.g. 4-bit vs 8-bit vs fp16 | Available |
| Charts | Throughput and TTFT against concurrency, one line per run | Available |
| Installable command | `uv tool install` from GitHub, and wheels attached to releases | Available |

## Architecture

```mermaid
flowchart LR
    CLI[CLI] --> Sweep[Sweep runner]
    Sweep --> Client[Async streaming client]
    Client -->|chat completions over SSE| Real[vLLM / llama.cpp / Ollama]
    Client -->|tests and CI| Fake[Fake streaming server]
    Client --> Metrics[Metrics and percentiles]
    Metrics --> Results[(JSON results)]
    Price[GPU hourly price] --> Metrics
    Results --> Compare[Compare]
    Compare --> Report[Tables and charts]
```

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and a running OpenAI-compatible server. Install the command from GitHub:

```bash
uv tool install "llm-serve-bench[charts] @ git+https://github.com/Junaidjameel773/llm-serve-bench"
llm-serve-bench --version
```

`[charts]` adds matplotlib for `compare --charts` and can be left out. Add `@v0.3.0` to the end of the URL to install
that release. Wheels are attached to the
[releases](https://github.com/Junaidjameel773/llm-serve-bench/releases), and [`CHANGELOG.md`](CHANGELOG.md) lists the changes.

The examples below use `uv run llm-serve-bench` from a clone of the repository. With the installed command, leave out
`uv run`.

```bash
git clone https://github.com/Junaidjameel773/llm-serve-bench.git
cd llm-serve-bench
uv sync
```

Point it at a server, for example a local Ollama:

```bash
ollama pull qwen2.5:0.5b
uv run llm-serve-bench probe --base-url http://localhost:11434/v1 --model qwen2.5:0.5b
```

### Starting a vLLM server

[`compose.yaml`](compose.yaml) serves Qwen2.5-0.5B-Instruct on port 8000, with limits that fit a GPU with 8 GB.
It needs Docker with the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html):

```bash
docker compose up
```

Without Docker, the same server can be started with uv on Linux:

```bash
uv venv --python 3.12 servers/vllm/.venv
uv pip install --python servers/vllm/.venv/bin/python vllm==0.36.0
servers/vllm/.venv/bin/vllm serve Qwen/Qwen2.5-0.5B-Instruct \
  --host 127.0.0.1 --gpu-memory-utilization 0.8 --max-model-len 4096
```

The first start downloads the model. Once the server reports that startup is complete, check it:

```bash
uv run llm-serve-bench probe --model Qwen/Qwen2.5-0.5B-Instruct
```

## Configuration

Settings come from environment variables. To use a file, run `cp .env.example .env` and start the tool with
`uv run --env-file .env llm-serve-bench probe`. Command-line flags take precedence.

| Variable | Flag | Default | Description |
| --- | --- | --- | --- |
| `LSB_BASE_URL` | `--base-url` | `http://localhost:8000/v1` | Server base URL, including `/v1` |
| `LSB_MODEL` | `--model` | none, required | Model name as the server knows it |
| `LSB_API_KEY` | none | empty | Bearer token, if the server requires one |
| `LSB_GPU_HOURLY_PRICE` | `--gpu-hourly-price` (`run` only) | none | Price of one GPU hour in any currency, for the cost estimate |

## Usage

| Command | Description | Status |
| --- | --- | --- |
| `llm-serve-bench probe` | Time one streaming request | Available |
| `llm-serve-bench run` | Run a load test at a fixed concurrency and print latency, throughput and error rate | Available |
| `llm-serve-bench run --sweep` | Run a grid of settings from a file | Available |
| `llm-serve-bench compare` | Compare saved runs in a Markdown table and, with `--charts`, in PNG charts | Available |
| `llm-serve-bench --version` | Print the installed version | Available |

`probe` options, in addition to those listed under Configuration:

| Flag | Default | Description |
| --- | --- | --- |
| `--prompt` | a short built-in prompt | Text to send |
| `--max-tokens` | `64` | Maximum number of tokens to generate |
| `--timeout` | `60` | Seconds without data before the request fails |

`probe` exits with status 1 if the request fails or the stream ends early.

`run` options, in addition to those listed under Configuration:

| Flag | Default | Description |
| --- | --- | --- |
| `--concurrency` | `4` | Number of requests kept in flight |
| `--requests` | `20` | Total number of requests to send |
| `--prompt-tokens` | `128` | Approximate prompt length |
| `--output-tokens` | `64` | Output length to ask for |
| `--ignore-eos` | off | Send `ignore_eos: true`, so a server that supports it generates the full output length |
| `--seed` | random, printed | Reuse the prompts of an earlier run |
| `--timeout` | `60` | Seconds without data before a request fails |
| `--sweep` | none | Run a grid of settings from this TOML file. Needs `--output` |
| `--output` | none | Save the run to this JSON file. Missing directories are created |
| `--force` | off | Replace the output file if it exists |
| `--label` | none | Short name saved with the run, such as `fp16` |
| `--note` | none | Free text saved with the run, such as hardware and server version |

```bash
uv run llm-serve-bench run --model qwen2.5:0.5b --base-url http://localhost:11434/v1 \
  --concurrency 8 --requests 100 --prompt-tokens 256 --output-tokens 128
```

Prompt length is approximate: prompts are made of common words, counted as one token each, because an
exact count needs the model's tokenizer. The server also adds its chat template. `run` prints the range of
prompt lengths the server reports, and how many outputs stopped short of the target length.

Every prompt starts with different text, so prefix caching does not shorten TTFT. Repeating a `--seed`
against a running server sends the same prompts again, which its cache may then answer faster.

`run` starts a new request as soon as one finishes (closed loop). Failed requests are counted and
reported without stopping the run. It exits with status 1 if no request succeeds or the
results cannot be saved, and with status 2 if the options or the output path are not usable.

### Sweeps

```bash
uv run llm-serve-bench run --model qwen2.5:0.5b --base-url http://localhost:11434/v1 \
  --sweep examples/sweep.toml --output results/sweep.json
```

[`examples/sweep.toml`](examples/sweep.toml) runs six combinations. A sweep file has these fields:

| Field | Description |
| --- | --- |
| `prompt_tokens`, `output_tokens`, `concurrency` | Lists of values. Every combination is run |
| `requests` | Measured requests per combination, at least the highest concurrency |
| `warmup_requests` | Requests sent before each combination and left out of the results. Default `0` |

A field in the file replaces the flag of the same name, and a missing field uses the flag. Combinations run
in the order of the lists: concurrency changes fastest, then output length, then prompt length. The seed
goes up by one for each combination, so prompts are not repeated.

All combinations are saved in one file, which is updated after each one, so an interrupted sweep keeps its
finished work. The exit status is 1 if any combination had no successful request.

### Saved runs

```bash
uv run llm-serve-bench run --model qwen2.5:0.5b --base-url http://localhost:11434/v1 \
  --output results/q4.json --label q4 --note "RTX 3060 Ti, driver and Ollama version"
```

The file holds a schema version, the time, the tool version, the base URL, the model, the label and the
note. Each entry in `runs` has the settings, the summary and the raw timings of every request, so
statistics can be recomputed. Times are in seconds.

The API key is never written, and it is removed from error messages. User names, passwords and query
strings are removed from the base URL. The note is saved as given. Prompts are not saved, but
the seed that produces them is.

### Comparing runs

```bash
uv run llm-serve-bench compare results/fp16.json results/8bit.json results/4bit.json
```

`compare` prints a Markdown table that can be pasted into a README or an issue. It has one row per file for
each combination of prompt length, output length and concurrency, as requested in the run. The columns are
TTFT and inter-token latency (p50 and p95), output speed, error rate and cost.

- Runs are named by their `--label`, or by the file name without one.
- Changes in percent are against the first file. The error rate is shown without a change.
- `missing` means the file has no run with that combination, and `n/a` that the value was not measured.
- The exit status is 2 if a file cannot be read, and 1 if the charts cannot be saved.

Charts need matplotlib, which is an optional extra:

```bash
uv sync --extra charts
uv run llm-serve-bench compare results/fp16.json results/4bit.json --charts results/charts
```

This also writes `throughput.png` (output speed) and `ttft-p95.png` to the directory, replacing earlier ones.
Both are plotted against concurrency, with one line per run and one panel for each pair of prompt and output
length. A run without a successful request has no TTFT, so its point is left out.

### Metrics

[docs/methodology.md](docs/methodology.md) defines every metric, and explains how load is generated and what the
numbers cannot tell you.

## Development

```bash
uv sync --extra charts       # install dependencies, without the extra the chart tests are skipped
uv run pytest                # run tests, no GPU needed
uv run ruff check            # lint
uv run ruff format           # format
uv run ruff format --check   # check formatting, as CI does
```

## Roadmap

| Milestone | Goal |
| --- | --- |
| v0.1 Core load generator | Concurrent load, controlled lengths, percentiles, saved runs, first check on a real GPU |
| v0.2 Sweeps and comparison | Sweep files, cost estimates, comparison tables and charts, quantization benchmark |
| v0.3 Ship-ready | End-to-end tests, cross-server benchmark, methodology and results docs, release |

## License

[MIT](LICENSE)
