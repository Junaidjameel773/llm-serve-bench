# vLLM, llama.cpp server and Ollama with the same model

How do the three supported servers compare with Qwen2.5-0.5B-Instruct in fp16 on one RTX 3060 Ti?

vLLM and llama.cpp server can be compared directly here. Ollama cannot, because its outputs were shorter (see
[Output lengths](#output-lengths)).

## Results

Each cell shows round 1 / round 2. All 1,440 measured requests succeeded.

Output speed over all requests, in tokens/s (higher is better):

| Prompt tokens | Concurrency | vLLM | llama.cpp server | Ollama (shorter outputs) |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | 305.6 / 305.4 | 255.4 / 255.0 | 257.7 / 254.3 |
| 128 | 4 | 1067.2 / 1064.8 | 920.7 / 917.1 | 822.4 / 723.1 |
| 128 | 8 | 1960.4 / 1952.6 | 1433.3 / 1430.0 | 907.4 / 957.7 |
| 512 | 1 | 295.6 / 295.0 | 242.8 / 241.9 | 244.5 / 238.7 |
| 512 | 4 | 958.5 / 954.6 | 807.6 / 806.2 | 334.7 / 286.0 |
| 512 | 8 | 1593.9 / 1582.5 | 1160.2 / 1163.1 | 874.8 / 649.0 |

p95 TTFT, in ms (lower is better):

| Prompt tokens | Concurrency | vLLM | llama.cpp server | Ollama (shorter outputs) |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | 11.7 / 11.8 | 13.3 / 13.3 | 13.4 / 14.8 |
| 128 | 4 | 28.6 / 28.6 | 46.5 / 40.8 | 34.7 / 36.6 |
| 128 | 8 | 48.9 / 49.3 | 73.7 / 69.4 | 59.3 / 78.8 |
| 512 | 1 | 23.4 / 23.6 | 30.1 / 30.1 | 29.7 / 31.4 |
| 512 | 4 | 74.3 / 74.7 | 107.5 / 107.5 | 903.4 / 107.6 |
| 512 | 8 | 143.6 / 142.0 | 199.6 / 200.6 | 225.3 / 274.6 |

![Output speed against concurrency](throughput.png)

![p95 TTFT against concurrency](ttft-p95.png)

[`table.md`](table.md) has the full comparison, including inter-token latency.

## What the numbers show

- vLLM had the highest output speed and the lowest p95 TTFT in every combination. Ollama's median TTFT was lower
  than vLLM's with 8 requests in flight, and with 4 at prompt length 512.
- vLLM's lead over llama.cpp server in output speed is 20% to 22% with one request at a time, 16% to 19% with four
  and 36% to 37% with eight.
- With one request at a time, Ollama and llama.cpp server generate at about the same speed. Ollama runs its own build of
  llama.cpp's server internally.
- With several requests in flight, some Ollama streams paused for up to 0.85 seconds. At prompt length 512 and
  concurrency 4 it was slow in both rounds, even slower than with 8 requests. The causes were not investigated here.
  [ollama/ollama#20398](https://github.com/ollama/ollama/issues/20398) reports a likely one: without a unified KV cache,
  the llama-server inside Ollama decodes much more slowly when the active requests sit in non-adjacent slots, which
  happens when requests of different lengths overlap, as Ollama's did here. The workaround reported there,
  `LLAMA_ARG_KV_UNIFIED=1`, was not tested in these runs.

## Output lengths

The sweep asks for exactly 128 output tokens with `ignore_eos`. vLLM and llama.cpp server followed it for every
request. Ollama ignored it and stopped when the model ended its answer:

| | Requests below 128 tokens | Mean output tokens | Shortest |
| --- | ---: | ---: | ---: |
| vLLM | 0 of 480 | 128.0 | 128 |
| llama.cpp server | 0 of 480 | 128.0 | 128 |
| Ollama | 236 of 480 | 96.5 | 10 |

Shorter outputs mean more prompts to process per generated token, and requests that end at different times. Both change
output speed and TTFT, so Ollama's numbers include an effect that has nothing to do with how fast it is.

## Spread between rounds

Output speed differed between rounds by up to 0.7% for vLLM, 0.4% for llama.cpp server and 26% for Ollama. Ollama's output
lengths also differed between rounds.

Some measurements are short: 40 requests with 8 in flight took vLLM less than 4 seconds.

## Setup

| | |
| --- | --- |
| Date | 29 December 2026 |
| GPU | NVIDIA GeForce RTX 3060 Ti, 8 GB, otherwise idle |
| Driver | 595.112.07 |
| Client | llm-serve-bench 0.1.0, on the same machine as the servers |

| | vLLM | llama.cpp server | Ollama |
| --- | --- | --- | --- |
| Version | 0.36.0 (PyTorch 2.14.0, CUDA 13.0) | b13797 (commit 52df7c2ec, CUDA 12.8 build) | 0.40.26 |
| Model | [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | `qwen2.5-0.5b-instruct-fp16.gguf` from [`Qwen/Qwen2.5-0.5B-Instruct-GGUF`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) | [`qwen2.5:0.5b-instruct-fp16`](https://ollama.com/library/qwen2.5:0.5b-instruct-fp16) |
| Weights | fp16, set with `--dtype float16` | fp16 GGUF | fp16 GGUF |
| Parallel requests | 8 (`--max-num-seqs`) | 8 (`--parallel`) | 8 (`OLLAMA_NUM_PARALLEL`) |
| Context per request | 1024 (`--max-model-len`) | 1024 (`--ctx-size 8192` for 8 slots) | 1024 (`OLLAMA_CONTEXT_LENGTH`) |
| VRAM in use after loading | 6141 MiB | 1257 MiB | 1301 MiB |

All other settings were defaults. vLLM's VRAM use is not what the model needs: it reserves memory for its cache up
to `--gpu-memory-utilization 0.8`.

The [sweep](sweep.toml) has 40 measured requests per combination after 8 warm-up requests. Prompts of 128 and 512 words came to 157
and 541 tokens on every server. All servers got the same prompts, and the two rounds used different ones.

The SHA-256 of the GGUF file used with llama.cpp server is
`8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc`.

## Reproducing it

Install vLLM as described in the [main README](../../../README.md#starting-a-vllm-server) and llama.cpp as in the
[quantization benchmark](../quantization/README.md#reproducing-it), and [install Ollama](https://ollama.com/download).
Then, from the root of this repository:

```bash
uvx --from huggingface_hub hf download Qwen/Qwen2.5-0.5B-Instruct-GGUF \
  qwen2.5-0.5b-instruct-fp16.gguf --local-dir servers/models
ollama pull qwen2.5:0.5b-instruct-fp16
bash docs/benchmarks/servers/run.sh servers/vllm/.venv/bin/vllm servers/llama.cpp/llama-server \
  servers/models/qwen2.5-0.5b-instruct-fp16.gguf "$(command -v ollama)"
```

[`run.sh`](run.sh) holds the exact server and client commands. It took 10 minutes, and replaces the JSON files in this
directory. If Ollama runs as a service under its own user, set `OLLAMA_MODELS` to a directory that holds the model and that
you can read. The table and charts come from:

```bash
cd docs/benchmarks/servers
uv run --extra charts llm-serve-bench compare vllm-run1.json vllm-run2.json \
  llama.cpp-run1.json llama.cpp-run2.json ollama-run1.json ollama-run2.json --charts . > table.md
```
