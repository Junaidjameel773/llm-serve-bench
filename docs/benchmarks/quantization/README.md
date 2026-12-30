# Qwen2.5-1.5B at 4-bit, 8-bit and fp16

How much faster does llama.cpp server get when only the quantization of the model changes?

This measures speed, not output quality. Quantization can make answers worse, and nothing here shows by how much.

## Results

Each cell shows round 1 / round 2. All 1,440 measured requests succeeded and produced the full 128 output tokens.

Output speed over all requests, in tokens/s (higher is better):

| Prompt tokens | Concurrency | q4_k_m | q8_0 | fp16 |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | 265.9 / 259.1 | 190.0 / 186.2 | 110.0 / 108.2 |
| 128 | 4 | 619.5 / 586.8 | 606.3 / 584.8 | 397.6 / 395.0 |
| 128 | 8 | 765.2 / 726.3 | 795.2 / 758.8 | 678.7 / 674.3 |
| 512 | 1 | 244.9 / 238.9 | 179.8 / 175.5 | 105.7 / 104.1 |
| 512 | 4 | 505.9 / 482.9 | 495.9 / 474.3 | 345.4 / 340.8 |
| 512 | 8 | 600.1 / 570.7 | 620.9 / 589.8 | 540.8 / 531.4 |

p95 TTFT, in ms (lower is better):

| Prompt tokens | Concurrency | q4_k_m | q8_0 | fp16 |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | 22.6 / 24.1 | 22.6 / 23.5 | 25.3 / 25.9 |
| 128 | 4 | 73.6 / 75.0 | 72.8 / 76.1 | 94.9 / 91.1 |
| 128 | 8 | 142.3 / 146.9 | 142.0 / 146.4 | 165.9 / 168.1 |
| 512 | 1 | 62.1 / 62.8 | 58.0 / 61.0 | 66.9 / 69.8 |
| 512 | 4 | 234.8 / 242.7 | 226.3 / 241.6 | 256.3 / 275.3 |
| 512 | 8 | 462.8 / 487.8 | 434.1 / 443.4 | 478.6 / 516.7 |

Peak VRAM use, the same in both rounds. 13 MiB were in use before each server started:

| Variant | File size | Peak VRAM | Layers on the GPU |
| --- | ---: | ---: | ---: |
| q4_k_m | 1.12 GB | 1401 MiB | 29 of 29 |
| q8_0 | 1.89 GB | 2031 MiB | 29 of 29 |
| fp16 | 3.56 GB | 3427 MiB | 29 of 29 |

![Output speed against concurrency](throughput.png)

![p95 TTFT against concurrency](ttft-p95.png)

[`table.md`](table.md) has the full comparison, including inter-token latency.

## What the numbers show

- With one request at a time, q4_k_m is 2.3 to 2.4 times as fast as fp16, and q8_0 is 1.7 times as fast.
- The gain shrinks as concurrency grows. With 8 requests in flight, q4_k_m is 7% to 13% faster than fp16, and
  q8_0 is 11% to 17% faster.
- With 8 requests in flight, q8_0 is 3% to 5% faster than q4_k_m in both rounds. That is about the size of the
  difference between rounds, so it is weak evidence.
- Prompt processing changes much less than generation, so TTFT is similar for all three.

## Spread between rounds

Round 2 was slower than round 1 in output speed for every combination: by up to 5.3% for q4_k_m, 5.0% for q8_0
and 1.7% for fp16. The cause was not investigated. The variants alternate within a round, so the slowdown does not favor one of
them. The largest difference in p95 TTFT was 8.0% (fp16, prompt 512, concurrency 8).

Differences between variants of about 5% or less should not be relied on.

## Setup

| | |
| --- | --- |
| Date | 29 December 2026 |
| GPU | NVIDIA GeForce RTX 3060 Ti, 8 GB, otherwise idle |
| Driver | 595.112.07 |
| Server | llama.cpp b13797 (commit 52df7c2ec), release build for Ubuntu with CUDA 12.8 |
| Model | [`Qwen/Qwen2.5-1.5B-Instruct-GGUF`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) |
| Client | llm-serve-bench 0.1.0, on the same machine as the server |

Every variant used the same server flags: all layers on the GPU, 8 parallel slots and a context of 8192 tokens, which
gives each slot 1024. Other flags were left at their defaults, except for more detailed logging.

The [sweep](sweep.toml) has 40 measured requests per combination after 8 warm-up requests, with `--ignore-eos`.
Prompts of 512 words came to 541 tokens with the chat template. All variants got the same prompts, and the two rounds used different ones.

SHA-256 of the model files:

```text
6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e  qwen2.5-1.5b-instruct-q4_k_m.gguf
d7efb072e7724d25048a4fda0a3e10b04bdef5d06b1403a1c93bd9f1240a63c8  qwen2.5-1.5b-instruct-q8_0.gguf
fc89e330deb3fd8fa560f1c0f35a1e2b8da96d59e13445559ed190307a6f5649  qwen2.5-1.5b-instruct-fp16.gguf
```

## Reproducing it

These steps were checked from a clean clone on the same machine on 30 December 2026.

From the root of this repository, install the
[llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b13797). Its two archives, the program and the CUDA
libraries, must be unpacked into the same directory:

```bash
mkdir -p servers/llama.cpp
for name in llama cudart-llama; do
  curl -fL "https://github.com/ggml-org/llama.cpp/releases/download/b13797/$name-b13797-bin-ubuntu-cuda-12.8-x64.tar.gz" |
    tar xz --strip-components=1 -C servers/llama.cpp
done
```

Then download the models and run the benchmark:

```bash
uvx --from huggingface_hub hf download Qwen/Qwen2.5-1.5B-Instruct-GGUF \
  qwen2.5-1.5b-instruct-q4_k_m.gguf qwen2.5-1.5b-instruct-q8_0.gguf \
  qwen2.5-1.5b-instruct-fp16.gguf --local-dir servers/models
bash docs/benchmarks/quantization/run.sh servers/llama.cpp/llama-server servers/models
```

[`run.sh`](run.sh) holds the exact server and client commands. It took 12 minutes, and replaces the JSON files
and [`vram.csv`](vram.csv) in this directory. The table and charts come from:

```bash
cd docs/benchmarks/quantization
uv run --extra charts llm-serve-bench compare fp16-run1.json fp16-run2.json \
  q8_0-run1.json q8_0-run2.json q4_k_m-run1.json q4_k_m-run2.json --charts . > table.md
```
