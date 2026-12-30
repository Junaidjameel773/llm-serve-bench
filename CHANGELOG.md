# Changelog

## 0.3.0 - 2026-12-30

- Benchmark of vLLM, llama.cpp server and Ollama with the same model
- Methodology page, and a results section in the README
- `--version` flag
- Installation from GitHub without cloning, and releases with a wheel and source archive
- End-to-end test of the installed command
- Fixed the llama.cpp install steps of the quantization benchmark

## 0.2.0 - 2026-12-29

- Benchmark of Qwen2.5-1.5B at 4-bit, 8-bit and fp16

## 0.1.0 - 2026-12-29

- `probe` command that times one streaming request
- `run` command for load tests at a fixed concurrency, with target prompt and output lengths
- Latency percentiles, throughput and error rate
- Cost estimate per 1M output tokens
- JSON results files with run metadata
- Sweeps over concurrency, prompt length and output length from a TOML file
- `compare` command with Markdown tables and optional PNG charts
- vLLM server setup with Docker Compose
