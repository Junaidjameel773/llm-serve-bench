#!/usr/bin/env bash
# Runs the sweep twice against vLLM, llama.cpp server and Ollama, one server at a time.
# Usage, from the repository root:
#   bash docs/benchmarks/servers/run.sh VLLM LLAMA_SERVER GGUF_FILE OLLAMA
# Ollama must already have the model. Set OLLAMA_MODELS if it is not in the default place.
set -euo pipefail
vllm=$1
llama=$2
gguf=$3
ollama=$4
here=$(dirname "$0")
port=8090
gpu=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)
mkdir -p "$here/logs"
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT
export OLLAMA_HOST=127.0.0.1:$port OLLAMA_NUM_PARALLEL=8 OLLAMA_CONTEXT_LENGTH=1024

for round in 1 2; do
  for name in vllm llama.cpp ollama; do
    # Every server gets fp16 weights, 8 parallel requests and 1024 tokens of context for each.
    case $name in
      vllm)
        model=Qwen/Qwen2.5-0.5B-Instruct
        version="vLLM $("$vllm" --version 2>/dev/null | tail -1)"
        command=("$vllm" serve "$model" --host 127.0.0.1 --port $port --dtype float16
          --gpu-memory-utilization 0.8 --max-model-len 1024 --max-num-seqs 8)
        ;;
      llama.cpp)
        model=qwen2.5-0.5b-instruct-fp16
        version="llama.cpp $("$llama" --version 2>&1 | grep -m1 '^version')"
        command=("$llama" --model "$gguf" --port $port --n-gpu-layers 99
          --ctx-size 8192 --parallel 8)
        ;;
      ollama)
        model=qwen2.5:0.5b-instruct-fp16
        version="Ollama $("$ollama" --version 2>&1 | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | tail -1)"
        command=("$ollama" serve)
        ;;
    esac
    "${command[@]}" > "$here/logs/$name-run$round.log" 2>&1 &
    pid=$!
    # A real request, as Ollama only loads the model when it is asked for something.
    until uv run llm-serve-bench probe --base-url "http://127.0.0.1:$port/v1" \
      --model "$model" 2> /dev/null; do
      kill -0 $pid
      sleep 1
    done
    echo "$name-run$round: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) in use"
    uv run llm-serve-bench run --base-url "http://127.0.0.1:$port/v1" --model "$model" \
      --sweep "$here/sweep.toml" --ignore-eos --seed $((round * 100)) --label "$name-run$round" \
      --note "$gpu, $version, fp16" --output "$here/$name-run$round.json" --force
    kill $pid
    wait $pid || true
    # Child processes may need a moment to free the GPU.
    sleep 5
  done
done
