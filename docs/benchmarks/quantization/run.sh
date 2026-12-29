#!/usr/bin/env bash
# Runs the sweep twice against each GGUF variant, one server at a time.
# Usage, from the repository root: bash docs/benchmarks/quantization/run.sh LLAMA_SERVER MODEL_DIR
set -euo pipefail
server=$1
models=$2
here=$(dirname "$0")
port=8090
gpu=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)
build=$("$server" --version 2>&1 | grep -m1 '^version')
mkdir -p "$here/logs"
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT

echo "run,peak_vram_mib,idle_vram_mib,offload" > "$here/vram.csv"
# The variants alternate, so that a slow drift such as heat does not favor one of them.
for round in 1 2; do
  for variant in q4_k_m q8_0 fp16; do
    name=$variant-run$round
    log=$here/logs/$name
    idle=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    # The context is shared by the slots, so each of the 8 requests gets 1024 tokens.
    "$server" --model "$models/qwen2.5-1.5b-instruct-$variant.gguf" --port $port \
      --n-gpu-layers 99 --ctx-size 8192 --parallel 8 --verbosity 4 > "$log.server.log" 2>&1 &
    server_pid=$!
    until curl -sf "http://127.0.0.1:$port/health" > /dev/null; do
      kill -0 $server_pid
      sleep 0.5
    done
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 > "$log.vram" &
    vram_pid=$!
    # Each round has its own seed, and all variants get the same prompts.
    uv run llm-serve-bench run --base-url "http://127.0.0.1:$port/v1" --model "$variant" \
      --sweep "$here/sweep.toml" --ignore-eos --seed $((round * 100)) --label "$name" \
      --note "$gpu, llama.cpp $build, qwen2.5-1.5b-instruct-$variant.gguf" \
      --output "$here/$name.json" --force
    kill $vram_pid $server_pid
    wait $vram_pid $server_pid || true
    offload=$(grep -oE 'offloaded [0-9]+/[0-9]+ layers' "$log.server.log" | tail -1)
    echo "$name,$(sort -n "$log.vram" | tail -1),$idle,$offload" >> "$here/vram.csv"
  done
done
