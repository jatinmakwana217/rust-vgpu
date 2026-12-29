#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${MODEL:-$DIR/models/qwen2.5-coder-1.5b-instruct-q4_0.gguf}"
LLAMA_DIR="${LLAMA_DIR:-$DIR/runtime/llama-b13368}"
PORT="${PORT:-8080}"
LLAMA_PORT="${LLAMA_PORT:-8081}"
PROFILE="${PROFILE:-16gb}"

cleanup() {
  if [[ -n "${LLAMA_PID:-}" ]]; then
    kill "$LLAMA_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "Starting local Qwen2.5-Coder-1.5B-Instruct (Q4_0) on 127.0.0.1:${LLAMA_PORT}..."
LD_LIBRARY_PATH="$LLAMA_DIR" "$LLAMA_DIR/llama-server" \
  -m "$MODEL" \
  --alias qwen2.5-coder-1.5b-instruct \
  --host 127.0.0.1 --port "$LLAMA_PORT" \
  -t 4 -c 4096 --n-gpu-layers 0 \
  > "$DIR/runtime/llama-server.log" 2>&1 &
LLAMA_PID=$!

for _ in $(seq 1 60); do
  if curl -sf "http://127.0.0.1:${LLAMA_PORT}/health" >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

echo "Starting RustVGPU-7 (${PROFILE}) on 0.0.0.0:${PORT} connected to Qwen2.5-Coder-1.5B..."
UPSTREAM_API_URL="http://127.0.0.1:${LLAMA_PORT}/v1/chat/completions" \
UPSTREAM_MODEL="qwen2.5-coder-1.5b-instruct" \
exec "$DIR/target/release/vgpu" --serve --port "$PORT" --profile "$PROFILE"
