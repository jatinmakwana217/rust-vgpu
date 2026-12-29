#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_TIER="${MODEL_TIER:-3b}"
LLAMA_DIR="${LLAMA_DIR:-$DIR/runtime/llama-b13368}"
PORT="${PORT:-8080}"
LLAMA_PORT="${LLAMA_PORT:-8081}"
PROFILE="${PROFILE:-16gb}"
CTX_SIZE="${CTX_SIZE:-8192}"
THREADS="${THREADS:-$(nproc)}"

case "$MODEL_TIER" in
  1.5b|1.5B)
    DEFAULT_MODEL="$DIR/models/qwen2.5-coder-1.5b-instruct-q4_0.gguf"
    DEFAULT_ALIAS="qwen2.5-coder-1.5b-instruct"
    ;;
  3b|3B)
    DEFAULT_MODEL="$DIR/models/qwen2.5-coder-3b-instruct-q4_k_m.gguf"
    DEFAULT_ALIAS="qwen2.5-coder-3b-instruct"
    ;;
  7b|7B)
    DEFAULT_MODEL="$DIR/models/qwen2.5-coder-7b-instruct-q4_k_m.gguf"
    DEFAULT_ALIAS="qwen2.5-coder-7b-instruct"
    ;;
  *)
    DEFAULT_MODEL="$DIR/models/qwen2.5-coder-3b-instruct-q4_k_m.gguf"
    DEFAULT_ALIAS="qwen2.5-coder-3b-instruct"
    ;;
esac

MODEL="${MODEL:-$DEFAULT_MODEL}"
ALIAS="${MODEL_ALIAS:-$DEFAULT_ALIAS}"

if [[ ! -f "$MODEL" ]]; then
  echo "Model not found at $MODEL — downloading tier '$MODEL_TIER'..."
  MODEL_TIER="$MODEL_TIER" "$DIR/scripts/download_model.sh" >/dev/null
fi

cleanup() {
  if [[ -n "${LLAMA_PID:-}" ]]; then
    kill "$LLAMA_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "Starting local ${ALIAS} (${MODEL}) on 127.0.0.1:${LLAMA_PORT} (${THREADS} threads, ctx ${CTX_SIZE})..."
LD_LIBRARY_PATH="$LLAMA_DIR" "$LLAMA_DIR/llama-server" \
  -m "$MODEL" \
  --alias "$ALIAS" \
  --host 127.0.0.1 --port "$LLAMA_PORT" \
  -t "$THREADS" -c "$CTX_SIZE" --n-gpu-layers 0 \
  > "$DIR/runtime/llama-server.log" 2>&1 &
LLAMA_PID=$!

for _ in $(seq 1 90); do
  if curl -sf "http://127.0.0.1:${LLAMA_PORT}/health" >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

echo "Starting RustVGPU-8 (${PROFILE}) on 0.0.0.0:${PORT} connected to ${ALIAS}..."
UPSTREAM_API_URL="http://127.0.0.1:${LLAMA_PORT}/v1/chat/completions" \
UPSTREAM_MODEL="$ALIAS" \
exec "$DIR/target/release/vgpu" --serve --port "$PORT" --profile "$PROFILE"
