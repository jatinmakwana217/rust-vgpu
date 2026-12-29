#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_TIER="${MODEL_TIER:-3b}"
LLAMA_TAG="${LLAMA_TAG:-b13368}"
LLAMA_DIR="${LLAMA_DIR:-$DIR/runtime/llama-${LLAMA_TAG}}"
PORT="${PORT:-8080}"
LLAMA_PORT="${LLAMA_PORT:-8081}"
PROFILE="${PROFILE:-16gb}"
CTX_SIZE="${CTX_SIZE:-8192}"
THREADS="${THREADS:-$(nproc)}"

case "$MODEL_TIER" in
  1.5b|1.5B|coder-1.5b)
    DEFAULT_MODEL="$DIR/models/qwen2.5-coder-1.5b-instruct-q4_0.gguf"
    DEFAULT_ALIAS="qwen2.5-coder-1.5b-instruct"
    ;;
  3b|3B|coder-3b)
    DEFAULT_MODEL="$DIR/models/qwen2.5-coder-3b-instruct-q4_k_m.gguf"
    DEFAULT_ALIAS="qwen2.5-coder-3b-instruct"
    ;;
  7b|7B|coder-7b)
    DEFAULT_MODEL="$DIR/models/qwen2.5-coder-7b-instruct-q4_k_m.gguf"
    DEFAULT_ALIAS="qwen2.5-coder-7b-instruct"
    ;;
  qwen3-1.7b|1.7b)
    DEFAULT_MODEL="$DIR/models/Qwen3-1.7B-Q8_0.gguf"
    DEFAULT_ALIAS="qwen3-1.7b"
    ;;
  qwen3-4b|4b)
    DEFAULT_MODEL="$DIR/models/Qwen3-4B-Q4_K_M.gguf"
    DEFAULT_ALIAS="qwen3-4b"
    ;;
  *)
    echo "Unknown MODEL_TIER='$MODEL_TIER'. Use: 1.5b | 3b | 7b | qwen3-1.7b | qwen3-4b" >&2
    exit 1
    ;;
esac

MODEL="${MODEL:-$DEFAULT_MODEL}"
ALIAS="${MODEL_ALIAS:-$DEFAULT_ALIAS}"

if [[ ! -x "$DIR/target/release/vgpu" ]]; then
  echo "Release binary not found — building RustVGPU..."
  (cd "$DIR" && cargo build --release)
fi

if [[ ! -x "$LLAMA_DIR/llama-server" ]]; then
  echo "llama-server not found — downloading (${LLAMA_TAG})..."
  mkdir -p "$DIR/runtime"
  TMP_TAR="$DIR/runtime/llama.tar.gz"
  curl -L --fail --progress-bar -o "$TMP_TAR" \
    "https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_TAG}/llama-${LLAMA_TAG}-bin-ubuntu-x64.tar.gz"
  tar -xzf "$TMP_TAR" -C "$DIR/runtime"
  rm -f "$TMP_TAR"
fi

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
