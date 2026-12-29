#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TIER="${MODEL_TIER:-3b}"
mkdir -p "$DIR/models"

case "$TIER" in
  1.5b|1.5B|coder-1.5b)
    FILE="qwen2.5-coder-1.5b-instruct-q4_0.gguf"
    URL="https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/main/$FILE"
    ALIAS="qwen2.5-coder-1.5b-instruct"
    ;;
  3b|3B|coder-3b)
    FILE="qwen2.5-coder-3b-instruct-q4_k_m.gguf"
    URL="https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct-GGUF/resolve/main/$FILE"
    ALIAS="qwen2.5-coder-3b-instruct"
    ;;
  7b|7B|coder-7b)
    FILE="qwen2.5-coder-7b-instruct-q4_k_m.gguf"
    URL="https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/$FILE"
    ALIAS="qwen2.5-coder-7b-instruct"
    ;;
  qwen3-1.7b|1.7b)
    FILE="Qwen3-1.7B-Q8_0.gguf"
    URL="https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/main/$FILE"
    ALIAS="qwen3-1.7b"
    ;;
  qwen3-4b|4b)
    FILE="Qwen3-4B-Q4_K_M.gguf"
    URL="https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/$FILE"
    ALIAS="qwen3-4b"
    ;;
  *)
    echo "Unknown MODEL_TIER='$TIER'. Use: 1.5b | 3b (default) | 7b | qwen3-1.7b | qwen3-4b" >&2
    exit 1
    ;;
esac

OUT="$DIR/models/$FILE"
if [[ -f "$OUT" ]]; then
  echo "Already downloaded: $OUT ($(du -h "$OUT" | cut -f1))"
else
  echo "Downloading $ALIAS ($FILE)..."
  curl -L --fail --progress-bar -o "$OUT" "$URL"
fi
echo "$OUT|$ALIAS"
