#!/usr/bin/env bash
set -euo pipefail

# One-command bootstrap for a fresh GitHub clone / Codespaces / Linux server.
# Builds RustVGPU, downloads prebuilt llama-server, fetches the Qwen2.5-Coder GGUF model,
# and optionally installs the Gradio AI Coding Agent UI.

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_TIER="${MODEL_TIER:-3b}"
LLAMA_TAG="${LLAMA_TAG:-b13368}"
INSTALL_GRADIO="${INSTALL_GRADIO:-1}"
SKIP_MODEL="${SKIP_MODEL:-0}"

echo "=== RustVGPU Full Setup (MODEL_TIER=${MODEL_TIER}) ==="

mkdir -p "$DIR/models" "$DIR/runtime"

# 1. Build RustVGPU release binary
if command -v cargo >/dev/null 2>&1; then
  echo "[1/4] Building RustVGPU in release mode..."
  (cd "$DIR" && cargo build --release)
else
  echo "ERROR: Rust/Cargo not found. Install from https://rustup.rs first." >&2
  exit 1
fi

# 2. Download prebuilt llama-server runtime (Linux x86_64) if missing
LLAMA_BIN="$DIR/runtime/llama-${LLAMA_TAG}/llama-server"
if [[ -x "$LLAMA_BIN" ]]; then
  echo "[2/4] llama-server already present at $LLAMA_BIN"
else
  echo "[2/4] Downloading prebuilt llama-server (${LLAMA_TAG})..."
  URL="https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_TAG}/llama-${LLAMA_TAG}-bin-ubuntu-x64.tar.gz"
  TMP_TAR="$DIR/runtime/llama.tar.gz"
  curl -L --fail --progress-bar -o "$TMP_TAR" "$URL"
  tar -xzf "$TMP_TAR" -C "$DIR/runtime"
  rm -f "$TMP_TAR"
fi

# 3. Download Qwen2.5-Coder GGUF model (auto-fetched from Hugging Face because GitHub limits files to 100 MB)
if [[ "$SKIP_MODEL" == "1" ]]; then
  echo "[3/4] Skipping model download (SKIP_MODEL=1)."
else
  echo "[3/4] Fetching Qwen2.5-Coder (${MODEL_TIER}) GGUF model..."
  MODEL_TIER="$MODEL_TIER" "$DIR/scripts/download_model.sh"
fi

# 4. Install Gradio AI Coding Agent virtualenv
if [[ "$INSTALL_GRADIO" == "1" ]]; then
  echo "[4/4] Setting up Gradio AI Coding Agent virtualenv..."
  if [[ ! -x "$DIR/gradio_app/.venv/bin/python" ]]; then
    python3 -m venv "$DIR/gradio_app/.venv"
  fi
  "$DIR/gradio_app/.venv/bin/pip" install -q --upgrade pip
  "$DIR/gradio_app/.venv/bin/pip" install -q -r "$DIR/gradio_app/requirements.txt"
else
  echo "[4/4] Skipping Gradio setup (INSTALL_GRADIO=0)."
fi

echo ""
echo "=== Setup Complete ==="
echo "Start RustVGPU + Qwen2.5-Coder (${MODEL_TIER}):  ./start_ai.sh"
echo "Start Gradio AI Coding Agent UI:               GRADIO_SHARE=1 ./gradio_app/.venv/bin/python gradio_app/app.py"
