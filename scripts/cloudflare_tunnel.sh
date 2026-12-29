#!/usr/bin/env bash
set -euo pipefail

# Exposes a local RustVGPU server (default :8080) or Gradio UI (:7860) publicly
# via a free Cloudflare Quick Tunnel (https://*.trycloudflare.com).
# For a permanent custom domain, pass TUNNEL_TOKEN=... from Cloudflare Zero Trust.

TARGET_URL="${1:-http://127.0.0.1:8080}"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$DIR/runtime/cloudflared"

if command -v cloudflared >/dev/null 2>&1; then
  BIN="$(command -v cloudflared)"
elif [[ ! -x "$BIN" ]]; then
  echo "Downloading cloudflared (linux-amd64)..."
  mkdir -p "$DIR/runtime"
  curl -L --fail --progress-bar -o "$BIN" \
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
  chmod +x "$BIN"
fi

if [[ -n "${TUNNEL_TOKEN:-}" ]]; then
  echo "Starting named Cloudflare Tunnel..."
  exec "$BIN" tunnel --no-autoupdate run --token "$TUNNEL_TOKEN"
else
  echo "Starting free Cloudflare Quick Tunnel -> ${TARGET_URL}"
  exec "$BIN" tunnel --no-autoupdate --url "$TARGET_URL"
fi
