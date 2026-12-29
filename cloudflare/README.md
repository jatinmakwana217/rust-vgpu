# Hosting RustVGPU-9 AI Studio on Cloudflare

This folder contains a **complete, self-hosted, full-stack AI Studio website** built on **Cloudflare Workers AI** — no dedicated GPU server required, free tier included.

## All Working Features
1. **AI Coding Agent Studio** — Multi-model (`Qwen2.5-Coder 32B`, `DeepSeek-R1 32B`, `Llama 3.3 70B`, `Llama 3.1 8B`, `QwQ 32B`), prompt presets, **multi-turn code refinement**, editable code box, **live sandboxed HTML/CSS/JS `<iframe>` preview**, Pop Out, Copy, and Download (`.html`, `.py`, `.rs`, `.js`).
2. **Image Generator Studio** — `FLUX.1 Schnell`, `SDXL Base 1.0`, `SDXL Lightning`, negative prompt, steps control, session gallery, and PNG download.
3. **Multi-Model Chat** — Full multi-turn conversation history, editable system prompt, temperature & max tokens, copy reply, clear history.
4. **RAG Embeddings & Similarity Search** — Live `@cf/baai/bge-base-en-v1.5` / `bge-small-en-v1.5` embeddings with real-time cosine similarity ranking bars.
5. **vGPU Status & Live Benchmarks** — Shows Cloudflare model registry and, when bridged via `ORIGIN_VGPU_URL`, displays live **`RustVGPU-9` VRAM telemetry** (peak VRAM, fragmentation %) and runs `POST /v1/gpu/benchmark`.
6. **API Explorer** — Copy-paste `cURL`, Python (`openai` SDK), and JavaScript `fetch` snippets targeting your live Worker URL.

## Option 1 — Auto-Deploy Directly From GitHub Actions (Recommended)
1. In GitHub repo → **Settings → Secrets and variables → Actions**, add:
   - `CLOUDFLARE_API_TOKEN` (Cloudflare API token with Workers edit permissions)
   - `CLOUDFLARE_ACCOUNT_ID` (your Cloudflare Account ID)
2. Go to **Actions → Deploy Cloudflare AI Studio → Run workflow** (or push to `cloudflare/`).

## Option 2 — Deploy in 3 Commands (CLI)
```bash
cd cloudflare
npm install
npx wrangler login
npx wrangler deploy
```

Your complete website & OpenAI-compatible API goes live at:
`https://rust-vgpu-ai-studio.<your-subdomain>.workers.dev`

### Optional Secrets
```bash
# Protect POST endpoints (/v1/chat/completions, /v1/images/generations, /v1/embeddings, /v1/gpu/benchmark)
npx wrangler secret put API_KEY

# Bridge your own self-hosted RustVGPU-9 + llama-server over HTTPS via Cloudflare Tunnel
npx wrangler secret put ORIGIN_VGPU_URL
```

## Option 3 — Expose Self-Hosted `RustVGPU-9` or Gradio via Cloudflare Tunnel
```bash
# Terminal 1: start RustVGPU-9 + Qwen2.5-Coder-3B
./start_ai.sh

# Terminal 2: public HTTPS URL (free Quick Tunnel)
bash scripts/cloudflare_tunnel.sh http://127.0.0.1:8080
# or for Gradio:
bash scripts/cloudflare_tunnel.sh http://127.0.0.1:7860
```
