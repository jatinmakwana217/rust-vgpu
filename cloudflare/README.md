# Hosting RustVGPU AI Studio on Cloudflare

## Architecture

1. **Cloudflare Workers AI (`cloudflare/src/worker.js`)** — *100% serverless, zero servers to maintain, free tier included.*
   Serves the full **AI Coding Agent Studio UI** (live HTML/CSS/JS `<iframe>` preview, download, multi-model chat, and real AI image generation) plus an **OpenAI-compatible API** powered directly by **Cloudflare's global GPUs**:
   - **Coding & Reasoning LLMs:**
     - `@cf/qwen/qwen2.5-coder-32b-instruct` *(default)*
     - `@cf/deepseek-ai/deepseek-r1-distill-qwen-32b`
     - `@cf/meta/llama-3.3-70b-instruct-fp8-fast`
     - `@cf/meta/llama-3.1-8b-instruct-fast`
     - `@cf/qwen/qwq-32b`
   - **Image Generation:**
     - `@cf/black-forest-labs/flux-1-schnell` *(default)*
     - `@cf/stabilityai/stable-diffusion-xl-base-1.0`
     - `@cf/bytedance/stable-diffusion-xl-lightning`
   - **Embeddings:**
     - `@cf/baai/bge-base-en-v1.5`
     - `@cf/baai/bge-small-en-v1.5`

2. **Optional Hybrid Bridge (`cloudflared`)** — Expose your own **RustVGPU-8 + `llama-server`** machine over HTTPS and link it as `origin-rust-vgpu` inside the Worker.

> **Why not run a 2 GB `.gguf` inside a Worker isolate?** Cloudflare Workers have strict per-isolate RAM/CPU limits, so multi-GB GGUF weights cannot execute directly inside a Worker. Workers AI runs those large 8B–70B models directly on Cloudflare's GPUs instead, while `cloudflared` bridges your own RustVGPU host whenever you want both.

## Deploy in 3 Commands

```bash
cd cloudflare
npm install
npx wrangler login
npx wrangler deploy
```

Your full studio & OpenAI-compatible API goes live immediately at:
`https://rust-vgpu-ai-studio.<your-subdomain>.workers.dev`

### Optional Secrets

```bash
# Protect POST endpoints (/v1/chat/completions, /v1/images/generations, /v1/embeddings)
npx wrangler secret put API_KEY

# Bridge your local/VM RustVGPU server via Cloudflare Tunnel
npx wrangler secret put ORIGIN_VGPU_URL
```

## Expose Your Local `rust-vgpu` or Gradio via Cloudflare Tunnel

```bash
# In terminal 1: start RustVGPU-8 + Qwen2.5-Coder-3B (or Qwen3-4B)
./start_ai.sh

# In terminal 2: get a public HTTPS URL (free Quick Tunnel)
bash scripts/cloudflare_tunnel.sh http://127.0.0.1:8080
```
