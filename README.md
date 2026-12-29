# RustVGPU (`vgpu`)

An **open-source, zero-dependency virtual (software) GPU written from scratch in Rust**.

Designed to model real GPU architecture while extracting high performance from ordinary CPUs via **runtime AVX2+FMA SIMD dispatch**, **multi-core workgroup scheduling**, **sparse 4 GiB / 8 GiB / 16 GiB demand-paged VRAM**, and **FP16 / INT8 / Q4_0 reduced-precision compute**.

## Live Gradio Tester & AI Coding Agent

- **Live Demo (temporary Gradio share link):** https://eef6617254d63f853c.gradio.live
  - Tabs:
    - **AI Coding Agent** — Generates **full single-file code** (`Web App HTML/CSS/JS`, `Python`, `Rust`, `JS Widget`, up to **`3,072` tokens**) using live **`Qwen2.5-Coder-3B-Instruct (Q4_K_M)`**, shows editable syntax-highlighted code with one-click file download, renders HTML/CSS/JS inside a **live sandboxed `<iframe>` preview**, runs/compiles **Python & Rust** live, and supports **multi-turn refinement & error fixing**.
    - **GPU Status**, **Live Benchmarks** (`SGEMM`, `Q8`, `Q4_0`, `F16C`, `VecFMA`), **Quick Chat**, and **Image Gen (RGBA Causal-MMDiT)**.
  - *Note:* `*.gradio.live` share links are temporary (up to 1 week, best effort, while the host VM runs).
- **Permanent 24/7 Hosting (Free):** Deploy [`gradio_app/Dockerfile`](gradio_app/Dockerfile) to a free **Hugging Face Docker Space** (see [`gradio_app/SPACE_README.md`](gradio_app/SPACE_README.md)) so anyone can test it permanently at `https://<user>-<space>.hf.space`.

## Full Setup From GitHub (Automatic Model Handling)

> **Why isn't the 2 GB `.gguf` file committed inside Git?** GitHub rejects files over **100 MB** in Git repositories. Instead, this repo handles models **automatically** on first setup/launch by fetching `Qwen2.5-Coder` (`1.5b`, `3b`, or `7b`) and the `llama-server` runtime into the gitignored `models/` and `runtime/` folders.

### Option A — 1-Command Clone & Run (Linux x86_64)
```bash
git clone https://github.com/jatinmakwana217/rust-vgpu.git
cd rust-vgpu
bash scripts/setup.sh     # builds RustVGPU, downloads llama-server + Qwen2.5-Coder-3B Q4_K_M, installs Gradio
./start_ai.sh             # launches API on :8080 (auto-downloads model/runtime if missing)
# In another terminal (or add GRADIO_SHARE=1 for a public link):
GRADIO_SHARE=1 ./gradio_app/.venv/bin/python gradio_app/app.py
```

### Option B — GitHub Codespaces (1-Click in Browser)
Click **Code → Codespaces → Create codespace on main** on GitHub. [`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json) automatically installs Rust + Python, runs `scripts/setup.sh`, and forwards ports **`8080`** (RustVGPU API) and **`7860`** (Gradio AI Coding Agent).

### Option C — Docker Compose
```bash
MODEL_TIER=3b docker compose up --build
```
Models and runtime are cached in `./models` and `./runtime` volumes.

### Option D — Host Full System on Cloudflare (Workers AI + Tunnel)
Deploy the full multi-model **AI Coding Agent Studio**, **live HTML preview**, **FLUX.1 / SDXL image generation**, **embeddings**, and **OpenAI-compatible API** globally on Cloudflare's free/serverless edge (see [`cloudflare/README.md`](cloudflare/README.md)):
```bash
cd cloudflare
npm install
npx wrangler login
npx wrangler deploy
```
Supported Cloudflare Workers AI models built right in:
- **Coding / Reasoning LLMs:** `qwen2.5-coder-32b-instruct`, `deepseek-r1-distill-qwen-32b`, `llama-3.3-70b-instruct-fp8-fast`, `llama-3.1-8b-instruct-fast`, `qwq-32b`
- **Image Generation:** `flux-1-schnell`, `stable-diffusion-xl-base-1.0`, `stable-diffusion-xl-lightning`
- **Embeddings:** `bge-base-en-v1.5`, `bge-small-en-v1.5`
- **Hybrid Bridge:** Expose your own local `rust-vgpu` server with `bash scripts/cloudflare_tunnel.sh http://127.0.0.1:8080` and set `ORIGIN_VGPU_URL` in Cloudflare.

### Local GGUF Model Tiers (`MODEL_TIER`)
- `1.5b` — `Qwen2.5-Coder-1.5B-Instruct (Q4_0)` (~1.0 GB, fastest)
- `3b` — `Qwen2.5-Coder-3B-Instruct (Q4_K_M)` (~2.0 GB, default balanced)
- `7b` — `Qwen2.5-Coder-7B-Instruct (Q4_K_M)` (~4.5 GB, best coding)
- `qwen3-1.7b` — `Qwen3-1.7B (Q8_0)` (~1.75 GB, reasoning + coding)
- `qwen3-4b` — `Qwen3-4B (Q4_K_M)` (~2.4 GB, strong reasoning + coding)

### GitHub Actions CI
Every push to `main` runs [`.github/workflows/ci.yml`](.github/workflows/ci.yml): `cargo test`, `cargo build --release`, live `16 GiB` benchmarks, shell script syntax checks, Gradio smoke tests, and uploads the compiled **`rust-vgpu-linux-x64`** binary artifact.

- **Run Gradio manually:**
  ```bash
  ./start_ai.sh &   # starts llama-server + RustVGPU-8 on :8080
  pip install -r gradio_app/requirements.txt
  GRADIO_SHARE=1 python3 gradio_app/app.py
  ```

## Honest Expectations

- **VRAM capacity (4 GiB / 8 GiB):** Fully real inside the virtual address space, backed lazily in **2 MiB pages** by host system RAM (with page reclamation on free). Untouched pages consume **0 bytes** of physical RAM.
- **Compute speed:** A software GPU runs on your host CPU cores, not thousands of physical GPU cores. It will **not** beat a physical RTX-class GPU on raw teraflops — no software can bypass physical silicon limits. Where `RustVGPU` excels is **zero-hardware portability, open-source transparency, custom architectures, learning, prototyping AI/graphics pipelines, and squeezed CPU SIMD performance**.

## Features

| Subsystem | Module | Highlights |
| --- | --- | --- |
| **Hybrid VRAM** | `src/memory.rs` | `Standard4GiB` / `Power8GiB` / `Ultra16GiB` / `Compact64MiB` / `Custom` profiles, 2 MiB sparse demand-paged buffers **plus** 64-byte aligned zero-copy slabs, **peak VRAM, alloc/free counters, and fragmentation ratio telemetry** |
| **Reduced Precision** | `src/precision.rs` | Hardware **`F16C`** `f16` (2×), symmetric `i8` / Q8 (4×), and `ggml`-compatible **`Q4_0` 4-bit block quantization (7.11× smaller)** |
| **SIMD Compute Engine** | `src/compute.rs` | Runtime `AVX2 + FMA + F16C` detection (scalar fallback), `6×16` / `4×16` packed **SGEMM**, AVX2 **`Q8` `dot4`**, AVX2 **`Q4_0` `dot4`**, **multi-SM parallel `F16C`**, AVX2 **`ReLU`**, **`dot_f32` / `batch_cosine_similarity`**, **fused `MatMul+Bias+GELU`**, **parallel `Conv2D 3×3`**, 4× unrolled **VecFMA**, **RMSNorm**, **RoPE**, **SwiGLU**, **GELU**, **Softmax**, **LayerNorm** |
| **GGUF Loader** | `src/gguf.rs` | Zero-dependency GGUF v2/v3 parser (metadata, architecture, tensor directory, `F32`/`F16`/`Q4_0`/`Q8_0` layouts) |
| **GQA Q8 / Q4_0 Transformer** | `src/llm.rs` | Decoder-only Transformer with **Grouped-Query Attention (`8/2`, 4× smaller KV-cache)**, RoPE, SwiGLU, and selectable **`Q8` or `Q4_0`** weights |
| **Image Gen (Causal-MMDiT)** | `src/image_gen.rs` | `Qwen-Image-2.1`-inspired Single-Stream Causal-MMDiT, hybrid attention w/ prefix KV-cache reuse, Euler Flow-Matching (`8`-step Turbo), 16× 64-ch RGBA VAE decoder |
| **RGBA PNG Encoder** | `src/png.rs` | Zero-dependency 32-bit RGBA PNG + Base64 encoder (stored DEFLATE, CRC32, Adler-32) |
| **OpenAI-Compat HTTP Service** | `src/server.rs` | Zero-dependency HTTP/1.1 API (`GET /`, `/health`, `/v1/models`, `/v1/gpu/status`, `POST /v1/gpu/benchmark`, `POST /v1/chat/completions` w/ SSE, **`POST /v1/images/generations`**, `GET /v1/images/<id>.png`) |
| **SIMT Shader VM** | `src/isa.rs` | Programmable register-based bytecode VM (`f0..f15`, `u0..u7`), shared workgroup memory, `Barrier` sync |
| **3D Rasterizer** | `src/raster.rs` | Zero-copy slab render targets, perspective transform, backface culling, barycentric rasterization, `f32` Z-buffer, Lambertian lighting, PPM output |

## Connecting Real `Qwen-Image-2.1` or Coding Models

Full **`Qwen-Image-2.1`** weights are ~33 GB (`Qwen3-VL-8B` + 7B 32-layer DiT + 64-ch RGBA VAE), so they require a real GPU server rather than a CPU-only VM. By default, `RustVGPU-9` runs compact deterministic demo weights inside its VRAM slabs so the full pipeline works standalone. To connect real hosted or local GPU servers:

```bash
# Real coding LLM bridge (Ollama / llama.cpp / vLLM / OpenAI-compatible)
export UPSTREAM_API_URL="http://127.0.0.1:11434/v1/chat/completions"
export UPSTREAM_MODEL="qwen2.5-coder:1.5b"

# Real Qwen-Image-2.1 bridge (Diffusers / vLLM-Omni / ComfyUI OpenAI-compatible endpoint)
export IMAGE_UPSTREAM_URL="http://<gpu-host>:8000/v1/images/generations"
export IMAGE_UPSTREAM_MODEL="Qwen-Image-2.1"

cargo run --release -- --serve --port 8080 --profile 16gb
```

## Benchmarks (4-core Intel Xeon @ 2.30 GHz)

| Workload | v0.2.0 | v0.3.0 | v0.4.0 | v0.5.0 | v0.6.0 | v0.7.0 (`16 GiB`) | v0.9.0 (`16 GiB`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SGEMM `1024×1024×1024` FP32** | `24.24 GFLOPS` | `85.62 GFLOPS` | `88.12 GFLOPS` | `90.77 GFLOPS` | `100.38 GFLOPS` | `83.53 GFLOPS` | **`89.30 GFLOPS`** (`24.05 ms`) |
| **MatMulQ8 `512×512×512` INT8** | `5.97 GOPS` | `6.26 GOPS` | `99.72 GOPS` | `74.26 GOPS` | `66.46 GOPS` | `63.62 GOPS` | **`105.68 GOPS`** (`2.54 ms`, 4× smaller) |
| **MatMulQ4 `512×512×512` Q4_0** | — | — | — | `21.44 GOPS` | `26.18 GOPS` | `15.74–26.18 GOPS` | **`36.57 GOPS`** (`7.34 ms`, **7.11× smaller**) |
| **F16C `4M` floats round-trip** | — | — | — | — | — | — | **`4.59 GB/s`** (`10.97 ms`, multi-SM) |
| **VecFMA `4M` floats (`64 MiB`)** | `0.21 GB/s` | `23.81 GB/s` | `20.06 GB/s` | `24.95 GB/s` | `22.00 GB/s` | `32.79 GB/s` | **`22.99 GB/s`** (`2.92 ms`) |
| **Fused `MatMul+Bias+GELU` `512³`** | — | — | — | — | — | — | **`30.74 GFLOPS`** (`8.81 ms`) |
| **Conv2D `3×3` `512×512` (parallel)** | — | — | — | — | — | — | **`3.45 ms`** (`75.88 MPix/s`) |
| **RAG CosineSim `1024×384` (AVX2)** | — | — | — | — | — | — | **`0.40 ms`** (`2.56M vecs/s`) |
| **LLM GQA Q8 (`2.36M` params)** | — | — | `46.1 tok/s` | `33.1 tok/s` | `45.3 tok/s` | `47.0 tok/s` | **`54.8 tok/s`** (`2.19 MiB` + `1.00 MiB` KV) |
| **LLM GQA Q4_0 (`2.36M` params)** | — | — | — | — | `53.5 tok/s` | `58.7 tok/s` | **`76.8 tok/s`** (`1.23 MiB` + `1.00 MiB` KV) |
| **ImageDiT (`256×256`, 8-step RGBA)** | — | — | — | — | — | `812.68 ms` | **`727.93 ms`** (`KV reused 7×`) |
| **Real `Qwen2.5-Coder-1.5B` Q4_0** | — | — | — | — | — | `15.9 tok/s` gen / `30.7 tok/s` prompt | — |
| **Real `Qwen2.5-Coder-3B` Q4_K_M** | — | — | — | — | — | **`10.1 tok/s` gen / `25.8 tok/s` prompt** *(v0.8.0 default, `8192` ctx)* | — |
| **3D Lit Cube (`512×512`)** | `30.06 ms` | `4.63 ms` | `4.73 ms` | `4.54 ms` | `4.97 ms` | `4.54 ms` | **`4.75 ms`** |

## Quick Start

```bash
# Run all unit tests (13/13)
cargo test

# Run full benchmark suite (4 GiB, 8 GiB, or 16 GiB profile)
cargo run --release -- --profile 16gb

# Inspect any real .gguf coding model header & tensor table (supports F32/F16/Q4_0/Q8_0/Q2_K..Q6_K)
cargo run --release -- --inspect-gguf models/qwen2.5-coder-3b-instruct-q4_k_m.gguf

# Start RustVGPU-8 paired with local Qwen2.5-Coder-3B-Instruct (Q4_K_M, 8192 ctx)
./start_ai.sh

# Switch model tiers easily: 1.5b (fastest), 3b (default balanced), or 7b (best quality)
MODEL_TIER=1.5b ./start_ai.sh
MODEL_TIER=7b   ./start_ai.sh
```

> **Note:** Large downloaded weights (`models/*.gguf`) and the `runtime/` binary folder are excluded from git via `.gitignore`.

## License

[MIT](LICENSE)
