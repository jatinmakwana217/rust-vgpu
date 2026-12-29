"""Gradio web tester for RustVGPU (virtual GPU, benchmarks, Coding AI, and RGBA ImageGen).

Connects to a running RustVGPU HTTP server (default: http://127.0.0.1:8080).
Supports both temporary public sharing (`GRADIO_SHARE=1` -> *.gradio.live, up to 72h)
and permanent deployment on Hugging Face Spaces.
"""

import base64
import io
import json
import os
import requests
from PIL import Image
import gradio as gr

VGPU_URL = os.environ.get("VGPU_API_URL", "http://127.0.0.1:8080").rstrip("/")
GRADIO_PORT = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
GRADIO_SHARE = os.environ.get("GRADIO_SHARE", "0").lower() in ("1", "true", "yes")


def fetch_models():
    try:
        r = requests.get(f"{VGPU_URL}/v1/models", timeout=5)
        r.raise_for_status()
        data = r.json().get("data", [])
        # Prefer real upstream coding model first if attached.
        ids = [m["id"] for m in data if "image" not in m.get("id", "")]
        upstream = [m["id"] for m in data if m.get("backend") == "upstream-chat-bridge"]
        ordered = upstream + [i for i in ids if i not in upstream]
        return ordered or ["rustvgpu-coder-mini-q4", "rustvgpu-coder-mini-q8"]
    except Exception:
        return ["qwen2.5-coder-1.5b-instruct", "rustvgpu-coder-mini-q4", "rustvgpu-coder-mini-q8"]


def get_status():
    try:
        r = requests.get(f"{VGPU_URL}/v1/gpu/status", timeout=8)
        r.raise_for_status()
        s = r.json()
        mb = lambda b: f"{b / (1024 * 1024):.2f} MiB"
        up = s.get("upstream", {})
        img_up = s.get("image_upstream", {})
        md = f"""### Device Online — `{s.get('device')}` (v{s.get('version')})

| Metric | Value |
| --- | --- |
| **Virtual VRAM Profile** | `{s.get('vram_profile')}` (profiles: `{', '.join(s.get('vram_profiles_available', []))}`) |
| **Physical RAM Resident** | `{mb(s.get('vram_physical_resident_bytes', 0))}` (paged: `{mb(s.get('vram_paged_bytes', 0))}`, slab: `{mb(s.get('vram_slab_bytes', 0))}`) |
| **Virtual SMs / Cores** | `{s.get('sm_count')}` |
| **SIMD Instructions** | `{s.get('simd')}` |
| **Quantization Modes** | `{', '.join(s.get('quantization', []))}` |
| **Zero-Copy / Native Ops** | `{s.get('zero_copy_ops', 0)} / {s.get('native_ops', 0)}` |
| **Total FLOPs Executed** | `{s.get('total_flops', 0) / 1e9:.2f} GFLOP` |
| **Active Coding AI** | `{up.get('model') + ' (live local GGUF)' if up.get('configured') else 'Built-in demo Q4/Q8'}` |
| **Image Gen Engine** | `{img_up.get('model') + ' (bridge)' if img_up.get('configured') else s.get('image_dit', {}).get('model', 'demo')}` |
| **Requests Served** | `{s.get('requests_served', 0)}` |
"""
        return md, s
    except Exception as e:
        return f"**Offline / Cannot reach `{VGPU_URL}`:** `{e}`", {"error": str(e)}


def run_benchmark():
    try:
        r = requests.post(f"{VGPU_URL}/v1/gpu/benchmark", timeout=120)
        r.raise_for_status()
        b = r.json()
        md = f"""### Benchmark Results (`RustVGPU` live run)

| Benchmark | Throughput | Latency | Notes |
| --- | ---: | ---: | --- |
| **SGEMM `1024×1024×1024` FP32** | **`{b.get('sgemm_1024_gflops', 0):.2f} GFLOPS`** | `{b.get('sgemm_1024_ms', 0):.2f} ms` | `6×16` packed AVX2+FMA |
| **MatMulQ8 `512×512×512` INT8** | **`{b.get('matmul_q8_512_gops', 0):.2f} GOPS`** | `{b.get('matmul_q8_512_ms', 0):.2f} ms` | `4×` smaller weights |
| **MatMulQ4_0 `512×512×512` 4-bit** | **`{b.get('matmul_q4_0_512_gops', 0):.2f} GOPS`** | `{b.get('matmul_q4_0_512_ms', 0):.2f} ms` | `{b.get('q4_0_compression_ratio', 7.11):.2f}×` smaller |
| **F16C Convert (`4M` floats)** | **`{b.get('f16c_convert_4m_gbps', 0):.2f} GB/s`** | `{b.get('f16c_convert_4m_ms', 0):.2f} ms` | Hardware `F16C` |
| **VecFMA (`4M` floats, `64 MiB`)** | **`{b.get('vec_fma_4m_gbps', 0):.2f} GB/s`** | `{b.get('vec_fma_4m_ms', 0):.2f} ms` | Zero-copy slab |
"""
        return md, b
    except Exception as e:
        return f"**Benchmark error:** `{e}`", {"error": str(e)}


def chat_coding_ai(prompt, model, max_tokens, temperature):
    if not prompt.strip():
        return "Please enter a prompt.", {}
    try:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
        }
        r = requests.post(f"{VGPU_URL}/v1/chat/completions", json=payload, timeout=180)
        r.raise_for_status()
        j = r.json()
        text = j["choices"][0]["message"]["content"] if "choices" in j else json.dumps(j, indent=2)
        meta = j.get("timings") or j.get("vgpu_telemetry") or j.get("usage", {})
        return text, meta
    except Exception as e:
        return f"Error calling `{VGPU_URL}/v1/chat/completions`: {e}", {"error": str(e)}


def generate_image(prompt, size, steps, transparent, seed):
    if not prompt.strip():
        return None, {"error": "Please enter a prompt."}
    try:
        payload = {
            "prompt": prompt,
            "size": size,
            "steps": int(steps),
            "transparent": bool(transparent),
            "seed": int(seed),
        }
        r = requests.post(f"{VGPU_URL}/v1/images/generations", json=payload, timeout=120)
        r.raise_for_status()
        j = r.json()
        b64 = j["data"][0]["b64_json"]
        img_bytes = base64.b64decode(b64)
        img = Image.open(io.BytesIO(img_bytes)).convert("RGBA")
        return img, j.get("vgpu_telemetry", {})
    except Exception as e:
        return None, {"error": str(e)}


def build_ui():
    models = fetch_models()
    with gr.Blocks(title="RustVGPU Interactive Tester") as demo:
        gr.Markdown(
            "# RustVGPU — Interactive Virtual GPU Tester\n"
            "Test **zero-dependency Rust virtual GPU** specs (`4/8/16 GiB` sparse+slab VRAM), "
            "live **AVX2+FMA / Q8 / Q4_0 / F16C** benchmarks, **Coding AI**, and "
            "**Qwen-Image-2.1-style Causal-MMDiT RGBA** generation.\n\n"
            "Source: [github.com/jatinmakwana217/rust-vgpu](https://github.com/jatinmakwana217/rust-vgpu)"
        )

        with gr.Tab("GPU Status"):
            status_btn = gr.Button("Refresh GPU Status", variant="primary")
            status_md = gr.Markdown()
            status_json = gr.JSON(label="Raw /v1/gpu/status JSON")
            status_btn.click(get_status, outputs=[status_md, status_json])
            demo.load(get_status, outputs=[status_md, status_json])

        with gr.Tab("Live Benchmarks"):
            bench_btn = gr.Button("Run Live Benchmarks on RustVGPU", variant="primary")
            bench_md = gr.Markdown("Click **Run Live Benchmarks** to execute `SGEMM`, `Q8`, `Q4_0`, `F16C`, and `VecFMA`.")
            bench_json = gr.JSON(label="Raw Benchmark JSON")
            bench_btn.click(run_benchmark, outputs=[bench_md, bench_json])

        with gr.Tab("Coding AI Chat"):
            with gr.Row():
                model_dd = gr.Dropdown(choices=models, value=models[0], label="Model")
                max_tok = gr.Slider(16, 512, value=160, step=16, label="Max Tokens")
                temp = gr.Slider(0.0, 1.5, value=0.2, step=0.1, label="Temperature")
            chat_prompt = gr.Textbox(
                value="Write a clean iterative Fibonacci function in Rust with a unit test.",
                lines=3,
                label="Coding Prompt",
            )
            chat_btn = gr.Button("Generate Code", variant="primary")
            chat_out = gr.Textbox(lines=14, label="Model Response")
            chat_meta = gr.JSON(label="Inference Telemetry / Timings")
            chat_btn.click(
                chat_coding_ai,
                inputs=[chat_prompt, model_dd, max_tok, temp],
                outputs=[chat_out, chat_meta],
            )

        with gr.Tab("Image Gen (RGBA DiT)"):
            img_prompt = gr.Textbox(
                value="neon cyberpunk glowing crystal orb floating in mist",
                lines=2,
                label="Prompt (built-in demo Causal-MMDiT weights; set IMAGE_UPSTREAM_URL for real Qwen-Image-2.1)",
            )
            with gr.Row():
                img_size = gr.Dropdown(choices=["128x128", "256x256"], value="256x256", label="Resolution")
                img_steps = gr.Slider(1, 24, value=8, step=1, label="Euler Steps (8 = Turbo)")
                img_alpha = gr.Checkbox(value=True, label="Transparent RGBA")
                img_seed = gr.Number(value=42, precision=0, label="Seed")
            img_btn = gr.Button("Generate RGBA PNG", variant="primary")
            img_out = gr.Image(type="pil", image_mode="RGBA", label="Generated 32-bit RGBA PNG")
            img_meta = gr.JSON(label="DiT Telemetry")
            img_btn.click(
                generate_image,
                inputs=[img_prompt, img_size, img_steps, img_alpha, img_seed],
                outputs=[img_out, img_meta],
            )

    return demo


if __name__ == "__main__":
    app = build_ui()
    app.launch(
        server_name="0.0.0.0",
        server_port=GRADIO_PORT,
        share=GRADIO_SHARE,
        show_error=True,
    )
