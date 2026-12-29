"""Gradio AI Coding Agent & Interactive Tester for RustVGPU.

Features:
- **AI Coding Agent** (default tab): generates FULL single-file Web Apps (HTML/CSS/JS),
  Python scripts, or Rust programs using the live local Qwen2.5-Coder-1.5B-Instruct (Q4_0)
  model (or built-in RustVGPU Q4/Q8 models), shows editable syntax-highlighted code with
  one-click file download, supports multi-turn refinement & error fixing, and provides a
  **full live preview** (sandboxed iframe for HTML/CSS/JS, optional run/compile output for
  Python & Rust).
- **GPU Status**: live specs, 4/8/16 GiB VRAM profile, SIMD flags, FLOPs.
- **Live Benchmarks**: SGEMM, Q8, Q4_0, F16C, and VecFMA.
- **Quick Chat**: free-form OpenAI-compatible coding chat.
- **Image Gen (RGBA DiT)**: Qwen-Image-2.1-inspired Causal-MMDiT RGBA PNG generator.
"""

import base64
import html
import io
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

import gradio as gr
import requests
from PIL import Image

VGPU_URL = os.environ.get("VGPU_API_URL", "http://127.0.0.1:8080").rstrip("/")
GRADIO_PORT = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
GRADIO_SHARE = os.environ.get("GRADIO_SHARE", "0").lower() in ("1", "true", "yes")
ALLOW_LOCAL_EXEC = os.environ.get("ALLOW_LOCAL_EXEC", "1").lower() in ("1", "true", "yes")

GEN_DIR = Path(__file__).parent / "generated"
GEN_DIR.mkdir(exist_ok=True)

MODES = {
    "Web App (HTML/CSS/JS)": {
        "lang": "html",
        "ext": ".html",
        "system": (
            "You are an expert frontend engineer. Output ONE complete, self-contained HTML5 file "
            "with embedded <style> and <script> tags. No external CDN dependencies unless necessary. "
            "Make it visually polished, responsive, dark-themed, and immediately interactive. "
            "Put the entire file inside a single ```html ... ``` code block with no truncation."
        ),
    },
    "Python": {
        "lang": "python",
        "ext": ".py",
        "system": (
            "You are an expert Python engineer. Output ONE complete, runnable Python 3 script "
            "using only the standard library when possible, including example output or a main block. "
            "Put the entire script inside a single ```python ... ``` code block."
        ),
    },
    "Rust": {
        "lang": "rust",
        "ext": ".rs",
        "system": (
            "You are an expert Rust engineer. Output ONE complete, self-contained Rust file "
            "with fn main() using only std (no external crates) so it compiles directly with rustc. "
            "Put the entire file inside a single ```rust ... ``` code block."
        ),
    },
    "JavaScript (HTML Widget)": {
        "lang": "html",
        "ext": ".html",
        "system": (
            "You are an expert JavaScript engineer. Output ONE complete self-contained HTML file "
            "with inline CSS and JavaScript that renders an interactive widget or visual demo. "
            "Put the entire file inside a single ```html ... ``` code block."
        ),
    },
}


def fetch_models():
    try:
        r = requests.get(f"{VGPU_URL}/v1/models", timeout=5)
        r.raise_for_status()
        data = r.json().get("data", [])
        ids = [m["id"] for m in data if "image" not in m.get("id", "")]
        upstream = [m["id"] for m in data if m.get("backend") == "upstream-chat-bridge"]
        ordered = upstream + [i for i in ids if i not in upstream]
        return ordered or ["rustvgpu-coder-mini-q4", "rustvgpu-coder-mini-q8"]
    except Exception:
        return ["qwen2.5-coder-3b-instruct", "qwen2.5-coder-1.5b-instruct", "rustvgpu-coder-mini-q4", "rustvgpu-coder-mini-q8"]


def extract_code(text: str, mode: str) -> str:
    """Extracts the largest/most complete fenced code block, falling back cleanly."""
    blocks = re.findall(r"```(?:[a-zA-Z0-9_+-]*)\s*\n(.*?)```", text, flags=re.DOTALL)
    if blocks:
        # Prefer the longest code block (usually the full application).
        best = max(blocks, key=len).strip()
        if best:
            return best
    # Handle truncated unclosed fence (e.g. hit max_tokens right before ```).
    unclosed = re.search(r"```(?:[a-zA-Z0-9_+-]*)\s*\n(.*)$", text, flags=re.DOTALL)
    if unclosed:
        return unclosed.group(1).strip()
    if mode in ("Web App (HTML/CSS/JS)", "JavaScript (HTML Widget)") and "<html" in text.lower():
        start = text.lower().find("<!doctype")
        if start == -1:
            start = text.lower().find("<html")
        return text[start:].strip()
    return text.strip()


def wrap_html_preview(code: str, mode: str) -> str:
    """Renders HTML/CSS/JS inside a sandboxed full-height iframe (no allow-same-origin)."""
    if not code.strip():
        return (
            "<div style='padding:36px;text-align:center;color:#8fa3bf;"
            "background:#0d131f;border:1px solid #233044;border-radius:10px;'>"
            "Generated live preview will appear here.</div>"
        )
    if mode not in ("Web App (HTML/CSS/JS)", "JavaScript (HTML Widget)"):
        return (
            "<div style='padding:24px;color:#cfe0f7;background:#0d131f;"
            "border:1px solid #233044;border-radius:10px;font-family:monospace;'>"
            f"Mode: <b>{html.escape(mode)}</b> — click <b>Run / Check Code</b> below to preview execution output."
            "</div>"
        )
    doc = code
    if "<html" not in doc.lower():
        doc = (
            "<!doctype html><html><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            "<style>body{margin:0;font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;}</style>"
            f"</head><body>{doc}</body></html>"
        )
    escaped = html.escape(doc, quote=True)
    return (
        "<div style='border:1px solid #2b3a55;border-radius:12px;overflow:hidden;background:#0b0f17;'>"
        "<div style='padding:6px 12px;background:#131a26;border-bottom:1px solid #233044;"
        "font-size:12px;color:#8fa3bf;font-family:monospace;display:flex;justify-content:space-between;'>"
        "<span>LIVE SANDBOXED PREVIEW</span><span>iframe • allow-scripts</span></div>"
        f"<iframe sandbox='allow-scripts allow-forms allow-modals' "
        f"style='width:100%;height:560px;border:0;background:#ffffff;display:block;' "
        f"srcdoc=\"{escaped}\"></iframe></div>"
    )


def save_code_file(code: str, mode: str) -> str | None:
    if not code.strip():
        return None
    ext = MODES.get(mode, MODES["Web App (HTML/CSS/JS)"])["ext"]
    # Keep recent files tidy.
    old = sorted(GEN_DIR.glob("generated_*"))
    for p in old[:-10]:
        try:
            p.unlink()
        except OSError:
            pass
    path = GEN_DIR / f"generated_{int(time.time())}{ext}"
    path.write_text(code, encoding="utf-8")
    return str(path)


def call_llm(messages, model: str, max_tokens: int, temperature: float):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
    }
    r = requests.post(f"{VGPU_URL}/v1/chat/completions", json=payload, timeout=300)
    r.raise_for_status()
    j = r.json()
    content = j["choices"][0]["message"]["content"] if "choices" in j else json.dumps(j, indent=2)
    meta = j.get("timings") or j.get("vgpu_telemetry") or j.get("usage", {})
    return content, meta


def agent_generate(prompt: str, mode: str, model: str, max_tokens: int, temperature: float):
    if not prompt.strip():
        return (
            gr.update(),
            "",
            wrap_html_preview("", mode),
            "Please enter what you want the AI agent to build.",
            None,
            {},
        )
    spec = MODES.get(mode, MODES["Web App (HTML/CSS/JS)"])
    messages = [
        {"role": "system", "content": spec["system"]},
        {"role": "user", "content": prompt.strip()},
    ]
    try:
        raw, meta = call_llm(messages, model, max_tokens, temperature)
        code = extract_code(raw, mode)
        preview = wrap_html_preview(code, mode)
        file_path = save_code_file(code, mode)
        status = f"Generated {len(code):,} chars ({len(code.splitlines())} lines) using `{model}`."
        if isinstance(meta, dict) and "predicted_per_second" in meta:
            status += f" Speed: **{meta['predicted_per_second']:.1f} tok/s** ({meta.get('predicted_n', 0)} tokens)."
        return (
            gr.update(value=code, language=spec["lang"]),
            raw,
            preview,
            status,
            file_path,
            meta,
        )
    except Exception as e:
        return (
            gr.update(),
            f"Error calling `{VGPU_URL}/v1/chat/completions`: {e}",
            wrap_html_preview("", mode),
            f"**Generation failed:** `{e}`",
            None,
            {"error": str(e)},
        )


def agent_refine(
    instruction: str,
    current_code: str,
    last_output: str,
    mode: str,
    model: str,
    max_tokens: int,
    temperature: float,
):
    if not instruction.strip():
        return (
            gr.update(),
            "",
            wrap_html_preview(current_code, mode),
            "Please enter a refinement or fix instruction.",
            None,
            {},
        )
    spec = MODES.get(mode, MODES["Web App (HTML/CSS/JS)"])
    err_ctx = ""
    if last_output and ("error" in last_output.lower() or "traceback" in last_output.lower()):
        err_ctx = f"\n\nLast compiler/runtime output to fix:\n```\n{last_output[:1500]}\n```"
    user_msg = (
        f"Here is the current complete code:\n```{spec['lang']}\n{current_code}\n```"
        f"{err_ctx}\n\n"
        f"Apply this change and return the FULL updated file (do not omit unchanged parts):\n{instruction.strip()}"
    )
    messages = [
        {"role": "system", "content": spec["system"]},
        {"role": "user", "content": user_msg},
    ]
    try:
        raw, meta = call_llm(messages, model, max_tokens, temperature)
        code = extract_code(raw, mode)
        preview = wrap_html_preview(code, mode)
        file_path = save_code_file(code, mode)
        status = f"Refined code: {len(code):,} chars ({len(code.splitlines())} lines) using `{model}`."
        if isinstance(meta, dict) and "predicted_per_second" in meta:
            status += f" Speed: **{meta['predicted_per_second']:.1f} tok/s**."
        return (
            gr.update(value=code, language=spec["lang"]),
            raw,
            preview,
            status,
            file_path,
            meta,
        )
    except Exception as e:
        return (
            gr.update(),
            f"Error: {e}",
            wrap_html_preview(current_code, mode),
            f"**Refinement failed:** `{e}`",
            None,
            {"error": str(e)},
        )


def refresh_preview(code: str, mode: str):
    file_path = save_code_file(code, mode)
    return wrap_html_preview(code, mode), file_path


def run_code_preview(code: str, mode: str) -> str:
    """Runs Python or compiles+runs Rust in a temporary directory with strict timeouts."""
    if not code.strip():
        return "No code to run yet."
    if mode in ("Web App (HTML/CSS/JS)", "JavaScript (HTML Widget)"):
        return "Web App / HTML mode renders directly in the live sandboxed preview iframe above."
    if not ALLOW_LOCAL_EXEC:
        return "Local code execution is disabled (ALLOW_LOCAL_EXEC=0)."

    with tempfile.TemporaryDirectory(prefix="vgpu_agent_") as tmp:
        tmp_path = Path(tmp)
        try:
            if mode == "Python":
                script = tmp_path / "main.py"
                script.write_text(code, encoding="utf-8")
                res = subprocess.run(
                    ["python3", "-I", str(script)],
                    cwd=tmp,
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                out = (res.stdout + ("\n--- STDERR ---\n" + res.stderr if res.stderr else "")).strip()
                return f"[Python exit {res.returncode}]\n{out or '(no output)'}"[:8000]
            if mode == "Rust":
                src = tmp_path / "main.rs"
                bin_path = tmp_path / "main_bin"
                src.write_text(code, encoding="utf-8")
                comp = subprocess.run(
                    ["rustc", "--edition=2021", str(src), "-o", str(bin_path)],
                    cwd=tmp,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                if comp.returncode != 0:
                    return f"[rustc compile error]\n{comp.stderr.strip()}"[:8000]
                run = subprocess.run(
                    [str(bin_path)],
                    cwd=tmp,
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                out = (run.stdout + ("\n--- STDERR ---\n" + run.stderr if run.stderr else "")).strip()
                return f"[Rust exit {run.returncode}]\n{out or '(no output)'}"[:8000]
            return f"Execution not supported for mode: {mode}"
        except subprocess.TimeoutExpired:
            return "Execution timed out (safety limit reached)."
        except Exception as e:
            return f"Execution error: {e}"


def on_mode_change(mode: str, code: str):
    lang = MODES.get(mode, MODES["Web App (HTML/CSS/JS)"])["lang"]
    return gr.update(language=lang), wrap_html_preview(code, mode)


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
| **Peak VRAM (Virt / Phys)** | `{mb(s.get('vram_peak_used_bytes', 0))}` / `{mb(s.get('vram_peak_resident_bytes', 0))}` |
| **Allocs / Frees / Frag** | `{s.get('vram_total_allocs', 0)}` / `{s.get('vram_total_frees', 0)}` / `{s.get('vram_fragmentation_ratio', 0.0) * 100:.2f}%` |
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
        md = f"""### Benchmark Results (`RustVGPU-9` live run)

| Benchmark | Throughput | Latency | Notes |
| --- | ---: | ---: | --- |
| **SGEMM `1024×1024×1024` FP32** | **`{b.get('sgemm_1024_gflops', 0):.2f} GFLOPS`** | `{b.get('sgemm_1024_ms', 0):.2f} ms` | `6×16` packed AVX2+FMA |
| **MatMulQ8 `512×512×512` INT8** | **`{b.get('matmul_q8_512_gops', 0):.2f} GOPS`** | `{b.get('matmul_q8_512_ms', 0):.2f} ms` | `4×` smaller weights |
| **MatMulQ4_0 `512×512×512` 4-bit** | **`{b.get('matmul_q4_0_512_gops', 0):.2f} GOPS`** | `{b.get('matmul_q4_0_512_ms', 0):.2f} ms` | `{b.get('q4_0_compression_ratio', 7.11):.2f}×` smaller |
| **F16C Convert (`4M` floats)** | **`{b.get('f16c_convert_4m_gbps', 0):.2f} GB/s`** | `{b.get('f16c_convert_4m_ms', 0):.2f} ms` | Multi-SM hardware `F16C` |
| **VecFMA (`4M` floats, `64 MiB`)** | **`{b.get('vec_fma_4m_gbps', 0):.2f} GB/s`** | `{b.get('vec_fma_4m_ms', 0):.2f} ms` | Zero-copy slab |
| **Fused `MatMul+Bias+GELU` `512³`** | **`{b.get('fused_matmul_bias_gelu_512_gflops', 0):.2f} GFLOPS`** | `{b.get('fused_matmul_bias_gelu_512_ms', 0):.2f} ms` | Single-pass fused |
| **Conv2D `3×3` (`512×512`)** | — | `{b.get('conv2d_3x3_512_ms', 0):.2f} ms` | Parallel 3×3 filter |
| **RAG CosineSim (`1024×384`)** | — | `{b.get('batch_cosine_sim_1024x384_ms', 0):.2f} ms` | AVX2+FMA batch search |
"""
        return md, b
    except Exception as e:
        return f"**Benchmark error:** `{e}`", {"error": str(e)}


def chat_coding_ai(prompt, model, max_tokens, temperature):
    if not prompt.strip():
        return "Please enter a prompt.", {}
    try:
        text, meta = call_llm(
            [{"role": "user", "content": prompt}], model, max_tokens, temperature
        )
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
        img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGBA")
        return img, j.get("vgpu_telemetry", {})
    except Exception as e:
        return None, {"error": str(e)}


def build_ui():
    models = fetch_models()
    with gr.Blocks(title="RustVGPU AI Coding Agent & Tester") as demo:
        gr.Markdown(
            "# RustVGPU — AI Coding Agent & Virtual GPU Studio\n"
            "Generate **full working apps & code** (`HTML/CSS/JS`, `Python`, `Rust`), **inspect & edit full code**, "
            "**preview live**, refine iteratively, and benchmark **RustVGPU** (`4/8/16 GiB` sparse+slab VRAM, AVX2+FMA/Q8/Q4_0). "
            "Repo: [github.com/jatinmakwana217/rust-vgpu](https://github.com/jatinmakwana217/rust-vgpu)"
        )

        # ------------------------------------------------------------------
        # Tab 1: Full AI Coding Agent + Live Code Viewer + Live Preview
        # ------------------------------------------------------------------
        with gr.Tab("AI Coding Agent"):
            with gr.Row():
                agent_mode = gr.Dropdown(
                    choices=list(MODES.keys()),
                    value="Web App (HTML/CSS/JS)",
                    label="Output Mode",
                )
                agent_model = gr.Dropdown(choices=models, value=models[0], label="Coding Model")
                agent_max_tok = gr.Slider(256, 3072, value=2048, step=128, label="Max Tokens")
                agent_temp = gr.Slider(0.0, 1.0, value=0.2, step=0.05, label="Temperature")

            agent_prompt = gr.Textbox(
                value="Build a sleek dark-mode calculator web app with keyboard support, history log, and smooth hover animations.",
                lines=3,
                label="What should the AI Agent build?",
                placeholder="Describe your app, game, dashboard, Python script, or Rust program...",
            )

            with gr.Row():
                ex_calc = gr.Button("Starter: Calculator", size="sm")
                ex_todo = gr.Button("Starter: Todo App", size="sm")
                ex_snake = gr.Button("Starter: Snake Game", size="sm")
                ex_py = gr.Button("Starter: Python Primes", size="sm")
                ex_rs = gr.Button("Starter: Rust Fibonacci", size="sm")
                gen_btn = gr.Button("Generate Full Code", variant="primary", scale=2)

            agent_status = gr.Markdown("Ready — enter a prompt or pick a starter, then click **Generate Full Code**.")

            with gr.Row(equal_height=False):
                with gr.Column(scale=1):
                    code_editor = gr.Code(
                        value="",
                        language="html",
                        label="Full Generated Code (editable — click Refresh Preview after edits)",
                        lines=28,
                    )
                    with gr.Row():
                        refresh_btn = gr.Button("Refresh Live Preview")
                        run_btn = gr.Button("Run / Check Code (Py/Rust)")
                        download_file = gr.File(label="Download Full Code")
                with gr.Column(scale=1):
                    preview_html = gr.HTML(
                        value=wrap_html_preview("", "Web App (HTML/CSS/JS)"),
                        label="Live Full Preview",
                    )
                    exec_out = gr.Textbox(
                        lines=7,
                        label="Execution / Compiler Output (Python & Rust)",
                        placeholder="Click 'Run / Check Code (Py/Rust)' to test Python or Rust code.",
                    )

            with gr.Row():
                refine_input = gr.Textbox(
                    placeholder="e.g., Add a light/dark mode toggle, fix the error, make buttons bigger...",
                    label="Refine / Fix / Upgrade Existing Code",
                    scale=4,
                )
                refine_btn = gr.Button("Apply Refinement", variant="secondary", scale=1)

            with gr.Accordion("Full Raw Model Output & Telemetry", open=False):
                raw_out = gr.Textbox(lines=10, label="Raw Response")
                agent_meta = gr.JSON(label="Timings / Telemetry")

            # Starter buttons
            ex_calc.click(
                lambda: (
                    "Web App (HTML/CSS/JS)",
                    "Build a sleek dark-mode calculator web app with keyboard support, history log, and smooth hover animations.",
                ),
                outputs=[agent_mode, agent_prompt],
            )
            ex_todo.click(
                lambda: (
                    "Web App (HTML/CSS/JS)",
                    "Build a modern dark-mode Todo List web app with add/complete/delete, filter tabs (All/Active/Done), localStorage saving, and task counter.",
                ),
                outputs=[agent_mode, agent_prompt],
            )
            ex_snake.click(
                lambda: (
                    "Web App (HTML/CSS/JS)",
                    "Build a playable neon dark-mode Snake game using HTML5 Canvas with score, high score, arrow keys + on-screen controls, and restart button.",
                ),
                outputs=[agent_mode, agent_prompt],
            )
            ex_py.click(
                lambda: (
                    "Python",
                    "Write a Python script using the Sieve of Eratosthenes to find all primes up to 1000, print the count, largest 10 primes, and twin prime pairs.",
                ),
                outputs=[agent_mode, agent_prompt],
            )
            ex_rs.click(
                lambda: (
                    "Rust",
                    "Write a standalone Rust program with fn main() that computes the first 25 Fibonacci numbers iteratively and verifies fib(10) == 55 and fib(20) == 6765.",
                ),
                outputs=[agent_mode, agent_prompt],
            )

            agent_mode.change(on_mode_change, inputs=[agent_mode, code_editor], outputs=[code_editor, preview_html])
            gen_btn.click(
                agent_generate,
                inputs=[agent_prompt, agent_mode, agent_model, agent_max_tok, agent_temp],
                outputs=[code_editor, raw_out, preview_html, agent_status, download_file, agent_meta],
            )
            refine_btn.click(
                agent_refine,
                inputs=[refine_input, code_editor, exec_out, agent_mode, agent_model, agent_max_tok, agent_temp],
                outputs=[code_editor, raw_out, preview_html, agent_status, download_file, agent_meta],
            )
            refresh_btn.click(
                refresh_preview,
                inputs=[code_editor, agent_mode],
                outputs=[preview_html, download_file],
            )
            run_btn.click(
                run_code_preview,
                inputs=[code_editor, agent_mode],
                outputs=[exec_out],
            )

        # ------------------------------------------------------------------
        # Tab 2: GPU Status
        # ------------------------------------------------------------------
        with gr.Tab("GPU Status"):
            status_btn = gr.Button("Refresh GPU Status", variant="primary")
            status_md = gr.Markdown()
            status_json = gr.JSON(label="Raw /v1/gpu/status JSON")
            status_btn.click(get_status, outputs=[status_md, status_json])
            demo.load(get_status, outputs=[status_md, status_json])

        # ------------------------------------------------------------------
        # Tab 3: Live Benchmarks
        # ------------------------------------------------------------------
        with gr.Tab("Live Benchmarks"):
            bench_btn = gr.Button("Run Live Benchmarks on RustVGPU", variant="primary")
            bench_md = gr.Markdown("Click **Run Live Benchmarks** to execute `SGEMM`, `Q8`, `Q4_0`, `F16C`, and `VecFMA`.")
            bench_json = gr.JSON(label="Raw Benchmark JSON")
            bench_btn.click(run_benchmark, outputs=[bench_md, bench_json])

        # ------------------------------------------------------------------
        # Tab 4: Quick Chat
        # ------------------------------------------------------------------
        with gr.Tab("Quick Chat"):
            with gr.Row():
                model_dd = gr.Dropdown(choices=models, value=models[0], label="Model")
                max_tok = gr.Slider(16, 1024, value=256, step=16, label="Max Tokens")
                temp = gr.Slider(0.0, 1.5, value=0.2, step=0.1, label="Temperature")
            chat_prompt = gr.Textbox(
                value="Explain how grouped-query attention (GQA) saves KV-cache memory in 5 bullet points.",
                lines=3,
                label="Prompt",
            )
            chat_btn = gr.Button("Send", variant="primary")
            chat_out = gr.Textbox(lines=14, label="Model Response")
            chat_meta = gr.JSON(label="Inference Telemetry / Timings")
            chat_btn.click(
                chat_coding_ai,
                inputs=[chat_prompt, model_dd, max_tok, temp],
                outputs=[chat_out, chat_meta],
            )

        # ------------------------------------------------------------------
        # Tab 5: Image Gen (RGBA DiT)
        # ------------------------------------------------------------------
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
