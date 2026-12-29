---
title: RustVGPU Interactive Tester
emoji: ⚡
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# RustVGPU Hugging Face Space

Runs the compiled Rust virtual GPU (`vgpu`) and its Gradio web tester together on port `7860`.
To deploy:
1. Create a free **Docker Space** at https://huggingface.co/new-space
2. Connect or push the `jatinmakwana217/rust-vgpu` repo (copy `gradio_app/Dockerfile` to the Space root if using the repo root).
3. Your Space stays live permanently at `https://<username>-<space-name>.hf.space` (waking automatically on visit).
