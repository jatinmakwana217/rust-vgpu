# Full-stack Dockerfile: RustVGPU-8 + Qwen2.5-Coder GGUF + Gradio AI Coding Agent
FROM rust:slim AS builder
WORKDIR /app
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN cargo build --release

FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends curl tar gzip ca-certificates && rm -rf /var/lib/apt/lists/*

COPY --from=builder /app/target/release/vgpu /app/target/release/vgpu
COPY scripts/download_model.sh /app/scripts/download_model.sh
COPY start_ai.sh /app/start_ai.sh
COPY gradio_app/requirements.txt /app/gradio_app/requirements.txt
COPY gradio_app/app.py /app/gradio_app/app.py
RUN chmod +x /app/scripts/download_model.sh /app/start_ai.sh \
 && pip install --no-cache-dir -r /app/gradio_app/requirements.txt

ENV MODEL_TIER=3b
ENV PROFILE=16gb
ENV PORT=8080
ENV LLAMA_PORT=8081
ENV GRADIO_SERVER_PORT=7860
ENV VGPU_API_URL=http://127.0.0.1:8080
EXPOSE 8080 7860

VOLUME ["/app/models", "/app/runtime"]

CMD ["sh", "-c", "/app/start_ai.sh & sleep 5 && python3 /app/gradio_app/app.py"]
