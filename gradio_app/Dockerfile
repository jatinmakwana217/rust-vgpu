# Hugging Face Spaces (Docker SDK) — Always-available RustVGPU + Gradio tester
FROM rust:slim AS builder
WORKDIR /app
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN cargo build --release

FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=builder /app/target/release/vgpu /app/vgpu
COPY gradio_app/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY gradio_app/app.py /app/app.py

ENV VGPU_API_URL=http://127.0.0.1:8080
ENV GRADIO_SERVER_PORT=7860
ENV GRADIO_SHARE=0
EXPOSE 7860

CMD sh -c "/app/vgpu --serve --host 127.0.0.1 --port 8080 --profile 16gb & sleep 1 && python3 /app/app.py"
