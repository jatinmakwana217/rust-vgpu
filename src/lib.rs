//! `vgpu` — An open-source, zero-dependency virtual (software) GPU written in Rust.
//!
//! Architecture:
//! - [`memory`]: Hybrid VRAM (`4 GiB` / `8 GiB` / `16 GiB` sparse 2 MiB demand-paged + 64-byte aligned zero-copy slabs).
//! - [`precision`]: Hardware `F16C` `f16` (2x), symmetric `i8` / Q8 (4x), and `ggml`-compatible `Q4_0` (7.11x smaller).
//! - [`compute`]: AVX2+FMA `6×16` SGEMM, AVX2 `Q8` `dot4`, AVX2 `Q4_0` `dot4`, `F16C`, `VecFMA`, and LLM kernels.
//! - [`gguf`]: Zero-dependency GGUF v2/v3 parser for real quantized coding models.
//! - [`llm`]: GQA `Q8` / `Q4_0` decoder-only Transformer engine backed by VRAM slabs & KV-cache.
//! - [`image_gen`]: `Qwen-Image-2.1`-inspired Single-Stream Causal-MMDiT + Flow-Matching Euler + RGBA VAE engine.
//! - [`png`]: Zero-dependency 32-bit RGBA PNG + Base64 encoder.
//! - [`server`]: OpenAI-compatible HTTP service (`/v1/chat/completions`, `/v1/images/generations`, SSE streaming).
//! - [`isa`]: Register-based SIMT compute shader bytecode VM with shared memory & barriers.
//! - [`raster`]: Software 3D triangle rasterizer with zero-copy slab render targets and Z-buffer.
//! - [`gpu`]: `VirtualGpu` device, `CommandBuffer`, and telemetry.

pub mod compute;
pub mod gguf;
pub mod gpu;
pub mod image_gen;
pub mod isa;
pub mod llm;
pub mod memory;
pub mod png;
pub mod precision;
pub mod raster;
pub mod server;

pub use compute::SimdCaps;
pub use gguf::{GgmlType, GgufFile, GgufTensorInfo, GgufValue};
pub use gpu::{
    Command, CommandBuffer, DeviceInfo, GpuStats, RenderTarget, ShaderHandle, VirtualGpu,
};
pub use image_gen::{ImageDiTConfig, ImageGenOutput, ImageGenRequest, QwenImageDiT};
pub use isa::{Builtin, Instruction, ShaderProgram};
pub use llm::{GenerationOutput, Q8Transformer, TransformerConfig, WeightFormat};
pub use memory::{BufferHandle, BufferKind, PAGE_SIZE, Vram, VramError, VramProfile};
pub use precision::{
    BlockQ4_0, Q4_0_BLOCK_BYTES, QK4_0, dequantize_i8, dequantize_q4_0, f16_to_f32, f32_to_f16,
    q4_0_blocks_to_bytes, q4_0_bytes_to_blocks, quantize_i8, quantize_q4_0,
};
pub use raster::{Mat4, Vec3, Vertex};
pub use server::UpstreamConfig;
