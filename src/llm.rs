//! Quantized (`Q8` / `Q4_0`) Transformer inference engine running on `RustVGPU-6`.
//!
//! Architecture mirrors modern coding LLMs (Llama-3 / Qwen2.5-Coder / DeepSeek-Coder):
//! - Byte-level tokenizer (vocab = 256)
//! - RMSNorm
//! - **Grouped-Query Attention (GQA)** with RoPE and VRAM-resident KV-cache (**4× smaller KV**)
//! - SwiGLU FFN (`down(silu(gate(x)) * up(x))`)
//! - Choice of **`Q8` (`i8` zero-copy slabs)** or **`Q4_0` (4-bit block, `7.11×` smaller than FP32)**
//! - AVX2 `dot4` kernels for both `Q8` and `Q4_0`

use std::time::Instant;

use crate::compute;
use crate::gpu::VirtualGpu;
use crate::memory::BufferHandle;
use crate::precision::{self, BlockQ4_0, Q4_0_BLOCK_BYTES};

/// Quantized weight storage format for Transformer linear layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightFormat {
    Q8,
    Q4_0,
}

/// Hyperparameters for a decoder-only GQA Transformer model on `RustVGPU`.
#[derive(Debug, Clone, Copy)]
pub struct TransformerConfig {
    pub vocab_size: usize,
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    /// Number of KV heads (`n_kv_heads < n_heads` enables Grouped-Query Attention).
    pub n_kv_heads: usize,
    pub max_seq_len: usize,
    pub norm_eps: f32,
    pub rope_theta: f32,
    pub weight_format: WeightFormat,
}

impl TransformerConfig {
    /// Compact 4-layer GQA Q8 coding-architecture model (4× smaller KV-cache via GQA).
    pub fn coder_mini() -> Self {
        Self {
            vocab_size: 256,
            dim: 256,
            hidden_dim: 512,
            n_layers: 4,
            n_heads: 8,
            n_kv_heads: 2,
            max_seq_len: 512,
            norm_eps: 1e-5,
            rope_theta: 10_000.0,
            weight_format: WeightFormat::Q8,
        }
    }

    /// Compact 4-layer GQA `Q4_0` coding-architecture model (`7.11×` smaller weights + 4× smaller KV).
    pub fn coder_mini_q4() -> Self {
        Self {
            weight_format: WeightFormat::Q4_0,
            ..Self::coder_mini()
        }
    }

    /// Upgraded 6-layer GQA `Q4_0` coding-architecture preset (dim=384, GQA 12/3, 1024 ctx).
    pub fn coder_plus_q4() -> Self {
        Self {
            vocab_size: 256,
            dim: 384,
            hidden_dim: 768,
            n_layers: 6,
            n_heads: 12,
            n_kv_heads: 3,
            max_seq_len: 1024,
            norm_eps: 1e-5,
            rope_theta: 10_000.0,
            weight_format: WeightFormat::Q4_0,
        }
    }

    pub fn head_dim(&self) -> usize {
        self.dim / self.n_heads
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim()
    }

    pub fn approx_params(&self) -> usize {
        let embed = self.vocab_size * self.dim;
        let kv_dim = self.kv_dim();
        let attn = 2 * self.dim * self.dim + 2 * self.dim * kv_dim;
        let ffn = 3 * self.dim * self.hidden_dim;
        let norm = 2 * self.dim;
        embed + self.n_layers * (attn + ffn + norm) + self.dim + embed
    }
}

enum QuantMatrix {
    Q8 {
        handle: BufferHandle,
        scale: f32,
        out_dim: usize,
        k_pad: usize,
    },
    Q4_0 {
        blocks: Vec<BlockQ4_0>,
        out_dim: usize,
        k: usize,
    },
}

struct TransformerLayer {
    attn_norm: Vec<f32>,
    wq: QuantMatrix,
    wk: QuantMatrix,
    wv: QuantMatrix,
    wo: QuantMatrix,
    ffn_norm: Vec<f32>,
    w_gate: QuantMatrix,
    w_up: QuantMatrix,
    w_down: QuantMatrix,
}

/// Generation result with real vGPU execution metrics.
#[derive(Debug, Clone)]
pub struct GenerationOutput {
    pub text: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub latency_ms: f64,
    pub tokens_per_sec: f64,
    pub flops_executed: u64,
    pub weight_vram_bytes: usize,
    pub kv_cache_vram_bytes: usize,
    pub format: WeightFormat,
    pub demo_weights: bool,
}

/// Decoder-only quantized (`Q8` or `Q4_0`) GQA Transformer executing on `VirtualGpu`.
pub struct Q8Transformer {
    pub cfg: TransformerConfig,
    pub name: String,
    pub demo_weights: bool,
    tok_embed: Vec<f32>,
    layers: Vec<TransformerLayer>,
    final_norm: Vec<f32>,
    lm_head: QuantMatrix,
    k_cache: BufferHandle,
    v_cache: BufferHandle,
    weight_bytes: usize,
    kv_bytes: usize,
}

impl Q8Transformer {
    /// Initializes the GQA Q8-quantized mini coding-architecture model in `gpu.vram` slabs.
    pub fn init_coder_mini(gpu: &mut VirtualGpu) -> Result<Self, String> {
        let cfg = TransformerConfig::coder_mini();
        Self::init_deterministic(gpu, cfg, "rustvgpu-coder-mini-q8", true)
    }

    /// Initializes the GQA `Q4_0` 4-bit mini coding-architecture model (`7.11×` smaller weights).
    pub fn init_coder_mini_q4(gpu: &mut VirtualGpu) -> Result<Self, String> {
        let cfg = TransformerConfig::coder_mini_q4();
        Self::init_deterministic(gpu, cfg, "rustvgpu-coder-mini-q4", true)
    }

    /// Initializes the upgraded 6-layer GQA `Q4_0` coding-architecture preset (dim=384, GQA 12/3, 1024 ctx).
    pub fn init_coder_plus_q4(gpu: &mut VirtualGpu) -> Result<Self, String> {
        let cfg = TransformerConfig::coder_plus_q4();
        Self::init_deterministic(gpu, cfg, "rustvgpu-coder-plus-q4", true)
    }

    pub fn init_deterministic(
        gpu: &mut VirtualGpu,
        cfg: TransformerConfig,
        name: impl Into<String>,
        demo_weights: bool,
    ) -> Result<Self, String> {
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut weight_bytes = 0usize;
        let kv_dim = cfg.kv_dim();

        let tok_embed = pseudo_weights(cfg.vocab_size * cfg.dim, 0.08, &mut seed);
        let mut layers = Vec::with_capacity(cfg.n_layers);

        for _ in 0..cfg.n_layers {
            let attn_norm = vec![1.0f32; cfg.dim];
            let ffn_norm = vec![1.0f32; cfg.dim];
            let wq = alloc_quant_matrix(
                gpu,
                cfg.weight_format,
                cfg.dim,
                cfg.dim,
                &mut seed,
                &mut weight_bytes,
            )?;
            let wk = alloc_quant_matrix(
                gpu,
                cfg.weight_format,
                kv_dim,
                cfg.dim,
                &mut seed,
                &mut weight_bytes,
            )?;
            let wv = alloc_quant_matrix(
                gpu,
                cfg.weight_format,
                kv_dim,
                cfg.dim,
                &mut seed,
                &mut weight_bytes,
            )?;
            let wo = alloc_quant_matrix(
                gpu,
                cfg.weight_format,
                cfg.dim,
                cfg.dim,
                &mut seed,
                &mut weight_bytes,
            )?;
            let w_gate = alloc_quant_matrix(
                gpu,
                cfg.weight_format,
                cfg.hidden_dim,
                cfg.dim,
                &mut seed,
                &mut weight_bytes,
            )?;
            let w_up = alloc_quant_matrix(
                gpu,
                cfg.weight_format,
                cfg.hidden_dim,
                cfg.dim,
                &mut seed,
                &mut weight_bytes,
            )?;
            let w_down = alloc_quant_matrix(
                gpu,
                cfg.weight_format,
                cfg.dim,
                cfg.hidden_dim,
                &mut seed,
                &mut weight_bytes,
            )?;
            layers.push(TransformerLayer {
                attn_norm,
                wq,
                wk,
                wv,
                wo,
                ffn_norm,
                w_gate,
                w_up,
                w_down,
            });
        }

        let final_norm = vec![1.0f32; cfg.dim];
        let lm_head = alloc_quant_matrix(
            gpu,
            cfg.weight_format,
            cfg.vocab_size,
            cfg.dim,
            &mut seed,
            &mut weight_bytes,
        )?;

        // GQA KV-cache stored in zero-copy VRAM slabs (sized by `kv_dim`, not full `dim`!).
        let kv_elems = cfg.n_layers * cfg.max_seq_len * kv_dim;
        let k_cache = gpu
            .vram
            .alloc_f32_slab(kv_elems)
            .map_err(|e| e.to_string())?;
        let v_cache = gpu
            .vram
            .alloc_f32_slab(kv_elems)
            .map_err(|e| e.to_string())?;
        let kv_bytes = kv_elems * 4 * 2;

        Ok(Self {
            cfg,
            name: name.into(),
            demo_weights,
            tok_embed,
            layers,
            final_norm,
            lm_head,
            k_cache,
            v_cache,
            weight_bytes,
            kv_bytes,
        })
    }

    pub fn weight_vram_bytes(&self) -> usize {
        self.weight_bytes
    }

    pub fn kv_cache_vram_bytes(&self) -> usize {
        self.kv_bytes
    }

    pub fn tokenize(&self, text: &str) -> Vec<u8> {
        let mut tokens: Vec<u8> = text.bytes().collect();
        if tokens.is_empty() {
            tokens.push(b' ');
        }
        let max_prompt = self.cfg.max_seq_len.saturating_sub(16).max(1);
        if tokens.len() > max_prompt {
            tokens.truncate(max_prompt);
        }
        tokens
    }

    /// Runs a real GQA prefill + autoregressive decode loop on `RustVGPU-6`.
    pub fn generate(
        &self,
        gpu: &mut VirtualGpu,
        prompt: &str,
        max_new_tokens: usize,
        temperature: f32,
    ) -> Result<GenerationOutput, String> {
        let start = Instant::now();
        let prompt_tokens = self.tokenize(prompt);
        let gen_limit = max_new_tokens
            .min(self.cfg.max_seq_len.saturating_sub(prompt_tokens.len()))
            .max(1);
        let sms = gpu.info().sm_count;
        let dim = self.cfg.dim;
        let kv_dim = self.cfg.kv_dim();
        let hdim = self.cfg.hidden_dim;
        let n_heads = self.cfg.n_heads;
        let n_kv_heads = self.cfg.n_kv_heads;
        let kv_group = (n_heads / n_kv_heads).max(1);
        let head_dim = self.cfg.head_dim();
        let inv_sqrt_hd = 1.0 / (head_dim as f32).sqrt();
        let dim_pad = dim.div_ceil(32) * 32;
        let hdim_pad = hdim.div_ceil(32) * 32;

        let mut x = vec![0.0f32; dim];
        let mut xb = vec![0.0f32; dim];
        let mut xq = vec![0i8; dim_pad];
        let mut hq = vec![0i8; hdim_pad];
        let mut q = vec![0.0f32; dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut attn_out = vec![0.0f32; dim];
        let mut proj = vec![0.0f32; dim];
        let mut gate = vec![0.0f32; hdim];
        let mut up = vec![0.0f32; hdim];
        let mut scores = vec![0.0f32; self.cfg.max_seq_len];
        let mut logits = vec![0.0f32; self.cfg.vocab_size];

        gpu.vram
            .as_f32_slice_mut(self.k_cache)
            .map_err(|e| e.to_string())?
            .fill(0.0);
        gpu.vram
            .as_f32_slice_mut(self.v_cache)
            .map_err(|e| e.to_string())?
            .fill(0.0);

        let mut flops = 0u64;
        let mut last_token = prompt_tokens[0];
        let mut generated: Vec<u8> = Vec::with_capacity(gen_limit);
        let mut rng_state: u64 = 0xD1B5_4A32_D192_ED03 ^ (prompt_tokens.len() as u64);

        let total_steps = prompt_tokens.len() + gen_limit;
        for pos in 0..total_steps {
            let tok = if pos < prompt_tokens.len() {
                prompt_tokens[pos]
            } else {
                last_token
            };

            let emb_off = (tok as usize) * dim;
            x.copy_from_slice(&self.tok_embed[emb_off..emb_off + dim]);

            for (l_idx, layer) in self.layers.iter().enumerate() {
                compute::rmsnorm(&x, &layer.attn_norm, &mut xb, self.cfg.norm_eps);
                let sx = quantize_into(&xb, &mut xq);

                matvec_quant(gpu, &xb, &xq, sx, &layer.wq, &mut q, sms)?;
                matvec_quant(gpu, &xb, &xq, sx, &layer.wk, &mut k, sms)?;
                matvec_quant(gpu, &xb, &xq, sx, &layer.wv, &mut v, sms)?;
                flops += ((dim * dim + 2 * dim * kv_dim) as u64) * 2;

                // Apply RoPE to Q heads and GQA KV heads
                for h in 0..n_heads {
                    let s = h * head_dim;
                    compute::rope_inplace(&mut q[s..s + head_dim], pos, self.cfg.rope_theta);
                }
                for kvh in 0..n_kv_heads {
                    let s = kvh * head_dim;
                    compute::rope_inplace(&mut k[s..s + head_dim], pos, self.cfg.rope_theta);
                }

                // Store compact GQA K, V in zero-copy VRAM KV-cache slabs
                let layer_base = l_idx * self.cfg.max_seq_len * kv_dim;
                let cache_off = layer_base + pos * kv_dim;
                {
                    let kc = gpu
                        .vram
                        .as_f32_slice_mut(self.k_cache)
                        .map_err(|e| e.to_string())?;
                    kc[cache_off..cache_off + kv_dim].copy_from_slice(&k);
                }
                {
                    let vc = gpu
                        .vram
                        .as_f32_slice_mut(self.v_cache)
                        .map_err(|e| e.to_string())?;
                    vc[cache_off..cache_off + kv_dim].copy_from_slice(&v);
                }

                // Causal Grouped-Query Attention (GQA)
                attn_out.fill(0.0);
                {
                    let kc = gpu
                        .vram
                        .as_f32_slice(self.k_cache)
                        .map_err(|e| e.to_string())?;
                    let vc = gpu
                        .vram
                        .as_f32_slice(self.v_cache)
                        .map_err(|e| e.to_string())?;

                    for h in 0..n_heads {
                        let hs = h * head_dim;
                        let kv_hs = (h / kv_group) * head_dim;
                        let qh = &q[hs..hs + head_dim];
                        let mut max_s = f32::NEG_INFINITY;
                        for t in 0..=pos {
                            let off = layer_base + t * kv_dim + kv_hs;
                            let kh = &kc[off..off + head_dim];
                            let mut dot = 0.0f32;
                            for d in 0..head_dim {
                                dot += qh[d] * kh[d];
                            }
                            let sc = dot * inv_sqrt_hd;
                            scores[t] = sc;
                            if sc > max_s {
                                max_s = sc;
                            }
                        }
                        let mut sum_exp = 0.0f32;
                        for sc in &mut scores[..=pos] {
                            *sc = (*sc - max_s).exp();
                            sum_exp += *sc;
                        }
                        let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                        let oh = &mut attn_out[hs..hs + head_dim];
                        for t in 0..=pos {
                            let w = scores[t] * inv_sum;
                            let off = layer_base + t * kv_dim + kv_hs;
                            let vh = &vc[off..off + head_dim];
                            for d in 0..head_dim {
                                oh[d] += w * vh[d];
                            }
                        }
                    }
                }
                flops += 2 * (pos as u64 + 1) * (dim as u64) * 2;

                let sa = quantize_into(&attn_out, &mut xq);
                matvec_quant(gpu, &attn_out, &xq, sa, &layer.wo, &mut proj, sms)?;
                for i in 0..dim {
                    x[i] += proj[i];
                }
                flops += (dim as u64) * (dim as u64) * 2;

                compute::rmsnorm(&x, &layer.ffn_norm, &mut xb, self.cfg.norm_eps);
                let sf = quantize_into(&xb, &mut xq);
                matvec_quant(gpu, &xb, &xq, sf, &layer.w_gate, &mut gate, sms)?;
                matvec_quant(gpu, &xb, &xq, sf, &layer.w_up, &mut up, sms)?;
                compute::silu_mul_inplace(&mut gate, &up);
                let sg = quantize_into(&gate, &mut hq);
                matvec_quant(gpu, &gate, &hq, sg, &layer.w_down, &mut proj, sms)?;
                for i in 0..dim {
                    x[i] += proj[i];
                }
                flops += 3 * (dim as u64) * (hdim as u64) * 2;
            }

            if pos + 1 >= prompt_tokens.len() {
                compute::rmsnorm(&x, &self.final_norm, &mut xb, self.cfg.norm_eps);
                let sl = quantize_into(&xb, &mut xq);
                matvec_quant(gpu, &xb, &xq, sl, &self.lm_head, &mut logits, sms)?;
                flops += (self.cfg.vocab_size as u64) * (dim as u64) * 2;

                let next_tok = sample_token(&logits, temperature, &mut rng_state);
                last_token = next_tok;
                generated.push(next_tok);
                if generated.len() >= gen_limit {
                    break;
                }
            }
        }

        let elapsed = start.elapsed().as_secs_f64();
        let printable: String = generated
            .iter()
            .map(|&b| {
                let c = b as char;
                if c.is_ascii_graphic() || c == ' ' || c == '\n' {
                    c
                } else {
                    '.'
                }
            })
            .collect();

        Ok(GenerationOutput {
            text: printable,
            prompt_tokens: prompt_tokens.len(),
            completion_tokens: generated.len(),
            latency_ms: elapsed * 1000.0,
            tokens_per_sec: (generated.len() as f64) / elapsed.max(1e-9),
            flops_executed: flops,
            weight_vram_bytes: self.weight_bytes,
            kv_cache_vram_bytes: self.kv_bytes,
            format: self.cfg.weight_format,
            demo_weights: self.demo_weights,
        })
    }
}

fn matvec_quant(
    gpu: &VirtualGpu,
    x_f32: &[f32],
    x_q8: &[i8],
    scale_x: f32,
    w: &QuantMatrix,
    out: &mut [f32],
    sms: usize,
) -> Result<(), String> {
    match w {
        QuantMatrix::Q8 {
            handle,
            scale,
            out_dim,
            k_pad,
        } => {
            let w_slice = gpu.vram.as_i8_slice(*handle).map_err(|e| e.to_string())?;
            compute::matvec_q8_packed(x_q8, scale_x, w_slice, *scale, out, *out_dim, *k_pad, sms);
        }
        QuantMatrix::Q4_0 { blocks, out_dim, k } => {
            compute::matvec_q4_0(x_f32, blocks, out, *out_dim, *k, sms);
        }
    }
    Ok(())
}

fn alloc_quant_matrix(
    gpu: &mut VirtualGpu,
    format: WeightFormat,
    out_dim: usize,
    in_dim: usize,
    seed: &mut u64,
    weight_bytes: &mut usize,
) -> Result<QuantMatrix, String> {
    let raw = pseudo_weights(out_dim * in_dim, 0.05, seed);
    match format {
        WeightFormat::Q8 => {
            let k_pad = in_dim.div_ceil(32) * 32;
            let (q, scale) = precision::quantize_i8(&raw);
            let mut packed = vec![0i8; out_dim * k_pad];
            for r in 0..out_dim {
                packed[r * k_pad..r * k_pad + in_dim]
                    .copy_from_slice(&q[r * in_dim..(r + 1) * in_dim]);
            }
            let handle = gpu
                .vram
                .alloc_i8_slab(packed.len())
                .map_err(|e| e.to_string())?;
            gpu.vram
                .write_i8s(handle, &packed)
                .map_err(|e| e.to_string())?;
            *weight_bytes += packed.len();
            Ok(QuantMatrix::Q8 {
                handle,
                scale,
                out_dim,
                k_pad,
            })
        }
        WeightFormat::Q4_0 => {
            let blocks = precision::quantize_q4_0(&raw);
            *weight_bytes += blocks.len() * Q4_0_BLOCK_BYTES;
            Ok(QuantMatrix::Q4_0 {
                blocks,
                out_dim,
                k: in_dim,
            })
        }
    }
}

fn quantize_into(src: &[f32], dst: &mut [i8]) -> f32 {
    let max_abs = src.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
    if max_abs == 0.0 {
        dst.fill(0);
        return 1.0;
    }
    let scale = max_abs / 127.0;
    let inv = 1.0 / scale;
    for (i, &v) in src.iter().enumerate() {
        dst[i] = (v * inv).round().clamp(-127.0, 127.0) as i8;
    }
    if src.len() < dst.len() {
        dst[src.len()..].fill(0);
    }
    scale
}

fn pseudo_weights(count: usize, scale: f32, seed: &mut u64) -> Vec<f32> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        *seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn sample_token(logits: &[f32], temperature: f32, rng: &mut u64) -> u8 {
    if temperature <= 1e-4 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as u8;
    }
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        let s = v / temperature;
        if s > max_v {
            max_v = s;
        }
    }
    let mut probs = vec![0.0f32; logits.len()];
    let mut sum = 0.0f32;
    for (i, &v) in logits.iter().enumerate() {
        let p = ((v / temperature) - max_v).exp();
        probs[i] = p;
        sum += p;
    }
    *rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
    let r = ((*rng >> 40) as f32) / ((1u32 << 24) as f32) * sum;
    let mut cdf = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        cdf += p;
        if cdf >= r {
            return i as u8;
        }
    }
    (logits.len() - 1) as u8
}
