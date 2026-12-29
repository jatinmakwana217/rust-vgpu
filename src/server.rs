//! Zero-dependency HTTP/1.1 service exposing `RustVGPU-5` as an OpenAI-compatible AI endpoint.
//!
//! Endpoints:
//! - `GET  /`                     — Interactive web console & live benchmark/chat dashboard
//! - `GET  /health`               — Health check
//! - `GET  /v1/models`            — OpenAI-compatible model listing
//! - `GET  /v1/gpu/status`        — Live vGPU telemetry (VRAM, SMs, SIMD, FLOPs, Q8 engine)
//! - `POST /v1/gpu/benchmark`     — Runs live SGEMM, MatMulQ8, and VecFMA benchmarks on the vGPU
//! - `POST /v1/chat/completions`  — OpenAI-compatible chat completions (local Q8 vGPU engine
//!                                  or optional upstream coding AI bridge via `UPSTREAM_API_URL`)

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::Command as ProcCommand;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::compute;
use crate::gpu::{CommandBuffer, VirtualGpu};
use crate::image_gen::{ImageGenRequest, QwenImageDiT};
use crate::llm::Q8Transformer;
use crate::png;
use crate::precision;

/// Optional bridge to an external OpenAI-compatible coding model (e.g., Ollama, vLLM,
/// llama.cpp server, or Gemini OpenAI-compatible endpoint).
#[derive(Debug, Clone)]
pub struct UpstreamConfig {
    pub url: String,
    pub model: String,
    pub api_key: Option<String>,
}

impl UpstreamConfig {
    pub fn from_env() -> Option<Self> {
        let url = std::env::var("UPSTREAM_API_URL").ok().filter(|s| !s.is_empty())?;
        let model = std::env::var("UPSTREAM_MODEL")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "qwen2.5-coder".to_string());
        let api_key = std::env::var("UPSTREAM_API_KEY")
            .ok()
            .filter(|s| !s.is_empty());
        Some(Self {
            url,
            model,
            api_key,
        })
    }

    pub fn image_from_env() -> Option<Self> {
        let url = std::env::var("IMAGE_UPSTREAM_URL").ok().filter(|s| !s.is_empty())?;
        let model = std::env::var("IMAGE_UPSTREAM_MODEL")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Qwen-Image-2.1".to_string());
        let api_key = std::env::var("IMAGE_UPSTREAM_API_KEY")
            .ok()
            .filter(|s| !s.is_empty());
        Some(Self {
            url,
            model,
            api_key,
        })
    }
}

pub struct ServerState {
    pub gpu: VirtualGpu,
    pub llm: Q8Transformer,
    pub llm_q4: Q8Transformer,
    pub image_dit: QwenImageDiT,
    pub generated_images: HashMap<String, Vec<u8>>,
    pub next_image_id: u64,
    pub upstream: Option<UpstreamConfig>,
    pub image_upstream: Option<UpstreamConfig>,
    pub requests_served: u64,
}

/// Starts the blocking HTTP/1.1 service on `bind_addr` (e.g., `0.0.0.0:8080`).
pub fn serve(
    bind_addr: &str,
    mut gpu: VirtualGpu,
    llm: Q8Transformer,
    upstream: Option<UpstreamConfig>,
) -> Result<(), String> {
    let llm_q4 = Q8Transformer::init_coder_mini_q4(&mut gpu)?;
    let image_dit = QwenImageDiT::init_mini(&mut gpu)?;
    let image_upstream = UpstreamConfig::image_from_env();
    let listener = TcpListener::bind(bind_addr)
        .map_err(|e| format!("failed to bind {bind_addr}: {e}"))?;

    println!("=== RustVGPU-9 AI Service Listening ===");
    println!("Address : http://{bind_addr}");
    println!("Health  : http://{bind_addr}/health");
    println!("Status  : http://{bind_addr}/v1/gpu/status");
    println!("Models  : http://{bind_addr}/v1/models");
    println!("Chat API: http://{bind_addr}/v1/chat/completions (supports stream=true SSE)");
    println!("ImageAPI: http://{bind_addr}/v1/images/generations (Qwen-Image-2.1 Causal-MMDiT)");
    if let Some(ref up) = upstream {
        println!("ChatBck : Upstream bridge -> {} (model: {})", up.url, up.model);
    } else {
        println!(
            "Models  : {} ({:.2} MiB Q8) | {} ({:.2} MiB Q4_0) | {} ({:.2} MiB DiT RGBA)",
            llm.name,
            llm.weight_vram_bytes() as f64 / (1024.0 * 1024.0),
            llm_q4.name,
            llm_q4.weight_vram_bytes() as f64 / (1024.0 * 1024.0),
            image_dit.name,
            image_dit.weight_vram_bytes() as f64 / (1024.0 * 1024.0)
        );
    }

    let state = Arc::new(Mutex::new(ServerState {
        gpu,
        llm,
        llm_q4,
        image_dit,
        generated_images: HashMap::new(),
        next_image_id: 1,
        upstream,
        image_upstream,
        requests_served: 0,
    }));

    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                let st = Arc::clone(&state);
                std::thread::spawn(move || {
                    let _ = handle_connection(stream, st);
                });
            }
            Err(e) => {
                eprintln!("accept error: {e}");
            }
        }
    }
    Ok(())
}

fn handle_connection(mut stream: TcpStream, state: Arc<Mutex<ServerState>>) -> std::io::Result<()> {
    let Some((method, path, body)) = read_http_request(&mut stream)? else {
        return Ok(());
    };
    let clean_path = path.split('?').next().unwrap_or(&path);

    if method == "OPTIONS" {
        return send_response(&mut stream, 204, "text/plain", "");
    }

    match (method.as_str(), clean_path) {
        ("GET", "/") => send_response(&mut stream, 200, "text/html; charset=utf-8", DASHBOARD_HTML),
        ("GET", "/health") => {
            send_response(&mut stream, 200, "application/json", r#"{"status":"ok","service":"rustvgpu","version":"0.9.0"}"#)
        }
        ("GET", "/v1/models") => {
            let guard = state.lock().unwrap();
            let mut models = format!(
                r#"{{"id":"{}","object":"model","owned_by":"rustvgpu","backend":"local-vgpu-q8-gqa","demo_weights":{}}},{{"id":"{}","object":"model","owned_by":"rustvgpu","backend":"local-vgpu-q4_0-gqa","demo_weights":{}}},{{"id":"{}","object":"model","owned_by":"rustvgpu","backend":"local-vgpu-qwen-image-2.1-dit","demo_weights":{}}}"#,
                json_escape(&guard.llm.name),
                guard.llm.demo_weights,
                json_escape(&guard.llm_q4.name),
                guard.llm_q4.demo_weights,
                json_escape(&guard.image_dit.name),
                guard.image_dit.demo_weights
            );
            if let Some(ref up) = guard.upstream {
                models.push_str(&format!(
                    r#",{{"id":"{}","object":"model","owned_by":"upstream","backend":"upstream-chat-bridge"}}"#,
                    json_escape(&up.model)
                ));
            }
            if let Some(ref iup) = guard.image_upstream {
                models.push_str(&format!(
                    r#",{{"id":"{}","object":"model","owned_by":"upstream","backend":"upstream-image-bridge"}}"#,
                    json_escape(&iup.model)
                ));
            }
            let resp = format!(r#"{{"object":"list","data":[{models}]}}"#);
            send_response(&mut stream, 200, "application/json", &resp)
        }
        ("GET", "/v1/gpu/status") => {
            let guard = state.lock().unwrap();
            let resp = build_status_json(&guard);
            send_response(&mut stream, 200, "application/json", &resp)
        }
        ("POST", "/v1/gpu/benchmark") => {
            let mut guard = state.lock().unwrap();
            guard.requests_served += 1;
            match run_live_benchmark(&mut guard.gpu) {
                Ok(json) => send_response(&mut stream, 200, "application/json", &json),
                Err(e) => {
                    let msg = format!(r#"{{"error":"{}"}}"#, json_escape(&e));
                    send_response(&mut stream, 500, "application/json", &msg)
                }
            }
        }
        ("POST", "/v1/images/generations") => {
            match handle_image_generation(&body, state) {
                Ok(json) => send_response(&mut stream, 200, "application/json", &json),
                Err((code, msg)) => {
                    let err_json = format!(r#"{{"error":{{"message":"{}"}}}}"#, json_escape(&msg));
                    send_response(&mut stream, code, "application/json", &err_json)
                }
            }
        }
        ("GET", p) if p.starts_with("/v1/images/") && p.ends_with(".png") => {
            let id = p.trim_start_matches("/v1/images/").trim_end_matches(".png");
            let img = state.lock().unwrap().generated_images.get(id).cloned();
            if let Some(bytes) = img {
                send_binary_response(&mut stream, 200, "image/png", &bytes)
            } else {
                send_response(&mut stream, 404, "application/json", r#"{"error":"image not found"}"#)
            }
        }
        ("POST", "/v1/chat/completions") => {
            let wants_stream = body_wants_stream(&body);
            let resp = handle_chat_completions(&body, state);
            match resp {
                Ok(json) => {
                    if wants_stream {
                        send_sse_completion(&mut stream, &json)
                    } else {
                        send_response(&mut stream, 200, "application/json", &json)
                    }
                }
                Err((code, msg)) => {
                    let err_json = format!(r#"{{"error":{{"message":"{}"}}}}"#, json_escape(&msg));
                    send_response(&mut stream, code, "application/json", &err_json)
                }
            }
        }
        _ => send_response(
            &mut stream,
            404,
            "application/json",
            r#"{"error":"not found"}"#,
        ),
    }
}

fn body_wants_stream(body: &str) -> bool {
    let Some(pos) = body.find("\"stream\"") else {
        return false;
    };
    let after = &body[pos + 8..];
    let Some(colon) = after.find(':') else {
        return false;
    };
    after[colon + 1..].trim_start().starts_with("true")
}

fn send_sse_completion(stream: &mut TcpStream, full_json: &str) -> std::io::Result<()> {
    let content = extract_json_string(full_json, "content").unwrap_or_default();
    let model = extract_json_string(full_json, "model").unwrap_or_else(|| "rustvgpu".to_string());
    let id = extract_json_string(full_json, "id").unwrap_or_else(|| "chatcmpl-vgpu".to_string());

    let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
    stream.write_all(header.as_bytes())?;

    // Stream text in small chunks matching OpenAI SSE `chat.completion.chunk` format.
    let chars: Vec<char> = content.chars().collect();
    for chunk in chars.chunks(16) {
        let piece: String = chunk.iter().collect();
        let line = format!(
            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
            json_escape(&id),
            json_escape(&model),
            json_escape(&piece)
        );
        stream.write_all(line.as_bytes())?;
    }
    let done_chunk = format!(
        "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\ndata: [DONE]\n\n",
        json_escape(&id),
        json_escape(&model)
    );
    stream.write_all(done_chunk.as_bytes())?;
    stream.flush()
}

fn build_status_json(st: &ServerState) -> String {
    let info = st.gpu.info();
    let s = st.gpu.stats();
    let upstream_json = match &st.upstream {
        Some(up) => format!(
            r#"{{"configured":true,"url":"{}","model":"{}"}}"#,
            json_escape(&up.url),
            json_escape(&up.model)
        ),
        None => r#"{"configured":false}"#.to_string(),
    };
    let img_up_json = match &st.image_upstream {
        Some(up) => format!(
            r#"{{"configured":true,"url":"{}","model":"{}"}}"#,
            json_escape(&up.url),
            json_escape(&up.model)
        ),
        None => r#"{"configured":false}"#.to_string(),
    };
    format!(
        concat!(
            "{{",
            "\"device\":\"{}\",",
            "\"version\":\"0.9.0\",",
            "\"vram_profile\":\"{}\",",
            "\"vram_profiles_available\":[\"4 GiB\",\"8 GiB\",\"16 GiB\"],",
            "\"vram_capacity_bytes\":{},",
            "\"vram_virtual_used_bytes\":{},",
            "\"vram_physical_resident_bytes\":{},",
            "\"vram_peak_used_bytes\":{},",
            "\"vram_peak_resident_bytes\":{},",
            "\"vram_total_allocs\":{},",
            "\"vram_total_frees\":{},",
            "\"vram_fragmentation_ratio\":{:.4},",
            "\"vram_paged_bytes\":{},",
            "\"vram_slab_bytes\":{},",
            "\"sm_count\":{},",
            "\"simd\":\"{}\",",
            "\"quantization\":[\"FP32\",\"FP16 (F16C)\",\"Q8\",\"Q4_0 (dot4)\"],",
            "\"gqa_kv_heads\":{},",
            "\"gguf_parser\":true,",
            "\"sse_streaming\":true,",
            "\"native_ops\":{},",
            "\"zero_copy_ops\":{},",
            "\"total_flops\":{},",
            "\"requests_served\":{},",
            "\"llm\":{{\"model\":\"{}\",\"params\":{},\"weight_vram_bytes\":{},\"kv_cache_vram_bytes\":{},\"demo_weights\":{}}},",
            "\"llm_q4\":{{\"model\":\"{}\",\"params\":{},\"weight_vram_bytes\":{},\"kv_cache_vram_bytes\":{},\"demo_weights\":{}}},",
            "\"image_dit\":{{\"model\":\"{}\",\"params\":{},\"weight_vram_bytes\":{},\"vae_scale\":{},\"rgba_transparency\":true,\"demo_weights\":{}}},",
            "\"upstream\":{},",
            "\"image_upstream\":{}",
            "}}"
        ),
        json_escape(&info.name),
        json_escape(&info.vram_profile),
        info.vram_bytes,
        st.gpu.vram.used_bytes(),
        st.gpu.vram.resident_bytes(),
        st.gpu.vram.peak_used_bytes(),
        st.gpu.vram.peak_resident_bytes(),
        st.gpu.vram.total_allocs(),
        st.gpu.vram.total_frees(),
        st.gpu.vram.fragmentation_ratio(),
        st.gpu.vram.paged_resident_bytes(),
        st.gpu.vram.slab_resident_bytes(),
        info.sm_count,
        json_escape(&info.simd.summary()),
        st.llm.cfg.n_kv_heads,
        s.native_ops,
        s.zero_copy_ops,
        s.total_flops,
        st.requests_served,
        json_escape(&st.llm.name),
        st.llm.cfg.approx_params(),
        st.llm.weight_vram_bytes(),
        st.llm.kv_cache_vram_bytes(),
        st.llm.demo_weights,
        json_escape(&st.llm_q4.name),
        st.llm_q4.cfg.approx_params(),
        st.llm_q4.weight_vram_bytes(),
        st.llm_q4.kv_cache_vram_bytes(),
        st.llm_q4.demo_weights,
        json_escape(&st.image_dit.name),
        st.image_dit.cfg.approx_params(),
        st.image_dit.weight_vram_bytes(),
        st.image_dit.cfg.vae_scale,
        st.image_dit.demo_weights,
        upstream_json,
        img_up_json
    )
}

fn run_live_benchmark(gpu: &mut VirtualGpu) -> Result<String, String> {
    // 1. SGEMM 1024x1024x1024 FP32 (6x16 packed zero-copy)
    let (m, k, n) = (1024usize, 1024usize, 1024usize);
    let ba = gpu.vram.alloc_f32_slab(m * k).map_err(|e| e.to_string())?;
    let bb = gpu.vram.alloc_f32_slab(k * n).map_err(|e| e.to_string())?;
    let bc = gpu.vram.alloc_f32_slab(m * n).map_err(|e| e.to_string())?;
    gpu.vram.as_f32_slice_mut(ba).map_err(|e| e.to_string())?.fill(0.01);
    gpu.vram.as_f32_slice_mut(bb).map_err(|e| e.to_string())?.fill(0.02);

    let mut best_sgemm = f64::INFINITY;
    for _ in 0..3 {
        let mut cmd = CommandBuffer::new();
        cmd.matmul_f32(ba, bb, bc, m, k, n);
        gpu.submit(cmd)?;
        best_sgemm = best_sgemm.min(gpu.stats().last_submit_duration.as_secs_f64());
    }
    let sgemm_gflops = (2.0 * (m as f64) * (k as f64) * (n as f64)) / best_sgemm / 1e9;
    let _ = gpu.vram.free(ba);
    let _ = gpu.vram.free(bb);
    let _ = gpu.vram.free(bc);

    // 2. MatMulQ8 512x512x512 INT8 (AVX2 dot4 zero-copy)
    let qn = 512usize;
    let qa = gpu.vram.alloc_i8_slab(qn * qn).map_err(|e| e.to_string())?;
    let qb = gpu.vram.alloc_i8_slab(qn * qn).map_err(|e| e.to_string())?;
    let qc = gpu.vram.alloc_f32_slab(qn * qn).map_err(|e| e.to_string())?;
    let (a_i8, sa) = precision::quantize_i8(&vec![0.3f32; qn * qn]);
    let (b_i8, sb) = precision::quantize_i8(&vec![0.2f32; qn * qn]);
    gpu.vram.write_i8s(qa, &a_i8).map_err(|e| e.to_string())?;
    gpu.vram.write_i8s(qb, &b_i8).map_err(|e| e.to_string())?;

    let mut best_q8 = f64::INFINITY;
    for _ in 0..3 {
        let mut cmd = CommandBuffer::new();
        cmd.matmul_q8(qa, qb, sa, sb, qc, qn, qn, qn);
        gpu.submit(cmd)?;
        best_q8 = best_q8.min(gpu.stats().last_submit_duration.as_secs_f64());
    }
    let q8_gops = (2.0 * (qn as f64).powi(3)) / best_q8 / 1e9;
    let _ = gpu.vram.free(qa);
    let _ = gpu.vram.free(qb);
    let _ = gpu.vram.free(qc);

    // 3. MatMulQ4_0 512x512x512 4-bit block quantization (AVX2 dot4, 7.11x smaller weights)
    let a_f32 = vec![0.25f32; qn * qn];
    let w_q4 = precision::quantize_q4_0(&vec![0.15f32; qn * qn]);
    let mut c_q4 = vec![0.0f32; qn * qn];
    let mut best_q4 = f64::INFINITY;
    for _ in 0..3 {
        let t_q4 = std::time::Instant::now();
        compute::matmul_q4_0(&a_f32, &w_q4, &mut c_q4, qn, qn, qn, gpu.info().sm_count);
        best_q4 = best_q4.min(t_q4.elapsed().as_secs_f64());
    }
    let q4_gops = (2.0 * (qn as f64).powi(3)) / best_q4 / 1e9;
    let q4_bytes = w_q4.len() * precision::Q4_0_BLOCK_BYTES;
    let fp32_weight_bytes = qn * qn * 4;

    // 4. Hardware F16C f32 <-> f16 conversion (4M floats)
    let bn = 4 * 1024 * 1024usize;
    let f32_src = vec![1.25f32; bn];
    let mut f16_buf = vec![0u16; bn];
    let t_f16 = std::time::Instant::now();
    compute::f32_to_f16_slice(&f32_src, &mut f16_buf);
    let f16_dt = t_f16.elapsed().as_secs_f64();
    let f16_gbps = ((bn * (4 + 2)) as f64) / f16_dt / 1e9;

    // 5. VecFMA 4M floats zero-copy slab
    let va = gpu.vram.alloc_f32_slab(bn).map_err(|e| e.to_string())?;
    let vb = gpu.vram.alloc_f32_slab(bn).map_err(|e| e.to_string())?;
    let vc = gpu.vram.alloc_f32_slab(bn).map_err(|e| e.to_string())?;
    let vo = gpu.vram.alloc_f32_slab(bn).map_err(|e| e.to_string())?;
    let mut best_fma = f64::INFINITY;
    for _ in 0..3 {
        let mut cmd = CommandBuffer::new();
        cmd.vec_fma(va, vb, vc, vo, bn);
        gpu.submit(cmd)?;
        best_fma = best_fma.min(gpu.stats().last_submit_duration.as_secs_f64());
    }
    let vecfma_gbps = ((bn * 4 * 4) as f64) / best_fma / 1e9;
    let _ = gpu.vram.free(va);
    let _ = gpu.vram.free(vb);
    let _ = gpu.vram.free(vc);
    let _ = gpu.vram.free(vo);

    // 6. Fused MatMul + Bias + GELU (512x512x512)
    let fa = vec![0.05f32; qn * qn];
    let fb = vec![0.04f32; qn * qn];
    let fbias = vec![0.1f32; qn];
    let mut fc = vec![0.0f32; qn * qn];
    let t_fused = std::time::Instant::now();
    compute::matmul_bias_gelu(&fa, &fb, &fbias, &mut fc, qn, qn, qn, gpu.info().sm_count);
    let fused_dt = t_fused.elapsed().as_secs_f64();
    let fused_gflops =
        (2.0 * (qn as f64).powi(3) + 9.0 * (qn * qn) as f64) / fused_dt / 1e9;

    // 7. Parallel Conv2D 3x3 (512x512)
    let c_in = vec![0.5f32; qn * qn];
    let mut c_out = vec![0.0f32; qn * qn];
    let blur = [1.0 / 9.0; 9];
    let t_conv = std::time::Instant::now();
    compute::conv2d_3x3(&c_in, &mut c_out, qn, qn, &blur, gpu.info().sm_count);
    let conv_dt = t_conv.elapsed().as_secs_f64();

    // 8. AVX2+FMA Batch Cosine Similarity (1024x384)
    let (rcount, rdim) = (1024usize, 384usize);
    let rq = vec![0.2f32; rdim];
    let rdb = vec![0.15f32; rcount * rdim];
    let mut rscores = vec![0.0f32; rcount];
    let t_cos = std::time::Instant::now();
    compute::batch_cosine_similarity(&rq, &rdb, &mut rscores, rcount, rdim, gpu.info().sm_count);
    let cos_dt = t_cos.elapsed().as_secs_f64();

    Ok(format!(
        concat!(
            "{{",
            "\"sgemm_1024_gflops\":{:.2},",
            "\"sgemm_1024_ms\":{:.2},",
            "\"matmul_q8_512_gops\":{:.2},",
            "\"matmul_q8_512_ms\":{:.2},",
            "\"matmul_q4_0_512_gops\":{:.2},",
            "\"matmul_q4_0_512_ms\":{:.2},",
            "\"q4_0_compression_ratio\":{:.2},",
            "\"f16c_convert_4m_gbps\":{:.2},",
            "\"f16c_convert_4m_ms\":{:.2},",
            "\"vec_fma_4m_gbps\":{:.2},",
            "\"vec_fma_4m_ms\":{:.2},",
            "\"fused_matmul_bias_gelu_512_gflops\":{:.2},",
            "\"fused_matmul_bias_gelu_512_ms\":{:.2},",
            "\"conv2d_3x3_512_ms\":{:.2},",
            "\"batch_cosine_sim_1024x384_ms\":{:.2}",
            "}}"
        ),
        sgemm_gflops,
        best_sgemm * 1000.0,
        q8_gops,
        best_q8 * 1000.0,
        q4_gops,
        best_q4 * 1000.0,
        fp32_weight_bytes as f64 / q4_bytes as f64,
        f16_gbps,
        f16_dt * 1000.0,
        vecfma_gbps,
        best_fma * 1000.0,
        fused_gflops,
        fused_dt * 1000.0,
        conv_dt * 1000.0,
        cos_dt * 1000.0
    ))
}

fn handle_chat_completions(
    body: &str,
    state: Arc<Mutex<ServerState>>,
) -> Result<String, (u16, String)> {
    let prompt = extract_prompt(body);
    let max_tokens = extract_json_usize(body, "max_tokens").unwrap_or(64).clamp(1, 256);
    let temperature = extract_json_f32(body, "temperature").unwrap_or(0.0).clamp(0.0, 2.0);
    let requested_model = extract_json_string(body, "model");

    // Check if an external coding AI upstream is configured and requested (or default).
    let use_q4 = requested_model
        .as_deref()
        .is_some_and(|m| m.contains("q4"));
    let upstream_opt = {
        let mut guard = state.lock().unwrap();
        guard.requests_served += 1;
        let use_local = requested_model.as_deref().is_some_and(|m| {
            m == guard.llm.name || m == guard.llm_q4.name || m == "local-vgpu" || m.contains("q4")
        });
        if use_local {
            None
        } else {
            guard.upstream.clone()
        }
    };

    if let Some(up) = upstream_opt {
        return forward_to_upstream(&up, body);
    }

    // Run real GQA Q8 or Q4_0 Transformer inference directly on `RustVGPU-6`.
    let mut guard = state.lock().unwrap();
    let ServerState {
        ref mut gpu,
        ref llm,
        ref llm_q4,
        ..
    } = *guard;
    let active_model = if use_q4 { llm_q4 } else { llm };
    let out = active_model
        .generate(gpu, &prompt, max_tokens, temperature)
        .map_err(|e| (500u16, e))?;

    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let fmt_label = if use_q4 { "Q4_0" } else { "Q8" };
    let content = if out.demo_weights {
        format!(
            "[RustVGPU-6 local GQA {} Transformer ({}) executed {} prompt + {} generated tokens in {:.1} ms ({:.1} tok/s, {:.2} MiB weights + {:.2} MiB GQA KV-cache in {} virtual VRAM). Note: built-in weights are untrained benchmark weights — set UPSTREAM_API_URL to attach a trained coding model.]\n\nRaw token output: {}",
            fmt_label,
            active_model.name,
            out.prompt_tokens,
            out.completion_tokens,
            out.latency_ms,
            out.tokens_per_sec,
            out.weight_vram_bytes as f64 / (1024.0 * 1024.0),
            out.kv_cache_vram_bytes as f64 / (1024.0 * 1024.0),
            gpu.info().vram_profile,
            out.text
        )
    } else {
        out.text.clone()
    };

    Ok(format!(
        concat!(
            "{{",
            "\"id\":\"chatcmpl-vgpu-{}\",",
            "\"object\":\"chat.completion\",",
            "\"created\":{},",
            "\"model\":\"{}\",",
            "\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"stop\"}}],",
            "\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},",
            "\"vgpu_telemetry\":{{\"format\":\"{}\",\"latency_ms\":{:.2},\"tokens_per_sec\":{:.2},\"flops_executed\":{},\"weight_vram_bytes\":{},\"kv_cache_vram_bytes\":{},\"demo_weights\":{}}}",
            "}}"
        ),
        created,
        created,
        json_escape(&active_model.name),
        json_escape(&content),
        out.prompt_tokens,
        out.completion_tokens,
        out.prompt_tokens + out.completion_tokens,
        fmt_label,
        out.latency_ms,
        out.tokens_per_sec,
        out.flops_executed,
        out.weight_vram_bytes,
        out.kv_cache_vram_bytes,
        out.demo_weights
    ))
}

fn handle_image_generation(
    body: &str,
    state: Arc<Mutex<ServerState>>,
) -> Result<String, (u16, String)> {
    let prompt = extract_json_string(body, "prompt").unwrap_or_else(|| "abstract glow".to_string());
    let steps = extract_json_usize(body, "steps").unwrap_or(8).clamp(1, 40);
    let seed = extract_json_usize(body, "seed").unwrap_or(42) as u64;
    let transparent = body_flag_true(body, "transparent");
    let (width, height) = parse_size(extract_json_string(body, "size").as_deref().unwrap_or("256x256"));

    let img_up = {
        let mut guard = state.lock().unwrap();
        guard.requests_served += 1;
        guard.image_upstream.clone()
    };

    if let Some(up) = img_up {
        return forward_to_upstream(&up, body);
    }

    let req = ImageGenRequest {
        prompt,
        width,
        height,
        steps,
        transparent,
        seed,
    };

    let (id, out) = {
        let mut guard = state.lock().unwrap();
        let ServerState {
            ref mut gpu,
            ref image_dit,
            ref mut generated_images,
            ref mut next_image_id,
            ..
        } = *guard;
        let out = image_dit.generate(gpu, &req).map_err(|e| (500u16, e))?;
        let id = format!("img-{}", *next_image_id);
        *next_image_id += 1;
        // Keep last 16 images in memory to bound RAM.
        if generated_images.len() >= 16 {
            if let Some(first_key) = generated_images.keys().next().cloned() {
                generated_images.remove(&first_key);
            }
        }
        generated_images.insert(id.clone(), out.png_bytes.clone());
        (id, out)
    };

    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let b64 = png::base64_encode(&out.png_bytes);
    let url = format!("/v1/images/{id}.png");

    Ok(format!(
        concat!(
            "{{",
            "\"created\":{},",
            "\"model\":\"rustvgpu-qwen-image-2.1-dit-mini\",",
            "\"data\":[{{\"url\":\"{}\",\"b64_json\":\"{}\"}}],",
            "\"vgpu_telemetry\":{{",
            "\"width\":{},\"height\":{},\"latent_w\":{},\"latent_h\":{},",
            "\"steps\":{},\"transparent\":{},\"prefix_tokens\":{},\"image_tokens\":{},",
            "\"kv_prefix_reused_steps\":{},\"flops_executed\":{},\"latency_ms\":{:.2},",
            "\"png_bytes\":{},\"vram_bytes\":{},\"demo_weights\":{}",
            "}}",
            "}}"
        ),
        created,
        url,
        b64,
        out.width,
        out.height,
        out.latent_w,
        out.latent_h,
        out.steps,
        out.transparent,
        out.prefix_tokens,
        out.image_tokens,
        out.kv_prefix_reused_steps,
        out.flops_executed,
        out.latency_ms,
        out.png_bytes.len(),
        out.vram_bytes,
        out.demo_weights
    ))
}

fn parse_size(s: &str) -> (usize, usize) {
    let mut parts = s.split('x');
    let w = parts.next().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(256);
    let h = parts.next().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(w);
    (w.clamp(64, 512), h.clamp(64, 512))
}

fn body_flag_true(body: &str, key: &str) -> bool {
    let pat = format!("\"{key}\"");
    let Some(pos) = body.find(&pat) else {
        return false;
    };
    let after = &body[pos + pat.len()..];
    let Some(colon) = after.find(':') else {
        return false;
    };
    after[colon + 1..].trim_start().starts_with("true")
}

fn forward_to_upstream(up: &UpstreamConfig, body: &str) -> Result<String, (u16, String)> {
    let mut cmd = ProcCommand::new("curl");
    cmd.args(["-sS", "--max-time", "120", "-X", "POST", &up.url])
        .args(["-H", "Content-Type: application/json"]);
    if let Some(ref key) = up.api_key {
        cmd.args(["-H", &format!("Authorization: Bearer {key}")]);
    }
    cmd.args(["-d", body]);
    let output = cmd
        .output()
        .map_err(|e| (502u16, format!("failed to call upstream via curl: {e}")))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err((502u16, format!("upstream request failed: {stderr}")));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn read_http_request(stream: &mut TcpStream) -> std::io::Result<Option<(String, String, String)>> {
    let mut buf = Vec::with_capacity(4096);
    let mut temp = [0u8; 4096];
    let header_end;

    loop {
        let n = stream.read(&mut temp)?;
        if n == 0 {
            return Ok(None);
        }
        buf.extend_from_slice(&temp[..n]);
        if let Some(pos) = find_bytes(&buf, b"\r\n\r\n") {
            header_end = pos + 4;
            break;
        }
        if buf.len() > 64 * 1024 {
            return Ok(None);
        }
    }

    let header_str = String::from_utf8_lossy(&buf[..header_end]);
    let mut lines = header_str.lines();
    let Some(request_line) = lines.next() else {
        return Ok(None);
    };
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("GET").to_string();
    let path = parts.next().unwrap_or("/").to_string();

    let mut content_length = 0usize;
    for line in lines {
        let lower = line.to_ascii_lowercase();
        if let Some(val) = lower.strip_prefix("content-length:") {
            content_length = val.trim().parse().unwrap_or(0);
        }
    }

    let max_body = 4 * 1024 * 1024;
    if content_length > max_body {
        content_length = max_body;
    }

    while buf.len() - header_end < content_length {
        let n = stream.read(&mut temp)?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&temp[..n]);
    }

    let body_slice = &buf[header_end..(header_end + content_length).min(buf.len())];
    let body = String::from_utf8_lossy(body_slice).into_owned();
    Ok(Some((method, path, body)))
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn send_response(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &str,
) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        500 => "Internal Server Error",
        502 => "Bad Gateway",
        _ => "OK",
    };
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    if !body.is_empty() {
        stream.write_all(body.as_bytes())?;
    }
    stream.flush()
}

fn send_binary_response(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status} OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn extract_prompt(body: &str) -> String {
    // Collect all `"content": "..."` strings from OpenAI `messages` arrays, or fall back to `"prompt"`.
    let mut contents = Vec::new();
    let mut rest = body;
    while let Some(pos) = rest.find("\"content\"") {
        let after = &rest[pos + 9..];
        if let Some((val, consumed)) = parse_json_str_after_colon(after) {
            contents.push(val);
            rest = &after[consumed..];
        } else {
            rest = after;
        }
    }
    if !contents.is_empty() {
        return contents.join("\n");
    }
    extract_json_string(body, "prompt").unwrap_or_else(|| body.to_string())
}

fn extract_json_string(body: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let pos = body.find(&pat)?;
    parse_json_str_after_colon(&body[pos + pat.len()..]).map(|(s, _)| s)
}

fn parse_json_str_after_colon(s: &str) -> Option<(String, usize)> {
    let colon = s.find(':')?;
    let bytes = s.as_bytes();
    let mut i = colon + 1;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if i >= bytes.len() || bytes[i] != b'"' {
        return None;
    }
    i += 1;
    let mut out = String::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' && i + 1 < bytes.len() {
            i += 1;
            match bytes[i] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                other => out.push(other as char),
            }
            i += 1;
        } else if b == b'"' {
            return Some((out, i + 1));
        } else {
            let ch = s[i..].chars().next()?;
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    None
}

fn extract_json_usize(body: &str, key: &str) -> Option<usize> {
    extract_json_number_str(body, key)?.parse().ok()
}

fn extract_json_f32(body: &str, key: &str) -> Option<f32> {
    extract_json_number_str(body, key)?.parse().ok()
}

fn extract_json_number_str(body: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let pos = body.find(&pat)?;
    let after = &body[pos + pat.len()..];
    let colon = after.find(':')?;
    let trimmed = after[colon + 1..].trim_start();
    let end = trimmed
        .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-'))
        .unwrap_or(trimmed.len());
    if end == 0 {
        None
    } else {
        Some(trimmed[..end].to_string())
    }
}

const DASHBOARD_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>RustVGPU-8 AI Service</title>
<style>
  :root { color-scheme: dark; --bg:#0b0f17; --card:#131a26; --border:#233044; --text:#e6edf7; --muted:#8fa3bf; --accent:#4da3ff; --ok:#38d39f; }
  body { margin:0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background:var(--bg); color:var(--text); }
  .wrap { max-width:980px; margin:0 auto; padding:24px; }
  h1 { margin:0 0 6px; font-size:24px; }
  .sub { color:var(--muted); margin-bottom:20px; font-size:14px; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; margin-bottom:20px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; margin-bottom:16px; }
  .label { color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:0.06em; }
  .val { font-size:16px; font-weight:700; margin-top:4px; }
  .btn { background:var(--accent); color:#071222; border:none; border-radius:8px; padding:9px 15px; font-weight:700; cursor:pointer; }
  .btn:disabled { opacity:0.5; cursor:wait; }
  textarea, input[type=text], select { background:#0d131f; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:9px; font-family:monospace; }
  textarea { width:100%; box-sizing:border-box; min-height:72px; }
  pre { background:#0d131f; border:1px solid var(--border); border-radius:8px; padding:12px; overflow:auto; white-space:pre-wrap; font-size:12px; color:#cfe0f7; }
  .row { display:flex; gap:10px; align-items:center; justify-content:space-between; flex-wrap:wrap; margin-bottom:10px; }
  .pill { font-size:12px; color:var(--ok); border:1px solid #1e5f4b; background:#0d2922; padding:3px 10px; border-radius:999px; }
  .checker { display:inline-block; margin-top:10px; border-radius:10px; border:1px solid var(--border); padding:8px; background:conic-gradient(#1f2736 25%, #121824 0 50%, #1f2736 0 75%, #121824 0) 0 0 / 16px 16px; }
  .checker img { display:block; max-width:256px; border-radius:6px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="row">
    <div>
      <h1>RustVGPU-8 AI Service</h1>
      <div class="sub">Zero-dependency Rust virtual GPU + GQA Q4/Q8 LLM + <code>Qwen-Image-2.1</code> Causal-MMDiT RGBA Pipeline</div>
    </div>
    <span class="pill" id="health">checking…</span>
  </div>
  <div class="grid" id="stats"></div>

  <div class="card">
    <div class="row"><strong>Image Generation (<code>POST /v1/images/generations</code> — Causal-MMDiT + Flow Matching + RGBA VAE)</strong><button class="btn" id="imgBtn">Generate Image</button></div>
    <textarea id="imgPrompt">neon cyberpunk glowing crystal orb floating in mist, transparent background</textarea>
    <div class="row" style="justify-content:flex-start; margin-top:8px">
      <select id="imgSize"><option value="128x128">128×128</option><option value="256x256" selected>256×256</option></select>
      <select id="imgSteps"><option value="4">4 steps</option><option value="8" selected>8 steps (Turbo)</option><option value="16">16 steps</option></select>
      <label style="font-size:13px"><input type="checkbox" id="imgAlpha" checked /> Transparent RGBA</label>
    </div>
    <div id="imgPreview"></div>
    <pre id="imgOut">Ready. (Built-in demo weights — set IMAGE_UPSTREAM_URL to attach full 33 GB Qwen-Image-2.1 GPU server.)</pre>
  </div>

  <div class="card">
    <div class="row"><strong>Live GPU Benchmarks</strong><button class="btn" id="benchBtn">Run Benchmark</button></div>
    <pre id="benchOut">Click "Run Benchmark" to run SGEMM 1024×1024, AVX2 Q8, Q4_0 dot4, F16C, and VecFMA 4M.</pre>
  </div>

  <div class="card">
    <div class="row">
      <strong>Coding AI Test Console (<code>POST /v1/chat/completions</code>)</strong>
      <div style="display:flex; gap:8px; align-items:center">
        <select id="chatModel"><option value="rustvgpu-coder-mini-q4">rustvgpu-coder-mini-q4</option><option value="rustvgpu-coder-mini-q8">rustvgpu-coder-mini-q8</option></select>
        <button class="btn" id="sendBtn">Send Prompt</button>
      </div>
    </div>
    <textarea id="prompt">Write a fast iterative Fibonacci function in Rust with a unit test.</textarea>
    <pre id="chatOut">Ready.</pre>
  </div>
</div>
<script>
const fmtMB = b => (b / (1024*1024)).toFixed(2) + ' MiB';
let modelInit = false;
async function loadStatus() {
  try {
    const r = await fetch('/v1/gpu/status'); const s = await r.json();
    document.getElementById('health').textContent = 'ONLINE • v' + s.version + ' • ' + s.vram_profile;
    if (!modelInit && s.upstream && s.upstream.configured) {
      const sel = document.getElementById('chatModel');
      const opt = document.createElement('option');
      opt.value = s.upstream.model;
      opt.textContent = s.upstream.model + ' (REAL LOCAL AI)';
      sel.insertBefore(opt, sel.firstChild);
      sel.value = s.upstream.model;
      modelInit = true;
    }
    document.getElementById('stats').innerHTML = [
      ['Virtual VRAM', s.vram_profile],
      ['Resident RAM', fmtMB(s.vram_physical_resident_bytes)],
      ['Virtual SMs', s.sm_count + ' cores'],
      ['SIMD Engine', s.simd],
      ['Active Coding AI', s.upstream.configured ? s.upstream.model : s.llm_q4.model + ' (demo)'],
      ['Image DiT', s.image_upstream.configured ? s.image_upstream.model + ' (bridge)' : fmtMB(s.image_dit.weight_vram_bytes) + ' RGBA'],
      ['Zero-Copy Ops', s.zero_copy_ops + ' / ' + s.native_ops],
      ['Total FLOPs', (s.total_flops / 1e9).toFixed(2) + ' GFLOP']
    ].map(([k,v]) => `<div class="card" style="margin:0"><div class="label">${k}</div><div class="val">${v}</div></div>`).join('');
  } catch (e) { document.getElementById('health').textContent = 'OFFLINE'; }
}
document.getElementById('imgBtn').onclick = async (e) => {
  e.target.disabled = true; document.getElementById('imgOut').textContent = 'Denoising via Euler Flow Matching on RustVGPU-8…';
  const r = await fetch('/v1/images/generations', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({
      prompt: document.getElementById('imgPrompt').value,
      size: document.getElementById('imgSize').value,
      steps: parseInt(document.getElementById('imgSteps').value, 10),
      transparent: document.getElementById('imgAlpha').checked
    })
  });
  const j = await r.json();
  if (j.data && j.data[0]) {
    const src = j.data[0].url || ('data:image/png;base64,' + j.data[0].b64_json);
    document.getElementById('imgPreview').innerHTML = `<div class="checker"><img src="${src}" alt="generated RGBA" /></div>`;
    document.getElementById('imgOut').textContent = JSON.stringify(j.vgpu_telemetry || j, null, 2);
  } else {
    document.getElementById('imgOut').textContent = JSON.stringify(j, null, 2);
  }
  e.target.disabled = false; loadStatus();
};
document.getElementById('benchBtn').onclick = async (e) => {
  e.target.disabled = true; document.getElementById('benchOut').textContent = 'Running on RustVGPU-8…';
  const r = await fetch('/v1/gpu/benchmark', { method:'POST' });
  document.getElementById('benchOut').textContent = JSON.stringify(await r.json(), null, 2);
  e.target.disabled = false; loadStatus();
};
document.getElementById('sendBtn').onclick = async (e) => {
  e.target.disabled = true; document.getElementById('chatOut').textContent = 'Generating…';
  const r = await fetch('/v1/chat/completions', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({ model: document.getElementById('chatModel').value, messages:[{role:'user', content:document.getElementById('prompt').value}], max_tokens:256, temperature:0.2 })
  });
  const j = await r.json();
  document.getElementById('chatOut').textContent = j.choices ? j.choices[0].message.content : JSON.stringify(j, null, 2);
  e.target.disabled = false; loadStatus();
};
loadStatus();
</script>
</body>
</html>"#;
