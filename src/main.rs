use vgpu::{
    Builtin, CommandBuffer, Instruction, Mat4, Q8Transformer, ShaderProgram, UpstreamConfig, Vec3,
    VirtualGpu, VramProfile, precision, raster, server,
};

fn build_block_sum_shader() -> ShaderProgram {
    // Parallel tree reduction per workgroup using shared memory + Barrier.
    use Instruction::*;
    ShaderProgram::new(
        "block_reduce_sum",
        vec![
            ReadBuiltin { dst_u: 0, builtin: Builtin::LocalIdX },
            ReadBuiltin { dst_u: 1, builtin: Builtin::GlobalIdX },
            ReadBuiltin { dst_u: 2, builtin: Builtin::BlockIdX },
            LoadF32 { dst_f: 0, buf: 0, idx_u: 1 },
            StoreShared { idx_u: 0, src_f: 0 },
            Barrier,
            ReadBuiltin { dst_u: 3, builtin: Builtin::BlockDimX },
            MovImmU { dst: 5, val: 0 },
            MovImmU { dst: 6, val: 1 },
            UShr { dst: 3, a: 3, b: 6 },
            BranchIfEqU { a: 3, b: 5, target: 19 },
            BranchIfGeU { a: 0, b: 3, target: 17 },
            UAdd { dst: 4, a: 0, b: 3 },
            LoadShared { dst_f: 0, idx_u: 0 },
            LoadShared { dst_f: 1, idx_u: 4 },
            FAdd { dst: 0, a: 0, b: 1 },
            StoreShared { idx_u: 0, src_f: 0 },
            Barrier,
            Jump { target: 9 },
            BranchIfNeU { a: 0, b: 5, target: 22 },
            LoadShared { dst_f: 0, idx_u: 5 },
            StoreF32 { buf: 1, idx_u: 2, src_f: 0 },
            Halt,
        ],
    )
}

fn parse_arg(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|pos| args.get(pos + 1).cloned())
}

fn parse_profile(args: &[String]) -> VramProfile {
    if let Some(val) = parse_arg(args, "--profile") {
        return match val.to_ascii_lowercase().as_str() {
            "4gb" | "4gib" | "4" => VramProfile::Standard4GiB,
            "8gb" | "8gib" | "8" => VramProfile::Power8GiB,
            "16gb" | "16gib" | "16" => VramProfile::Ultra16GiB,
            "64mb" | "64mib" => VramProfile::Compact64MiB,
            other => {
                eprintln!("Unknown profile '{other}', defaulting to 8 GiB");
                VramProfile::Power8GiB
            }
        };
    }
    VramProfile::Power8GiB
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();

    if let Some(gguf_path) = parse_arg(&args, "--inspect-gguf") {
        let gguf = vgpu::GgufFile::open(&gguf_path)?;
        println!("GGUF v{} | file: {gguf_path}", gguf.version);
        println!(
            "Architecture: {} | Name: {} | Tensors: {} | Data offset: {} bytes",
            gguf.architecture().unwrap_or("unknown"),
            gguf.model_name().unwrap_or("unnamed"),
            gguf.tensors.len(),
            gguf.data_offset
        );
        for t in gguf.tensors.iter().take(16) {
            println!(
                "  - {:<32} {:<6} dims={:?} bytes={:?}",
                t.name,
                t.dtype.name(),
                t.dims,
                t.byte_size()
            );
        }
        return Ok(());
    }

    let profile = parse_profile(&args);
    let serve_mode = args.iter().any(|a| a == "--serve");

    let mut gpu = VirtualGpu::from_profile(profile);

    if serve_mode {
        let port = parse_arg(&args, "--port").unwrap_or_else(|| "8080".to_string());
        let host = parse_arg(&args, "--host").unwrap_or_else(|| "0.0.0.0".to_string());
        let addr = format!("{host}:{port}");
        let llm = Q8Transformer::init_coder_mini(&mut gpu)?;
        let upstream = UpstreamConfig::from_env();
        server::serve(&addr, gpu, llm, upstream)?;
        return Ok(());
    }

    let info = gpu.info().clone();
    println!("=== {} (v0.9.0) ===", info.name);
    println!(
        "Virtual VRAM: {} ({} x 2 MiB pages) | Virtual SMs: {} | SIMD: {} | Warp: {}",
        info.vram_profile,
        gpu.vram.total_pages(),
        info.sm_count,
        info.simd.summary(),
        info.warp_size
    );

    // -------------------------------------------------------------------------
    // 1. Sparse Paged VRAM Test (reserve 1 GiB virtually, commit only 2 MiB)
    // -------------------------------------------------------------------------
    let sparse_buf = gpu.vram.alloc_f32(256 * 1024 * 1024)?; // 1 GiB virtual reservation!
    gpu.vram.write_f32s(sparse_buf, &[1.0, 2.0, 3.0, 4.0])?;
    let sample = gpu.vram.read_f32s(sparse_buf, 4)?;
    println!(
        "\n[VRAM     ] Reserved 1.00 GiB virtual tensor -> physical RAM used: {:.2} MiB ({} pages), sample = {:?}",
        gpu.vram.resident_bytes() as f64 / (1024.0 * 1024.0),
        gpu.vram.resident_pages(),
        sample
    );
    gpu.vram.free(sparse_buf)?;
    println!(
        "[VRAM     ] Freed 1.00 GiB tensor -> physical RAM reclaimed: {:.2} MiB ({} pages)",
        gpu.vram.resident_bytes() as f64 / (1024.0 * 1024.0),
        gpu.vram.resident_pages()
    );

    // -------------------------------------------------------------------------
    // 2. Zero-Copy Slab + 6x16 AVX2+FMA Packed SGEMM (1024 x 1024 x 1024)
    // -------------------------------------------------------------------------
    let (m, k, n) = (1024usize, 1024usize, 1024usize);
    let a_host: Vec<f32> = (0..m * k).map(|i| ((i % 97) as f32) * 0.01 - 0.5).collect();
    let b_host: Vec<f32> = (0..k * n).map(|i| ((i % 89) as f32) * 0.01 - 0.4).collect();

    let buf_a = gpu.vram.alloc_f32_slab(m * k)?;
    let buf_b = gpu.vram.alloc_f32_slab(k * n)?;
    let buf_c = gpu.vram.alloc_f32_slab(m * n)?;
    gpu.vram.write_f32s(buf_a, &a_host)?;
    gpu.vram.write_f32s(buf_b, &b_host)?;

    let mut best_sgemm_dt = f64::INFINITY;
    for _ in 0..5 {
        let mut cmd = CommandBuffer::new();
        cmd.matmul_f32(buf_a, buf_b, buf_c, m, k, n);
        gpu.submit(cmd)?;
        best_sgemm_dt = best_sgemm_dt.min(gpu.stats().last_submit_duration.as_secs_f64());
    }
    let flops_gemm = 2.0 * (m as f64) * (k as f64) * (n as f64);
    let c_sample = gpu.vram.as_f32_slice(buf_c)?[0];
    let c_ref: f32 = (0..k).map(|p| a_host[p] * b_host[p * n]).sum();
    println!(
        "[SGEMM    ] {m}x{k}x{n} FP32 (6x16 packed zero-copy): best {:.2} GFLOPS ({:.2} ms) | c[0]={c_sample:.5} ref={c_ref:.5}",
        flops_gemm / best_sgemm_dt / 1e9,
        best_sgemm_dt * 1000.0
    );

    // -------------------------------------------------------------------------
    // 3. AVX2 INT8/Q8 Packed Dot-Product MatMul (512 x 512) — 4x VRAM savings
    // -------------------------------------------------------------------------
    let (qm, qk, qn) = (512usize, 512usize, 512usize);
    let qa_f32: Vec<f32> = (0..qm * qk).map(|i| ((i % 61) as f32) * 0.02 - 0.6).collect();
    let qb_f32: Vec<f32> = (0..qk * qn).map(|i| ((i % 53) as f32) * 0.02 - 0.5).collect();
    let (qa_i8, sa) = precision::quantize_i8(&qa_f32);
    let (qb_i8, sb) = precision::quantize_i8(&qb_f32);

    let buf_qa = gpu.vram.alloc_i8_slab(qm * qk)?;
    let buf_qb = gpu.vram.alloc_i8_slab(qk * qn)?;
    let buf_qc = gpu.vram.alloc_f32_slab(qm * qn)?;
    gpu.vram.write_i8s(buf_qa, &qa_i8)?;
    gpu.vram.write_i8s(buf_qb, &qb_i8)?;

    let mut best_q8_dt = f64::INFINITY;
    for _ in 0..5 {
        let mut cmd = CommandBuffer::new();
        cmd.matmul_q8(buf_qa, buf_qb, sa, sb, buf_qc, qm, qk, qn);
        gpu.submit(cmd)?;
        best_q8_dt = best_q8_dt.min(gpu.stats().last_submit_duration.as_secs_f64());
    }
    let q_gops = (2.0 * (qm as f64) * (qk as f64) * (qn as f64)) / best_q8_dt / 1e9;
    let fp32_bytes = (qm * qk + qk * qn) * 4;
    let q8_bytes = qm * qk + qk * qn;
    println!(
        "[MatMulQ8 ] {qm}x{qk}x{qn} INT8 (AVX2 dot4 zero-copy): best {:.2} GOPS ({:.2} ms) | weights: {:.2} MiB vs {:.2} MiB FP32 (4x smaller)",
        q_gops,
        best_q8_dt * 1000.0,
        q8_bytes as f64 / (1024.0 * 1024.0),
        fp32_bytes as f64 / (1024.0 * 1024.0)
    );

    // -------------------------------------------------------------------------
    // 3b. AVX2 Q4_0 4-bit Block MatMul (512 x 512) — 7.11x VRAM savings
    // -------------------------------------------------------------------------
    let w_q4 = precision::quantize_q4_0(&qb_f32);
    let mut c_q4 = vec![0.0f32; qm * qn];
    let mut best_q4_dt = f64::INFINITY;
    for _ in 0..3 {
        let t0 = std::time::Instant::now();
        vgpu::compute::matmul_q4_0(&qa_f32, &w_q4, &mut c_q4, qm, qk, qn, info.sm_count);
        best_q4_dt = best_q4_dt.min(t0.elapsed().as_secs_f64());
    }
    let q4_gops = (2.0 * (qm as f64) * (qk as f64) * (qn as f64)) / best_q4_dt / 1e9;
    let q4_weight_bytes = w_q4.len() * precision::Q4_0_BLOCK_BYTES;
    let fp32_weight_bytes = qk * qn * 4;
    println!(
        "[MatMulQ4 ] {qm}x{qk}x{qn} Q4_0 (AVX2 4-bit block): best {:.2} GOPS ({:.2} ms) | weights: {:.2} MiB vs {:.2} MiB FP32 ({:.2}x smaller)",
        q4_gops,
        best_q4_dt * 1000.0,
        q4_weight_bytes as f64 / (1024.0 * 1024.0),
        fp32_weight_bytes as f64 / (1024.0 * 1024.0),
        fp32_weight_bytes as f64 / q4_weight_bytes as f64
    );

    // -------------------------------------------------------------------------
    // 4. Hardware F16C Conversion & Streaming Vector FMA Bandwidth
    // -------------------------------------------------------------------------
    let bn = 4 * 1024 * 1024usize;
    let bytes_moved = (bn * 4 * 4) as f64;
    let f32_src = vec![1.25f32; bn];
    let mut f16_dst = vec![0u16; bn];
    let mut f32_back = vec![0.0f32; bn];
    let t_f16 = std::time::Instant::now();
    vgpu::compute::f32_to_f16_slice(&f32_src, &mut f16_dst);
    vgpu::compute::f16_to_f32_slice(&f16_dst, &mut f32_back);
    let f16_dt = t_f16.elapsed().as_secs_f64();
    let f16_gbps = ((bn * (4 + 2) * 2) as f64) / f16_dt / 1e9;
    println!(
        "[F16C     ] 4M floats f32->f16->f32 round-trip: {:.2} GB/s ({:.2} ms) | out[0]={:.2}",
        f16_gbps,
        f16_dt * 1000.0,
        f32_back[0]
    );

    let sa_buf = gpu.vram.alloc_f32_slab(bn)?;
    let sb_buf = gpu.vram.alloc_f32_slab(bn)?;
    let sc_buf = gpu.vram.alloc_f32_slab(bn)?;
    let so_buf = gpu.vram.alloc_f32_slab(bn)?;
    gpu.vram.as_f32_slice_mut(sa_buf)?.fill(1.5);
    gpu.vram.as_f32_slice_mut(sb_buf)?.fill(2.0);
    gpu.vram.as_f32_slice_mut(sc_buf)?.fill(0.5);
    gpu.vram.as_f32_slice_mut(so_buf)?.fill(0.0);

    let mut best_slab_dt = f64::INFINITY;
    for _ in 0..5 {
        let mut cmd = CommandBuffer::new();
        cmd.vec_fma(sa_buf, sb_buf, sc_buf, so_buf, bn);
        gpu.submit(cmd)?;
        best_slab_dt = best_slab_dt.min(gpu.stats().last_submit_duration.as_secs_f64());
    }
    let slab_gbps = bytes_moved / best_slab_dt / 1e9;
    println!(
        "[VecFMA   ] {}M floats (AVX2+FMA 4x unroll zero-copy): {:.2} GB/s ({:.2} ms)",
        bn / (1024 * 1024),
        slab_gbps,
        best_slab_dt * 1000.0
    );

    // 4b. Fused MatMul + Bias + GELU (512 x 512 x 512)
    let fn_dim = 512usize;
    let fa_host = vec![0.05f32; fn_dim * fn_dim];
    let fb_host = vec![0.04f32; fn_dim * fn_dim];
    let fbias_host = vec![0.1f32; fn_dim];
    let mut fc_host = vec![0.0f32; fn_dim * fn_dim];
    let mut best_fused_dt = f64::INFINITY;
    for _ in 0..3 {
        let t0 = std::time::Instant::now();
        vgpu::compute::matmul_bias_gelu(
            &fa_host,
            &fb_host,
            &fbias_host,
            &mut fc_host,
            fn_dim,
            fn_dim,
            fn_dim,
            info.sm_count,
        );
        best_fused_dt = best_fused_dt.min(t0.elapsed().as_secs_f64());
    }
    let fused_gflops =
        (2.0 * (fn_dim as f64).powi(3) + 9.0 * (fn_dim * fn_dim) as f64) / best_fused_dt / 1e9;
    println!(
        "[FusedGELU] {fn_dim}x{fn_dim}x{fn_dim} MatMul+Bias+GELU: best {:.2} GFLOPS ({:.2} ms)",
        fused_gflops,
        best_fused_dt * 1000.0
    );

    // 4c. Parallel Conv2D 3x3 (512 x 512)
    let (cw, ch) = (512usize, 512usize);
    let c_in: Vec<f32> = (0..cw * ch).map(|i| (i % 256) as f32 / 255.0).collect();
    let mut c_out = vec![0.0f32; cw * ch];
    let blur = [1.0 / 9.0; 9];
    let mut best_conv_dt = f64::INFINITY;
    for _ in 0..5 {
        let t0 = std::time::Instant::now();
        vgpu::compute::conv2d_3x3(&c_in, &mut c_out, cw, ch, &blur, info.sm_count);
        best_conv_dt = best_conv_dt.min(t0.elapsed().as_secs_f64());
    }
    println!(
        "[Conv2D3x3] {cw}x{ch} parallel 3x3 convolution: best {:.2} ms ({:.2} MPix/s)",
        best_conv_dt * 1000.0,
        (cw * ch) as f64 / best_conv_dt / 1e6
    );

    // 4d. AVX2+FMA Batch Cosine Similarity (1024 x 384 RAG vector search)
    let (rcount, rdim) = (1024usize, 384usize);
    let rquery: Vec<f32> = (0..rdim).map(|i| ((i % 31) as f32) * 0.03 - 0.4).collect();
    let rdb: Vec<f32> = (0..rcount * rdim)
        .map(|i| ((i % 43) as f32) * 0.02 - 0.4)
        .collect();
    let mut rscores = vec![0.0f32; rcount];
    let mut best_cos_dt = f64::INFINITY;
    for _ in 0..5 {
        let t0 = std::time::Instant::now();
        vgpu::compute::batch_cosine_similarity(
            &rquery,
            &rdb,
            &mut rscores,
            rcount,
            rdim,
            info.sm_count,
        );
        best_cos_dt = best_cos_dt.min(t0.elapsed().as_secs_f64());
    }
    println!(
        "[CosineSim] {rcount}x{rdim} RAG batch search (AVX2+FMA): best {:.2} ms ({:.2}M vecs/s)",
        best_cos_dt * 1000.0,
        rcount as f64 / best_cos_dt / 1e6
    );

    // -------------------------------------------------------------------------
    // 5. GQA Q8 vs Q4_0 Coding-Architecture Transformers (4x smaller KV-cache!)
    // -------------------------------------------------------------------------
    let llm_q8 = Q8Transformer::init_coder_mini(&mut gpu)?;
    let q8_out = llm_q8.generate(&mut gpu, "fn fib(n: u64) -> u64 {", 32, 0.0)?;
    println!(
        "[LLM Q8   ] {} ({} params, GQA 8/2, {:.2} MiB weights + {:.2} MiB KV): {:.1} tok/s ({:.2} ms)",
        llm_q8.name,
        llm_q8.cfg.approx_params(),
        q8_out.weight_vram_bytes as f64 / (1024.0 * 1024.0),
        q8_out.kv_cache_vram_bytes as f64 / (1024.0 * 1024.0),
        q8_out.tokens_per_sec,
        q8_out.latency_ms
    );

    let llm_q4 = Q8Transformer::init_coder_mini_q4(&mut gpu)?;
    let q4_out = llm_q4.generate(&mut gpu, "fn fib(n: u64) -> u64 {", 32, 0.0)?;
    println!(
        "[LLM Q4_0 ] {} ({} params, GQA 8/2, {:.2} MiB weights + {:.2} MiB KV): {:.1} tok/s ({:.2} ms)",
        llm_q4.name,
        llm_q4.cfg.approx_params(),
        q4_out.weight_vram_bytes as f64 / (1024.0 * 1024.0),
        q4_out.kv_cache_vram_bytes as f64 / (1024.0 * 1024.0),
        q4_out.tokens_per_sec,
        q4_out.latency_ms
    );

    // -------------------------------------------------------------------------
    // 5b. Qwen-Image-2.1 Causal-MMDiT + Flow-Matching Euler + 16x RGBA VAE
    // -------------------------------------------------------------------------
    let img_dit = vgpu::QwenImageDiT::init_mini(&mut gpu)?;
    let img_out = img_dit.generate(
        &mut gpu,
        &vgpu::ImageGenRequest {
            prompt: "neon cyberpunk glowing crystal orb, transparent background".to_string(),
            width: 256,
            height: 256,
            steps: 8,
            transparent: true,
            seed: 42,
        },
    )?;
    std::fs::write("qwen_dit_sample.png", &img_out.png_bytes)?;
    println!(
        "[ImageDiT ] {} ({} params, {}x{}, {} steps, KV reused {}x): {:.2} ms | {:.1} KiB RGBA PNG -> qwen_dit_sample.png",
        img_dit.name,
        img_dit.cfg.approx_params(),
        img_out.width,
        img_out.height,
        img_out.steps,
        img_out.kv_prefix_reused_steps,
        img_out.latency_ms,
        img_out.png_bytes.len() as f64 / 1024.0
    );

    // -------------------------------------------------------------------------
    // 6. SIMT Shader VM & 3D Graphics Sanity Check
    // -------------------------------------------------------------------------
    let (r_block, r_grid) = (256u32, 16u32);
    let r_total = (r_block * r_grid) as usize;
    let buf_in = gpu.vram.alloc_f32(r_total)?;
    let buf_partials = gpu.vram.alloc_f32(r_grid as usize)?;
    gpu.vram
        .write_f32s(buf_in, &(1..=r_total).map(|i| i as f32).collect::<Vec<_>>())?;
    let reduce_shader = gpu.register_shader(build_block_sum_shader());
    let mut cmd = CommandBuffer::new();
    cmd.dispatch(reduce_shader, vec![buf_in, buf_partials], r_grid, r_block, r_block as usize);
    gpu.submit(cmd)?;
    let gpu_sum: f32 = gpu.vram.read_f32s(buf_partials, r_grid as usize)?.iter().sum();
    let expected_sum: f32 = (r_total as f32) * (r_total as f32 + 1.0) * 0.5;
    println!(
        "[ShaderVM ] block_reduce_sum ({r_total} floats): gpu={gpu_sum} expected={expected_sum} ({:.2} ms)",
        gpu.stats().last_submit_duration.as_secs_f64() * 1000.0
    );

    let (width, height) = (512usize, 512usize);
    let target = gpu.create_render_target(width, height)?;
    let (verts, indices) = raster::unit_cube();
    let model = Mat4::rotate_y(0.62).mul(Mat4::rotate_x(0.45));
    let view = Mat4::look_at(
        Vec3::new(0.0, 0.4, 2.6),
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
    );
    let proj = Mat4::perspective(45.0f32.to_radians(), 1.0, 0.1, 100.0);
    let mut cmd = CommandBuffer::new();
    cmd.clear_color(target, [18, 22, 34, 255])
        .clear_depth(target, f32::INFINITY)
        .draw_indexed(
            verts,
            indices,
            proj.mul(view).mul(model),
            model,
            Vec3::new(0.4, 0.7, 0.9),
            target,
        );
    gpu.submit(cmd)?;
    let frame = gpu.vram.read_bytes(target.color, 0, width * height * 4)?;
    raster::write_ppm("cube.ppm", width, height, &frame)?;
    println!(
        "[Graphics ] 3D lit cube ({width}x{height}, zero-copy): saved cube.ppm ({:.2} ms)",
        gpu.stats().last_submit_duration.as_secs_f64() * 1000.0
    );

    for h in [
        buf_a, buf_b, buf_c, buf_qa, buf_qb, buf_qc, sa_buf, sb_buf, sc_buf, so_buf, buf_in,
        buf_partials,
    ] {
        gpu.vram.free(h)?;
    }

    let s = gpu.stats();
    println!("\n=== Telemetry ===");
    println!(
        "Commands: {} | Native ops: {} (zero-copy: {}) | Total FLOPs: {:.2} GFLOP | Shader instrs: {} | Pixels shaded: {}",
        s.commands_executed,
        s.native_ops,
        s.zero_copy_ops,
        s.total_flops as f64 / 1e9,
        s.shader_instructions,
        s.pixels_shaded
    );
    println!(
        "VRAM: {:.2} MiB virtual used / {} capacity | {:.2} MiB physical RAM resident ({} paged, {} slab) | peak: {:.2} MiB virt / {:.2} MiB phys | allocs/frees: {}/{} | frag: {:.2}%",
        gpu.vram.used_bytes() as f64 / (1024.0 * 1024.0),
        info.vram_profile,
        gpu.vram.resident_bytes() as f64 / (1024.0 * 1024.0),
        gpu.vram.resident_pages(),
        gpu.vram.slab_count(),
        gpu.vram.peak_used_bytes() as f64 / (1024.0 * 1024.0),
        gpu.vram.peak_resident_bytes() as f64 / (1024.0 * 1024.0),
        gpu.vram.total_allocs(),
        gpu.vram.total_frees(),
        gpu.vram.fragmentation_ratio() * 100.0
    );
    println!("\nRun HTTP AI service with: cargo run --release -- --serve --port 8080 --profile 8gb");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use vgpu::compute;

    #[test]
    fn sparse_4gb_and_8gb_vram_profiles() {
        let mut g4 = VirtualGpu::from_profile(VramProfile::Standard4GiB);
        assert_eq!(g4.vram.capacity(), 4usize * 1024 * 1024 * 1024);
        let h4 = g4.vram.alloc_f32(128 * 1024 * 1024).unwrap();
        assert_eq!(g4.vram.resident_bytes(), 0);
        g4.vram.write_f32s(h4, &[42.0, 99.0]).unwrap();
        assert_eq!(g4.vram.resident_pages(), 1);
        assert_eq!(g4.vram.read_f32s(h4, 2).unwrap(), vec![42.0, 99.0]);
        g4.vram.free(h4).unwrap();
        assert_eq!(g4.vram.resident_bytes(), 0);

        let mut g8 = VirtualGpu::from_profile(VramProfile::Power8GiB);
        assert_eq!(g8.vram.capacity(), 8usize * 1024 * 1024 * 1024);
        let h8 = g8.vram.alloc_f32(512 * 1024 * 1024).unwrap();
        assert_eq!(g8.vram.resident_bytes(), 0);
        g8.vram.free(h8).unwrap();
    }

    #[test]
    fn zero_copy_slab_alignment_and_ops() {
        let mut gpu = VirtualGpu::from_profile(VramProfile::Power8GiB);
        let n = 4096usize;
        let a = gpu.vram.alloc_f32_slab(n).unwrap();
        let b = gpu.vram.alloc_f32_slab(n).unwrap();
        let c = gpu.vram.alloc_f32_slab(n).unwrap();
        let o = gpu.vram.alloc_f32_slab(n).unwrap();

        assert_eq!(gpu.vram.as_f32_slice(a).unwrap().as_ptr() as usize % 64, 0);
        gpu.vram.as_f32_slice_mut(a).unwrap().fill(3.0);
        gpu.vram.as_f32_slice_mut(b).unwrap().fill(4.0);
        gpu.vram.as_f32_slice_mut(c).unwrap().fill(5.0);

        let mut cmd = CommandBuffer::new();
        cmd.vec_fma(a, b, c, o, n);
        gpu.submit(cmd).unwrap();

        assert_eq!(gpu.stats().zero_copy_ops, 1);
        assert!(gpu.vram.as_f32_slice(o).unwrap().iter().all(|&v| v == 17.0));
        for h in [a, b, c, o] {
            gpu.vram.free(h).unwrap();
        }
        assert_eq!(gpu.vram.slab_resident_bytes(), 0);
    }

    #[test]
    fn matmul_q8_avx2_exact_against_i32_reference() {
        let shapes = [(16, 64, 32), (37, 53, 29), (32, 128, 65), (9, 32, 7)];
        for (m, k, n) in shapes {
            let a: Vec<i8> = (0..m * k).map(|i| ((i as i32 * 37) % 255 - 127) as i8).collect();
            let b: Vec<i8> = (0..k * n).map(|i| ((i as i32 * 53) % 255 - 127) as i8).collect();
            let (sa, sb) = (0.015f32, 0.02f32);
            let mut c = vec![0.0f32; m * n];
            compute::matmul_q8(&a, &b, sa, sb, &mut c, m, k, n, 4);

            for i in 0..m {
                for j in 0..n {
                    let sum: i32 = (0..k)
                        .map(|p| (a[i * k + p] as i32) * (b[p * n + j] as i32))
                        .sum();
                    let expected = (sum as f32) * sa * sb;
                    assert!(
                        (c[i * n + j] - expected).abs() < 1e-4,
                        "shape ({m},{k},{n}) mismatch at ({i},{j}): {} vs {}",
                        c[i * n + j],
                        expected
                    );
                }
            }
        }
    }

    #[test]
    fn sgemm_packed_avx2_all_shapes_and_tails() {
        let shapes = [
            (48, 64, 64),
            (10, 32, 32),
            (37, 53, 29),
            (15, 19, 17),
            (290, 270, 275),
        ];
        for (m, k, n) in shapes {
            let a: Vec<f32> = (0..m * k).map(|i| ((i % 19) as f32) * 0.1 - 0.9).collect();
            let b: Vec<f32> = (0..k * n).map(|i| ((i % 17) as f32) * 0.1 - 0.8).collect();
            let mut c = vec![0.0f32; m * n];
            compute::matmul_f32(&a, &b, &mut c, m, k, n, 4);

            for i in (0..m).step_by(if m > 60 { 7 } else { 1 }) {
                for j in (0..n).step_by(if n > 60 { 7 } else { 1 }) {
                    let expected: f32 = (0..k).map(|p| a[i * k + p] * b[p * n + j]).sum();
                    assert!((c[i * n + j] - expected).abs() < 1e-3);
                }
            }
        }
    }

    #[test]
    fn q8_transformer_generates_on_vram_slabs() {
        let mut gpu = VirtualGpu::from_profile(VramProfile::Power8GiB);
        let llm = Q8Transformer::init_coder_mini(&mut gpu).unwrap();
        let out = llm.generate(&mut gpu, "fn main() {", 12, 0.0).unwrap();
        assert_eq!(out.completion_tokens, 12);
        assert!(out.flops_executed > 0);
        assert!(out.weight_vram_bytes > 0);
        assert!(out.kv_cache_vram_bytes > 0);
    }

    #[test]
    fn llm_primitives_rmsnorm_rope_swiglu() {
        let x = vec![1.0f32, 2.0, 3.0, 4.0];
        let w = vec![1.0f32; 4];
        let mut out = vec![0.0f32; 4];
        compute::rmsnorm(&x, &w, &mut out, 1e-5);
        let mean_sq: f32 = out.iter().map(|v| v * v).sum::<f32>() / 4.0;
        assert!((mean_sq - 1.0).abs() < 1e-4);

        let mut r = vec![1.0f32, 0.0, 0.0, 1.0];
        let norm_before: f32 = r.iter().map(|v| v * v).sum();
        compute::rope_inplace(&mut r, 7, 10_000.0);
        let norm_after: f32 = r.iter().map(|v| v * v).sum();
        assert!((norm_before - norm_after).abs() < 1e-5);

        let mut gate = vec![0.0f32, 1.0];
        let up = vec![2.0f32, 3.0];
        compute::silu_mul_inplace(&mut gate, &up);
        assert!(gate[0].abs() < 1e-6);
        assert!((gate[1] - 3.0 * (1.0 / (1.0 + (-1.0f32).exp()))).abs() < 1e-5);
    }

    #[test]
    fn rasterizer_works_on_slab_vram() {
        let mut gpu = VirtualGpu::from_profile(VramProfile::Standard4GiB);
        let target = gpu.create_render_target(128, 128).unwrap();
        let (verts, indices) = raster::unit_cube();
        let model = Mat4::rotate_y(0.5).mul(Mat4::rotate_x(0.4));
        let view = Mat4::look_at(
            Vec3::new(0.0, 0.3, 2.5),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        );
        let proj = Mat4::perspective(45.0f32.to_radians(), 1.0, 0.1, 100.0);
        let mut cmd = CommandBuffer::new();
        cmd.clear_color(target, [0, 0, 0, 255])
            .clear_depth(target, f32::INFINITY)
            .draw_indexed(
                verts,
                indices,
                proj.mul(view).mul(model),
                model,
                Vec3::new(0.5, 0.7, 0.8),
                target,
            );
        gpu.submit(cmd).unwrap();
        assert_eq!(gpu.stats().zero_copy_ops, 1);
        assert!(gpu.stats().pixels_shaded > 100);
    }

    #[test]
    fn ultra_16gb_profile_sparse() {
        let mut g16 = VirtualGpu::from_profile(VramProfile::Ultra16GiB);
        assert_eq!(g16.vram.capacity(), 16usize * 1024 * 1024 * 1024);
        let h = g16.vram.alloc_f32(1024 * 1024 * 1024).unwrap(); // 4 GiB virtual!
        assert_eq!(g16.vram.resident_bytes(), 0);
        g16.vram.free(h).unwrap();
    }

    #[test]
    fn q4_0_quantize_and_avx2_matmul() {
        let (m, k, n) = (5usize, 64usize, 17usize);
        let a: Vec<f32> = (0..m * k).map(|i| ((i % 23) as f32) * 0.05 - 0.5).collect();
        let w: Vec<f32> = (0..n * k).map(|i| ((i % 19) as f32) * 0.05 - 0.45).collect();
        let blocks = precision::quantize_q4_0(&w);
        assert_eq!(blocks.len(), n * (k / 32));

        // Raw byte round-trip
        let raw = precision::q4_0_blocks_to_bytes(&blocks);
        let back = precision::q4_0_bytes_to_blocks(&raw);
        let deq = precision::dequantize_q4_0(&back, w.len());
        assert_eq!(deq.len(), w.len());

        let mut c_avx = vec![0.0f32; m * n];
        compute::matmul_q4_0(&a, &blocks, &mut c_avx, m, k, n, 4);

        // Compare against float reference using dequantized Q4_0 weights
        for i in 0..m {
            for j in 0..n {
                let ref_val: f32 = (0..k).map(|p| a[i * k + p] * deq[j * k + p]).sum();
                assert!(
                    (c_avx[i * n + j] - ref_val).abs() < 0.25,
                    "q4_0 mismatch at ({i},{j}): {} vs {}",
                    c_avx[i * n + j],
                    ref_val
                );
            }
        }

        // Single-token matvec matches first row
        let mut mv = vec![0.0f32; n];
        compute::matvec_q4_0(&a[..k], &blocks, &mut mv, n, k, 4);
        for j in 0..n {
            assert!((mv[j] - c_avx[j]).abs() < 1e-4);
        }
    }

    #[test]
    fn gguf_v3_header_and_tensor_parser() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
        buf.extend_from_slice(&1u64.to_le_bytes()); // 1 metadata KV

        // Metadata: general.architecture = "qwen2"
        let key = b"general.architecture";
        buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
        buf.extend_from_slice(key);
        buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
        let val = b"qwen2";
        buf.extend_from_slice(&(val.len() as u64).to_le_bytes());
        buf.extend_from_slice(val);

        // Tensor: blk.0.attn_q.weight [64, 64] Q4_0 offset 0
        let tname = b"blk.0.attn_q.weight";
        buf.extend_from_slice(&(tname.len() as u64).to_le_bytes());
        buf.extend_from_slice(tname);
        buf.extend_from_slice(&2u32.to_le_bytes()); // 2 dims
        buf.extend_from_slice(&64u64.to_le_bytes());
        buf.extend_from_slice(&64u64.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes()); // Q4_0
        buf.extend_from_slice(&0u64.to_le_bytes()); // offset 0

        let gguf = vgpu::GgufFile::from_bytes(&buf).unwrap();
        assert_eq!(gguf.version, 3);
        assert_eq!(gguf.architecture(), Some("qwen2"));
        assert_eq!(gguf.tensors.len(), 1);
        assert_eq!(gguf.tensors[0].dtype, vgpu::GgmlType::Q4_0);
        assert_eq!(gguf.tensors[0].byte_size(), Some((64 * 64 / 32) * 18));
    }

    #[test]
    fn f16c_slice_roundtrip_and_gqa_q4_transformer() {
        let src: Vec<f32> = (0..37).map(|i| (i as f32 - 18.0) * 0.25).collect();
        let mut h = vec![0u16; src.len()];
        let mut dst = vec![0.0f32; src.len()];
        compute::f32_to_f16_slice(&src, &mut h);
        compute::f16_to_f32_slice(&h, &mut dst);
        for (a, b) in src.iter().zip(dst.iter()) {
            assert!((a - b).abs() < 0.01, "{a} vs {b}");
        }

        let mut gpu = VirtualGpu::from_profile(VramProfile::Ultra16GiB);
        let q8 = Q8Transformer::init_coder_mini(&mut gpu).unwrap();
        let q4 = Q8Transformer::init_coder_mini_q4(&mut gpu).unwrap();
        // GQA shrinks KV-cache 4x (1.00 MiB vs 4.00 MiB), and Q4_0 shrinks weights >1.7x vs Q8.
        assert_eq!(q8.kv_cache_vram_bytes(), 1024 * 1024);
        assert_eq!(q4.kv_cache_vram_bytes(), 1024 * 1024);
        assert!(q4.weight_vram_bytes() * 3 < q8.weight_vram_bytes() * 2);

        let out = q4.generate(&mut gpu, "fn add(a: i32, b: i32)", 10, 0.0).unwrap();
        assert_eq!(out.completion_tokens, 10);
        assert_eq!(out.format, vgpu::WeightFormat::Q4_0);
    }

    #[test]
    fn qwen_image_dit_rgba_png_and_kv_reuse() {
        let mut gpu = VirtualGpu::from_profile(VramProfile::Ultra16GiB);
        let dit = vgpu::QwenImageDiT::init_mini(&mut gpu).unwrap();
        let out = dit
            .generate(
                &mut gpu,
                &vgpu::ImageGenRequest {
                    prompt: "glowing crystal".to_string(),
                    width: 128,
                    height: 128,
                    steps: 8,
                    transparent: true,
                    seed: 7,
                },
            )
            .unwrap();
        assert_eq!(out.width, 128);
        assert_eq!(out.height, 128);
        assert_eq!(out.latent_w, 8);
        assert_eq!(out.latent_h, 8);
        assert_eq!(out.kv_prefix_reused_steps, 7);
        assert!(out.flops_executed > 0);
        assert!(out.png_bytes.starts_with(&[137, 80, 78, 71, 13, 10, 26, 10]));
        let b64 = vgpu::png::base64_encode(&out.png_bytes[..9]);
        assert_eq!(b64.len(), 12);
    }

    #[test]
    fn coder_plus_q4_and_gguf_k_quants() {
        assert_eq!(vgpu::GgmlType::from_u32(12), vgpu::GgmlType::Q4K);
        assert_eq!(vgpu::GgmlType::from_u32(14), vgpu::GgmlType::Q6K);
        assert_eq!(vgpu::GgmlType::Q4K.block_layout(), Some((256, 144)));
        assert_eq!(vgpu::GgmlType::Q6K.block_layout(), Some((256, 210)));

        let mut gpu = VirtualGpu::from_profile(VramProfile::Ultra16GiB);
        let plus = Q8Transformer::init_coder_plus_q4(&mut gpu).unwrap();
        assert_eq!(plus.cfg.n_layers, 6);
        assert_eq!(plus.cfg.n_heads, 12);
        assert_eq!(plus.cfg.n_kv_heads, 3);
        let out = plus.generate(&mut gpu, "fn main() {}", 4, 0.0).unwrap();
        assert_eq!(out.completion_tokens, 4);
    }

    #[test]
    fn v090_relu_dot_cosine_sim_and_fused_kernels() {
        // AVX2 ReLU
        let mut r: Vec<f32> = (-20..25).map(|x| x as f32 * 0.5).collect();
        compute::relu_inplace(&mut r, 2);
        for (i, &val) in r.iter().enumerate() {
            let orig = (i as i32 - 20) as f32 * 0.5;
            let expected = orig.max(0.0);
            assert!((val - expected).abs() < 1e-6);
        }

        // AVX2+FMA dot_f32 & cosine_similarity
        let a: Vec<f32> = (0..137).map(|i| (i % 13) as f32 * 0.1 - 0.5).collect();
        let b: Vec<f32> = (0..137).map(|i| (i % 17) as f32 * 0.1 - 0.7).collect();
        let d_fast = compute::dot_f32(&a, &b);
        let d_ref: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        assert!((d_fast - d_ref).abs() < 1e-4, "{d_fast} vs {d_ref}");
        assert!((compute::cosine_similarity(&a, &a) - 1.0).abs() < 1e-5);

        let mut db = Vec::with_capacity(a.len() * 3);
        db.extend_from_slice(&a);
        db.extend_from_slice(&a.iter().map(|x| -x).collect::<Vec<_>>());
        db.extend_from_slice(&b);
        let mut scores = vec![0.0f32; 3];
        compute::batch_cosine_similarity(&a, &db, &mut scores, 3, a.len(), 2);
        assert!((scores[0] - 1.0).abs() < 1e-5);
        assert!((scores[1] + 1.0).abs() < 1e-5);
        assert!((scores[2] - compute::cosine_similarity(&a, &b)).abs() < 1e-5);

        // Fused MatMul + Bias + GELU via CommandBuffer
        let (m, k, n) = (17usize, 33usize, 19usize);
        let ma: Vec<f32> = (0..m * k).map(|i| ((i % 11) as f32) * 0.05 - 0.25).collect();
        let mb: Vec<f32> = (0..k * n).map(|i| ((i % 7) as f32) * 0.05 - 0.15).collect();
        let bias: Vec<f32> = (0..n).map(|i| i as f32 * 0.02 - 0.1).collect();

        let mut gpu = VirtualGpu::from_profile(VramProfile::Standard4GiB);
        let ba = gpu.vram.alloc_f32_slab(m * k).unwrap();
        let bb = gpu.vram.alloc_f32_slab(k * n).unwrap();
        let bbias = gpu.vram.alloc_f32_slab(n).unwrap();
        let bc = gpu.vram.alloc_f32_slab(m * n).unwrap();
        gpu.vram.write_f32s(ba, &ma).unwrap();
        gpu.vram.write_f32s(bb, &mb).unwrap();
        gpu.vram.write_f32s(bbias, &bias).unwrap();
        let mut cmd = CommandBuffer::new();
        cmd.matmul_bias_gelu(ba, bb, bbias, bc, m, k, n);
        gpu.submit(cmd).unwrap();
        let fused = gpu.vram.read_f32s(bc, m * n).unwrap();

        let mut ref_c = vec![0.0f32; m * n];
        compute::matmul_f32(&ma, &mb, &mut ref_c, m, k, n, 2);
        for i in 0..m {
            for j in 0..n {
                ref_c[i * n + j] += bias[j];
            }
        }
        compute::gelu_inplace(&mut ref_c, 2);
        for i in 0..m * n {
            assert!(
                (fused[i] - ref_c[i]).abs() < 1e-4,
                "fused mismatch at {i}: {} vs {}",
                fused[i],
                ref_c[i]
            );
        }

        // Parallel Conv2D 3x3 identity kernel
        let (w, h) = (16usize, 12usize);
        let img: Vec<f32> = (0..w * h).map(|i| i as f32).collect();
        let mut out_img = vec![0.0f32; w * h];
        let identity = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        compute::conv2d_3x3(&img, &mut out_img, w, h, &identity, 2);
        assert_eq!(out_img, img);
    }

    #[test]
    fn vram_peak_and_fragmentation_telemetry() {
        let mut gpu = VirtualGpu::from_profile(VramProfile::Compact64MiB);
        let a = gpu.vram.alloc_f32_slab(1024 * 256).unwrap(); // 1 MiB
        let b = gpu.vram.alloc_f32_slab(1024 * 256).unwrap(); // 1 MiB
        let c = gpu.vram.alloc_f32_slab(1024 * 256).unwrap(); // 1 MiB
        assert_eq!(gpu.vram.total_allocs(), 3);
        assert_eq!(gpu.vram.total_frees(), 0);
        assert!(gpu.vram.peak_used_bytes() >= 3 * 1024 * 1024);
        assert!(gpu.vram.peak_resident_bytes() >= 3 * 1024 * 1024);

        // Free middle block to create fragmentation
        gpu.vram.free(b).unwrap();
        assert_eq!(gpu.vram.total_frees(), 1);
        assert!(gpu.vram.fragmentation_ratio() > 0.0);

        gpu.vram.free(a).unwrap();
        gpu.vram.free(c).unwrap();
        assert_eq!(gpu.vram.used_bytes(), 0);
        assert_eq!(gpu.vram.fragmentation_ratio(), 0.0);
        assert!(gpu.vram.peak_used_bytes() >= 3 * 1024 * 1024);
    }
}
