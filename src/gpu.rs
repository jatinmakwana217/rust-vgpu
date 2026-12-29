//! Virtual GPU device, command processor, and parallel workgroup / SIMD scheduler.

use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use crate::compute::{self, SimdCaps};
use crate::isa::{Binding, ShaderProgram, execute_workgroup};
use crate::memory::{BufferHandle, BufferKind, Vram, VramError, VramProfile};
use crate::raster::{self, Mat4, Vec3, Vertex};

/// Static properties of the virtual GPU device.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub name: String,
    pub vram_bytes: usize,
    pub vram_profile: String,
    pub sm_count: usize,
    pub warp_size: u32,
    pub max_threads_per_block: u32,
    pub simd: SimdCaps,
}

/// Cumulative runtime telemetry across submitted command buffers.
#[derive(Debug, Default, Clone)]
pub struct GpuStats {
    pub command_buffers_submitted: u64,
    pub commands_executed: u64,
    pub compute_dispatches: u64,
    pub native_ops: u64,
    pub zero_copy_ops: u64,
    pub total_flops: u64,
    pub workgroups_executed: u64,
    pub threads_executed: u64,
    pub shader_instructions: u64,
    pub draw_calls: u64,
    pub triangles_submitted: u64,
    pub triangles_drawn: u64,
    pub pixels_shaded: u64,
    pub last_submit_duration: Duration,
}

/// Handle to a compiled compute shader registered on the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShaderHandle(pub usize);

/// Render target descriptor referencing RGBA8 color and f32 depth buffers in VRAM.
#[derive(Debug, Clone, Copy)]
pub struct RenderTarget {
    pub color: BufferHandle,
    pub depth: BufferHandle,
    pub width: usize,
    pub height: usize,
}

/// Commands queued onto a `CommandBuffer` for execution by the virtual GPU.
pub enum Command {
    ClearColor {
        target: RenderTarget,
        color: [u8; 4],
    },
    ClearDepth {
        target: RenderTarget,
        depth: f32,
    },
    CopyBuffer {
        src: BufferHandle,
        dst: BufferHandle,
        len: usize,
    },
    /// Fast AVX2+FMA parallel vector FMA: `out = a * b + c`.
    VecFma {
        a: BufferHandle,
        b: BufferHandle,
        c: BufferHandle,
        out: BufferHandle,
        count: usize,
    },
    /// Fast AVX2+FMA tiled matrix multiply: `c (m×n) = a (m×k) * b (k×n)`.
    MatMulF32 {
        a: BufferHandle,
        b: BufferHandle,
        c: BufferHandle,
        m: usize,
        k: usize,
        n: usize,
    },
    /// Quantized INT8 matrix multiply: `c = (a_i8 * scale_a) * (b_i8 * scale_b)` (4× less VRAM).
    MatMulQ8 {
        a: BufferHandle,
        b: BufferHandle,
        scale_a: f32,
        scale_b: f32,
        c: BufferHandle,
        m: usize,
        k: usize,
        n: usize,
    },
    /// Fused FP32 matrix multiply + bias + GELU activation: `c = gelu(a * b + bias)`.
    MatMulBiasGelu {
        a: BufferHandle,
        b: BufferHandle,
        bias: BufferHandle,
        c: BufferHandle,
        m: usize,
        k: usize,
        n: usize,
    },
    Relu {
        buf: BufferHandle,
        count: usize,
    },
    Gelu {
        buf: BufferHandle,
        count: usize,
    },
    Softmax {
        buf: BufferHandle,
        rows: usize,
        cols: usize,
    },
    LayerNorm {
        buf: BufferHandle,
        rows: usize,
        cols: usize,
        eps: f32,
    },
    /// Programmable SIMT bytecode shader dispatch.
    DispatchCompute {
        shader: ShaderHandle,
        bindings: Vec<BufferHandle>,
        grid_x: u32,
        block_x: u32,
        shared_floats: usize,
    },
    /// Software 3D triangle rasterization pass.
    DrawIndexed {
        vertices: Vec<Vertex>,
        indices: Vec<u32>,
        mvp: Mat4,
        model: Mat4,
        light_dir: Vec3,
        target: RenderTarget,
    },
}

/// Recordable command queue mirroring modern GPU APIs (Vulkan / WebGPU / CUDA streams).
#[derive(Default)]
pub struct CommandBuffer {
    commands: Vec<Command>,
}

impl CommandBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear_color(&mut self, target: RenderTarget, color: [u8; 4]) -> &mut Self {
        self.commands.push(Command::ClearColor { target, color });
        self
    }

    pub fn clear_depth(&mut self, target: RenderTarget, depth: f32) -> &mut Self {
        self.commands.push(Command::ClearDepth { target, depth });
        self
    }

    pub fn copy_buffer(&mut self, src: BufferHandle, dst: BufferHandle, len: usize) -> &mut Self {
        self.commands.push(Command::CopyBuffer { src, dst, len });
        self
    }

    pub fn vec_fma(
        &mut self,
        a: BufferHandle,
        b: BufferHandle,
        c: BufferHandle,
        out: BufferHandle,
        count: usize,
    ) -> &mut Self {
        self.commands.push(Command::VecFma {
            a,
            b,
            c,
            out,
            count,
        });
        self
    }

    pub fn matmul_f32(
        &mut self,
        a: BufferHandle,
        b: BufferHandle,
        c: BufferHandle,
        m: usize,
        k: usize,
        n: usize,
    ) -> &mut Self {
        self.commands.push(Command::MatMulF32 { a, b, c, m, k, n });
        self
    }

    #[allow(clippy::too_many_arguments)]
    pub fn matmul_q8(
        &mut self,
        a: BufferHandle,
        b: BufferHandle,
        scale_a: f32,
        scale_b: f32,
        c: BufferHandle,
        m: usize,
        k: usize,
        n: usize,
    ) -> &mut Self {
        self.commands.push(Command::MatMulQ8 {
            a,
            b,
            scale_a,
            scale_b,
            c,
            m,
            k,
            n,
        });
        self
    }

    #[allow(clippy::too_many_arguments)]
    pub fn matmul_bias_gelu(
        &mut self,
        a: BufferHandle,
        b: BufferHandle,
        bias: BufferHandle,
        c: BufferHandle,
        m: usize,
        k: usize,
        n: usize,
    ) -> &mut Self {
        self.commands.push(Command::MatMulBiasGelu {
            a,
            b,
            bias,
            c,
            m,
            k,
            n,
        });
        self
    }

    pub fn relu(&mut self, buf: BufferHandle, count: usize) -> &mut Self {
        self.commands.push(Command::Relu { buf, count });
        self
    }

    pub fn gelu(&mut self, buf: BufferHandle, count: usize) -> &mut Self {
        self.commands.push(Command::Gelu { buf, count });
        self
    }

    pub fn softmax(&mut self, buf: BufferHandle, rows: usize, cols: usize) -> &mut Self {
        self.commands.push(Command::Softmax { buf, rows, cols });
        self
    }

    pub fn layernorm(
        &mut self,
        buf: BufferHandle,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> &mut Self {
        self.commands.push(Command::LayerNorm {
            buf,
            rows,
            cols,
            eps,
        });
        self
    }

    pub fn dispatch(
        &mut self,
        shader: ShaderHandle,
        bindings: Vec<BufferHandle>,
        grid_x: u32,
        block_x: u32,
        shared_floats: usize,
    ) -> &mut Self {
        self.commands.push(Command::DispatchCompute {
            shader,
            bindings,
            grid_x,
            block_x,
            shared_floats,
        });
        self
    }

    pub fn draw_indexed(
        &mut self,
        vertices: Vec<Vertex>,
        indices: Vec<u32>,
        mvp: Mat4,
        model: Mat4,
        light_dir: Vec3,
        target: RenderTarget,
    ) -> &mut Self {
        self.commands.push(Command::DrawIndexed {
            vertices,
            indices,
            mvp,
            model,
            light_dir,
            target,
        });
        self
    }

    pub fn len(&self) -> usize {
        self.commands.len()
    }

    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }
}

/// Software/virtual GPU combining sparse 4 GiB / 8 GiB VRAM, AVX2+FMA compute kernels,
/// a programmable SIMT bytecode VM, and a 3D software rasterizer.
pub struct VirtualGpu {
    info: DeviceInfo,
    pub vram: Vram,
    shaders: Vec<ShaderProgram>,
    stats: GpuStats,
}

impl VirtualGpu {
    /// Creates a new virtual GPU from a VRAM preset (`Standard4GiB`, `Power8GiB`, etc.).
    pub fn from_profile(profile: VramProfile) -> Self {
        let sm_count = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        Self::with_profile_and_sms(profile, sm_count)
    }

    /// Creates a new virtual GPU with a custom virtual VRAM size in bytes.
    pub fn new(vram_bytes: usize) -> Self {
        Self::from_profile(VramProfile::Custom(vram_bytes))
    }

    pub fn with_profile_and_sms(profile: VramProfile, sm_count: usize) -> Self {
        let sm_count = sm_count.max(1);
        let simd = SimdCaps::detect();
        let vram_bytes = profile.bytes();
        let vram_profile = profile.label();
        Self {
            info: DeviceInfo {
                name: format!(
                    "RustVGPU-9 ({vram_profile} Sparse+Slab, {})",
                    simd.summary()
                ),
                vram_bytes,
                vram_profile,
                sm_count,
                warp_size: 32,
                max_threads_per_block: 1024,
                simd,
            },
            vram: Vram::from_profile(profile),
            shaders: Vec::new(),
            stats: GpuStats::default(),
        }
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    pub fn stats(&self) -> &GpuStats {
        &self.stats
    }

    pub fn register_shader(&mut self, program: ShaderProgram) -> ShaderHandle {
        let id = self.shaders.len();
        self.shaders.push(program);
        ShaderHandle(id)
    }

    /// Allocates a paired slab-backed RGBA8 color buffer and f32 depth buffer inside virtual VRAM
    /// for zero-copy software rasterization.
    pub fn create_render_target(
        &mut self,
        width: usize,
        height: usize,
    ) -> Result<RenderTarget, VramError> {
        let byte_size = width * height * 4;
        let color = self.vram.alloc_slab(byte_size)?;
        let depth = self.vram.alloc_slab(byte_size)?;
        Ok(RenderTarget {
            color,
            depth,
            width,
            height,
        })
    }

    /// Submits and synchronously executes a recorded command buffer on the virtual GPU.
    pub fn submit(&mut self, cmd_buf: CommandBuffer) -> Result<(), String> {
        let start = Instant::now();
        self.stats.command_buffers_submitted += 1;
        let sms = self.info.sm_count;

        for cmd in cmd_buf.commands {
            self.stats.commands_executed += 1;
            match cmd {
                Command::ClearColor { target, color } => {
                    self.vram
                        .fill_bytes(target.color, &color)
                        .map_err(|e| e.to_string())?;
                }
                Command::ClearDepth { target, depth } => {
                    self.vram
                        .fill_bytes(target.depth, &depth.to_le_bytes())
                        .map_err(|e| e.to_string())?;
                }
                Command::CopyBuffer { src, dst, len } => {
                    self.vram
                        .copy_buffer(src, dst, len)
                        .map_err(|e| e.to_string())?;
                }
                Command::VecFma { a, b, c, out, count } => {
                    if a.kind == BufferKind::Slab
                        && b.kind == BufferKind::Slab
                        && c.kind == BufferKind::Slab
                        && out.kind == BufferKind::Slab
                        && out.id != a.id
                        && out.id != b.id
                        && out.id != c.id
                    {
                        let (av, bv, cv, ov) = self
                            .vram
                            .vec_fma_slabs_mut(a, b, c, out)
                            .map_err(|e| e.to_string())?;
                        compute::vec_fma(&av[..count], &bv[..count], &cv[..count], &mut ov[..count], sms);
                        self.stats.zero_copy_ops += 1;
                    } else {
                        let av = self.vram.read_f32s(a, count).map_err(|e| e.to_string())?;
                        let bv = self.vram.read_f32s(b, count).map_err(|e| e.to_string())?;
                        let cv = self.vram.read_f32s(c, count).map_err(|e| e.to_string())?;
                        let mut ov = vec![0.0f32; count];
                        compute::vec_fma(&av, &bv, &cv, &mut ov, sms);
                        self.vram
                            .write_f32s(out, &ov)
                            .map_err(|e| e.to_string())?;
                    }
                    self.stats.native_ops += 1;
                    self.stats.total_flops += (count as u64) * 2;
                }
                Command::MatMulF32 { a, b, c, m, k, n } => {
                    if a.kind == BufferKind::Slab
                        && b.kind == BufferKind::Slab
                        && c.kind == BufferKind::Slab
                        && c.id != a.id
                        && c.id != b.id
                    {
                        let (av, bv, cv) = self
                            .vram
                            .matmul_f32_slabs_mut(a, b, c)
                            .map_err(|e| e.to_string())?;
                        compute::matmul_f32(
                            &av[..m * k],
                            &bv[..k * n],
                            &mut cv[..m * n],
                            m,
                            k,
                            n,
                            sms,
                        );
                        self.stats.zero_copy_ops += 1;
                    } else {
                        let av = self.vram.read_f32s(a, m * k).map_err(|e| e.to_string())?;
                        let bv = self.vram.read_f32s(b, k * n).map_err(|e| e.to_string())?;
                        let mut cv = vec![0.0f32; m * n];
                        compute::matmul_f32(&av, &bv, &mut cv, m, k, n, sms);
                        self.vram.write_f32s(c, &cv).map_err(|e| e.to_string())?;
                    }
                    self.stats.native_ops += 1;
                    self.stats.total_flops += (m as u64) * (n as u64) * (k as u64) * 2;
                }
                Command::MatMulQ8 {
                    a,
                    b,
                    scale_a,
                    scale_b,
                    c,
                    m,
                    k,
                    n,
                } => {
                    if a.kind == BufferKind::Slab
                        && b.kind == BufferKind::Slab
                        && c.kind == BufferKind::Slab
                        && c.id != a.id
                        && c.id != b.id
                    {
                        let (av, bv, cv) = self
                            .vram
                            .matmul_q8_slabs_mut(a, b, c)
                            .map_err(|e| e.to_string())?;
                        compute::matmul_q8(
                            &av[..m * k],
                            &bv[..k * n],
                            scale_a,
                            scale_b,
                            &mut cv[..m * n],
                            m,
                            k,
                            n,
                            sms,
                        );
                        self.stats.zero_copy_ops += 1;
                    } else {
                        let av = self.vram.read_i8s(a, m * k).map_err(|e| e.to_string())?;
                        let bv = self.vram.read_i8s(b, k * n).map_err(|e| e.to_string())?;
                        let mut cv = vec![0.0f32; m * n];
                        compute::matmul_q8(&av, &bv, scale_a, scale_b, &mut cv, m, k, n, sms);
                        self.vram.write_f32s(c, &cv).map_err(|e| e.to_string())?;
                    }
                    self.stats.native_ops += 1;
                    self.stats.total_flops += (m as u64) * (n as u64) * (k as u64) * 2;
                }
                Command::MatMulBiasGelu {
                    a,
                    b,
                    bias,
                    c,
                    m,
                    k,
                    n,
                } => {
                    let bias_v = self.vram.read_f32s(bias, n).map_err(|e| e.to_string())?;
                    if a.kind == BufferKind::Slab
                        && b.kind == BufferKind::Slab
                        && c.kind == BufferKind::Slab
                        && c.id != a.id
                        && c.id != b.id
                    {
                        let (av, bv, cv) = self
                            .vram
                            .matmul_f32_slabs_mut(a, b, c)
                            .map_err(|e| e.to_string())?;
                        compute::matmul_bias_gelu(
                            &av[..m * k],
                            &bv[..k * n],
                            &bias_v,
                            &mut cv[..m * n],
                            m,
                            k,
                            n,
                            sms,
                        );
                        self.stats.zero_copy_ops += 1;
                    } else {
                        let av = self.vram.read_f32s(a, m * k).map_err(|e| e.to_string())?;
                        let bv = self.vram.read_f32s(b, k * n).map_err(|e| e.to_string())?;
                        let mut cv = vec![0.0f32; m * n];
                        compute::matmul_bias_gelu(&av, &bv, &bias_v, &mut cv, m, k, n, sms);
                        self.vram.write_f32s(c, &cv).map_err(|e| e.to_string())?;
                    }
                    self.stats.native_ops += 1;
                    self.stats.total_flops +=
                        (m as u64) * (n as u64) * (k as u64) * 2 + (m as u64) * (n as u64) * 9;
                }
                Command::Relu { buf, count } => {
                    if buf.kind == BufferKind::Slab {
                        let data = self
                            .vram
                            .as_f32_slice_mut(buf)
                            .map_err(|e| e.to_string())?;
                        compute::relu_inplace(&mut data[..count], sms);
                        self.stats.zero_copy_ops += 1;
                    } else {
                        let mut data =
                            self.vram.read_f32s(buf, count).map_err(|e| e.to_string())?;
                        compute::relu_inplace(&mut data, sms);
                        self.vram
                            .write_f32s(buf, &data)
                            .map_err(|e| e.to_string())?;
                    }
                    self.stats.native_ops += 1;
                    self.stats.total_flops += count as u64;
                }
                Command::Gelu { buf, count } => {
                    if buf.kind == BufferKind::Slab {
                        let data = self
                            .vram
                            .as_f32_slice_mut(buf)
                            .map_err(|e| e.to_string())?;
                        compute::gelu_inplace(&mut data[..count], sms);
                        self.stats.zero_copy_ops += 1;
                    } else {
                        let mut data =
                            self.vram.read_f32s(buf, count).map_err(|e| e.to_string())?;
                        compute::gelu_inplace(&mut data, sms);
                        self.vram
                            .write_f32s(buf, &data)
                            .map_err(|e| e.to_string())?;
                    }
                    self.stats.native_ops += 1;
                    self.stats.total_flops += (count as u64) * 8;
                }
                Command::Softmax { buf, rows, cols } => {
                    if buf.kind == BufferKind::Slab {
                        let data = self
                            .vram
                            .as_f32_slice_mut(buf)
                            .map_err(|e| e.to_string())?;
                        compute::softmax_rows(&mut data[..rows * cols], rows, cols, sms);
                        self.stats.zero_copy_ops += 1;
                    } else {
                        let mut data = self
                            .vram
                            .read_f32s(buf, rows * cols)
                            .map_err(|e| e.to_string())?;
                        compute::softmax_rows(&mut data, rows, cols, sms);
                        self.vram
                            .write_f32s(buf, &data)
                            .map_err(|e| e.to_string())?;
                    }
                    self.stats.native_ops += 1;
                    self.stats.total_flops += (rows * cols) as u64 * 4;
                }
                Command::LayerNorm {
                    buf,
                    rows,
                    cols,
                    eps,
                } => {
                    if buf.kind == BufferKind::Slab {
                        let data = self
                            .vram
                            .as_f32_slice_mut(buf)
                            .map_err(|e| e.to_string())?;
                        compute::layernorm_rows(&mut data[..rows * cols], rows, cols, eps, sms);
                        self.stats.zero_copy_ops += 1;
                    } else {
                        let mut data = self
                            .vram
                            .read_f32s(buf, rows * cols)
                            .map_err(|e| e.to_string())?;
                        compute::layernorm_rows(&mut data, rows, cols, eps, sms);
                        self.vram
                            .write_f32s(buf, &data)
                            .map_err(|e| e.to_string())?;
                    }
                    self.stats.native_ops += 1;
                    self.stats.total_flops += (rows * cols) as u64 * 5;
                }
                Command::DispatchCompute {
                    shader,
                    bindings,
                    grid_x,
                    block_x,
                    shared_floats,
                } => {
                    self.exec_compute(shader, &bindings, grid_x, block_x, shared_floats)?;
                }
                Command::DrawIndexed {
                    vertices,
                    indices,
                    mvp,
                    model,
                    light_dir,
                    target,
                } => {
                    let rs = if target.color.kind == BufferKind::Slab
                        && target.depth.kind == BufferKind::Slab
                    {
                        let (color_bytes, depth_bytes) = self
                            .vram
                            .disjoint_slab_bytes_mut(target.color, target.depth)
                            .map_err(|e| e.to_string())?;
                        self.stats.zero_copy_ops += 1;
                        raster::draw_indexed(
                            &vertices,
                            &indices,
                            mvp,
                            model,
                            light_dir,
                            target.width,
                            target.height,
                            color_bytes,
                            depth_bytes,
                        )
                    } else {
                        let byte_size = target.width * target.height * 4;
                        let mut color_bytes = self
                            .vram
                            .read_bytes(target.color, 0, byte_size)
                            .map_err(|e| e.to_string())?;
                        let mut depth_bytes = self
                            .vram
                            .read_bytes(target.depth, 0, byte_size)
                            .map_err(|e| e.to_string())?;
                        let rs = raster::draw_indexed(
                            &vertices,
                            &indices,
                            mvp,
                            model,
                            light_dir,
                            target.width,
                            target.height,
                            &mut color_bytes,
                            &mut depth_bytes,
                        );
                        self.vram
                            .write_bytes(target.color, 0, &color_bytes)
                            .map_err(|e| e.to_string())?;
                        self.vram
                            .write_bytes(target.depth, 0, &depth_bytes)
                            .map_err(|e| e.to_string())?;
                        rs
                    };
                    self.stats.draw_calls += 1;
                    self.stats.triangles_submitted += rs.triangles_submitted;
                    self.stats.triangles_drawn += rs.triangles_drawn;
                    self.stats.pixels_shaded += rs.pixels_shaded;
                }
            }
        }

        self.stats.last_submit_duration = start.elapsed();
        Ok(())
    }

    fn exec_compute(
        &mut self,
        shader: ShaderHandle,
        binding_handles: &[BufferHandle],
        grid_x: u32,
        block_x: u32,
        shared_floats: usize,
    ) -> Result<(), String> {
        let program = self
            .shaders
            .get(shader.0)
            .ok_or_else(|| format!("invalid shader handle {}", shader.0))?;
        if block_x == 0 || block_x > self.info.max_threads_per_block {
            return Err(format!(
                "block_x {block_x} must be in 1..={}",
                self.info.max_threads_per_block
            ));
        }

        // Pack only the actually-bound buffers into a compact lock-free AtomicU32 mirror.
        // This guarantees sparse 4 GiB / 8 GiB VRAM buffers separated by gigabytes never
        // allocate huge gap memory.
        let mut bindings = Vec::with_capacity(binding_handles.len());
        let mut atomic_vram: Vec<AtomicU32> = Vec::new();
        for &h in binding_handles {
            let word_len = h.size / 4;
            let word_base = atomic_vram.len();
            let words = self
                .vram
                .read_u32s(h, word_len)
                .map_err(|e| e.to_string())?;
            atomic_vram.extend(words.into_iter().map(AtomicU32::new));
            bindings.push(Binding {
                word_base,
                word_len,
            });
        }

        let worker_count = self.info.sm_count.min(grid_x as usize).max(1);
        let next_block = AtomicU32::new(0);
        let mut results = Vec::with_capacity(worker_count);

        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..worker_count)
                .map(|_| {
                    let next_block = &next_block;
                    let atomic_vram = &atomic_vram;
                    let bindings = &bindings;
                    scope.spawn(move || -> Result<u64, String> {
                        let mut instrs = 0u64;
                        loop {
                            let bid = next_block.fetch_add(1, Ordering::Relaxed);
                            if bid >= grid_x {
                                break;
                            }
                            instrs += execute_workgroup(
                                program,
                                atomic_vram,
                                bindings,
                                bid,
                                block_x,
                                grid_x,
                                shared_floats,
                            )?;
                        }
                        Ok(instrs)
                    })
                })
                .collect();

            for h in handles {
                results.push(
                    h.join()
                        .map_err(|_| "SM worker thread panicked".to_string())?,
                );
            }
            Ok::<(), String>(())
        })?;

        let mut total_instrs = 0u64;
        for r in results {
            total_instrs += r?;
        }

        // Write updated bound buffer words back into paged VRAM.
        for (&h, b) in binding_handles.iter().zip(bindings.iter()) {
            let words: Vec<u32> = atomic_vram[b.word_base..b.word_base + b.word_len]
                .iter()
                .map(|w| w.load(Ordering::Relaxed))
                .collect();
            self.vram
                .write_u32s(h, &words)
                .map_err(|e| e.to_string())?;
        }

        self.stats.compute_dispatches += 1;
        self.stats.workgroups_executed += grid_x as u64;
        self.stats.threads_executed += (grid_x as u64) * (block_x as u64);
        self.stats.shader_instructions += total_instrs;
        Ok(())
    }
}
