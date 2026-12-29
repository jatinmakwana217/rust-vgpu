//! High-performance parallel compute kernels with runtime AVX2+FMA SIMD dispatch.
//!
//! Features:
//! - `6×16` and `4×16` register-blocked GotoBLAS-style **SGEMM (`matmul_f32`)** with
//!   contiguous L1/L2 panel packing (`KC=256, NC=256`) and 4-way k-loop unrolling.
//! - AVX2 **`Q4_0` (4-bit block)** and **`Q8` (8-bit)** dot-product kernels.
//! - 4-way unrolled AVX2+FMA **`vec_fma`** (`32` floats per iteration).
//! - Parallel multi-SM execution across disjoint output slices via `std::thread::scope`.
//! - Safe portable scalar fallbacks when AVX2+FMA is unavailable or for tail elements.

use crate::precision::{BlockQ4_0, QK4_0};

/// Detected SIMD capabilities of the host CPU backing this virtual GPU.
#[derive(Debug, Clone, Copy)]
pub struct SimdCaps {
    pub sse4_2: bool,
    pub avx2: bool,
    pub fma: bool,
    pub f16c: bool,
}

impl SimdCaps {
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                sse4_2: std::arch::is_x86_feature_detected!("sse4.2"),
                avx2: std::arch::is_x86_feature_detected!("avx2"),
                fma: std::arch::is_x86_feature_detected!("fma"),
                f16c: std::arch::is_x86_feature_detected!("f16c"),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self {
                sse4_2: false,
                avx2: false,
                fma: false,
                f16c: false,
            }
        }
    }

    pub fn summary(self) -> String {
        let mut list = Vec::new();
        if self.sse4_2 {
            list.push("SSE4.2");
        }
        if self.avx2 {
            list.push("AVX2");
        }
        if self.fma {
            list.push("FMA");
        }
        if self.f16c {
            list.push("F16C");
        }
        if list.is_empty() {
            "Scalar".to_string()
        } else {
            list.join(" + ")
        }
    }

    pub fn has_avx2_fma(self) -> bool {
        self.avx2 && self.fma
    }
}

/// Parallel vectorized FMA: `out[i] = a[i] * b[i] + c[i]`.
pub fn vec_fma(a: &[f32], b: &[f32], c: &[f32], out: &mut [f32], sm_count: usize) {
    let n = out.len().min(a.len()).min(b.len()).min(c.len());
    if n == 0 {
        return;
    }
    let caps = SimdCaps::detect();
    let workers = sm_count.max(1).min(n.div_ceil(4096));
    let chunk = n.div_ceil(workers);

    if workers == 1 {
        #[cfg(target_arch = "x86_64")]
        if caps.has_avx2_fma() {
            // SAFETY: runtime check confirmed AVX2 + FMA support.
            unsafe { vec_fma_avx2(&a[..n], &b[..n], &c[..n], &mut out[..n]) };
            return;
        }
        for i in 0..n {
            out[i] = a[i].mul_add(b[i], c[i]);
        }
        return;
    }

    std::thread::scope(|scope| {
        for (ti, out_chunk) in out[..n].chunks_mut(chunk).enumerate() {
            let start = ti * chunk;
            let end = start + out_chunk.len();
            let (ac, bc, cc) = (&a[start..end], &b[start..end], &c[start..end]);
            scope.spawn(move || {
                #[cfg(target_arch = "x86_64")]
                if caps.has_avx2_fma() {
                    // SAFETY: runtime check confirmed AVX2 + FMA support.
                    unsafe { vec_fma_avx2(ac, bc, cc, out_chunk) };
                    return;
                }
                let _ = caps;
                for i in 0..out_chunk.len() {
                    out_chunk[i] = ac[i].mul_add(bc[i], cc[i]);
                }
            });
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_fma_avx2(a: &[f32], b: &[f32], c: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = out.len();
    let mut i = 0usize;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let cp = c.as_ptr();
    let op = out.as_mut_ptr();

    // 4-way unrolled: 32 floats per iteration
    while i + 32 <= n {
        // SAFETY: bounds verified by `i + 32 <= n`.
        unsafe {
            let r0 = _mm256_fmadd_ps(
                _mm256_loadu_ps(ap.add(i)),
                _mm256_loadu_ps(bp.add(i)),
                _mm256_loadu_ps(cp.add(i)),
            );
            let r1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(ap.add(i + 8)),
                _mm256_loadu_ps(bp.add(i + 8)),
                _mm256_loadu_ps(cp.add(i + 8)),
            );
            let r2 = _mm256_fmadd_ps(
                _mm256_loadu_ps(ap.add(i + 16)),
                _mm256_loadu_ps(bp.add(i + 16)),
                _mm256_loadu_ps(cp.add(i + 16)),
            );
            let r3 = _mm256_fmadd_ps(
                _mm256_loadu_ps(ap.add(i + 24)),
                _mm256_loadu_ps(bp.add(i + 24)),
                _mm256_loadu_ps(cp.add(i + 24)),
            );
            _mm256_storeu_ps(op.add(i), r0);
            _mm256_storeu_ps(op.add(i + 8), r1);
            _mm256_storeu_ps(op.add(i + 16), r2);
            _mm256_storeu_ps(op.add(i + 24), r3);
        }
        i += 32;
    }
    while i + 8 <= n {
        // SAFETY: bounds verified by `i + 8 <= n`.
        unsafe {
            let r = _mm256_fmadd_ps(
                _mm256_loadu_ps(ap.add(i)),
                _mm256_loadu_ps(bp.add(i)),
                _mm256_loadu_ps(cp.add(i)),
            );
            _mm256_storeu_ps(op.add(i), r);
        }
        i += 8;
    }
    while i < n {
        out[i] = a[i].mul_add(b[i], c[i]);
        i += 1;
    }
}

/// Cache-blocking parameters tuned for 6×16 AVX2+FMA register-blocked SGEMM.
const KC: usize = 256;
const NC: usize = 256; // must be multiple of 16
const NR: usize = 16;

/// Parallel register-blocked SGEMM: `C (m×n) = A (m×k) * B (k×n)` (row-major).
///
/// Uses a `6×16` AVX2+FMA micro-kernel (12 `ymm` accumulator registers, 15/16 total) with
/// `4×16` fallback for 4-row tails, GotoBLAS-style contiguous panel packing for `A` and `B`,
/// and 4-way `k`-loop unrolling.
pub fn matmul_f32(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    sm_count: usize,
) {
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), k * n);
    assert_eq!(c.len(), m * n);
    if m == 0 || k == 0 || n == 0 {
        return;
    }

    let caps = SimdCaps::detect();
    #[cfg(target_arch = "x86_64")]
    if caps.has_avx2_fma() && n >= 16 && k >= 4 {
        matmul_f32_packed_avx2(a, b, c, m, k, n, sm_count);
        return;
    }
    let _ = caps;
    matmul_f32_scalar(a, b, c, m, k, n, sm_count);
}

#[cfg(target_arch = "x86_64")]
fn matmul_f32_packed_avx2(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    sm_count: usize,
) {
    let workers = sm_count.max(1).min(m.div_ceil(6));
    let mut packed_b = vec![0.0f32; KC * NC];

    for pc in (0..k).step_by(KC) {
        let kc = (k - pc).min(KC);
        let accumulate = pc > 0;

        for jc in (0..n).step_by(NC) {
            let nc = (n - jc).min(NC);
            let full_panels = nc / NR;
            let tail_cols = nc % NR;

            // Pack contiguous B micro-panels (each `kc × 16`) once in L2/L3 cache for all SMs.
            if full_panels > 0 {
                pack_b_panels(b, n, pc, kc, jc, full_panels, &mut packed_b);
            }

            if workers == 1 {
                let mut packed_a = vec![0.0f32; 6 * KC];
                compute_rows_avx2(
                    a,
                    b,
                    &packed_b,
                    &mut packed_a,
                    c,
                    0,
                    m,
                    k,
                    n,
                    pc,
                    kc,
                    jc,
                    nc,
                    full_panels,
                    tail_cols,
                    accumulate,
                );
            } else {
                // Split M rows in multiples of 6 so every SM hits full 6×16 micro-kernels.
                let total_6_blocks = m.div_ceil(6);
                let blocks_per_worker = total_6_blocks.div_ceil(workers);
                let rows_per_worker = blocks_per_worker * 6;
                let packed_b_ref = &packed_b[..full_panels * kc * NR];

                std::thread::scope(|scope| {
                    for (wi, c_chunk) in c.chunks_mut(rows_per_worker * n).enumerate() {
                        let i_start = wi * rows_per_worker;
                        let i_count = c_chunk.len() / n;
                        scope.spawn(move || {
                            let mut packed_a = vec![0.0f32; 6 * KC];
                            compute_rows_avx2(
                                a,
                                b,
                                packed_b_ref,
                                &mut packed_a,
                                c_chunk,
                                i_start,
                                i_count,
                                k,
                                n,
                                pc,
                                kc,
                                jc,
                                nc,
                                full_panels,
                                tail_cols,
                                accumulate,
                            );
                        });
                    }
                });
            }
        }
    }
}

/// Packs `full_panels` contiguous `kc × 16` slices of `B` sequentially into `packed_b`.
fn pack_b_panels(
    b: &[f32],
    n: usize,
    pc: usize,
    kc: usize,
    jc: usize,
    full_panels: usize,
    packed_b: &mut [f32],
) {
    let mut dst_off = 0usize;
    for jp in 0..full_panels {
        let col = jc + jp * NR;
        for p in 0..kc {
            let src_off = (pc + p) * n + col;
            packed_b[dst_off..dst_off + NR].copy_from_slice(&b[src_off..src_off + NR]);
            dst_off += NR;
        }
    }
}

/// Packs `mr` rows × `kc` cols of `A` into `packed_a[p * mr + r]` for stride-free broadcasts.
#[inline]
fn pack_a_micro(a: &[f32], k: usize, i_abs: usize, mr: usize, pc: usize, kc: usize, dst: &mut [f32]) {
    for p in 0..kc {
        let col = pc + p;
        let base = p * mr;
        for r in 0..mr {
            dst[base + r] = a[(i_abs + r) * k + col];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn compute_rows_avx2(
    a: &[f32],
    b: &[f32],
    packed_b: &[f32],
    packed_a: &mut [f32],
    c_chunk: &mut [f32],
    i_abs_base: usize,
    i_count: usize,
    k: usize,
    n: usize,
    pc: usize,
    kc: usize,
    jc: usize,
    nc: usize,
    full_panels: usize,
    tail_cols: usize,
    accumulate: bool,
) {
    let mut i = 0usize;

    // 6-row micro-panels (optimal 6×16 AVX2+FMA register blocking: 12 accum + 2 B + 1 A = 15 YMM)
    while i + 6 <= i_count {
        pack_a_micro(a, k, i_abs_base + i, 6, pc, kc, &mut packed_a[..6 * kc]);
        for jp in 0..full_panels {
            let col = jc + jp * NR;
            let pb = &packed_b[jp * kc * NR..(jp + 1) * kc * NR];
            let c_sub = &mut c_chunk[i * n + col..];
            // SAFETY: caller verified AVX2 + FMA; dimensions guarantee valid access for 6 rows × 16 cols.
            unsafe {
                micro_6x16_avx2(kc, packed_a.as_ptr(), pb.as_ptr(), c_sub.as_mut_ptr(), n, accumulate);
            }
        }
        i += 6;
    }

    // 4-row micro-panel tail (4×16 AVX2+FMA)
    if i + 4 <= i_count {
        pack_a_micro(a, k, i_abs_base + i, 4, pc, kc, &mut packed_a[..4 * kc]);
        for jp in 0..full_panels {
            let col = jc + jp * NR;
            let pb = &packed_b[jp * kc * NR..(jp + 1) * kc * NR];
            let c_sub = &mut c_chunk[i * n + col..];
            // SAFETY: caller verified AVX2 + FMA; dimensions guarantee valid access for 4 rows × 16 cols.
            unsafe {
                micro_4x16_avx2(kc, packed_a.as_ptr(), pb.as_ptr(), c_sub.as_mut_ptr(), n, accumulate);
            }
        }
        i += 4;
    }

    // Remaining 1..3 rows across full 16-col panels
    while i < i_count {
        let i_abs = i_abs_base + i;
        let col_end = jc + full_panels * NR;
        if !accumulate {
            c_chunk[i * n + jc..i * n + col_end].fill(0.0);
        }
        for p in 0..kc {
            let av = a[i_abs * k + pc + p];
            let b_row = &b[(pc + p) * n + jc..(pc + p) * n + col_end];
            let c_row = &mut c_chunk[i * n + jc..i * n + col_end];
            for (dst, &bv) in c_row.iter_mut().zip(b_row.iter()) {
                *dst = av.mul_add(bv, *dst);
            }
        }
        i += 1;
    }

    // Partial tail columns (`< 16`) across all rows in this worker slice
    if tail_cols > 0 {
        let col_start = jc + full_panels * NR;
        let col_end = jc + nc;
        for row in 0..i_count {
            let i_abs = i_abs_base + row;
            if !accumulate {
                c_chunk[row * n + col_start..row * n + col_end].fill(0.0);
            }
            for p in 0..kc {
                let av = a[i_abs * k + pc + p];
                let b_row = &b[(pc + p) * n + col_start..(pc + p) * n + col_end];
                let c_row = &mut c_chunk[row * n + col_start..row * n + col_end];
                for (dst, &bv) in c_row.iter_mut().zip(b_row.iter()) {
                    *dst = av.mul_add(bv, *dst);
                }
            }
        }
    }
}

/// `6×16` AVX2+FMA register-blocked micro-kernel.
/// Accumulates 6 rows × 16 columns entirely inside 12 YMM registers across the `kc` loop.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn micro_6x16_avx2(
    kc: usize,
    mut pa: *const f32,
    mut pb: *const f32,
    c: *mut f32,
    ldc: usize,
    accumulate: bool,
) {
    use std::arch::x86_64::*;

    // SAFETY: Caller ensures `pa` holds `6*kc` floats, `pb` holds `16*kc` floats,
    // and `c` addresses a valid `6×16` submatrix with row stride `ldc`.
    unsafe {
        let (mut c00, mut c01, mut c10, mut c11, mut c20, mut c21);
        let (mut c30, mut c31, mut c40, mut c41, mut c50, mut c51);

        if accumulate {
            c00 = _mm256_loadu_ps(c);
            c01 = _mm256_loadu_ps(c.add(8));
            c10 = _mm256_loadu_ps(c.add(ldc));
            c11 = _mm256_loadu_ps(c.add(ldc + 8));
            c20 = _mm256_loadu_ps(c.add(ldc * 2));
            c21 = _mm256_loadu_ps(c.add(ldc * 2 + 8));
            c30 = _mm256_loadu_ps(c.add(ldc * 3));
            c31 = _mm256_loadu_ps(c.add(ldc * 3 + 8));
            c40 = _mm256_loadu_ps(c.add(ldc * 4));
            c41 = _mm256_loadu_ps(c.add(ldc * 4 + 8));
            c50 = _mm256_loadu_ps(c.add(ldc * 5));
            c51 = _mm256_loadu_ps(c.add(ldc * 5 + 8));
        } else {
            c00 = _mm256_setzero_ps();
            c01 = _mm256_setzero_ps();
            c10 = _mm256_setzero_ps();
            c11 = _mm256_setzero_ps();
            c20 = _mm256_setzero_ps();
            c21 = _mm256_setzero_ps();
            c30 = _mm256_setzero_ps();
            c31 = _mm256_setzero_ps();
            c40 = _mm256_setzero_ps();
            c41 = _mm256_setzero_ps();
            c50 = _mm256_setzero_ps();
            c51 = _mm256_setzero_ps();
        }

        macro_rules! rank1_6x16 {
            () => {{
                let b0 = _mm256_loadu_ps(pb);
                let b1 = _mm256_loadu_ps(pb.add(8));

                let a0 = _mm256_broadcast_ss(&*pa);
                c00 = _mm256_fmadd_ps(a0, b0, c00);
                c01 = _mm256_fmadd_ps(a0, b1, c01);

                let a1 = _mm256_broadcast_ss(&*pa.add(1));
                c10 = _mm256_fmadd_ps(a1, b0, c10);
                c11 = _mm256_fmadd_ps(a1, b1, c11);

                let a2 = _mm256_broadcast_ss(&*pa.add(2));
                c20 = _mm256_fmadd_ps(a2, b0, c20);
                c21 = _mm256_fmadd_ps(a2, b1, c21);

                let a3 = _mm256_broadcast_ss(&*pa.add(3));
                c30 = _mm256_fmadd_ps(a3, b0, c30);
                c31 = _mm256_fmadd_ps(a3, b1, c31);

                let a4 = _mm256_broadcast_ss(&*pa.add(4));
                c40 = _mm256_fmadd_ps(a4, b0, c40);
                c41 = _mm256_fmadd_ps(a4, b1, c41);

                let a5 = _mm256_broadcast_ss(&*pa.add(5));
                c50 = _mm256_fmadd_ps(a5, b0, c50);
                c51 = _mm256_fmadd_ps(a5, b1, c51);

                pa = pa.add(6);
                pb = pb.add(16);
            }};
        }

        let mut p = 0usize;
        while p + 4 <= kc {
            rank1_6x16!();
            rank1_6x16!();
            rank1_6x16!();
            rank1_6x16!();
            p += 4;
        }
        while p < kc {
            rank1_6x16!();
            p += 1;
        }

        _mm256_storeu_ps(c, c00);
        _mm256_storeu_ps(c.add(8), c01);
        _mm256_storeu_ps(c.add(ldc), c10);
        _mm256_storeu_ps(c.add(ldc + 8), c11);
        _mm256_storeu_ps(c.add(ldc * 2), c20);
        _mm256_storeu_ps(c.add(ldc * 2 + 8), c21);
        _mm256_storeu_ps(c.add(ldc * 3), c30);
        _mm256_storeu_ps(c.add(ldc * 3 + 8), c31);
        _mm256_storeu_ps(c.add(ldc * 4), c40);
        _mm256_storeu_ps(c.add(ldc * 4 + 8), c41);
        _mm256_storeu_ps(c.add(ldc * 5), c50);
        _mm256_storeu_ps(c.add(ldc * 5 + 8), c51);
    }
}

/// `4×16` AVX2+FMA register-blocked micro-kernel for 4-row tails.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn micro_4x16_avx2(
    kc: usize,
    mut pa: *const f32,
    mut pb: *const f32,
    c: *mut f32,
    ldc: usize,
    accumulate: bool,
) {
    use std::arch::x86_64::*;

    // SAFETY: Caller ensures `pa` holds `4*kc` floats, `pb` holds `16*kc` floats,
    // and `c` addresses a valid `4×16` submatrix with row stride `ldc`.
    unsafe {
        let (mut c00, mut c01, mut c10, mut c11, mut c20, mut c21, mut c30, mut c31);

        if accumulate {
            c00 = _mm256_loadu_ps(c);
            c01 = _mm256_loadu_ps(c.add(8));
            c10 = _mm256_loadu_ps(c.add(ldc));
            c11 = _mm256_loadu_ps(c.add(ldc + 8));
            c20 = _mm256_loadu_ps(c.add(ldc * 2));
            c21 = _mm256_loadu_ps(c.add(ldc * 2 + 8));
            c30 = _mm256_loadu_ps(c.add(ldc * 3));
            c31 = _mm256_loadu_ps(c.add(ldc * 3 + 8));
        } else {
            c00 = _mm256_setzero_ps();
            c01 = _mm256_setzero_ps();
            c10 = _mm256_setzero_ps();
            c11 = _mm256_setzero_ps();
            c20 = _mm256_setzero_ps();
            c21 = _mm256_setzero_ps();
            c30 = _mm256_setzero_ps();
            c31 = _mm256_setzero_ps();
        }

        for _ in 0..kc {
            let b0 = _mm256_loadu_ps(pb);
            let b1 = _mm256_loadu_ps(pb.add(8));

            let a0 = _mm256_broadcast_ss(&*pa);
            c00 = _mm256_fmadd_ps(a0, b0, c00);
            c01 = _mm256_fmadd_ps(a0, b1, c01);

            let a1 = _mm256_broadcast_ss(&*pa.add(1));
            c10 = _mm256_fmadd_ps(a1, b0, c10);
            c11 = _mm256_fmadd_ps(a1, b1, c11);

            let a2 = _mm256_broadcast_ss(&*pa.add(2));
            c20 = _mm256_fmadd_ps(a2, b0, c20);
            c21 = _mm256_fmadd_ps(a2, b1, c21);

            let a3 = _mm256_broadcast_ss(&*pa.add(3));
            c30 = _mm256_fmadd_ps(a3, b0, c30);
            c31 = _mm256_fmadd_ps(a3, b1, c31);

            pa = pa.add(4);
            pb = pb.add(16);
        }

        _mm256_storeu_ps(c, c00);
        _mm256_storeu_ps(c.add(8), c01);
        _mm256_storeu_ps(c.add(ldc), c10);
        _mm256_storeu_ps(c.add(ldc + 8), c11);
        _mm256_storeu_ps(c.add(ldc * 2), c20);
        _mm256_storeu_ps(c.add(ldc * 2 + 8), c21);
        _mm256_storeu_ps(c.add(ldc * 3), c30);
        _mm256_storeu_ps(c.add(ldc * 3 + 8), c31);
    }
}

/// Portable safe scalar fallback for non-AVX2 hosts or narrow matrices.
fn matmul_f32_scalar(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    sm_count: usize,
) {
    let workers = sm_count.max(1).min(m);
    let rows_per_worker = m.div_ceil(workers);
    let tile_k = 64usize;
    let tile_n = 128usize;

    std::thread::scope(|scope| {
        for (wi, c_rows) in c.chunks_mut(rows_per_worker * n).enumerate() {
            let row_start = wi * rows_per_worker;
            let row_count = c_rows.len() / n;
            let a_slice = &a[row_start * k..(row_start + row_count) * k];

            scope.spawn(move || {
                c_rows.fill(0.0);
                for pk in (0..k).step_by(tile_k) {
                    let k_end = (pk + tile_k).min(k);
                    for jn in (0..n).step_by(tile_n) {
                        let n_end = (jn + tile_n).min(n);
                        for i in 0..row_count {
                            let c_row = &mut c_rows[i * n + jn..i * n + n_end];
                            for p in pk..k_end {
                                let av = a_slice[i * k + p];
                                let b_row = &b[p * n + jn..p * n + n_end];
                                for (dst, &bv) in c_row.iter_mut().zip(b_row.iter()) {
                                    *dst = av.mul_add(bv, *dst);
                                }
                            }
                        }
                    }
                }
            });
        }
    });
}

/// Parallel quantized INT8 matrix multiply: `C (m×n) = (A_i8 * scale_a) * (B_i8 * scale_b)`.
/// Uses 4× less VRAM for weights and activations than FP32.
///
/// On x86_64 with AVX2, packs `B` into contiguous columns (padded to 32-byte lanes) and
/// uses `_mm256_sign_epi8` + `_mm256_maddubs_epi16` + `_mm256_madd_epi16` to avoid `i16`
/// overflow while achieving high INT8 dot-product throughput (exact for `[-127, 127]`).
pub fn matmul_q8(
    a: &[i8],
    b: &[i8],
    scale_a: f32,
    scale_b: f32,
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    sm_count: usize,
) {
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), k * n);
    assert_eq!(c.len(), m * n);
    if m == 0 || k == 0 || n == 0 {
        return;
    }

    let caps = SimdCaps::detect();
    #[cfg(target_arch = "x86_64")]
    if caps.avx2 && k >= 32 {
        matmul_q8_packed_avx2(a, b, scale_a, scale_b, c, m, k, n, sm_count);
        return;
    }
    let _ = caps;
    matmul_q8_scalar(a, b, scale_a, scale_b, c, m, k, n, sm_count);
}

#[cfg(target_arch = "x86_64")]
fn matmul_q8_packed_avx2(
    a: &[i8],
    b: &[i8],
    scale_a: f32,
    scale_b: f32,
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    sm_count: usize,
) {
    let combined_scale = scale_a * scale_b;
    let k_pad = k.div_ceil(32) * 32;

    // Pack B transposed into `N × k_pad` contiguous rows so every AVX2 load reads 32 adjacent
    // i8 weights. Clamp -128 -> -127 so `abs(a) * b` pairs never overflow signed `i16`.
    let mut b_t = vec![0i8; n * k_pad];
    for p in 0..k {
        let b_row = &b[p * n..(p + 1) * n];
        for j in 0..n {
            b_t[j * k_pad + p] = b_row[j].max(-127);
        }
    }

    let workers = sm_count.max(1).min(m);
    let rows_per_worker = m.div_ceil(workers);
    let b_t_ref = &b_t;

    std::thread::scope(|scope| {
        for (wi, c_rows) in c.chunks_mut(rows_per_worker * n).enumerate() {
            let row_start = wi * rows_per_worker;
            let row_count = c_rows.len() / n;
            let a_slice = &a[row_start * k..(row_start + row_count) * k];

            scope.spawn(move || {
                let mut a_pad = vec![0i8; k_pad];
                for i in 0..row_count {
                    let src_a = &a_slice[i * k..(i + 1) * k];
                    for p in 0..k {
                        a_pad[p] = src_a[p].max(-127);
                    }
                    let c_row = &mut c_rows[i * n..(i + 1) * n];
                    let mut j = 0usize;
                    while j + 4 <= n {
                        let b0 = &b_t_ref[j * k_pad..(j + 1) * k_pad];
                        let b1 = &b_t_ref[(j + 1) * k_pad..(j + 2) * k_pad];
                        let b2 = &b_t_ref[(j + 2) * k_pad..(j + 3) * k_pad];
                        let b3 = &b_t_ref[(j + 3) * k_pad..(j + 4) * k_pad];
                        // SAFETY: runtime check confirmed AVX2; all slices have length `k_pad` (multiple of 32).
                        let (s0, s1, s2, s3) = unsafe { dot4_i8_avx2(&a_pad, b0, b1, b2, b3) };
                        c_row[j] = (s0 as f32) * combined_scale;
                        c_row[j + 1] = (s1 as f32) * combined_scale;
                        c_row[j + 2] = (s2 as f32) * combined_scale;
                        c_row[j + 3] = (s3 as f32) * combined_scale;
                        j += 4;
                    }
                    while j < n {
                        let bj = &b_t_ref[j * k_pad..(j + 1) * k_pad];
                        // SAFETY: runtime check confirmed AVX2; slices have length `k_pad` (multiple of 32).
                        let sum = unsafe { dot_i8_avx2(&a_pad, bj) };
                        c_row[j] = (sum as f32) * combined_scale;
                        j += 1;
                    }
                }
            });
        }
    });
}

/// Computes 4 exact `i8 × i8 -> i32` dot products sharing one `a` vector in AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot4_i8_avx2(
    a: &[i8],
    b0: &[i8],
    b1: &[i8],
    b2: &[i8],
    b3: &[i8],
) -> (i32, i32, i32, i32) {
    use std::arch::x86_64::*;
    let len = a.len();
    let ap = a.as_ptr() as *const __m256i;
    let b0p = b0.as_ptr() as *const __m256i;
    let b1p = b1.as_ptr() as *const __m256i;
    let b2p = b2.as_ptr() as *const __m256i;
    let b3p = b3.as_ptr() as *const __m256i;

    // SAFETY: Caller guarantees `len` is a multiple of 32 and values are in `[-127, 127]`.
    unsafe {
        let ones = _mm256_set1_epi16(1);
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut acc2 = _mm256_setzero_si256();
        let mut acc3 = _mm256_setzero_si256();

        let chunks = len / 32;
        for c in 0..chunks {
            let av = _mm256_loadu_si256(ap.add(c));
            let ax = _mm256_abs_epi8(av);

            let y0 = _mm256_sign_epi8(_mm256_loadu_si256(b0p.add(c)), av);
            let y1 = _mm256_sign_epi8(_mm256_loadu_si256(b1p.add(c)), av);
            let y2 = _mm256_sign_epi8(_mm256_loadu_si256(b2p.add(c)), av);
            let y3 = _mm256_sign_epi8(_mm256_loadu_si256(b3p.add(c)), av);

            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(ax, y0), ones));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(ax, y1), ones));
            acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_maddubs_epi16(ax, y2), ones));
            acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_maddubs_epi16(ax, y3), ones));
        }

        (
            hsum_i32_avx2(acc0),
            hsum_i32_avx2(acc1),
            hsum_i32_avx2(acc2),
            hsum_i32_avx2(acc3),
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_avx2(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    let len = a.len();
    let ap = a.as_ptr() as *const __m256i;
    let bp = b.as_ptr() as *const __m256i;

    // SAFETY: Caller guarantees `len` is a multiple of 32 and values are in `[-127, 127]`.
    unsafe {
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_si256();
        let chunks = len / 32;
        for c in 0..chunks {
            let av = _mm256_loadu_si256(ap.add(c));
            let ax = _mm256_abs_epi8(av);
            let y = _mm256_sign_epi8(_mm256_loadu_si256(bp.add(c)), av);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(ax, y), ones));
        }
        hsum_i32_avx2(acc)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum_i32_avx2(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    // SAFETY: AVX2 is enabled by target_feature.
    let hi = _mm256_extracti128_si256(v, 1);
    let lo = _mm256_castsi256_si128(v);
    let sum128 = _mm_add_epi32(lo, hi);
    let shuf = _mm_shuffle_epi32(sum128, 0b01_00_11_10);
    let sum64 = _mm_add_epi32(sum128, shuf);
    let shuf2 = _mm_shuffle_epi32(sum64, 0b00_00_00_01);
    let sum32 = _mm_add_epi32(sum64, shuf2);
    _mm_cvtsi128_si32(sum32)
}

fn matmul_q8_scalar(
    a: &[i8],
    b: &[i8],
    scale_a: f32,
    scale_b: f32,
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    sm_count: usize,
) {
    let combined_scale = scale_a * scale_b;
    let workers = sm_count.max(1).min(m);
    let rows_per_worker = m.div_ceil(workers);

    std::thread::scope(|scope| {
        for (wi, c_rows) in c.chunks_mut(rows_per_worker * n).enumerate() {
            let row_start = wi * rows_per_worker;
            let row_count = c_rows.len() / n;
            let a_slice = &a[row_start * k..(row_start + row_count) * k];

            scope.spawn(move || {
                let mut acc = vec![0i32; n];
                for i in 0..row_count {
                    acc.fill(0);
                    for p in 0..k {
                        let av = a_slice[i * k + p] as i32;
                        let b_row = &b[p * n..(p + 1) * n];
                        for (dst, &bv) in acc.iter_mut().zip(b_row.iter()) {
                            *dst += av * (bv as i32);
                        }
                    }
                    let c_row = &mut c_rows[i * n..(i + 1) * n];
                    for (dst, &sum) in c_row.iter_mut().zip(acc.iter()) {
                        *dst = (sum as f32) * combined_scale;
                    }
                }
            });
        }
    });
}

/// Fast Q8 matrix-vector multiply using pre-packed row-major `B_T` (`out_dim × k_pad`).
/// Designed for single-token autoregressive LLM decode on `RustVGPU-4`.
pub fn matvec_q8_packed(
    x_q8: &[i8],
    scale_x: f32,
    w_packed: &[i8],
    scale_w: f32,
    out: &mut [f32],
    out_dim: usize,
    k_pad: usize,
    sm_count: usize,
) {
    assert_eq!(x_q8.len(), k_pad);
    assert_eq!(w_packed.len(), out_dim * k_pad);
    assert_eq!(out.len(), out_dim);
    let combined = scale_x * scale_w;
    let caps = SimdCaps::detect();
    let workers = sm_count.max(1).min(out_dim.div_ceil(64));
    let chunk = out_dim.div_ceil(workers);

    std::thread::scope(|scope| {
        for (wi, out_part) in out.chunks_mut(chunk).enumerate() {
            let row_base = wi * chunk;
            let count = out_part.len();
            scope.spawn(move || {
                #[cfg(target_arch = "x86_64")]
                if caps.avx2 && k_pad % 32 == 0 {
                    let mut j = 0usize;
                    while j + 4 <= count {
                        let r = row_base + j;
                        let b0 = &w_packed[r * k_pad..(r + 1) * k_pad];
                        let b1 = &w_packed[(r + 1) * k_pad..(r + 2) * k_pad];
                        let b2 = &w_packed[(r + 2) * k_pad..(r + 3) * k_pad];
                        let b3 = &w_packed[(r + 3) * k_pad..(r + 4) * k_pad];
                        // SAFETY: runtime check confirmed AVX2 and `k_pad % 32 == 0`.
                        let (s0, s1, s2, s3) = unsafe { dot4_i8_avx2(x_q8, b0, b1, b2, b3) };
                        out_part[j] = (s0 as f32) * combined;
                        out_part[j + 1] = (s1 as f32) * combined;
                        out_part[j + 2] = (s2 as f32) * combined;
                        out_part[j + 3] = (s3 as f32) * combined;
                        j += 4;
                    }
                    while j < count {
                        let r = row_base + j;
                        let bj = &w_packed[r * k_pad..(r + 1) * k_pad];
                        // SAFETY: runtime check confirmed AVX2 and `k_pad % 32 == 0`.
                        let s = unsafe { dot_i8_avx2(x_q8, bj) };
                        out_part[j] = (s as f32) * combined;
                        j += 1;
                    }
                    return;
                }
                let _ = caps;
                for j in 0..count {
                    let r = row_base + j;
                    let bj = &w_packed[r * k_pad..(r + 1) * k_pad];
                    let sum: i32 = x_q8
                        .iter()
                        .zip(bj.iter())
                        .map(|(&a, &b)| (a as i32) * (b as i32))
                        .sum();
                    out_part[j] = (sum as f32) * combined;
                }
            });
        }
    });
}

/// Parallel ReLU: `data[i] = max(0, data[i])` using AVX2 `_mm256_max_ps` when available.
pub fn relu_inplace(data: &mut [f32], sm_count: usize) {
    if data.is_empty() {
        return;
    }
    let caps = SimdCaps::detect();
    let workers = sm_count.max(1).min(data.len().div_ceil(4096));
    let chunk = data.len().div_ceil(workers);
    std::thread::scope(|scope| {
        for part in data.chunks_mut(chunk) {
            scope.spawn(move || {
                #[cfg(target_arch = "x86_64")]
                if caps.avx2 {
                    // SAFETY: runtime check confirmed AVX2 support.
                    unsafe { relu_avx2(part) };
                    return;
                }
                let _ = caps;
                for v in part {
                    if *v < 0.0 {
                        *v = 0.0;
                    }
                }
            });
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn relu_avx2(data: &mut [f32]) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let n = data.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: bounds checked by `i + 8 <= n`.
        unsafe {
            let v = _mm256_loadu_ps(data.as_ptr().add(i));
            _mm256_storeu_ps(data.as_mut_ptr().add(i), _mm256_max_ps(v, zero));
        }
        i += 8;
    }
    while i < n {
        if data[i] < 0.0 {
            data[i] = 0.0;
        }
        i += 1;
    }
}

/// Parallel GELU activation (tanh approximation used in Transformers/LLMs).
pub fn gelu_inplace(data: &mut [f32], sm_count: usize) {
    if data.is_empty() {
        return;
    }
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    let chunk = data.len().div_ceil(sm_count.max(1));
    std::thread::scope(|scope| {
        for part in data.chunks_mut(chunk) {
            scope.spawn(move || {
                for v in part {
                    let x = *v;
                    let inner = SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x);
                    *v = 0.5 * x * (1.0 + inner.tanh());
                }
            });
        }
    });
}

/// SwiGLU elementwise gate (`gate[i] = silu(gate[i]) * up[i]`) used in Llama / Qwen2.5-Coder.
pub fn silu_mul_inplace(gate: &mut [f32], up: &[f32]) {
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        let x = *g;
        let silu = x / (1.0 + (-x).exp());
        *g = silu * u;
    }
}

/// RMSNorm (`out[i] = x[i] * weight[i] / sqrt(mean(x^2) + eps)`) used in modern coding LLMs.
pub fn rmsnorm(x: &[f32], weight: &[f32], out: &mut [f32], eps: f32) {
    let n = x.len();
    let ss: f32 = x.iter().map(|&v| v * v).sum::<f32>() / (n as f32);
    let inv_rms = 1.0 / (ss + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

/// Rotary Positional Embedding (RoPE) applied in-place to a single head vector.
pub fn rope_inplace(vec: &mut [f32], pos: usize, theta_base: f32) {
    let dim = vec.len();
    for i in (0..dim).step_by(2) {
        let freq = 1.0 / theta_base.powf((i as f32) / (dim as f32));
        let angle = (pos as f32) * freq;
        let (sin, cos) = angle.sin_cos();
        let v0 = vec[i];
        let v1 = vec[i + 1];
        vec[i] = v0 * cos - v1 * sin;
        vec[i + 1] = v0 * sin + v1 * cos;
    }
}

/// Parallel row-wise numerically stable softmax.
pub fn softmax_rows(data: &mut [f32], rows: usize, cols: usize, sm_count: usize) {
    assert_eq!(data.len(), rows * cols);
    if rows == 0 || cols == 0 {
        return;
    }
    let rows_per_worker = rows.div_ceil(sm_count.max(1));
    std::thread::scope(|scope| {
        for chunk in data.chunks_mut(rows_per_worker * cols) {
            scope.spawn(move || {
                for row in chunk.chunks_exact_mut(cols) {
                    let max_val = row.iter().fold(f32::NEG_INFINITY, |acc, &v| acc.max(v));
                    let mut sum = 0.0f32;
                    for v in row.iter_mut() {
                        *v = (*v - max_val).exp();
                        sum += *v;
                    }
                    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                    for v in row.iter_mut() {
                        *v *= inv;
                    }
                }
            });
        }
    });
}

/// Parallel row-wise LayerNorm (`(x - mean) / sqrt(var + eps)`).
pub fn layernorm_rows(data: &mut [f32], rows: usize, cols: usize, eps: f32, sm_count: usize) {
    assert_eq!(data.len(), rows * cols);
    if rows == 0 || cols == 0 {
        return;
    }
    let rows_per_worker = rows.div_ceil(sm_count.max(1));
    std::thread::scope(|scope| {
        for chunk in data.chunks_mut(rows_per_worker * cols) {
            scope.spawn(move || {
                for row in chunk.chunks_exact_mut(cols) {
                    let inv_n = 1.0 / (cols as f32);
                    let mean: f32 = row.iter().sum::<f32>() * inv_n;
                    let var: f32 = row
                        .iter()
                        .map(|&v| {
                            let d = v - mean;
                            d * d
                        })
                        .sum::<f32>()
                        * inv_n;
                    let inv_std = 1.0 / (var + eps).sqrt();
                    for v in row.iter_mut() {
                        *v = (*v - mean) * inv_std;
                    }
                }
            });
        }
    });
}

/// Parallel sum reduction returning `f64` for high numerical accuracy.
pub fn sum_reduce(data: &[f32], sm_count: usize) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let chunk = data.len().div_ceil(sm_count.max(1));
    let mut partials = Vec::new();
    std::thread::scope(|scope| {
        let handles: Vec<_> = data
            .chunks(chunk)
            .map(|part| scope.spawn(move || -> f64 { part.iter().map(|&v| v as f64).sum() }))
            .collect();
        for h in handles {
            partials.push(h.join().unwrap_or(0.0));
        }
    });
    partials.into_iter().sum()
}

/// Computes `C (m×n) = A (m×k, f32) * W^T (n×k, Q4_0)` where `W` is stored row-major as
/// `n * (k / 32)` standard `BlockQ4_0` blocks (~7.11× smaller than FP32).
///
/// Input activations `A` are quantized per 32-element block on the fly to `i8`, and dot
/// products run in **4-row AVX2 register-blocked loops** (`dot4_q4_0_q8_avx2`) reusing
/// activation loads and `abs()` across 4 weight rows simultaneously.
pub fn matmul_q4_0(
    a_f32: &[f32],
    w_q4: &[BlockQ4_0],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    sm_count: usize,
) {
    assert_eq!(k % QK4_0, 0, "k must be a multiple of 32 for Q4_0");
    let nb = k / QK4_0;
    assert_eq!(a_f32.len(), m * k);
    assert_eq!(w_q4.len(), n * nb);
    assert_eq!(c.len(), m * n);
    if m == 0 || k == 0 || n == 0 {
        return;
    }

    let caps = SimdCaps::detect();
    let workers = sm_count.max(1).min(m);
    let rows_per_worker = m.div_ceil(workers);

    std::thread::scope(|scope| {
        for (wi, c_rows) in c.chunks_mut(rows_per_worker * n).enumerate() {
            let row_start = wi * rows_per_worker;
            let row_count = c_rows.len() / n;
            let a_slice = &a_f32[row_start * k..(row_start + row_count) * k];

            scope.spawn(move || {
                let mut a_q8 = vec![0i8; k];
                let mut a_scales = vec![0.0f32; nb];
                for i in 0..row_count {
                    quantize_blocks_q8(&a_slice[i * k..(i + 1) * k], &mut a_q8, &mut a_scales);
                    let c_row = &mut c_rows[i * n..(i + 1) * n];
                    compute_q4_rows(&a_q8, &a_scales, w_q4, nb, c_row, 0, n, caps.avx2);
                }
            });
        }
    });
}

/// Fast single-token `Q4_0` matrix-vector multiply: `out[n] = W_q4[n×k] * x_f32[k]`.
pub fn matvec_q4_0(
    x_f32: &[f32],
    w_q4: &[BlockQ4_0],
    out: &mut [f32],
    out_dim: usize,
    k: usize,
    sm_count: usize,
) {
    assert_eq!(k % QK4_0, 0, "k must be a multiple of 32 for Q4_0");
    let nb = k / QK4_0;
    assert_eq!(x_f32.len(), k);
    assert_eq!(w_q4.len(), out_dim * nb);
    assert_eq!(out.len(), out_dim);

    let mut x_q8 = vec![0i8; k];
    let mut x_scales = vec![0.0f32; nb];
    quantize_blocks_q8(x_f32, &mut x_q8, &mut x_scales);

    let caps = SimdCaps::detect();
    let workers = sm_count.max(1).min(out_dim.div_ceil(64));
    let chunk = out_dim.div_ceil(workers);
    let x_q8_ref = &x_q8;
    let x_sc_ref = &x_scales;

    std::thread::scope(|scope| {
        for (wi, out_part) in out.chunks_mut(chunk).enumerate() {
            let row_base = wi * chunk;
            let count = out_part.len();
            scope.spawn(move || {
                compute_q4_rows(x_q8_ref, x_sc_ref, w_q4, nb, out_part, row_base, count, caps.avx2);
            });
        }
    });
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn compute_q4_rows(
    a_q8: &[i8],
    a_scales: &[f32],
    w_q4: &[BlockQ4_0],
    nb: usize,
    out: &mut [f32],
    row_base: usize,
    count: usize,
    use_avx2: bool,
) {
    let mut j = 0usize;
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        while j + 4 <= count {
            let r = row_base + j;
            let w0 = &w_q4[r * nb..(r + 1) * nb];
            let w1 = &w_q4[(r + 1) * nb..(r + 2) * nb];
            let w2 = &w_q4[(r + 2) * nb..(r + 3) * nb];
            let w3 = &w_q4[(r + 3) * nb..(r + 4) * nb];
            // SAFETY: caller verified AVX2 via runtime detection and slices match `nb`.
            let (s0, s1, s2, s3) = unsafe { dot4_q4_0_q8_avx2(a_q8, a_scales, w0, w1, w2, w3) };
            out[j] = s0;
            out[j + 1] = s1;
            out[j + 2] = s2;
            out[j + 3] = s3;
            j += 4;
        }
    }
    while j < count {
        let r = row_base + j;
        let w_row = &w_q4[r * nb..(r + 1) * nb];
        out[j] = dot_q4_0_q8(a_q8, a_scales, w_row, use_avx2);
        j += 1;
    }
}

fn quantize_blocks_q8(src: &[f32], dst_q: &mut [i8], dst_scales: &mut [f32]) {
    let nb = dst_scales.len();
    for b in 0..nb {
        let s = &src[b * QK4_0..(b + 1) * QK4_0];
        let q = &mut dst_q[b * QK4_0..(b + 1) * QK4_0];
        let max_abs = s.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        if max_abs == 0.0 {
            q.fill(0);
            dst_scales[b] = 0.0;
            continue;
        }
        let scale = max_abs / 127.0;
        let inv = 1.0 / scale;
        for i in 0..QK4_0 {
            q[i] = (s[i] * inv).round().clamp(-127.0, 127.0) as i8;
        }
        dst_scales[b] = scale;
    }
}

#[inline]
fn dot_q4_0_q8(a_q8: &[i8], a_scales: &[f32], w_row: &[BlockQ4_0], use_avx2: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: caller verified AVX2 via runtime feature detection.
        return unsafe { dot_q4_0_q8_avx2(a_q8, a_scales, w_row) };
    }
    let _ = use_avx2;
    let mut sum = 0.0f32;
    for (b, wb) in w_row.iter().enumerate() {
        let aq = &a_q8[b * QK4_0..(b + 1) * QK4_0];
        let mut isum = 0i32;
        for i in 0..16 {
            let w0 = ((wb.qs[i] & 0x0f) as i32) - 8;
            let w1 = ((wb.qs[i] >> 4) as i32) - 8;
            isum += w0 * (aq[i] as i32) + w1 * (aq[i + 16] as i32);
        }
        sum += (isum as f32) * (wb.scale() * a_scales[b]);
    }
    sum
}

/// 4-row register-blocked AVX2 `Q4_0 × Q8` dot product reusing activation `av`/`ax` across 4 rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot4_q4_0_q8_avx2(
    a_q8: &[i8],
    a_scales: &[f32],
    w0: &[BlockQ4_0],
    w1: &[BlockQ4_0],
    w2: &[BlockQ4_0],
    w3: &[BlockQ4_0],
) -> (f32, f32, f32, f32) {
    use std::arch::x86_64::*;
    // SAFETY: Caller guarantees AVX2 support and equal block counts (`a_q8.len() == nb * 32`).
    unsafe {
        let mask_low = _mm_set1_epi8(0x0f);
        let bias_8 = _mm256_set1_epi8(8);
        let ones = _mm256_set1_epi16(1);
        let (mut t0, mut t1, mut t2, mut t3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let nb = w0.len();

        for b in 0..nb {
            let a_sc = a_scales[b];
            let av = _mm256_loadu_si256(a_q8.as_ptr().add(b * QK4_0) as *const __m256i);
            let ax = _mm256_abs_epi8(av);

            macro_rules! accum_block {
                ($wb:expr, $acc:ident) => {{
                    let q = _mm_loadu_si128($wb.qs.as_ptr() as *const __m128i);
                    let lo = _mm_and_si128(q, mask_low);
                    let hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask_low);
                    let nib = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
                    let w_i8 = _mm256_sub_epi8(nib, bias_8);
                    let wy = _mm256_sign_epi8(w_i8, av);
                    let prod = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, wy), ones);
                    let isum = hsum_i32_avx2(prod);
                    $acc += (isum as f32) * ($wb.scale() * a_sc);
                }};
            }

            accum_block!(w0[b], t0);
            accum_block!(w1[b], t1);
            accum_block!(w2[b], t2);
            accum_block!(w3[b], t3);
        }
        (t0, t1, t2, t3)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q4_0_q8_avx2(a_q8: &[i8], a_scales: &[f32], w_row: &[BlockQ4_0]) -> f32 {
    use std::arch::x86_64::*;
    // SAFETY: Caller guarantees AVX2 support and matching lengths (`a_q8.len() == w_row.len() * 32`).
    unsafe {
        let mask_low = _mm_set1_epi8(0x0f);
        let bias_8 = _mm256_set1_epi8(8);
        let ones = _mm256_set1_epi16(1);
        let mut total = 0.0f32;

        for (b, wb) in w_row.iter().enumerate() {
            let q = _mm_loadu_si128(wb.qs.as_ptr() as *const __m128i);
            let lo = _mm_and_si128(q, mask_low);
            let hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask_low);
            let nib = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
            let w_i8 = _mm256_sub_epi8(nib, bias_8); // [-8, 7]

            let av = _mm256_loadu_si256(a_q8.as_ptr().add(b * QK4_0) as *const __m256i);
            let ax = _mm256_abs_epi8(av);
            let wy = _mm256_sign_epi8(w_i8, av);
            let prod = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, wy), ones);
            let isum = hsum_i32_avx2(prod);
            total += (isum as f32) * (wb.scale() * a_scales[b]);
        }
        total
    }
}

/// Hardware-accelerated parallel batch `f32 -> f16` conversion using `F16C` (`_mm256_cvtps_ph`)
/// across all virtual SMs, with safe portable fallback.
pub fn f32_to_f16_slice(src: &[f32], dst: &mut [u16]) {
    let n = src.len().min(dst.len());
    if n == 0 {
        return;
    }
    let sms = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1);
    let workers = sms.min(n.div_ceil(16_384)).max(1);
    let chunk = n.div_ceil(workers).div_ceil(8) * 8;
    #[cfg(target_arch = "x86_64")]
    let has_f16c = SimdCaps::detect().f16c && std::arch::is_x86_feature_detected!("avx");
    #[cfg(not(target_arch = "x86_64"))]
    let has_f16c = false;

    std::thread::scope(|scope| {
        for (ti, d_part) in dst[..n].chunks_mut(chunk).enumerate() {
            let start = ti * chunk;
            let s_part = &src[start..start + d_part.len()];
            scope.spawn(move || {
                #[cfg(target_arch = "x86_64")]
                if has_f16c {
                    // SAFETY: runtime check confirmed AVX + F16C.
                    unsafe { f32_to_f16_f16c(s_part, d_part) };
                    return;
                }
                let _ = has_f16c;
                for i in 0..d_part.len() {
                    d_part[i] = crate::precision::f32_to_f16(s_part[i]);
                }
            });
        }
    });
}

/// Hardware-accelerated parallel batch `f16 -> f32` conversion using `F16C` (`_mm256_cvtph_ps`)
/// across all virtual SMs, with safe portable fallback.
pub fn f16_to_f32_slice(src: &[u16], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    if n == 0 {
        return;
    }
    let sms = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1);
    let workers = sms.min(n.div_ceil(16_384)).max(1);
    let chunk = n.div_ceil(workers).div_ceil(8) * 8;
    #[cfg(target_arch = "x86_64")]
    let has_f16c = SimdCaps::detect().f16c && std::arch::is_x86_feature_detected!("avx");
    #[cfg(not(target_arch = "x86_64"))]
    let has_f16c = false;

    std::thread::scope(|scope| {
        for (ti, d_part) in dst[..n].chunks_mut(chunk).enumerate() {
            let start = ti * chunk;
            let s_part = &src[start..start + d_part.len()];
            scope.spawn(move || {
                #[cfg(target_arch = "x86_64")]
                if has_f16c {
                    // SAFETY: runtime check confirmed AVX + F16C.
                    unsafe { f16_to_f32_f16c(s_part, d_part) };
                    return;
                }
                let _ = has_f16c;
                for i in 0..d_part.len() {
                    d_part[i] = crate::precision::f16_to_f32(s_part[i]);
                }
            });
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
unsafe fn f32_to_f16_f16c(src: &[f32], dst: &mut [u16]) {
    use std::arch::x86_64::*;
    let n = src.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: bounds verified by `i + 8 <= n`.
        unsafe {
            let vf = _mm256_loadu_ps(src.as_ptr().add(i));
            let vh = _mm256_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT);
            _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, vh);
        }
        i += 8;
    }
    while i < n {
        dst[i] = crate::precision::f32_to_f16(src[i]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
unsafe fn f16_to_f32_f16c(src: &[u16], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = src.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: bounds verified by `i + 8 <= n`.
        unsafe {
            let vh = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
            let vf = _mm256_cvtph_ps(vh);
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), vf);
        }
        i += 8;
    }
    while i < n {
        dst[i] = crate::precision::f16_to_f32(src[i]);
        i += 1;
    }
}

/// AVX2+FMA accelerated `f32` dot product with safe portable fallback.
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    #[cfg(target_arch = "x86_64")]
    if SimdCaps::detect().has_avx2_fma() && n >= 8 {
        // SAFETY: runtime check confirmed AVX2 + FMA.
        return unsafe { dot_f32_avx2(&a[..n], &b[..n]) };
    }
    a[..n].iter().zip(b[..n].iter()).map(|(&x, &y)| x * y).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: bounds verified by `i + 16 <= n`.
        unsafe {
            let a0 = _mm256_loadu_ps(a.as_ptr().add(i));
            let b0 = _mm256_loadu_ps(b.as_ptr().add(i));
            acc0 = _mm256_fmadd_ps(a0, b0, acc0);
            let a1 = _mm256_loadu_ps(a.as_ptr().add(i + 8));
            let b1 = _mm256_loadu_ps(b.as_ptr().add(i + 8));
            acc1 = _mm256_fmadd_ps(a1, b1, acc1);
        }
        i += 16;
    }
    while i + 8 <= n {
        // SAFETY: bounds verified by `i + 8 <= n`.
        unsafe {
            let av = _mm256_loadu_ps(a.as_ptr().add(i));
            let bv = _mm256_loadu_ps(b.as_ptr().add(i));
            acc0 = _mm256_fmadd_ps(av, bv, acc0);
        }
        i += 8;
    }
    let sum = _mm256_add_ps(acc0, acc1);
    let mut lanes = [0.0f32; 8];
    // SAFETY: `lanes` holds 8 `f32` elements (32 bytes).
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), sum) };
    let mut total: f32 = lanes.iter().sum();
    while i < n {
        total = a[i].mul_add(b[i], total);
        i += 1;
    }
    total
}

/// Computes cosine similarity between two equal-length embedding vectors (`[-1.0, 1.0]`).
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let dot = dot_f32(a, b);
    let na = dot_f32(a, a).sqrt();
    let nb = dot_f32(b, b).sqrt();
    let denom = na * nb;
    if denom > 1e-12 {
        (dot / denom).clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Parallel RAG vector search kernel: scores `query[dim]` against `count` row-major vectors in `db[count * dim]`.
pub fn batch_cosine_similarity(
    query: &[f32],
    db: &[f32],
    out: &mut [f32],
    count: usize,
    dim: usize,
    sm_count: usize,
) {
    assert_eq!(query.len(), dim);
    assert_eq!(db.len(), count * dim);
    assert_eq!(out.len(), count);
    if count == 0 || dim == 0 {
        return;
    }
    let q_norm = dot_f32(query, query).sqrt();
    if q_norm <= 1e-12 {
        out.fill(0.0);
        return;
    }
    let workers = sm_count.max(1).min(count.div_ceil(16));
    let chunk = count.div_ceil(workers);
    std::thread::scope(|scope| {
        for (wi, o_part) in out.chunks_mut(chunk).enumerate() {
            let row_base = wi * chunk;
            scope.spawn(move || {
                for (j, dst) in o_part.iter_mut().enumerate() {
                    let row = &db[(row_base + j) * dim..(row_base + j + 1) * dim];
                    let v_norm = dot_f32(row, row).sqrt();
                    *dst = if v_norm > 1e-12 {
                        (dot_f32(query, row) / (q_norm * v_norm)).clamp(-1.0, 1.0)
                    } else {
                        0.0
                    };
                }
            });
        }
    });
}

/// Fused operator: `C (m×n) = GELU(A (m×k) * B (k×n) + bias[n])`.
/// Combines our `6×16` AVX2+FMA packed SGEMM with fused bias add and GELU activation.
#[allow(clippy::too_many_arguments)]
pub fn matmul_bias_gelu(
    a: &[f32],
    b: &[f32],
    bias: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    sm_count: usize,
) {
    assert_eq!(bias.len(), n);
    matmul_f32(a, b, c, m, k, n, sm_count);
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    let workers = sm_count.max(1).min(m);
    let rows_per_worker = m.div_ceil(workers);
    std::thread::scope(|scope| {
        for c_chunk in c.chunks_mut(rows_per_worker * n) {
            scope.spawn(move || {
                for row in c_chunk.chunks_exact_mut(n) {
                    for (dst, &bv) in row.iter_mut().zip(bias.iter()) {
                        let x = *dst + bv;
                        let inner = SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x);
                        *dst = 0.5 * x * (1.0 + inner.tanh());
                    }
                }
            });
        }
    });
}

/// Parallel 3×3 single-channel image convolution (edge detection, blur, sharpen, emboss).
pub fn conv2d_3x3(
    input: &[f32],
    output: &mut [f32],
    width: usize,
    height: usize,
    kernel: &[f32; 9],
    sm_count: usize,
) {
    assert_eq!(input.len(), width * height);
    assert_eq!(output.len(), width * height);
    if width == 0 || height == 0 {
        return;
    }
    let workers = sm_count.max(1).min(height);
    let rows_per_worker = height.div_ceil(workers);
    std::thread::scope(|scope| {
        for (wi, out_chunk) in output.chunks_mut(rows_per_worker * width).enumerate() {
            let y_base = wi * rows_per_worker;
            let h_count = out_chunk.len() / width;
            scope.spawn(move || {
                for ly in 0..h_count {
                    let y = y_base + ly;
                    let row_out = &mut out_chunk[ly * width..(ly + 1) * width];
                    for x in 0..width {
                        let mut acc = 0.0f32;
                        for ky in 0..3 {
                            let sy = (y as isize + ky as isize - 1).clamp(0, height as isize - 1) as usize;
                            for kx in 0..3 {
                                let sx = (x as isize + kx as isize - 1).clamp(0, width as isize - 1) as usize;
                                acc = input[sy * width + sx].mul_add(kernel[ky * 3 + kx], acc);
                            }
                        }
                        row_out[x] = acc;
                    }
                }
            });
        }
    });
}
