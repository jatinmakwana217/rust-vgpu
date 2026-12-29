//! Reduced-precision numeric formats for higher effective VRAM capacity.
//!
//! - IEEE-754 binary16 (`f16`): 2x smaller than `f32`
//! - Symmetric `i8` quantization (`q8`): 4x smaller than `f32`

/// Converts an `f32` to IEEE-754 binary16 (`f16`) bits using pure safe arithmetic.
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        // Inf or NaN
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }

    let half_exp = exp - 127 + 15;
    if half_exp >= 0x1f {
        // Overflow -> Inf
        return sign | 0x7c00;
    }
    if half_exp <= 0 {
        // Subnormal or underflow to zero
        if half_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - half_exp);
        let rounded = (m + 0x0000_1000) >> 13;
        return sign | (rounded as u16);
    }

    // Normal half with round-to-nearest-even-ish rounding.
    let rounded_mant = mant + 0x0000_1000;
    if rounded_mant >= 0x0080_0000 {
        let next_exp = half_exp + 1;
        if next_exp >= 0x1f {
            return sign | 0x7c00;
        }
        return sign | ((next_exp as u16) << 10);
    }

    sign | ((half_exp as u16) << 10) | ((rounded_mant >> 13) as u16)
}

/// Converts IEEE-754 binary16 (`f16`) bits back to `f32`.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;

    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Normalize subnormal
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            let f_exp = ((e + 127) as u32) << 23;
            sign | f_exp | (m << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };

    f32::from_bits(out_bits)
}

/// Symmetric per-tensor `i8` quantization (`q = round(x / scale)`).
/// Returns `(quantized_values, scale)`.
pub fn quantize_i8(input: &[f32]) -> (Vec<i8>, f32) {
    let max_abs = input.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
    if max_abs == 0.0 {
        return (vec![0i8; input.len()], 1.0);
    }
    let scale = max_abs / 127.0;
    let inv_scale = 1.0 / scale;
    let quantized = input
        .iter()
        .map(|&v| (v * inv_scale).round().clamp(-127.0, 127.0) as i8)
        .collect();
    (quantized, scale)
}

/// Dequantizes symmetric `i8` values back to `f32`.
pub fn dequantize_i8(input: &[i8], scale: f32) -> Vec<f32> {
    input.iter().map(|&q| (q as f32) * scale).collect()
}

/// Number of weights in one `Q4_0` block (matches `ggml` / `llama.cpp` standard).
pub const QK4_0: usize = 32;

/// Serialized byte size of one `Q4_0` block (`2` bytes `f16` scale + `16` bytes packed nibbles).
pub const Q4_0_BLOCK_BYTES: usize = 18;

/// Standard `Q4_0` 4-bit quantized block (~7.11× smaller than `f32`).
///
/// Layout matches `llama.cpp` / GGUF `Q4_0`:
/// - `d`: IEEE-754 `f16` block scale
/// - `qs[i]`: low nibble = `w[i] + 8`, high nibble = `w[i + 16] + 8` for `i in 0..16`
#[derive(Debug, Clone, Copy)]
pub struct BlockQ4_0 {
    pub d: u16,
    pub qs: [u8; 16],
}

impl BlockQ4_0 {
    pub fn scale(&self) -> f32 {
        f16_to_f32(self.d)
    }

    pub fn to_bytes(&self) -> [u8; Q4_0_BLOCK_BYTES] {
        let mut out = [0u8; Q4_0_BLOCK_BYTES];
        out[..2].copy_from_slice(&self.d.to_le_bytes());
        out[2..].copy_from_slice(&self.qs);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Q4_0_BLOCK_BYTES {
            return None;
        }
        let d = u16::from_le_bytes([bytes[0], bytes[1]]);
        let mut qs = [0u8; 16];
        qs.copy_from_slice(&bytes[2..18]);
        Some(Self { d, qs })
    }
}

/// Quantizes `f32` values into standard `Q4_0` blocks (zero-pads the final partial block if needed).
pub fn quantize_q4_0(input: &[f32]) -> Vec<BlockQ4_0> {
    let n_blocks = input.len().div_ceil(QK4_0);
    let mut blocks = Vec::with_capacity(n_blocks);

    for b in 0..n_blocks {
        let start = b * QK4_0;
        let mut chunk = [0.0f32; QK4_0];
        let take = (input.len() - start).min(QK4_0);
        chunk[..take].copy_from_slice(&input[start..start + take]);

        let max_abs = chunk.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        let d = max_abs / 7.0;
        let d_f16 = f32_to_f16(d);
        let d_eff = f16_to_f32(d_f16);
        let inv_d = if d_eff > 0.0 { 1.0 / d_eff } else { 0.0 };

        let mut qs = [0u8; 16];
        for i in 0..16 {
            let q0 = ((chunk[i] * inv_d).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
            let q1 = ((chunk[i + 16] * inv_d).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
            qs[i] = (q0 & 0x0f) | ((q1 & 0x0f) << 4);
        }
        blocks.push(BlockQ4_0 { d: d_f16, qs });
    }

    blocks
}

/// Dequantizes `Q4_0` blocks back to `f32` (truncated to `count` elements).
pub fn dequantize_q4_0(blocks: &[BlockQ4_0], count: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(count);
    for block in blocks {
        let d = block.scale();
        for i in 0..16 {
            let q0 = ((block.qs[i] & 0x0f) as i32) - 8;
            if out.len() < count {
                out.push((q0 as f32) * d);
            }
        }
        for i in 0..16 {
            let q1 = ((block.qs[i] >> 4) as i32) - 8;
            if out.len() < count {
                out.push((q1 as f32) * d);
            }
        }
    }
    out
}

/// Packs `Q4_0` blocks into raw contiguous bytes (`18` bytes per block).
pub fn q4_0_blocks_to_bytes(blocks: &[BlockQ4_0]) -> Vec<u8> {
    let mut out = Vec::with_capacity(blocks.len() * Q4_0_BLOCK_BYTES);
    for b in blocks {
        out.extend_from_slice(&b.to_bytes());
    }
    out
}

/// Unpacks raw `Q4_0` bytes back into `BlockQ4_0` structs.
pub fn q4_0_bytes_to_blocks(bytes: &[u8]) -> Vec<BlockQ4_0> {
    bytes
        .chunks_exact(Q4_0_BLOCK_BYTES)
        .filter_map(BlockQ4_0::from_bytes)
        .collect()
}
