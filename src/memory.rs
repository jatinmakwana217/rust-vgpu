//! Hybrid virtual GPU memory (VRAM) supporting 4 GiB, 8 GiB, or custom profiles.
//!
//! Two backing modes share one unified virtual address space (managed by an aligned
//! first-fit coalescing free-list):
//! 1. **Sparse Demand-Paged (`alloc` / `alloc_f32`)**: 2 MiB pages allocated lazily on first
//!    write and reclaimed on `free()`. Declaring a 4 GiB or 8 GiB GPU uses zero host RAM
//!    for untouched regions.
//! 2. **Zero-Copy Contiguous Slabs (`alloc_slab` / `alloc_f32_slab`)**: 64-byte aligned
//!    contiguous backing buffers that let compute kernels borrow `&[f32]` / `&mut [f32]`
//!    directly with **zero heap allocation and zero copy overhead**.

use std::collections::{BTreeMap, HashMap};
use std::fmt;

use crate::precision::{f16_to_f32, f32_to_f16};

/// Default alignment (bytes) for VRAM allocations (matches cache-line / SIMD alignment).
pub const DEFAULT_ALIGN: usize = 64;

/// Size of one lazily-backed virtual VRAM page (2 MiB).
pub const PAGE_SIZE: usize = 2 * 1024 * 1024;

/// 64-byte aligned cache-line unit so slab allocations are always AVX2 / cache-line aligned
/// with zero `unsafe` code.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct CacheLine([u8; 64]);

/// Contiguous 64-byte aligned backing slab for zero-copy compute and rendering.
struct AlignedSlab {
    lines: Vec<CacheLine>,
    byte_len: usize,
}

impl AlignedSlab {
    fn new(byte_len: usize) -> Self {
        let num_lines = byte_len.div_ceil(64).max(1);
        Self {
            lines: vec![CacheLine([0u8; 64]); num_lines],
            byte_len,
        }
    }

    fn allocated_bytes(&self) -> usize {
        self.lines.len() * 64
    }

    fn as_bytes(&self) -> &[u8] {
        // SAFETY: `CacheLine` is `#[repr(C, align(64))]` wrapping `[u8; 64]` with no padding,
        // and `self.byte_len <= self.lines.len() * 64`.
        unsafe { std::slice::from_raw_parts(self.lines.as_ptr() as *const u8, self.byte_len) }
    }

    fn as_bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: `CacheLine` is `#[repr(C, align(64))]` wrapping `[u8; 64]` with no padding,
        // and `self.byte_len <= self.lines.len() * 64`.
        unsafe {
            std::slice::from_raw_parts_mut(self.lines.as_mut_ptr() as *mut u8, self.byte_len)
        }
    }

    fn as_f32s(&self) -> Result<&[f32], VramError> {
        if self.byte_len % 4 != 0 {
            return Err(VramError::Misaligned {
                size: self.byte_len,
                elem_size: 4,
            });
        }
        let len = self.byte_len / 4;
        // SAFETY: `lines` is 64-byte aligned (satisfies 4-byte `f32` alignment),
        // initialized to zero bytes (valid `f32`), and `len * 4 == self.byte_len`.
        Ok(unsafe { std::slice::from_raw_parts(self.lines.as_ptr() as *const f32, len) })
    }

    fn as_f32s_mut(&mut self) -> Result<&mut [f32], VramError> {
        if self.byte_len % 4 != 0 {
            return Err(VramError::Misaligned {
                size: self.byte_len,
                elem_size: 4,
            });
        }
        let len = self.byte_len / 4;
        // SAFETY: `lines` is 64-byte aligned (satisfies 4-byte `f32` alignment),
        // initialized to zero bytes (valid `f32`), and `len * 4 == self.byte_len`.
        Ok(unsafe { std::slice::from_raw_parts_mut(self.lines.as_mut_ptr() as *mut f32, len) })
    }

    fn as_i8s(&self) -> &[i8] {
        // SAFETY: `i8` has alignment 1 and identical layout to `u8`.
        unsafe { std::slice::from_raw_parts(self.lines.as_ptr() as *const i8, self.byte_len) }
    }

    fn as_i8s_mut(&mut self) -> &mut [i8] {
        // SAFETY: `i8` has alignment 1 and identical layout to `u8`.
        unsafe {
            std::slice::from_raw_parts_mut(self.lines.as_mut_ptr() as *mut i8, self.byte_len)
        }
    }
}

/// Backing storage class of a VRAM buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BufferKind {
    /// Sparse 2 MiB demand-paged virtual buffer.
    Paged,
    /// Contiguous 64-byte aligned zero-copy slab buffer.
    Slab,
}

/// Preset virtual VRAM capacities.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VramProfile {
    /// 64 MiB compact testing profile.
    Compact64MiB,
    /// 4 GiB virtual GPU profile (lazy-paged).
    Standard4GiB,
    /// 8 GiB virtual GPU profile (lazy-paged).
    Power8GiB,
    /// 16 GiB virtual GPU profile (lazy-paged — fits larger quantized coding models virtually).
    Ultra16GiB,
    /// Custom virtual VRAM capacity in bytes.
    Custom(usize),
}

impl VramProfile {
    pub fn bytes(self) -> usize {
        match self {
            VramProfile::Compact64MiB => 64 * 1024 * 1024,
            VramProfile::Standard4GiB => 4usize * 1024 * 1024 * 1024,
            VramProfile::Power8GiB => 8usize * 1024 * 1024 * 1024,
            VramProfile::Ultra16GiB => 16usize * 1024 * 1024 * 1024,
            VramProfile::Custom(b) => b.max(DEFAULT_ALIGN),
        }
    }

    pub fn label(self) -> String {
        let bytes = self.bytes();
        if bytes >= 1024 * 1024 * 1024 && bytes % (1024 * 1024 * 1024) == 0 {
            format!("{} GiB", bytes / (1024 * 1024 * 1024))
        } else if bytes >= 1024 * 1024 {
            format!("{:.1} MiB", bytes as f64 / (1024.0 * 1024.0))
        } else {
            format!("{bytes} B")
        }
    }
}

/// Opaque handle describing a contiguous virtual allocation inside VRAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferHandle {
    pub id: u64,
    pub offset: usize,
    pub size: usize,
    pub kind: BufferKind,
}

#[derive(Debug, Clone)]
pub enum VramError {
    OutOfMemory { requested: usize, available: usize },
    InvalidHandle(u64),
    OutOfBounds { offset: usize, len: usize, capacity: usize },
    NotSlabBacked(u64),
    Misaligned { size: usize, elem_size: usize },
    OverlappingBuffers,
}

impl fmt::Display for VramError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VramError::OutOfMemory { requested, available } => write!(
                f,
                "VRAM out of memory: requested {requested} bytes, available {available} bytes"
            ),
            VramError::InvalidHandle(id) => write!(f, "invalid VRAM buffer handle {id}"),
            VramError::OutOfBounds {
                offset,
                len,
                capacity,
            } => write!(
                f,
                "VRAM out of bounds: offset {offset} + len {len} > buffer size {capacity}"
            ),
            VramError::NotSlabBacked(id) => {
                write!(f, "VRAM buffer handle {id} is paged, not a zero-copy slab")
            }
            VramError::Misaligned { size, elem_size } => write!(
                f,
                "VRAM buffer byte size {size} is not a multiple of element size {elem_size}"
            ),
            VramError::OverlappingBuffers => {
                write!(f, "mutable VRAM buffer handles must be distinct")
            }
        }
    }
}

impl std::error::Error for VramError {}

#[derive(Debug, Clone, Copy)]
struct FreeBlock {
    offset: usize,
    size: usize,
}

/// Hybrid virtual VRAM pool combining sparse 2 MiB demand-paged memory and
/// 64-byte aligned zero-copy slabs.
pub struct Vram {
    capacity: usize,
    pages: BTreeMap<usize, Box<[u8]>>,
    slabs: HashMap<u64, AlignedSlab>,
    free_blocks: Vec<FreeBlock>,
    live_allocs: Vec<(u64, usize, usize, BufferKind)>,
    next_id: u64,
    used_bytes: usize,
    slab_bytes: usize,
    peak_used_bytes: usize,
    peak_resident_bytes: usize,
    total_allocs: u64,
    total_frees: u64,
}

impl Vram {
    /// Creates a new sparse virtual VRAM pool of `capacity_bytes` bytes.
    pub fn new(capacity_bytes: usize) -> Self {
        Self {
            capacity: capacity_bytes,
            pages: BTreeMap::new(),
            slabs: HashMap::new(),
            free_blocks: vec![FreeBlock {
                offset: 0,
                size: capacity_bytes,
            }],
            live_allocs: Vec::new(),
            next_id: 1,
            used_bytes: 0,
            slab_bytes: 0,
            peak_used_bytes: 0,
            peak_resident_bytes: 0,
            total_allocs: 0,
            total_frees: 0,
        }
    }

    pub fn from_profile(profile: VramProfile) -> Self {
        Self::new(profile.bytes())
    }

    /// Total virtual VRAM capacity (e.g. 4 GiB or 8 GiB).
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Virtual bytes currently reserved by live buffer allocations.
    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    /// Remaining virtual bytes available for allocation.
    pub fn free_bytes(&self) -> usize {
        self.capacity.saturating_sub(self.used_bytes)
    }

    /// Physical host RAM currently committed by touched 2 MiB pages.
    pub fn paged_resident_bytes(&self) -> usize {
        self.pages.values().map(|p| p.len()).sum()
    }

    /// Physical host RAM currently backing zero-copy contiguous slabs.
    pub fn slab_resident_bytes(&self) -> usize {
        self.slab_bytes
    }

    /// Total physical host RAM currently committed (pages + zero-copy slabs).
    pub fn resident_bytes(&self) -> usize {
        self.paged_resident_bytes() + self.slab_bytes
    }

    /// Number of lazily-allocated 2 MiB backing pages currently resident in host RAM.
    pub fn resident_pages(&self) -> usize {
        self.pages.len()
    }

    /// Number of live zero-copy contiguous slabs.
    pub fn slab_count(&self) -> usize {
        self.slabs.len()
    }

    /// Total virtual 2 MiB pages spanned by this VRAM address space.
    pub fn total_pages(&self) -> usize {
        self.capacity.div_ceil(PAGE_SIZE)
    }

    pub fn alloc_count(&self) -> usize {
        self.live_allocs.len()
    }

    pub fn peak_used_bytes(&self) -> usize {
        self.peak_used_bytes
    }

    pub fn peak_resident_bytes(&self) -> usize {
        self.peak_resident_bytes
    }

    pub fn total_allocs(&self) -> u64 {
        self.total_allocs
    }

    pub fn total_frees(&self) -> u64 {
        self.total_frees
    }

    /// Returns free-space fragmentation in `[0.0, 1.0]` (`0.0` = one contiguous free block).
    pub fn fragmentation_ratio(&self) -> f32 {
        let total_free = self.free_bytes();
        if total_free == 0 || self.free_blocks.len() <= 1 {
            return 0.0;
        }
        let largest = self.free_blocks.iter().map(|b| b.size).max().unwrap_or(0);
        1.0 - (largest as f32 / total_free as f32)
    }

    /// Reserves `size` virtual bytes backed lazily by 2 MiB sparse pages.
    /// No host RAM is consumed until written.
    pub fn alloc(&mut self, size: usize, align: usize) -> Result<BufferHandle, VramError> {
        self.alloc_inner(size, align, BufferKind::Paged)
    }

    /// Reserves `size` virtual bytes backed immediately by a contiguous 64-byte aligned slab
    /// for zero-copy SIMD compute and rendering.
    pub fn alloc_slab(&mut self, size: usize) -> Result<BufferHandle, VramError> {
        self.alloc_inner(size, DEFAULT_ALIGN, BufferKind::Slab)
    }

    fn alloc_inner(
        &mut self,
        size: usize,
        align: usize,
        kind: BufferKind,
    ) -> Result<BufferHandle, VramError> {
        let align = align.max(1);
        let size = size.max(1);

        let mut chosen: Option<(usize, usize, usize)> = None;
        for (i, block) in self.free_blocks.iter().enumerate() {
            let aligned_start = align_up(block.offset, align);
            let padding = aligned_start.saturating_sub(block.offset);
            if block.size >= padding.saturating_add(size) {
                chosen = Some((i, aligned_start, padding));
                break;
            }
        }

        let Some((idx, aligned_start, padding)) = chosen else {
            return Err(VramError::OutOfMemory {
                requested: size,
                available: self.free_bytes(),
            });
        };

        let block = self.free_blocks.remove(idx);
        let end = aligned_start + size;
        let block_end = block.offset + block.size;

        if padding > 0 {
            self.free_blocks.push(FreeBlock {
                offset: block.offset,
                size: padding,
            });
        }
        if block_end > end {
            self.free_blocks.push(FreeBlock {
                offset: end,
                size: block_end - end,
            });
        }
        self.free_blocks.sort_by_key(|b| b.offset);

        let id = self.next_id;
        self.next_id += 1;
        self.live_allocs.push((id, aligned_start, size, kind));
        self.used_bytes += size;
        self.total_allocs += 1;
        if self.used_bytes > self.peak_used_bytes {
            self.peak_used_bytes = self.used_bytes;
        }

        match kind {
            BufferKind::Paged => {
                self.zero_if_resident(aligned_start, size);
            }
            BufferKind::Slab => {
                let slab = AlignedSlab::new(size);
                self.slab_bytes += slab.allocated_bytes();
                self.slabs.insert(id, slab);
            }
        }
        let resident = self.resident_bytes();
        if resident > self.peak_resident_bytes {
            self.peak_resident_bytes = resident;
        }

        Ok(BufferHandle {
            id,
            offset: aligned_start,
            size,
            kind,
        })
    }

    pub fn alloc_f32(&mut self, count: usize) -> Result<BufferHandle, VramError> {
        self.alloc(count.saturating_mul(4), DEFAULT_ALIGN)
    }

    pub fn alloc_f32_slab(&mut self, count: usize) -> Result<BufferHandle, VramError> {
        self.alloc_slab(count.saturating_mul(4))
    }

    pub fn alloc_f16(&mut self, count: usize) -> Result<BufferHandle, VramError> {
        self.alloc(count.saturating_mul(2), DEFAULT_ALIGN)
    }

    pub fn alloc_i8(&mut self, count: usize) -> Result<BufferHandle, VramError> {
        self.alloc(count, DEFAULT_ALIGN)
    }

    pub fn alloc_i8_slab(&mut self, count: usize) -> Result<BufferHandle, VramError> {
        self.alloc_slab(count)
    }

    pub fn alloc_u32(&mut self, count: usize) -> Result<BufferHandle, VramError> {
        self.alloc(count.saturating_mul(4), DEFAULT_ALIGN)
    }

    /// Borrows a slab-backed buffer as a zero-copy `&[f32]`.
    pub fn as_f32_slice(&self, handle: BufferHandle) -> Result<&[f32], VramError> {
        if handle.kind != BufferKind::Slab {
            return Err(VramError::NotSlabBacked(handle.id));
        }
        let slab = self
            .slabs
            .get(&handle.id)
            .ok_or(VramError::InvalidHandle(handle.id))?;
        slab.as_f32s()
    }

    /// Borrows a slab-backed buffer as a zero-copy `&mut [f32]`.
    pub fn as_f32_slice_mut(&mut self, handle: BufferHandle) -> Result<&mut [f32], VramError> {
        if handle.kind != BufferKind::Slab {
            return Err(VramError::NotSlabBacked(handle.id));
        }
        let slab = self
            .slabs
            .get_mut(&handle.id)
            .ok_or(VramError::InvalidHandle(handle.id))?;
        slab.as_f32s_mut()
    }

    /// Borrows a slab-backed buffer as a zero-copy `&[i8]`.
    pub fn as_i8_slice(&self, handle: BufferHandle) -> Result<&[i8], VramError> {
        if handle.kind != BufferKind::Slab {
            return Err(VramError::NotSlabBacked(handle.id));
        }
        let slab = self
            .slabs
            .get(&handle.id)
            .ok_or(VramError::InvalidHandle(handle.id))?;
        Ok(slab.as_i8s())
    }

    /// Borrows two distinct slab-backed buffers mutably for zero-copy rendering or copy ops.
    pub(crate) fn disjoint_slab_bytes_mut(
        &mut self,
        a: BufferHandle,
        b: BufferHandle,
    ) -> Result<(&mut [u8], &mut [u8]), VramError> {
        if a.kind != BufferKind::Slab {
            return Err(VramError::NotSlabBacked(a.id));
        }
        if b.kind != BufferKind::Slab {
            return Err(VramError::NotSlabBacked(b.id));
        }
        if a.id == b.id {
            return Err(VramError::OverlappingBuffers);
        }
        let [sa, sb] = self.slabs.get_disjoint_mut([&a.id, &b.id]);
        let sa = sa.ok_or(VramError::InvalidHandle(a.id))?;
        let sb = sb.ok_or(VramError::InvalidHandle(b.id))?;
        Ok((sa.as_bytes_mut(), sb.as_bytes_mut()))
    }

    /// Borrows 3 read-only slabs and 1 distinct mutable output slab (zero-copy `VecFma`).
    pub(crate) fn vec_fma_slabs_mut(
        &mut self,
        a: BufferHandle,
        b: BufferHandle,
        c: BufferHandle,
        out: BufferHandle,
    ) -> Result<(&[f32], &[f32], &[f32], &mut [f32]), VramError> {
        for h in [a, b, c, out] {
            if h.kind != BufferKind::Slab {
                return Err(VramError::NotSlabBacked(h.id));
            }
        }
        if out.id == a.id || out.id == b.id || out.id == c.id {
            return Err(VramError::OverlappingBuffers);
        }
        let sa = self.slabs.get(&a.id).ok_or(VramError::InvalidHandle(a.id))?;
        let sb = self.slabs.get(&b.id).ok_or(VramError::InvalidHandle(b.id))?;
        let sc = self.slabs.get(&c.id).ok_or(VramError::InvalidHandle(c.id))?;
        let so = self
            .slabs
            .get(&out.id)
            .ok_or(VramError::InvalidHandle(out.id))?;
        // Validate alignment before creating disjoint raw slices.
        let _ = sa.as_f32s()?;
        let _ = sb.as_f32s()?;
        let _ = sc.as_f32s()?;
        let out_len = so.as_f32s()?.len();
        let a_ptr = sa.lines.as_ptr() as *const f32;
        let a_len = sa.byte_len / 4;
        let b_ptr = sb.lines.as_ptr() as *const f32;
        let b_len = sb.byte_len / 4;
        let c_ptr = sc.lines.as_ptr() as *const f32;
        let c_len = sc.byte_len / 4;
        let so_mut = self
            .slabs
            .get_mut(&out.id)
            .ok_or(VramError::InvalidHandle(out.id))?;
        let o_ptr = so_mut.lines.as_mut_ptr() as *mut f32;
        // SAFETY: `out.id` is verified distinct from `a.id`, `b.id`, and `c.id`. Each slab owns
        // a separate heap `Vec<CacheLine>`, so mutating `out` cannot invalidate or alias `a/b/c`.
        unsafe {
            Ok((
                std::slice::from_raw_parts(a_ptr, a_len),
                std::slice::from_raw_parts(b_ptr, b_len),
                std::slice::from_raw_parts(c_ptr, c_len),
                std::slice::from_raw_parts_mut(o_ptr, out_len),
            ))
        }
    }

    /// Borrows 2 read-only `f32` slabs and 1 distinct mutable output `f32` slab (`MatMulF32`).
    pub(crate) fn matmul_f32_slabs_mut(
        &mut self,
        a: BufferHandle,
        b: BufferHandle,
        c: BufferHandle,
    ) -> Result<(&[f32], &[f32], &mut [f32]), VramError> {
        for h in [a, b, c] {
            if h.kind != BufferKind::Slab {
                return Err(VramError::NotSlabBacked(h.id));
            }
        }
        if c.id == a.id || c.id == b.id {
            return Err(VramError::OverlappingBuffers);
        }
        let sa = self.slabs.get(&a.id).ok_or(VramError::InvalidHandle(a.id))?;
        let sb = self.slabs.get(&b.id).ok_or(VramError::InvalidHandle(b.id))?;
        let sc = self.slabs.get(&c.id).ok_or(VramError::InvalidHandle(c.id))?;
        let a_len = sa.as_f32s()?.len();
        let b_len = sb.as_f32s()?.len();
        let c_len = sc.as_f32s()?.len();
        let a_ptr = sa.lines.as_ptr() as *const f32;
        let b_ptr = sb.lines.as_ptr() as *const f32;
        let sc_mut = self
            .slabs
            .get_mut(&c.id)
            .ok_or(VramError::InvalidHandle(c.id))?;
        let c_ptr = sc_mut.lines.as_mut_ptr() as *mut f32;
        // SAFETY: `c.id` is distinct from `a.id` and `b.id`, each with its own heap allocation.
        unsafe {
            Ok((
                std::slice::from_raw_parts(a_ptr, a_len),
                std::slice::from_raw_parts(b_ptr, b_len),
                std::slice::from_raw_parts_mut(c_ptr, c_len),
            ))
        }
    }

    /// Borrows 2 read-only `i8` slabs and 1 distinct mutable output `f32` slab (`MatMulQ8`).
    pub(crate) fn matmul_q8_slabs_mut(
        &mut self,
        a: BufferHandle,
        b: BufferHandle,
        c: BufferHandle,
    ) -> Result<(&[i8], &[i8], &mut [f32]), VramError> {
        for h in [a, b, c] {
            if h.kind != BufferKind::Slab {
                return Err(VramError::NotSlabBacked(h.id));
            }
        }
        if c.id == a.id || c.id == b.id {
            return Err(VramError::OverlappingBuffers);
        }
        let sa = self.slabs.get(&a.id).ok_or(VramError::InvalidHandle(a.id))?;
        let sb = self.slabs.get(&b.id).ok_or(VramError::InvalidHandle(b.id))?;
        let sc = self.slabs.get(&c.id).ok_or(VramError::InvalidHandle(c.id))?;
        let a_len = sa.byte_len;
        let b_len = sb.byte_len;
        let c_len = sc.as_f32s()?.len();
        let a_ptr = sa.lines.as_ptr() as *const i8;
        let b_ptr = sb.lines.as_ptr() as *const i8;
        let sc_mut = self
            .slabs
            .get_mut(&c.id)
            .ok_or(VramError::InvalidHandle(c.id))?;
        let c_ptr = sc_mut.lines.as_mut_ptr() as *mut f32;
        // SAFETY: `c.id` is distinct from `a.id` and `b.id`, each with its own heap allocation.
        unsafe {
            Ok((
                std::slice::from_raw_parts(a_ptr, a_len),
                std::slice::from_raw_parts(b_ptr, b_len),
                std::slice::from_raw_parts_mut(c_ptr, c_len),
            ))
        }
    }

    /// Frees a buffer handle, coalesces adjacent free regions, and reclaims backing RAM.
    pub fn free(&mut self, handle: BufferHandle) -> Result<(), VramError> {
        let Some(pos) = self.live_allocs.iter().position(|&(id, off, sz, kind)| {
            id == handle.id && off == handle.offset && sz == handle.size && kind == handle.kind
        }) else {
            return Err(VramError::InvalidHandle(handle.id));
        };

        let (id, offset, size, kind) = self.live_allocs.remove(pos);
        self.used_bytes -= size;
        self.total_frees += 1;
        self.free_blocks.push(FreeBlock { offset, size });
        self.free_blocks.sort_by_key(|b| b.offset);

        let mut merged: Vec<FreeBlock> = Vec::with_capacity(self.free_blocks.len());
        for block in self.free_blocks.drain(..) {
            if let Some(last) = merged.last_mut()
                && last.offset + last.size == block.offset
            {
                last.size += block.size;
                continue;
            }
            merged.push(block);
        }
        self.free_blocks = merged;

        match kind {
            BufferKind::Paged => {
                self.reclaim_free_pages(offset, size);
            }
            BufferKind::Slab => {
                if let Some(slab) = self.slabs.remove(&id) {
                    self.slab_bytes -= slab.allocated_bytes();
                }
            }
        }
        Ok(())
    }

    pub fn write_bytes(
        &mut self,
        handle: BufferHandle,
        offset: usize,
        src: &[u8],
    ) -> Result<(), VramError> {
        self.check_range(handle, offset, src.len())?;
        if handle.kind == BufferKind::Slab {
            let slab = self
                .slabs
                .get_mut(&handle.id)
                .ok_or(VramError::InvalidHandle(handle.id))?;
            slab.as_bytes_mut()[offset..offset + src.len()].copy_from_slice(src);
            return Ok(());
        }
        self.write_abs(handle.offset + offset, src);
        Ok(())
    }

    pub fn read_bytes(
        &self,
        handle: BufferHandle,
        offset: usize,
        len: usize,
    ) -> Result<Vec<u8>, VramError> {
        self.check_range(handle, offset, len)?;
        if handle.kind == BufferKind::Slab {
            let slab = self
                .slabs
                .get(&handle.id)
                .ok_or(VramError::InvalidHandle(handle.id))?;
            return Ok(slab.as_bytes()[offset..offset + len].to_vec());
        }
        let mut out = vec![0u8; len];
        self.read_abs(handle.offset + offset, &mut out);
        Ok(out)
    }

    pub fn write_f32s(&mut self, handle: BufferHandle, values: &[f32]) -> Result<(), VramError> {
        let byte_len = values.len() * 4;
        self.check_range(handle, 0, byte_len)?;
        if handle.kind == BufferKind::Slab {
            let slab = self
                .slabs
                .get_mut(&handle.id)
                .ok_or(VramError::InvalidHandle(handle.id))?;
            slab.as_f32s_mut()?[..values.len()].copy_from_slice(values);
            return Ok(());
        }
        let mut abs = handle.offset;
        let mut idx = 0usize;
        while idx < values.len() {
            let page_idx = abs / PAGE_SIZE;
            let page_off = abs % PAGE_SIZE;
            let page_len = self.page_len(page_idx);
            let avail_bytes = page_len - page_off;
            let fits_aligned = avail_bytes / 4;
            if fits_aligned > 0 && page_off % 4 == 0 {
                let take = fits_aligned.min(values.len() - idx);
                let page = self.ensure_page(page_idx);
                let mut dst = &mut page[page_off..page_off + take * 4];
                for &v in &values[idx..idx + take] {
                    dst[..4].copy_from_slice(&v.to_le_bytes());
                    dst = &mut dst[4..];
                }
                idx += take;
                abs += take * 4;
            } else {
                self.write_abs(abs, &values[idx].to_le_bytes());
                idx += 1;
                abs += 4;
            }
        }
        Ok(())
    }

    pub fn read_f32s(&self, handle: BufferHandle, count: usize) -> Result<Vec<f32>, VramError> {
        let byte_len = count * 4;
        self.check_range(handle, 0, byte_len)?;
        if handle.kind == BufferKind::Slab {
            let slab = self
                .slabs
                .get(&handle.id)
                .ok_or(VramError::InvalidHandle(handle.id))?;
            return Ok(slab.as_f32s()?[..count].to_vec());
        }
        let mut out = vec![0.0f32; count];
        self.read_f32s_into(handle, 0, &mut out)?;
        Ok(out)
    }

    pub fn read_f32s_into(
        &self,
        handle: BufferHandle,
        elem_offset: usize,
        out: &mut [f32],
    ) -> Result<(), VramError> {
        let byte_off = elem_offset * 4;
        let byte_len = out.len() * 4;
        self.check_range(handle, byte_off, byte_len)?;
        if handle.kind == BufferKind::Slab {
            let slab = self
                .slabs
                .get(&handle.id)
                .ok_or(VramError::InvalidHandle(handle.id))?;
            out.copy_from_slice(&slab.as_f32s()?[elem_offset..elem_offset + out.len()]);
            return Ok(());
        }
        let mut abs = handle.offset + byte_off;
        let mut idx = 0usize;
        while idx < out.len() {
            let page_idx = abs / PAGE_SIZE;
            let page_off = abs % PAGE_SIZE;
            let page_len = self.page_len(page_idx);
            let avail_bytes = page_len - page_off;
            let fits_aligned = avail_bytes / 4;
            if fits_aligned > 0 && page_off % 4 == 0 {
                let take = fits_aligned.min(out.len() - idx);
                if let Some(page) = self.pages.get(&page_idx) {
                    let src = &page[page_off..page_off + take * 4];
                    for (dst, chunk) in out[idx..idx + take].iter_mut().zip(src.chunks_exact(4)) {
                        *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    }
                } else {
                    out[idx..idx + take].fill(0.0);
                }
                idx += take;
                abs += take * 4;
            } else {
                let mut tmp = [0u8; 4];
                self.read_abs(abs, &mut tmp);
                out[idx] = f32::from_le_bytes(tmp);
                idx += 1;
                abs += 4;
            }
        }
        Ok(())
    }

    /// Writes `f32` values compressed to IEEE-754 `f16` (2x smaller VRAM footprint).
    pub fn write_f16s_from_f32(
        &mut self,
        handle: BufferHandle,
        values: &[f32],
    ) -> Result<(), VramError> {
        let mut bytes = Vec::with_capacity(values.len() * 2);
        for &v in values {
            bytes.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
        self.write_bytes(handle, 0, &bytes)
    }

    /// Reads `f16` values from VRAM and expands them to `f32`.
    pub fn read_f16s_as_f32(
        &self,
        handle: BufferHandle,
        count: usize,
    ) -> Result<Vec<f32>, VramError> {
        let bytes = self.read_bytes(handle, 0, count * 2)?;
        Ok(bytes
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect())
    }

    pub fn write_i8s(&mut self, handle: BufferHandle, values: &[i8]) -> Result<(), VramError> {
        self.check_range(handle, 0, values.len())?;
        if handle.kind == BufferKind::Slab {
            let slab = self
                .slabs
                .get_mut(&handle.id)
                .ok_or(VramError::InvalidHandle(handle.id))?;
            slab.as_i8s_mut()[..values.len()].copy_from_slice(values);
            return Ok(());
        }
        let bytes: Vec<u8> = values.iter().map(|&v| v as u8).collect();
        self.write_bytes(handle, 0, &bytes)
    }

    pub fn read_i8s(&self, handle: BufferHandle, count: usize) -> Result<Vec<i8>, VramError> {
        self.check_range(handle, 0, count)?;
        if handle.kind == BufferKind::Slab {
            let slab = self
                .slabs
                .get(&handle.id)
                .ok_or(VramError::InvalidHandle(handle.id))?;
            return Ok(slab.as_i8s()[..count].to_vec());
        }
        let bytes = self.read_bytes(handle, 0, count)?;
        Ok(bytes.into_iter().map(|b| b as i8).collect())
    }

    pub fn write_u32s(&mut self, handle: BufferHandle, values: &[u32]) -> Result<(), VramError> {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.write_bytes(handle, 0, &bytes)
    }

    pub fn read_u32s(&self, handle: BufferHandle, count: usize) -> Result<Vec<u32>, VramError> {
        let bytes = self.read_bytes(handle, 0, count * 4)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    pub fn fill_bytes(&mut self, handle: BufferHandle, pattern: &[u8]) -> Result<(), VramError> {
        self.check_range(handle, 0, handle.size)?;
        if pattern.is_empty() {
            return Ok(());
        }
        if handle.kind == BufferKind::Slab {
            let slab = self
                .slabs
                .get_mut(&handle.id)
                .ok_or(VramError::InvalidHandle(handle.id))?;
            let dst = slab.as_bytes_mut();
            fill_slice_pattern(dst, pattern, 0);
            return Ok(());
        }
        let mut abs = handle.offset;
        let end = handle.offset + handle.size;
        let mut pat_pos = 0usize;
        while abs < end {
            let page_idx = abs / PAGE_SIZE;
            let page_off = abs % PAGE_SIZE;
            let take = (self.page_len(page_idx) - page_off).min(end - abs);
            let page = self.ensure_page(page_idx);
            let dst = &mut page[page_off..page_off + take];
            pat_pos = fill_slice_pattern(dst, pattern, pat_pos);
            abs += take;
        }
        Ok(())
    }

    pub fn copy_buffer(
        &mut self,
        src: BufferHandle,
        dst: BufferHandle,
        len: usize,
    ) -> Result<(), VramError> {
        self.check_range(src, 0, len)?;
        self.check_range(dst, 0, len)?;
        if src.kind == BufferKind::Slab && dst.kind == BufferKind::Slab && src.id != dst.id {
            let (s_bytes, d_bytes) = self.disjoint_slab_bytes_mut(src, dst)?;
            d_bytes[..len].copy_from_slice(&s_bytes[..len]);
            return Ok(());
        }
        let data = self.read_bytes(src, 0, len)?;
        self.write_bytes(dst, 0, &data)
    }

    fn write_abs(&mut self, mut abs: usize, mut src: &[u8]) {
        while !src.is_empty() {
            let page_idx = abs / PAGE_SIZE;
            let page_off = abs % PAGE_SIZE;
            let take = (self.page_len(page_idx) - page_off).min(src.len());
            let page = self.ensure_page(page_idx);
            page[page_off..page_off + take].copy_from_slice(&src[..take]);
            abs += take;
            src = &src[take..];
        }
    }

    fn read_abs(&self, mut abs: usize, mut dst: &mut [u8]) {
        while !dst.is_empty() {
            let page_idx = abs / PAGE_SIZE;
            let page_off = abs % PAGE_SIZE;
            let take = (self.page_len(page_idx) - page_off).min(dst.len());
            if let Some(page) = self.pages.get(&page_idx) {
                dst[..take].copy_from_slice(&page[page_off..page_off + take]);
            } else {
                dst[..take].fill(0);
            }
            abs += take;
            dst = &mut dst[take..];
        }
    }

    fn zero_if_resident(&mut self, mut abs: usize, mut len: usize) {
        while len > 0 {
            let page_idx = abs / PAGE_SIZE;
            let page_off = abs % PAGE_SIZE;
            let take = (self.page_len(page_idx) - page_off).min(len);
            if let Some(page) = self.pages.get_mut(&page_idx) {
                page[page_off..page_off + take].fill(0);
            }
            abs += take;
            len -= take;
        }
    }

    fn reclaim_free_pages(&mut self, offset: usize, size: usize) {
        let first_page = offset / PAGE_SIZE;
        let last_page = (offset + size.saturating_sub(1)) / PAGE_SIZE;
        for page_idx in first_page..=last_page {
            let page_start = page_idx * PAGE_SIZE;
            let page_end = page_start + self.page_len(page_idx);
            let still_used = self.live_allocs.iter().any(|&(_, a_off, a_sz, kind)| {
                kind == BufferKind::Paged && {
                    let a_end = a_off + a_sz;
                    a_off < page_end && a_end > page_start
                }
            });
            if !still_used {
                self.pages.remove(&page_idx);
            }
        }
    }

    fn page_len(&self, page_idx: usize) -> usize {
        let start = page_idx * PAGE_SIZE;
        self.capacity.saturating_sub(start).min(PAGE_SIZE)
    }

    fn ensure_page(&mut self, page_idx: usize) -> &mut Box<[u8]> {
        let len = self.page_len(page_idx);
        self.pages
            .entry(page_idx)
            .or_insert_with(|| vec![0u8; len].into_boxed_slice())
    }

    fn check_range(
        &self,
        handle: BufferHandle,
        offset: usize,
        len: usize,
    ) -> Result<(), VramError> {
        if offset.checked_add(len).is_none_or(|end| end > handle.size) {
            return Err(VramError::OutOfBounds {
                offset,
                len,
                capacity: handle.size,
            });
        }
        if handle
            .offset
            .checked_add(handle.size)
            .is_none_or(|end| end > self.capacity)
        {
            return Err(VramError::InvalidHandle(handle.id));
        }
        Ok(())
    }
}

fn fill_slice_pattern(dst: &mut [u8], pattern: &[u8], mut pat_pos: usize) -> usize {
    if pattern.len() == 4 && pat_pos % 4 == 0 {
        let mut chunks = dst.chunks_exact_mut(4);
        for chunk in &mut chunks {
            chunk.copy_from_slice(pattern);
        }
        for b in chunks.into_remainder() {
            *b = pattern[pat_pos % 4];
            pat_pos += 1;
        }
        pat_pos
    } else {
        for b in dst.iter_mut() {
            *b = pattern[pat_pos % pattern.len()];
            pat_pos += 1;
        }
        pat_pos
    }
}

fn align_up(value: usize, align: usize) -> usize {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}
