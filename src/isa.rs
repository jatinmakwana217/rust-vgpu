//! Register-based SIMT compute shader ISA and workgroup execution engine.
//!
//! Each thread has:
//! - 16 `f32` registers (`f0..f15`)
//! - 8 `u32` integer/index registers (`u0..u7`)
//! - Built-in thread/workgroup IDs (`GlobalIdX`, `LocalIdX`, `BlockIdX`, `BlockDimX`, `GridDimX`)
//!
//! Threads within a workgroup share `shared: Vec<f32>` and synchronize at `Instruction::Barrier`.

use std::sync::atomic::{AtomicU32, Ordering};

pub const NUM_F_REGS: usize = 16;
pub const NUM_U_REGS: usize = 8;
pub const MAX_BINDINGS: usize = 8;

/// Built-in SIMT coordinate registers readable via `ReadBuiltin`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Builtin {
    GlobalIdX,
    LocalIdX,
    BlockIdX,
    BlockDimX,
    GridDimX,
}

/// Shader bytecode instruction set.
#[derive(Debug, Clone)]
pub enum Instruction {
    // Immediate & register moves
    MovImmF { dst: u8, val: f32 },
    MovImmU { dst: u8, val: u32 },
    MovF { dst: u8, src: u8 },
    MovU { dst: u8, src: u8 },
    ReadBuiltin { dst_u: u8, builtin: Builtin },

    // Conversions
    UtoF { dst_f: u8, src_u: u8 },
    FtoU { dst_u: u8, src_f: u8 },

    // Global VRAM access (indices are in f32 elements, not bytes)
    LoadF32 { dst_f: u8, buf: u8, idx_u: u8 },
    StoreF32 { buf: u8, idx_u: u8, src_f: u8 },

    // Workgroup shared memory access
    LoadShared { dst_f: u8, idx_u: u8 },
    StoreShared { idx_u: u8, src_f: u8 },

    // Workgroup barrier: all active threads wait until every thread in the block reaches here.
    Barrier,

    // Unsigned integer ALU
    UAdd { dst: u8, a: u8, b: u8 },
    USub { dst: u8, a: u8, b: u8 },
    UMul { dst: u8, a: u8, b: u8 },
    UDiv { dst: u8, a: u8, b: u8 },
    URem { dst: u8, a: u8, b: u8 },
    UShr { dst: u8, a: u8, b: u8 },
    UShl { dst: u8, a: u8, b: u8 },
    UAnd { dst: u8, a: u8, b: u8 },

    // Floating-point ALU
    FAdd { dst: u8, a: u8, b: u8 },
    FSub { dst: u8, a: u8, b: u8 },
    FMul { dst: u8, a: u8, b: u8 },
    FDiv { dst: u8, a: u8, b: u8 },
    FFma { dst: u8, a: u8, b: u8, c: u8 },
    FNeg { dst: u8, src: u8 },
    FAbs { dst: u8, src: u8 },
    FSqrt { dst: u8, src: u8 },
    FMin { dst: u8, a: u8, b: u8 },
    FMax { dst: u8, a: u8, b: u8 },
    FSin { dst: u8, src: u8 },
    FCos { dst: u8, src: u8 },

    // Control flow
    Jump { target: usize },
    BranchIfLtU { a: u8, b: u8, target: usize },
    BranchIfGeU { a: u8, b: u8, target: usize },
    BranchIfEqU { a: u8, b: u8, target: usize },
    BranchIfNeU { a: u8, b: u8, target: usize },

    /// Terminates execution for the current thread.
    Halt,
}

/// Compiled compute shader program.
#[derive(Debug, Clone)]
pub struct ShaderProgram {
    pub name: String,
    pub code: Vec<Instruction>,
}

impl ShaderProgram {
    pub fn new(name: impl Into<String>, code: Vec<Instruction>) -> Self {
        Self {
            name: name.into(),
            code,
        }
    }
}

/// Descriptor pointing to a buffer slice inside the compact atomic dispatch mirror.
#[derive(Debug, Clone, Copy)]
pub struct Binding {
    pub word_base: usize,
    pub word_len: usize,
}

/// Per-thread register file and execution state.
#[derive(Clone)]
struct ThreadState {
    pc: usize,
    f: [f32; NUM_F_REGS],
    u: [u32; NUM_U_REGS],
    local_id: u32,
    global_id: u32,
    halted: bool,
    at_barrier: bool,
}

impl ThreadState {
    fn new(block_id: u32, block_dim: u32, local_id: u32) -> Self {
        Self {
            pc: 0,
            f: [0.0; NUM_F_REGS],
            u: [0; NUM_U_REGS],
            local_id,
            global_id: block_id * block_dim + local_id,
            halted: false,
            at_barrier: false,
        }
    }
}

/// Executes a single workgroup against global VRAM using atomic `u32` words for lock-free
/// parallel writes from multiple virtual SMs (safe even when workgroups access disjoint indices).
pub(crate) fn execute_workgroup(
    program: &ShaderProgram,
    vram_words: &[AtomicU32],
    bindings: &[Binding],
    block_id: u32,
    block_dim: u32,
    grid_dim: u32,
    shared_floats: usize,
) -> Result<u64, String> {
    let mut threads: Vec<ThreadState> = (0..block_dim)
        .map(|lid| ThreadState::new(block_id, block_dim, lid))
        .collect();
    let mut shared = vec![0.0f32; shared_floats];
    let mut instructions_run: u64 = 0;
    let max_steps_per_thread: usize = 100_000;
    let mut thread_steps = vec![0usize; block_dim as usize];

    loop {
        let mut any_waiting_barrier = false;
        let mut any_alive = false;

        for (tid, t) in threads.iter_mut().enumerate() {
            if t.halted {
                continue;
            }
            any_alive = true;
            if t.at_barrier {
                any_waiting_barrier = true;
                continue;
            }

            while !t.halted && !t.at_barrier {
                if thread_steps[tid] >= max_steps_per_thread {
                    return Err(format!(
                        "shader '{}' exceeded step limit ({max_steps_per_thread}) on thread {}",
                        program.name, t.global_id
                    ));
                }
                let Some(inst) = program.code.get(t.pc) else {
                    t.halted = true;
                    break;
                };
                t.pc += 1;
                thread_steps[tid] += 1;
                instructions_run += 1;

                match *inst {
                    Instruction::MovImmF { dst, val } => t.f[dst as usize] = val,
                    Instruction::MovImmU { dst, val } => t.u[dst as usize] = val,
                    Instruction::MovF { dst, src } => t.f[dst as usize] = t.f[src as usize],
                    Instruction::MovU { dst, src } => t.u[dst as usize] = t.u[src as usize],
                    Instruction::ReadBuiltin { dst_u, builtin } => {
                        t.u[dst_u as usize] = match builtin {
                            Builtin::GlobalIdX => t.global_id,
                            Builtin::LocalIdX => t.local_id,
                            Builtin::BlockIdX => block_id,
                            Builtin::BlockDimX => block_dim,
                            Builtin::GridDimX => grid_dim,
                        };
                    }
                    Instruction::UtoF { dst_f, src_u } => {
                        t.f[dst_f as usize] = t.u[src_u as usize] as f32;
                    }
                    Instruction::FtoU { dst_u, src_f } => {
                        t.u[dst_u as usize] = t.f[src_f as usize].max(0.0) as u32;
                    }
                    Instruction::LoadF32 { dst_f, buf, idx_u } => {
                        let word_idx = resolve_word_index(bindings, buf, t.u[idx_u as usize])?;
                        let bits = vram_words[word_idx].load(Ordering::Relaxed);
                        t.f[dst_f as usize] = f32::from_bits(bits);
                    }
                    Instruction::StoreF32 { buf, idx_u, src_f } => {
                        let word_idx = resolve_word_index(bindings, buf, t.u[idx_u as usize])?;
                        let bits = t.f[src_f as usize].to_bits();
                        vram_words[word_idx].store(bits, Ordering::Relaxed);
                    }
                    Instruction::LoadShared { dst_f, idx_u } => {
                        let idx = t.u[idx_u as usize] as usize;
                        let val = *shared
                            .get(idx)
                            .ok_or_else(|| format!("shared memory load out of bounds: {idx}"))?;
                        t.f[dst_f as usize] = val;
                    }
                    Instruction::StoreShared { idx_u, src_f } => {
                        let idx = t.u[idx_u as usize] as usize;
                        let slot = shared
                            .get_mut(idx)
                            .ok_or_else(|| format!("shared memory store out of bounds: {idx}"))?;
                        *slot = t.f[src_f as usize];
                    }
                    Instruction::Barrier => {
                        t.at_barrier = true;
                        any_waiting_barrier = true;
                    }
                    Instruction::UAdd { dst, a, b } => {
                        t.u[dst as usize] = t.u[a as usize].wrapping_add(t.u[b as usize]);
                    }
                    Instruction::USub { dst, a, b } => {
                        t.u[dst as usize] = t.u[a as usize].wrapping_sub(t.u[b as usize]);
                    }
                    Instruction::UMul { dst, a, b } => {
                        t.u[dst as usize] = t.u[a as usize].wrapping_mul(t.u[b as usize]);
                    }
                    Instruction::UDiv { dst, a, b } => {
                        let rhs = t.u[b as usize];
                        t.u[dst as usize] = if rhs == 0 { 0 } else { t.u[a as usize] / rhs };
                    }
                    Instruction::URem { dst, a, b } => {
                        let rhs = t.u[b as usize];
                        t.u[dst as usize] = if rhs == 0 { 0 } else { t.u[a as usize] % rhs };
                    }
                    Instruction::UShr { dst, a, b } => {
                        t.u[dst as usize] = t.u[a as usize] >> (t.u[b as usize] & 31);
                    }
                    Instruction::UShl { dst, a, b } => {
                        t.u[dst as usize] = t.u[a as usize] << (t.u[b as usize] & 31);
                    }
                    Instruction::UAnd { dst, a, b } => {
                        t.u[dst as usize] = t.u[a as usize] & t.u[b as usize];
                    }
                    Instruction::FAdd { dst, a, b } => {
                        t.f[dst as usize] = t.f[a as usize] + t.f[b as usize];
                    }
                    Instruction::FSub { dst, a, b } => {
                        t.f[dst as usize] = t.f[a as usize] - t.f[b as usize];
                    }
                    Instruction::FMul { dst, a, b } => {
                        t.f[dst as usize] = t.f[a as usize] * t.f[b as usize];
                    }
                    Instruction::FDiv { dst, a, b } => {
                        t.f[dst as usize] = t.f[a as usize] / t.f[b as usize];
                    }
                    Instruction::FFma { dst, a, b, c } => {
                        t.f[dst as usize] = t.f[a as usize].mul_add(t.f[b as usize], t.f[c as usize]);
                    }
                    Instruction::FNeg { dst, src } => t.f[dst as usize] = -t.f[src as usize],
                    Instruction::FAbs { dst, src } => t.f[dst as usize] = t.f[src as usize].abs(),
                    Instruction::FSqrt { dst, src } => t.f[dst as usize] = t.f[src as usize].sqrt(),
                    Instruction::FMin { dst, a, b } => {
                        t.f[dst as usize] = t.f[a as usize].min(t.f[b as usize]);
                    }
                    Instruction::FMax { dst, a, b } => {
                        t.f[dst as usize] = t.f[a as usize].max(t.f[b as usize]);
                    }
                    Instruction::FSin { dst, src } => t.f[dst as usize] = t.f[src as usize].sin(),
                    Instruction::FCos { dst, src } => t.f[dst as usize] = t.f[src as usize].cos(),
                    Instruction::Jump { target } => t.pc = target,
                    Instruction::BranchIfLtU { a, b, target } => {
                        if t.u[a as usize] < t.u[b as usize] {
                            t.pc = target;
                        }
                    }
                    Instruction::BranchIfGeU { a, b, target } => {
                        if t.u[a as usize] >= t.u[b as usize] {
                            t.pc = target;
                        }
                    }
                    Instruction::BranchIfEqU { a, b, target } => {
                        if t.u[a as usize] == t.u[b as usize] {
                            t.pc = target;
                        }
                    }
                    Instruction::BranchIfNeU { a, b, target } => {
                        if t.u[a as usize] != t.u[b as usize] {
                            t.pc = target;
                        }
                    }
                    Instruction::Halt => t.halted = true,
                }
            }
        }

        if !any_alive {
            break;
        }
        if any_waiting_barrier {
            // Release all threads waiting at the barrier for the next phase.
            for t in &mut threads {
                t.at_barrier = false;
            }
        }
    }

    Ok(instructions_run)
}

fn resolve_word_index(bindings: &[Binding], buf: u8, elem_idx: u32) -> Result<usize, String> {
    let binding = bindings
        .get(buf as usize)
        .ok_or_else(|| format!("unbound shader buffer slot {buf}"))?;
    let idx = elem_idx as usize;
    if idx >= binding.word_len {
        return Err(format!(
            "shader buffer[{buf}] access out of bounds: elem {elem_idx} >= len {}",
            binding.word_len
        ));
    }
    Ok(binding.word_base + idx)
}
