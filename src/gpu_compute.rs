#![allow(dead_code)]

use std::borrow::Cow;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicI8, Ordering};
use std::sync::Arc;
use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;

use crate::cell::{BondRow, Cell, Food};
use crate::constants::*;
use crate::genome::CellType;
use crate::spatial_grid::{MAX_HASH_BUCKETS, MIN_HASH_BUCKETS};

pub const FLAG_DEAD: u32 = 1 << 0;
pub const FLAG_SPECIAL: u32 = 1 << 1;
pub const FLAG_CILIO: u32 = 1 << 2;
pub const FLAG_GAMETE: u32 = 1 << 3;
pub const FLAG_LIPASE_SEC: u32 = 1 << 4;
pub const FLAG_PHAGO_HUNGRY: u32 = 1 << 5;
pub const FLAG_KER_DIRECT: u32 = 1 << 6;
pub const FLAG_HAS_BONDS: u32 = 1 << 7;
pub const FLAG_LIPO: u32 = 1 << 8;
pub const FLAG_SECRO_PROT: u32 = 1 << 9;
pub const FLAG_SECRO_SIG: u32 = 1 << 10;
pub const FLAG_VIRO: u32 = 1 << 11;
pub const FLAG_OTHER_SPECIAL: u32 = 1 << 12;
pub const FLAG_IS_SECRO1: u32 = 1 << 13;
pub const FLAG_IS_SECRO2: u32 = 1 << 14;
const PACK_PAR_THRESHOLD: usize = 4_096;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ComputeMode {
    #[default]
    Cpu,
    GpuAccelerated,
}

impl ComputeMode {
    pub fn label(self) -> &'static str {
        match self { ComputeMode::Cpu => "CPU", ComputeMode::GpuAccelerated => "GPU Accelerated" }
    }
    pub fn as_key(self) -> &'static str {
        match self { ComputeMode::Cpu => "cpu", ComputeMode::GpuAccelerated => "gpu_accelerated" }
    }
    pub fn from_key(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "gpu" | "gpu_accelerated" | "gpuaccelerated" | "hybrid" | "accelerated" | "1" | "true" => ComputeMode::GpuAccelerated,
            _ => ComputeMode::Cpu,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuParams {
    pub cell_count: u32, pub food_count: u32, pub grid_mask: u32, pub max_neighbor_checks: u32,
    pub dt: f32, pub inv_cell_size: f32, pub food_decay: f32, pub pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuHybridCell {
    pub x: f32, pub y: f32, pub radius: f32, pub stiffness: f32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuForceOut { pub fx: f32, pub fy: f32, pub needs_cpu_contacts: u32 }

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuHybridFood {
    pub x: f32, pub y: f32, pub mass: f32, pub coating: f32,
    pub toxicity: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuFoodOut { pub eater_idx: i32, pub new_mass: f32, pub coating: f32, pub toxicity: f32 }

const _: () = assert!(std::mem::size_of::<GpuParams>() == 32 && std::mem::align_of::<GpuParams>() == 4);
const _: () = assert!(std::mem::size_of::<GpuHybridCell>() == 20 && std::mem::align_of::<GpuHybridCell>() == 4);
const _: () = assert!(std::mem::size_of::<GpuForceOut>() == 12 && std::mem::align_of::<GpuForceOut>() == 4);
const _: () = assert!(std::mem::size_of::<GpuHybridFood>() == 20 && std::mem::align_of::<GpuHybridFood>() == 4);
const _: () = assert!(std::mem::size_of::<GpuFoodOut>() == 16 && std::mem::align_of::<GpuFoodOut>() == 4);

const WGSL_COMMON: &str = r#"
const CELL_REP_K: f32 = 500.0;
const FLAG_DEAD: u32 = 1u; const FLAG_SPECIAL: u32 = 2u; const FLAG_CILIO: u32 = 4u;
const FLAG_GAMETE: u32 = 8u; const FLAG_LIPASE: u32 = 16u; const FLAG_PHAGO_H: u32 = 32u;
const FLAG_KER_DIRECT: u32 = 64u; const FLAG_HAS_BONDS: u32 = 128u; const FLAG_LIPO: u32 = 256u;
const FLAG_SECRO_PROT: u32 = 512u; const FLAG_SECRO_SIG: u32 = 1024u;
const FLAG_VIRO: u32 = 2048u; const FLAG_OTHER_SP: u32 = 4096u; const FLAG_SEC1: u32 = 8192u; const FLAG_SEC2: u32 = 16384u;
struct Params {
    cell_count: u32, food_count: u32, grid_mask: u32, max_neighbor_checks: u32,
    dt: f32, inv_cell_size: f32, food_decay: f32, pad0: u32,
};
struct HCell { x: f32, y: f32, radius: f32, stiffness: f32, flags: u32 };
struct FOut { fx: f32, fy: f32, needs_cpu_contacts: u32 };
struct HFood { x: f32, y: f32, mass: f32, coating: f32, toxicity: f32 };
struct FoodOut { eater_idx: i32, new_mass: f32, coating: f32, toxicity: f32 };
fn is_fin(v: f32) -> bool { return (bitcast<u32>(v) & 0x7F800000u) != 0x7F800000u; }
fn sclamp(v: f32, lo: f32, hi: f32) -> f32 { return select(0.0, clamp(v, lo, hi), is_fin(v)); }
fn hcoords(ix: i32, iy: i32, mask: u32) -> u32 { return ((bitcast<u32>(ix) * 73856093u) ^ (bitcast<u32>(iy) * 19349663u)) & mask; }
fn off3(oi: u32) -> vec2<i32> {
    switch (oi) {
        case 0u: { return vec2<i32>(0, 0); } case 1u: { return vec2<i32>(1, 0); } case 2u: { return vec2<i32>(-1, 0); }
        case 3u: { return vec2<i32>(0, 1); } case 4u: { return vec2<i32>(0, -1); } case 5u: { return vec2<i32>(1, 1); }
        case 6u: { return vec2<i32>(-1, 1); } case 7u: { return vec2<i32>(1, -1); } default: { return vec2<i32>(-1, -1); }
    }
}
"#;

const WGSL_GRID: &str = r#"
@group(0) @binding(0) var<uniform> p: Params; @group(0) @binding(1) var<storage, read> cells: array<HCell>;
@group(0) @binding(2) var<storage, read_write> heads: array<atomic<i32>>; @group(0) @binding(3) var<storage, read_write> next: array<i32>;
@compute @workgroup_size(128) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x; if (i >= p.cell_count) { return; } let c = cells[i]; if ((c.flags & FLAG_DEAD) != 0u) { return; }
    let fx = floor(c.x * p.inv_cell_size); let fy = floor(c.y * p.inv_cell_size);
    if (!is_fin(fx) || !is_fin(fy) || abs(fx) > 1.0e8 || abs(fy) > 1.0e8) { return; }
    next[i] = atomicExchange(&heads[hcoords(i32(fx), i32(fy), p.grid_mask)], i32(i) + 1);
}"#;

const WGSL_REP: &str = r#"
@group(0) @binding(0) var<uniform> p: Params; @group(0) @binding(1) var<storage, read> cells: array<HCell>;
@group(0) @binding(2) var<storage, read> heads: array<i32>; @group(0) @binding(3) var<storage, read> next: array<i32>;
@group(0) @binding(4) var<storage, read_write> fout: array<FOut>;
@compute @workgroup_size(128) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x; if (i >= p.cell_count) { return; } let c = cells[i];
    if ((c.flags & FLAG_DEAD) != 0u) { fout[i] = FOut(0.0, 0.0, 0u); return; }
    let i_viro = (c.flags & FLAG_VIRO) != 0u;
    let i_other_sp = (c.flags & FLAG_OTHER_SP) != 0u;
    let i_sec1 = (c.flags & FLAG_SEC1) != 0u;
    let i_sec2 = (c.flags & FLAG_SEC2) != 0u;
    let i_gtag = c.flags >> 15u;
    let i_cilio = (c.flags & FLAG_CILIO) != 0u;
    let i_gamete = (c.flags & FLAG_GAMETE) != 0u;
    let i_prot = (c.flags & FLAG_SECRO_PROT) != 0u;
    let i_sig = (c.flags & FLAG_SECRO_SIG) != 0u;
    let bx = floor(c.x * p.inv_cell_size); let by = floor(c.y * p.inv_cell_size);
    if (!is_fin(bx) || !is_fin(by) || abs(bx) > 1.0e8 || abs(by) > 1.0e8) { fout[i] = FOut(0.0, 0.0, 0u); return; }
    let si = max(c.stiffness, 0.05); var fx = 0.0; var fy = 0.0; var need = 0u;
    var s0 = 0xFFFFFFFFu; var s1 = 0xFFFFFFFFu; var s2 = 0xFFFFFFFFu; var s3 = 0xFFFFFFFFu; var s4 = 0xFFFFFFFFu; var s5 = 0xFFFFFFFFu; var s6 = 0xFFFFFFFFu; var s7 = 0xFFFFFFFFu; var chk = 0u;
    for (var oi = 0u; oi < 9u; oi = oi + 1u) {
        if (chk >= p.max_neighbor_checks) { break; }
        let off = off3(oi); let h = hcoords(i32(bx) + off.x, i32(by) + off.y, p.grid_mask);
        if (heads[h] <= 0) { continue; } if (h == s0 || h == s1 || h == s2 || h == s3 || h == s4 || h == s5 || h == s6 || h == s7) { continue; } switch (oi) { case 0u: { s0 = h; } case 1u: { s1 = h; } case 2u: { s2 = h; } case 3u: { s3 = h; } case 4u: { s4 = h; } case 5u: { s5 = h; } case 6u: { s6 = h; } case 7u: { s7 = h; } default: {} }
        var cur = heads[h];
        while (cur > 0 && chk < p.max_neighbor_checks) {
            let j = u32(cur - 1); if (j >= p.cell_count) { break; } cur = next[j]; chk = chk + 1u;
            if (j == i) { continue; } let o = cells[j]; if ((o.flags & FLAG_DEAD) != 0u) { continue; }
            let dx = c.x - o.x; let dy = c.y - o.y; let d2 = dx * dx + dy * dy; let sr = c.radius + o.radius;
            if (is_fin(d2) && d2 > 1e-10 && d2 < sr * sr) {
                if (i_gamete && (o.flags & FLAG_GAMETE) != 0u) {
                    need = 1u;
                    break;
                }
                let d = sqrt(d2); let lens = (((-d + c.radius - o.radius) * (-d - c.radius + o.radius)) * ((-d + c.radius + o.radius) * (d + c.radius + o.radius))) / d2;
                let eff = 1.0 / ((0.5 / si) + (0.5 / max(o.stiffness, 0.05)));
                let fr = sclamp((lens * CELL_REP_K * eff) / d, -1.0e6, 1.0e6);
                fx = sclamp(fx + dx * fr, -1.0e6, 1.0e6); fy = sclamp(fy + dy * fr, -1.0e6, 1.0e6);
                if (i_cilio || (o.flags & FLAG_CILIO) != 0u) { need = 3u; }
                else if (i_other_sp && (o.flags & FLAG_KER_DIRECT) == 0u) { need = 3u; }
                else if (i_viro && (o.flags & FLAG_KER_DIRECT) == 0u && i_gtag != (o.flags >> 15u)) { need = 3u; }
                else if (i_sec1 && (o.flags & (FLAG_KER_DIRECT | FLAG_SEC1)) == 0u) { need = 3u; }
                else if (i_sec2 && (o.flags & (FLAG_KER_DIRECT | FLAG_SEC2)) == 0u) { need = 3u; }
                else if (i_prot && (o.flags & FLAG_HAS_BONDS) != 0u) { need = 3u; }
                else if (i_sig && (o.flags & FLAG_LIPO) == 0u) { need = 3u; }
            }
        }
        if (need == 1u) { break; }
    }
    let zero_out = (need == 1u);
    fout[i] = FOut(select(fx, 0.0, zero_out), select(fy, 0.0, zero_out), need);
}"#;

const WGSL_FOOD: &str = r#"
@group(0) @binding(0) var<uniform> p: Params; @group(0) @binding(1) var<storage, read> cells: array<HCell>;
@group(0) @binding(2) var<storage, read> heads: array<i32>; @group(0) @binding(3) var<storage, read> next: array<i32>;
@group(0) @binding(4) var<storage, read> foods: array<HFood>; @group(0) @binding(5) var<storage, read_write> food_out: array<FoodOut>;
@compute @workgroup_size(128) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let fi = gid.x; if (fi >= p.food_count) { return; } let f = foods[fi];
    var mass = f.mass - p.food_decay; var coat = f.coating; var tox = f.toxicity;
    if (!is_fin(mass) || mass <= 0.0 || !is_fin(f.x) || !is_fin(f.y)) { food_out[fi] = FoodOut(-1, 0.0, coat, tox); return; }
    let bx = floor(f.x * p.inv_cell_size); let by = floor(f.y * p.inv_cell_size);
    if (!is_fin(bx) || !is_fin(by) || abs(bx) > 1.0e8 || abs(by) > 1.0e8) { food_out[fi] = FoodOut(-1, mass, coat, tox); return; }
    var found = -1; var s0 = 0xFFFFFFFFu; var s1 = 0xFFFFFFFFu; var s2 = 0xFFFFFFFFu; var s3 = 0xFFFFFFFFu; var s4 = 0xFFFFFFFFu; var s5 = 0xFFFFFFFFu; var s6 = 0xFFFFFFFFu; var s7 = 0xFFFFFFFFu; var chk = 0u;
    for (var oi = 0u; oi < 9u; oi = oi + 1u) {
        if (found >= 0 || chk >= p.max_neighbor_checks) { break; }
        let off = off3(oi); let h = hcoords(i32(bx) + off.x, i32(by) + off.y, p.grid_mask);
        if (heads[h] <= 0) { continue; } if (h == s0 || h == s1 || h == s2 || h == s3 || h == s4 || h == s5 || h == s6 || h == s7) { continue; } switch (oi) { case 0u: { s0 = h; } case 1u: { s1 = h; } case 2u: { s2 = h; } case 3u: { s3 = h; } case 4u: { s4 = h; } case 5u: { s5 = h; } case 6u: { s6 = h; } case 7u: { s7 = h; } default: {} }
        var cur = heads[h];
        while (cur > 0 && chk < p.max_neighbor_checks) {
            let ci = u32(cur - 1); if (ci >= p.cell_count) { break; } cur = next[ci]; chk = chk + 1u;
            let c = cells[ci]; if ((c.flags & FLAG_DEAD) != 0u || (c.flags & (FLAG_PHAGO_H | FLAG_LIPASE)) == 0u) { continue; }
            let dx = c.x - f.x; let dy = c.y - f.y; let rr = c.radius + 0.007;
            if (dx * dx + dy * dy >= rr * rr) { continue; }
            if ((c.flags & FLAG_LIPASE) != 0u) { coat = max(0.0, coat - p.dt); tox = max(0.0, tox - p.dt); }
            if (found < 0 && coat <= 0.0 && tox <= 0.0 && (c.flags & FLAG_PHAGO_H) != 0u) { found = i32(ci); break; }
        }
    }
    food_out[fi] = FoodOut(found, mass, coat, tox);
}"#;

fn mk_bgl(b: u32, uniform: bool, ro: bool) -> wgpu::BindGroupLayoutEntry {
    let ty = if uniform { wgpu::BufferBindingType::Uniform } else { wgpu::BufferBindingType::Storage { read_only: ro } };
    wgpu::BindGroupLayoutEntry { binding: b, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None }, count: None }
}
fn bg_e(b: u32, buf: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> { wgpu::BindGroupEntry { binding: b, resource: buf.as_entire_binding() } }
fn mk_pipe(dev: &wgpu::Device, lbl: &str, body: &str, entries: &[wgpu::BindGroupLayoutEntry]) -> (wgpu::BindGroupLayout, wgpu::ComputePipeline) {
    let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(lbl), entries });
    let pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(lbl), bind_group_layouts: &[&bgl], push_constant_ranges: &[] });
    let sm = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(lbl), source: wgpu::ShaderSource::Wgsl(Cow::Owned(format!("{}{}", WGSL_COMMON, body))) });
    let pipe = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(lbl), layout: Some(&pl), module: &sm, entry_point: "main", compilation_options: Default::default(), cache: None });
    (bgl, pipe)
}
fn grid_buckets_for(n: usize) -> usize { n.saturating_mul(4).min(MAX_HASH_BUCKETS).next_power_of_two().clamp(MIN_HASH_BUCKETS, MAX_HASH_BUCKETS) }

#[inline]
fn cell_flags(c: &Cell) -> u32 {
    if c.dead {
        return FLAG_DEAD;
    }
    let mut fl = 0u32;
    if c.bond_count > 0 {
        fl |= FLAG_HAS_BONDS;
    }
    match c.cell_type {
        CellType::Devorocyte => fl |= FLAG_SPECIAL | FLAG_OTHER_SPECIAL,
        CellType::Virocyte => fl |= FLAG_SPECIAL | FLAG_VIRO,
        CellType::Glueocyte => {
            if c.age >= 0.1 && c.bond_count < 5 { fl |= FLAG_SPECIAL | FLAG_OTHER_SPECIAL; }
        }
        CellType::Secrocyte => {
            if c.nitrate >= 0.2 {
                let sec_t = c.genome.modes[c.mode_idx.min(MAX_MODES - 1)].secretion_type;
                if sec_t == 1 { fl |= FLAG_SPECIAL | FLAG_IS_SECRO1; }
                else if sec_t == 2 { fl |= FLAG_LIPASE_SEC | FLAG_SPECIAL | FLAG_IS_SECRO2; }
                else if sec_t == 3 && c.age > 0.5 { fl |= FLAG_SECRO_PROT; }
                else if (7..=14).contains(&sec_t) { fl |= FLAG_SECRO_SIG; }
            }
        }
        CellType::Ciliocyte => fl |= FLAG_SPECIAL | FLAG_CILIO | FLAG_OTHER_SPECIAL,
        CellType::Keratinocyte => fl |= FLAG_KER_DIRECT,
        CellType::Lipocyte => fl |= FLAG_LIPO,
        CellType::Gamete => { if c.age > 0.5 { fl |= FLAG_GAMETE; } }
        CellType::Phagocyte => { if c.mass < MAX_MASS { fl |= FLAG_PHAGO_HUNGRY; } }
        _ => {}
    }
    let gptr = Arc::as_ptr(&c.genome) as usize;
    let gtag = ((gptr.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 47) as u32) & 0x1FFFFu32;
    fl | (gtag << 15)
}

#[inline]
fn pack_cell(c: &Cell) -> GpuHybridCell {
    GpuHybridCell { x: c.x as f32, y: c.y as f32, radius: c.radius as f32, stiffness: c.genome.modes[c.mode_idx.min(MAX_MODES - 1)].stiffness as f32, flags: cell_flags(c) }
}
#[inline]
fn pack_food(f: &Food) -> GpuHybridFood {
    GpuHybridFood { x: f.x, y: f.y, mass: f.mass, coating: f.coating, toxicity: f.toxicity }
}

struct SlotBufs {
    params: wgpu::Buffer, grid_heads: wgpu::Buffer, cell_next: wgpu::Buffer,
    cells: wgpu::Buffer, force_out: wgpu::Buffer, force_stg: wgpu::Buffer,
    foods: wgpu::Buffer, food_out: wgpu::Buffer, food_stg: wgpu::Buffer,
    force_flag: Arc<AtomicI8>, food_flag: Arc<AtomicI8>,
    bgs: Option<[wgpu::BindGroup; 3]>,
}
pub struct PendingMeta { pub cn: usize, pub fn_: usize }
struct PendingHybrid { slot: usize, cn: usize, fn_: usize }

impl SlotBufs {
    fn new(dev: &wgpu::Device, cell_cap: usize, food_cap: usize, grid_cap: usize) -> Self {
        let mk = |l: &str, n: usize, sz: usize, u| dev.create_buffer(&wgpu::BufferDescriptor { label: Some(l), size: (n.max(16) * sz) as u64, usage: u, mapped_at_creation: false });
        let st_rw = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let st_src = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let stg = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
        Self {
            params: mk("params", 1, 32, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST),
            grid_heads: mk("grid", grid_cap, 4, st_rw), cell_next: mk("next", cell_cap, 4, st_rw),
            cells: mk("hc", cell_cap, 20, st_rw), force_out: mk("fo", cell_cap, 12, st_src), force_stg: mk("fo_s", cell_cap, 12, stg),
            foods: mk("hf", food_cap, 20, st_rw), food_out: mk("fdo", food_cap, 16, st_src), food_stg: mk("fdo_s", food_cap, 16, stg),
            force_flag: Arc::new(AtomicI8::new(0)), food_flag: Arc::new(AtomicI8::new(0)),
            bgs: None,
        }
    }
    fn rebuild_bgs(&mut self, dev: &wgpu::Device, p_grid: &wgpu::BindGroupLayout, p_rep: &wgpu::BindGroupLayout, p_food: &wgpu::BindGroupLayout) {
        self.bgs = Some([
            dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: p_grid, entries: &[bg_e(0, &self.params), bg_e(1, &self.cells), bg_e(2, &self.grid_heads), bg_e(3, &self.cell_next)] }),
            dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: p_rep, entries: &[bg_e(0, &self.params), bg_e(1, &self.cells), bg_e(2, &self.grid_heads), bg_e(3, &self.cell_next), bg_e(4, &self.force_out)] }),
            dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: p_food, entries: &[bg_e(0, &self.params), bg_e(1, &self.cells), bg_e(2, &self.grid_heads), bg_e(3, &self.cell_next), bg_e(4, &self.foods), bg_e(5, &self.food_out)] }),
        ]);
    }
}

pub struct GpuComputeEngine {
    device: wgpu::Device, queue: wgpu::Queue, adapter_name: String, faulted: Arc<AtomicBool>,
    max_bind_bytes: u64, max_buf_bytes: u64, max_dispatch_x: u32,
    p_grid: (wgpu::BindGroupLayout, wgpu::ComputePipeline),
    p_rep: (wgpu::BindGroupLayout, wgpu::ComputePipeline),
    p_food: (wgpu::BindGroupLayout, wgpu::ComputePipeline),
    slots: [SlotBufs; 2], slot: usize, pending: Option<PendingHybrid>,
    grid_cap: usize, cell_cap: usize, food_cap: usize, active_grid: usize,
    cpu_cells: Vec<GpuHybridCell>, cpu_foods: Vec<GpuHybridFood>,
    resident: Option<ResidentEngine>,
}

const READBACK_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(1_500);
const ABORT_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(250);
const DROP_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(50);

impl Drop for GpuComputeEngine {
    fn drop(&mut self) {
        if let Some(p) = self.pending.take() {
            if self.is_faulted() {
                return;
            }
            let sb = &self.slots[p.slot];
            let deadline = std::time::Instant::now() + DROP_TIMEOUT;
            if Self::wait_flag_until(&self.device, &self.faulted, &sb.force_flag, deadline).is_ok() {
                Self::safe_unmap(&sb.force_stg);
            } else {
                self.faulted.store(true, Ordering::SeqCst);
                return;
            }
            if p.fn_ > 0 && Self::wait_flag_until(&self.device, &self.faulted, &sb.food_flag, deadline).is_ok() {
                Self::safe_unmap(&sb.food_stg);
            }
        }
    }
}

impl GpuComputeEngine {
    pub fn try_new() -> Result<Self, String> {
        let prev = panic::take_hook(); panic::set_hook(Box::new(|_| {}));
        let res = panic::catch_unwind(AssertUnwindSafe(Self::try_new_inner));
        panic::set_hook(prev);
        match res { Ok(r) => r, Err(_) => Err("wgpu panicked during initialization".to_string()) }
    }
    fn try_new_inner() -> Result<Self, String> {
        let backends = wgpu::util::backend_bits_from_env().unwrap_or(wgpu::Backends::PRIMARY);
        let inst = wgpu::Instance::new(wgpu::InstanceDescriptor { backends, ..Default::default() });
        let adapter = pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, force_fallback_adapter: false, compatible_surface: None })).ok_or("No Vulkan/DX12/Metal adapter found")?;
        let info = adapter.get_info();
        eprintln!(
            "GPU Compute: selected adapter '{}' | backend={:?} | type={:?} | driver='{}' ({})",
            info.name, info.backend, info.device_type, info.driver, info.driver_info
        );
        if info.device_type == wgpu::DeviceType::Cpu { return Err(format!("Software adapter '{}' skipped", info.name)); }
        let al = adapter.limits();
        if al.max_storage_buffers_per_shader_stage < 6 || al.max_compute_invocations_per_workgroup < 128 { return Err(format!("Adapter '{}' lacks compute limits", info.name)); }
        let mut req = wgpu::Limits::default();
        req.max_storage_buffer_binding_size = req.max_storage_buffer_binding_size.min(al.max_storage_buffer_binding_size);
        req.max_buffer_size = req.max_buffer_size.min(al.max_buffer_size);
        req.max_compute_workgroups_per_dimension = req.max_compute_workgroups_per_dimension.min(al.max_compute_workgroups_per_dimension);
        req.max_storage_buffers_per_shader_stage = al.max_storage_buffers_per_shader_stage.min(16).max(req.max_storage_buffers_per_shader_stage);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("cell-lab-hybrid"), required_features: wgpu::Features::empty(), required_limits: req.clone(), memory_hints: wgpu::MemoryHints::Performance }, None)).map_err(|e| format!("request_device: {}", e))?;
        let faulted = Arc::new(AtomicBool::new(false));
        let ff = Arc::clone(&faulted);
        device.on_uncaptured_error(Box::new(move |e| {
            eprintln!("GPU Compute error: {}", e);
            ff.store(true, Ordering::SeqCst);
        }));
        let fl = Arc::clone(&faulted);
        device.set_device_lost_callback(move |reason, msg| {
            if reason != wgpu::DeviceLostReason::Dropped {
                eprintln!("GPU Compute device lost ({:?}): {}", reason, msg);
            }
            fl.store(true, Ordering::SeqCst);
        });
        let (ic, ifd, ig) = (16_384usize, 16_384usize, 65_536usize);
        let resident = Some(ResidentEngine::new(&device));
        Ok(Self {
            adapter_name: format!("{} ({:?})", info.name, info.backend),
            max_bind_bytes: req.max_storage_buffer_binding_size as u64, max_buf_bytes: req.max_buffer_size,
            max_dispatch_x: req.max_compute_workgroups_per_dimension, faulted,
            p_grid: mk_pipe(&device, "h_grid", WGSL_GRID, &[mk_bgl(0, true, true), mk_bgl(1, false, true), mk_bgl(2, false, false), mk_bgl(3, false, false)]),
            p_rep: mk_pipe(&device, "h_rep", WGSL_REP, &[mk_bgl(0, true, true), mk_bgl(1, false, true), mk_bgl(2, false, true), mk_bgl(3, false, true), mk_bgl(4, false, false)]),
            p_food: mk_pipe(&device, "h_food", WGSL_FOOD, &[mk_bgl(0, true, true), mk_bgl(1, false, true), mk_bgl(2, false, true), mk_bgl(3, false, true), mk_bgl(4, false, true), mk_bgl(5, false, false)]),
            slots: [SlotBufs::new(&device, ic, ifd, ig), SlotBufs::new(&device, ic, ifd, ig)],
            slot: 0, pending: None, grid_cap: ig, cell_cap: ic, food_cap: ifd, active_grid: ig,
            cpu_cells: Vec::with_capacity(ic), cpu_foods: Vec::with_capacity(ifd), resident, device, queue,
        })
    }
    pub fn adapter_name(&self) -> &str { &self.adapter_name }
    pub fn is_faulted(&self) -> bool { self.faulted.load(Ordering::Relaxed) }
    pub fn has_pending(&self) -> bool { self.pending.is_some() }
    pub fn pending_meta(&self) -> Option<PendingMeta> { self.pending.as_ref().map(|p| PendingMeta { cn: p.cn, fn_: p.fn_ }) }
    pub fn poll_device(&self) { self.device.poll(wgpu::Maintain::Poll); }
    fn wait_flag_until(
        dev: &wgpu::Device,
        faulted: &AtomicBool,
        flag: &AtomicI8,
        deadline: std::time::Instant,
    ) -> Result<(), String> {
        let poll_start = std::time::Instant::now();
        let mut spins = 0u32;
        loop {
            match flag.load(Ordering::Acquire) { 1 => return Ok(()), -1 => return Err("map_async error".to_string()), _ => {} }
            if faulted.load(Ordering::Relaxed) { return Err("GPU device faulted/lost during readback".to_string()); }
            dev.poll(wgpu::Maintain::Poll);
            match flag.load(Ordering::Acquire) { 1 => return Ok(()), -1 => return Err("map_async error".to_string()), _ => {} }
            if faulted.load(Ordering::Relaxed) { return Err("GPU device faulted/lost during readback".to_string()); }
            let now = std::time::Instant::now();
            if now >= deadline { return Err("GPU readback timed out".to_string()); }
            spins = spins.saturating_add(1);
            if spins < 256 { std::hint::spin_loop(); }
            else if now.duration_since(poll_start) < std::time::Duration::from_millis(80) { std::thread::yield_now(); }
            else { std::thread::sleep(std::time::Duration::from_micros(250)); }
        }
    }
    fn safe_unmap(buf: &wgpu::Buffer) {
        let prev = panic::take_hook(); panic::set_hook(Box::new(|_| {}));
        let _ = panic::catch_unwind(AssertUnwindSafe(|| buf.unmap()));
        panic::set_hook(prev);
    }
    pub fn abort_pending(&mut self) {
        if let Some(p) = self.pending.take() {
            if self.is_faulted() {
                return;
            }
            let sb = &self.slots[p.slot];
            let deadline = std::time::Instant::now() + ABORT_TIMEOUT;
            let f_ok = Self::wait_flag_until(&self.device, &self.faulted, &sb.force_flag, deadline);
            if f_ok.is_ok() { Self::safe_unmap(&sb.force_stg); }
            else { eprintln!("GPU Compute abort_pending (force): {}", f_ok.unwrap_err()); self.faulted.store(true, Ordering::SeqCst); return; }
            if p.fn_ > 0 {
                let fd_ok = Self::wait_flag_until(&self.device, &self.faulted, &sb.food_flag, deadline);
                if fd_ok.is_ok() { Self::safe_unmap(&sb.food_stg); }
                else { eprintln!("GPU Compute abort_pending (food): {}", fd_ok.unwrap_err()); self.faulted.store(true, Ordering::SeqCst); }
            }
        }
    }
    fn check_buf(&self, cap: usize, stride: usize) -> Result<u64, String> {
        let bytes = cap.max(16).checked_mul(stride).ok_or("GPU buffer size overflow")? as u64;
        if bytes > self.max_bind_bytes || bytes > self.max_buf_bytes { return Err("GPU buffer exceeds adapter limits".to_string()); }
        Ok(bytes)
    }
    fn ensure_caps(&mut self, cn: usize, fn_: usize) -> Result<(), String> {
        let gn = grid_buckets_for(cn);
        let max_wg = (cn.max(fn_) + 127) / 128;
        if max_wg as u32 > self.max_dispatch_x { return Err("Entity count exceeds GPU dispatch limit".to_string()); }
        let mut resized = false;
        let need_g = gn > self.grid_cap; let need_c = cn > self.cell_cap; let need_f = fn_ > self.food_cap;
        if need_g || need_c || need_f {
            self.abort_pending();
            if self.is_faulted() { return Err("GPU device faulted".to_string()); }
        }
        let st_rw = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let st_src = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let stg = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
        if need_g {
            let sz = self.check_buf(gn, 4)?;
            for sb in &mut self.slots { sb.grid_heads = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("grid"), size: sz, usage: st_rw, mapped_at_creation: false }); }
            self.grid_cap = gn; resized = true;
        }
        if need_c {
            let cc = cn.saturating_add(cn / 2).max(cn).next_power_of_two().max(8_192);
            let (s_n, s_c, s_f) = (self.check_buf(cc, 4)?, self.check_buf(cc, 20)?, self.check_buf(cc, 12)?);
            for sb in &mut self.slots {
                sb.cell_next = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("next"), size: s_n, usage: st_rw, mapped_at_creation: false });
                sb.cells = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("hc"), size: s_c, usage: st_rw, mapped_at_creation: false });
                sb.force_out = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("fo"), size: s_f, usage: st_src, mapped_at_creation: false });
                sb.force_stg = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("fo_s"), size: s_f, usage: stg, mapped_at_creation: false });
            }
            self.cell_cap = cc; resized = true;
        }
        if need_f {
            let fc = fn_.saturating_add(fn_ / 2).max(fn_).next_power_of_two().max(8_192);
            let (s_fd, s_fo) = (self.check_buf(fc, 20)?, self.check_buf(fc, 16)?);
            for sb in &mut self.slots {
                sb.foods = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("hf"), size: s_fd, usage: st_rw, mapped_at_creation: false });
                sb.food_out = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("fdo"), size: s_fo, usage: st_src, mapped_at_creation: false });
                sb.food_stg = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("fdo_s"), size: s_fo, usage: stg, mapped_at_creation: false });
            }
            self.food_cap = fc; resized = true;
        }
        self.active_grid = gn;
        for sb in &mut self.slots {
            if resized { sb.bgs = None; }
            if sb.bgs.is_none() { sb.rebuild_bgs(&self.device, &self.p_grid.0, &self.p_rep.0, &self.p_food.0); }
        }
        Ok(())
    }

    pub fn submit_hybrid(&mut self, cells: &[Cell], foods: &[Food], dt: f64, do_food: bool) -> Result<(), String> {
        if self.is_faulted() { return Err("GPU device faulted".to_string()); }
        if self.pending.is_some() {
            self.abort_pending();
            if self.is_faulted() { return Err("GPU device faulted".to_string()); }
        }
        let (cn, fn_) = (cells.len(), if do_food { foods.len() } else { 0 });
        if cn == 0 { return Ok(()); }
        self.ensure_caps(cn, fn_)?;
        self.cpu_cells.resize(cn, GpuHybridCell::default());
        if cn >= PACK_PAR_THRESHOLD { self.cpu_cells.par_iter_mut().zip(cells.par_iter()).with_min_len(1024).for_each(|(dst, c)| *dst = pack_cell(c)); }
        else { for (dst, c) in self.cpu_cells.iter_mut().zip(cells.iter()) { *dst = pack_cell(c); } }
        if fn_ > 0 {
            self.cpu_foods.resize(fn_, GpuHybridFood::default());
            if fn_ >= PACK_PAR_THRESHOLD { self.cpu_foods.par_iter_mut().zip(foods.par_iter()).with_min_len(1024).for_each(|(dst, f)| *dst = pack_food(f)); }
            else { for (dst, f) in self.cpu_foods.iter_mut().zip(foods.iter()) { *dst = pack_food(f); } }
        }
        let s = self.slot; let sb = &self.slots[s];
        let params = GpuParams {
            cell_count: cn as u32, food_count: fn_ as u32, grid_mask: (self.active_grid - 1) as u32,
            max_neighbor_checks: MAX_NEIGHBOR_CHECKS as u32, dt: dt as f32,
            inv_cell_size: (1.0 / (2.2 * MAX_R)) as f32, food_decay: (FOOD_DECAY_RATE * dt) as f32, pad0: 0,
        };
        self.queue.write_buffer(&sb.cells, 0, bytemuck::cast_slice(&self.cpu_cells[..cn]));
        if fn_ > 0 { self.queue.write_buffer(&sb.foods, 0, bytemuck::cast_slice(&self.cpu_foods[..fn_])); }
        self.queue.write_buffer(&sb.params, 0, bytemuck::bytes_of(&params));
        let bgs = sb.bgs.as_ref().unwrap();
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("hyb") });
        enc.clear_buffer(&sb.grid_heads, 0, Some((self.active_grid * 4) as u64));
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
            cp.set_pipeline(&self.p_grid.1); cp.set_bind_group(0, &bgs[0], &[]); cp.dispatch_workgroups(((cn + 127) / 128) as u32, 1, 1);
            cp.set_pipeline(&self.p_rep.1); cp.set_bind_group(0, &bgs[1], &[]); cp.dispatch_workgroups(((cn + 127) / 128) as u32, 1, 1);
            if fn_ > 0 { cp.set_pipeline(&self.p_food.1); cp.set_bind_group(0, &bgs[2], &[]); cp.dispatch_workgroups(((fn_ + 127) / 128) as u32, 1, 1); }
        }
        enc.copy_buffer_to_buffer(&sb.force_out, 0, &sb.force_stg, 0, (cn * 12) as u64);
        if fn_ > 0 { enc.copy_buffer_to_buffer(&sb.food_out, 0, &sb.food_stg, 0, (fn_ * 16) as u64); }
        self.queue.submit(Some(enc.finish()));
        sb.force_flag.store(0, Ordering::Release);
        let ff = Arc::clone(&sb.force_flag);
        sb.force_stg.slice(..((cn * 12) as u64)).map_async(wgpu::MapMode::Read, move |r| { ff.store(if r.is_ok() { 1 } else { -1 }, Ordering::Release); });
        if fn_ > 0 {
            sb.food_flag.store(0, Ordering::Release);
            let fdf = Arc::clone(&sb.food_flag);
            sb.food_stg.slice(..((fn_ * 16) as u64)).map_async(wgpu::MapMode::Read, move |r| { fdf.store(if r.is_ok() { 1 } else { -1 }, Ordering::Release); });
        }
        self.pending = Some(PendingHybrid { slot: s, cn, fn_ });
        self.slot = 1 - s;
        Ok(())
    }

    pub fn collect_hybrid(&mut self, f_out: &mut Vec<GpuForceOut>, fd_out: &mut Vec<GpuFoodOut>) -> Result<(), String> {
        let Some(p) = self.pending.take() else { f_out.clear(); fd_out.clear(); return Ok(()); };
        if self.is_faulted() {
            f_out.clear();
            fd_out.clear();
            return Err("GPU device faulted".to_string());
        }
        let sb = &self.slots[p.slot];
        let deadline = std::time::Instant::now() + READBACK_TIMEOUT;
        let ok_f = Self::wait_flag_until(&self.device, &self.faulted, &sb.force_flag, deadline);
        if ok_f.is_ok() {
            let data = sb.force_stg.slice(..((p.cn * 12) as u64)).get_mapped_range();
            f_out.clear(); f_out.extend_from_slice(bytemuck::cast_slice(&data)); drop(data);
            sb.force_stg.unmap();
        } else {
            self.faulted.store(true, Ordering::SeqCst);
            f_out.clear();
            fd_out.clear();
            return ok_f;
        }
        let ok_fd = if p.fn_ > 0 {
            let res = Self::wait_flag_until(&self.device, &self.faulted, &sb.food_flag, deadline);
            if res.is_ok() {
                let data = sb.food_stg.slice(..((p.fn_ * 16) as u64)).get_mapped_range();
                fd_out.clear(); fd_out.extend_from_slice(bytemuck::cast_slice(&data)); drop(data);
                sb.food_stg.unmap();
            }
            res
        } else { fd_out.clear(); Ok(()) };
        if ok_fd.is_err() { self.faulted.store(true, Ordering::SeqCst); }
        ok_fd
    }

    pub fn run_hybrid_pass(&mut self, cells: &[Cell], foods: &[Food], dt: f64, do_food: bool, f_out: &mut Vec<GpuForceOut>, fd_out: &mut Vec<GpuFoodOut>) -> Result<(), String> {
        self.submit_hybrid(cells, foods, dt, do_food)?;
        self.collect_hybrid(f_out, fd_out)
    }

    pub fn upload_resident(&mut self, cells: &[Cell], bonds: &[BondRow], foods: &[Food]) -> Result<(bool, bool, usize), String> {
        if self.is_faulted() { return Err("GPU device faulted".to_string()); }
        let cn = cells.len();
        if cn == 0 { return Ok((false, false, 1)); }
        if self.resident.is_none() { self.resident = Some(ResidentEngine::new(&self.device)); }
        let fn_ = foods.len();
        let gn = grid_buckets_for(cn);
        if ((cn.max(fn_) + 127) / 128) as u32 > self.max_dispatch_x {
            return Err("Entity count exceeds GPU dispatch limit".to_string());
        }
        let (max_b, has_signals) = if cn >= PACK_PAR_THRESHOLD {
            cells.par_iter().with_min_len(1024)
                .map(|c| (c.bond_count.min(MAX_BONDS), c.signals.iter().any(|&v| v.abs() >= 1e-5)))
                .reduce(|| (0usize, false), |a, b| (a.0.max(b.0), a.1 || b.1))
        } else {
            let (mut mb, mut hs) = (0usize, false);
            for c in cells { mb = mb.max(c.bond_count.min(MAX_BONDS)); hs |= c.signals.iter().any(|&v| v.abs() >= 1e-5); }
            (mb, hs)
        };
        let has_bonds = max_b > 0;
        let bond_stride = if has_bonds { max_b.clamp(1, MAX_BONDS) } else { 1 };
        let res = self.resident.as_mut().unwrap();
        res.ensure_caps(&self.device, cn, fn_, gn, has_bonds, bond_stride, self.max_bind_bytes, self.max_buf_bytes)?;
        res.cpu_upload.resize(cn, GpuResCell::default());
        let pack_one = |i: usize, c: &Cell| -> GpuResCell {
            let mut rc = pack_res_cell(c);
            if Cell::is_keratinized(cells, bonds, i) { rc.flags |= RES_FLAG_KERATINIZED; }
            rc
        };
        if cn >= PACK_PAR_THRESHOLD {
            res.cpu_upload.par_iter_mut().zip(cells.par_iter()).enumerate().with_min_len(1024).for_each(|(i, (dst, c))| *dst = pack_one(i, c));
        } else {
            for (i, (dst, c)) in res.cpu_upload.iter_mut().zip(cells.iter()).enumerate() { *dst = pack_one(i, c); }
        }
        self.queue.write_buffer(&res.res_cells[0], 0, bytemuck::cast_slice(&res.cpu_upload[..cn]));
        if has_bonds {
            let total_b = cn * bond_stride;
            res.cpu_bonds.resize(total_b, GpuBond::empty());
            let pack_row = |(i, dst_row): (usize, &mut [GpuBond])| {
                let bc = cells[i].bond_count.min(bond_stride);
                if bc == 0 { return; }
                let src_row = &bonds[i];
                for b in 0..bc {
                    let sb = src_row[b];
                    let partner = if (sb.partner as usize) < cn && sb.partner as usize != i { sb.partner } else { u32::MAX };
                    dst_row[b] = GpuBond { partner, flags: if sb.is_birth_bond { 1u32 } else { 0u32 }, angle1: sb.angle1, angle2: sb.angle2, stiffness: sb.stiffness, length_offset: sb.length_offset };
                }
            };
            if cn >= 1024 {
                res.cpu_bonds[..total_b].par_chunks_mut(bond_stride).enumerate().with_min_len(256).for_each(pack_row);
            } else {
                for (i, dst_row) in res.cpu_bonds[..total_b].chunks_mut(bond_stride).enumerate() { pack_row((i, dst_row)); }
            }
            self.queue.write_buffer(&res.bonds, 0, bytemuck::cast_slice(&res.cpu_bonds[..total_b]));
        }
        if fn_ > 0 {
            res.cpu_foods.resize(fn_, GpuResFood::default());
            if fn_ >= PACK_PAR_THRESHOLD {
                res.cpu_foods.par_iter_mut().zip(foods.par_iter()).with_min_len(1024).for_each(|(dst, f)| *dst = pack_res_food(f));
            } else {
                for (dst, f) in res.cpu_foods.iter_mut().zip(foods.iter()) { *dst = pack_res_food(f); }
            }
            self.queue.write_buffer(&res.res_foods, 0, bytemuck::cast_slice(&res.cpu_foods[..fn_]));
        }
        res.cur_buf = 0; res.cell_count = cn; res.food_count = fn_; res.active_grid = gn;
        res.has_bonds = has_bonds; res.has_signals = has_signals; res.bonds_dirty = false; res.bond_stride = bond_stride;
        Ok((has_bonds, has_signals, bond_stride))
    }

    pub fn append_resident_foods(&mut self, new_foods: &[Food], old_count: usize) -> Result<(), String> {
        if self.is_faulted() { return Err("GPU device faulted".to_string()); }
        if new_foods.is_empty() { return Ok(()); }
        let Some(res) = self.resident.as_mut() else { return Err("Resident engine not initialized".to_string()); };
        if old_count != res.food_count { return Err("Resident food count desynchronized".to_string()); }
        let new_fn = old_count.checked_add(new_foods.len()).ok_or("Food count overflow")?;
        if ((new_fn + 127) / 128) as u32 > self.max_dispatch_x { return Err("Food count exceeds GPU dispatch limit".to_string()); }
        if new_fn > res.food_cap {
            let fc = new_fn.saturating_add(new_fn / 4).max(new_fn).next_power_of_two().max(16_384);
            let bytes = fc.checked_mul(32).ok_or("Resident food buffer overflow")? as u64;
            if bytes > self.max_bind_bytes || bytes > self.max_buf_bytes { return Err("Resident food buffer exceeds adapter limits".to_string()); }
            let st_rw_src = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
            let stg = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
            let new_buf = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("r_foods"), size: bytes, usage: st_rw_src, mapped_at_creation: false });
            let new_stg = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("r_foods_s"), size: bytes, usage: stg, mapped_at_creation: false });
            if old_count > 0 {
                let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("r_food_grow") });
                enc.copy_buffer_to_buffer(&res.res_foods, 0, &new_buf, 0, (old_count * 32) as u64);
                self.queue.submit(Some(enc.finish()));
            }
            res.res_foods = new_buf; res.res_foods_stg = new_stg; res.food_cap = fc;
            res.rebuild_bgs(&self.device);
        }
        res.cpu_foods.resize(new_foods.len(), GpuResFood::default());
        for (dst, f) in res.cpu_foods[..new_foods.len()].iter_mut().zip(new_foods.iter()) { *dst = pack_res_food(f); }
        self.queue.write_buffer(&res.res_foods, (old_count * 32) as u64, bytemuck::cast_slice(&res.cpu_foods[..new_foods.len()]));
        res.food_count = new_fn;
        Ok(())
    }

    pub fn write_resident_food_slots(&mut self, updates: &[(usize, Food)]) -> Result<(), String> {
        if self.is_faulted() { return Err("GPU device faulted".to_string()); }
        if updates.is_empty() { return Ok(()); }
        let Some(res) = self.resident.as_ref() else { return Err("Resident engine not initialized".to_string()); };
        for &(idx, ref f) in updates {
            if idx < res.food_count {
                let gf = pack_res_food(f);
                self.queue.write_buffer(&res.res_foods, (idx * 32) as u64, bytemuck::bytes_of(&gf));
            }
        }
        Ok(())
    }

    pub fn reupload_resident_foods(&mut self, foods: &[Food]) -> Result<(), String> {
        if self.is_faulted() { return Err("GPU device faulted".to_string()); }
        let Some(res) = self.resident.as_mut() else { return Err("Resident engine not initialized".to_string()); };
        let fn_ = foods.len();
        if ((fn_ + 127) / 128) as u32 > self.max_dispatch_x { return Err("Food count exceeds GPU dispatch limit".to_string()); }
        res.ensure_caps(&self.device, res.cell_count, fn_, res.active_grid, res.has_bonds, res.bond_stride, self.max_bind_bytes, self.max_buf_bytes)?;
        if fn_ > 0 {
            res.cpu_foods.resize(fn_, GpuResFood::default());
            if fn_ >= PACK_PAR_THRESHOLD {
                res.cpu_foods.par_iter_mut().zip(foods.par_iter()).with_min_len(1024).for_each(|(dst, f)| *dst = pack_res_food(f));
            } else {
                for (dst, f) in res.cpu_foods.iter_mut().zip(foods.iter()) { *dst = pack_res_food(f); }
            }
            self.queue.write_buffer(&res.res_foods, 0, bytemuck::cast_slice(&res.cpu_foods[..fn_]));
        }
        res.food_count = fn_;
        Ok(())
    }

    pub fn run_resident_batch(&mut self, substeps: usize, params: GpuResParams, render_out: &mut Vec<GpuRenderOut>, food_out: &mut Vec<GpuResFood>, events_out: &mut Vec<[u32; 2]>, pull_foods: bool) -> Result<(u32, u32, u32), String> {
        if self.is_faulted() { return Err("GPU device faulted".to_string()); }
        let Some(res) = self.resident.as_mut() else { return Err("Resident engine not initialized".to_string()); };
        let (cn, fn_) = (res.cell_count, res.food_count);
        if cn == 0 || substeps == 0 { return Ok((0, 0, 0)); }
        let mut p = params;
        p.cell_count = cn as u32; p.food_count = fn_ as u32; p.grid_mask = (res.active_grid - 1) as u32; p.max_neighbor_checks = MAX_NEIGHBOR_CHECKS as u32;
        p.bond_stride = res.bond_stride.max(1) as u32;
        p.flags &= !(RP_HAS_BONDS | RP_HAS_SIGNALS);
        if res.has_bonds { p.flags |= RP_HAS_BONDS; }
        if res.has_signals { p.flags |= RP_HAS_SIGNALS; }
        self.queue.write_buffer(&res.params, 0, bytemuck::bytes_of(&p));
        let (wg_c, wg_f) = (((cn + 127) / 128) as u32, ((fn_ + 127) / 128) as u32);
        let (grid_clear, eat_clear) = ((res.active_grid * 4) as u64, (cn * 4) as u64);
        let do_sig = res.has_signals && res.has_bonds;
        let bgs = res.bgs.as_ref().unwrap();
        let mut cur = res.cur_buf;
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("res_batch") });
        enc.clear_buffer(&res.status, 0, Some(16));
        for _ in 0..substeps {
            let dst = 1 - cur;
            enc.clear_buffer(&res.grid_heads, 0, Some(grid_clear));
            if fn_ > 0 { enc.clear_buffer(&res.eat_accum, 0, Some(eat_clear)); }
            {
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
                cp.set_pipeline(&res.p_pre.1); cp.set_bind_group(0, &bgs.pre[cur], &[]); cp.dispatch_workgroups(wg_c, 1, 1);
                cp.set_pipeline(&res.p_grid.1); cp.set_bind_group(0, &bgs.grid, &[]); cp.dispatch_workgroups(wg_c, 1, 1);
                if fn_ > 0 { cp.set_pipeline(&res.p_food.1); cp.set_bind_group(0, &bgs.food[cur], &[]); cp.dispatch_workgroups(wg_f, 1, 1); }
                cp.set_pipeline(&res.p_post.1); cp.set_bind_group(0, &bgs.post[cur], &[]); cp.dispatch_workgroups(wg_c, 1, 1);
                if do_sig {
                    cp.set_pipeline(&res.p_sig0.1); cp.set_bind_group(0, &bgs.sig0[dst], &[]); cp.dispatch_workgroups(wg_c, 1, 1);
                    cp.set_pipeline(&res.p_sig_mid.1); cp.set_bind_group(0, &bgs.sig_ba[dst], &[]); cp.dispatch_workgroups(wg_c, 1, 1);
                    cp.set_bind_group(0, &bgs.sig_ab[dst], &[]); cp.dispatch_workgroups(wg_c, 1, 1);
                    cp.set_pipeline(&res.p_sig3.1); cp.set_bind_group(0, &bgs.sig3[dst], &[]); cp.dispatch_workgroups(wg_c, 1, 1);
                }
            }
            cur = dst;
        }
        res.cur_buf = cur;
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
            cp.set_pipeline(&res.p_render.1); cp.set_bind_group(0, &bgs.render[cur], &[]); cp.dispatch_workgroups(wg_c, 1, 1);
        }
        enc.copy_buffer_to_buffer(&res.status, 0, &res.status_stg, 0, 16);
        enc.copy_buffer_to_buffer(&res.events, 0, &res.events_stg, 0, (MAX_RES_EVENTS * 8) as u64);
        enc.copy_buffer_to_buffer(&res.render_out, 0, &res.render_stg, 0, (cn * 32) as u64);
        let do_pull_foods = pull_foods && fn_ > 0;
        if do_pull_foods { enc.copy_buffer_to_buffer(&res.res_foods, 0, &res.res_foods_stg, 0, (fn_ * 32) as u64); }
        self.queue.submit(Some(enc.finish()));
        res.status_flag.store(0, Ordering::Release); let fs = Arc::clone(&res.status_flag);
        res.status_stg.slice(..16).map_async(wgpu::MapMode::Read, move |r| { fs.store(if r.is_ok() { 1 } else { -1 }, Ordering::Release); });
        res.events_flag.store(0, Ordering::Release); let fe = Arc::clone(&res.events_flag);
        res.events_stg.slice(..((MAX_RES_EVENTS * 8) as u64)).map_async(wgpu::MapMode::Read, move |r| { fe.store(if r.is_ok() { 1 } else { -1 }, Ordering::Release); });
        res.render_flag.store(0, Ordering::Release); let fr = Arc::clone(&res.render_flag);
        res.render_stg.slice(..((cn * 32) as u64)).map_async(wgpu::MapMode::Read, move |r| { fr.store(if r.is_ok() { 1 } else { -1 }, Ordering::Release); });
        if do_pull_foods {
            res.foods_flag.store(0, Ordering::Release); let ff = Arc::clone(&res.foods_flag);
            res.res_foods_stg.slice(..((fn_ * 32) as u64)).map_async(wgpu::MapMode::Read, move |r| { ff.store(if r.is_ok() { 1 } else { -1 }, Ordering::Release); });
        }
        let deadline = std::time::Instant::now() + READBACK_TIMEOUT;
        let _ = self.device.poll(wgpu::Maintain::Poll);
        let ok_s = Self::wait_flag_until(&self.device, &self.faulted, &res.status_flag, deadline);
        let (status_flags, dead_cells, dead_foods, ev_count) = if ok_s.is_ok() {
            let data = res.status_stg.slice(..16).get_mapped_range(); let w: &[u32] = bytemuck::cast_slice(&data); let t = (w[0], w[1], w[2], w[3]); drop(data); res.status_stg.unmap(); t
        } else { self.faulted.store(true, Ordering::SeqCst); return Err(ok_s.unwrap_err()); };
        events_out.clear();
        let ok_e = Self::wait_flag_until(&self.device, &self.faulted, &res.events_flag, deadline);
        if ok_e.is_ok() {
            let n_ev = (ev_count as usize).min(MAX_RES_EVENTS);
            if n_ev > 0 && (status_flags & 16u32) != 0 {
                let data = res.events_stg.slice(..((MAX_RES_EVENTS * 8) as u64)).get_mapped_range();
                let pairs: &[[u32; 2]] = bytemuck::cast_slice(&data);
                events_out.extend_from_slice(&pairs[..n_ev]);
                drop(data);
            }
            res.events_stg.unmap();
        } else { self.faulted.store(true, Ordering::SeqCst); return Err(ok_e.unwrap_err()); }
        if (status_flags & 8u32) != 0 { res.bonds_dirty = true; }
        if res.has_signals && (status_flags & 4u32) == 0 { res.has_signals = false; }
        let ok_r = Self::wait_flag_until(&self.device, &self.faulted, &res.render_flag, deadline);
        if ok_r.is_ok() {
            let data = res.render_stg.slice(..((cn * 32) as u64)).get_mapped_range(); if render_out.len() != cn { render_out.resize(cn, bytemuck::Zeroable::zeroed()); } render_out.copy_from_slice(bytemuck::cast_slice(&data)); drop(data); res.render_stg.unmap();
        } else { self.faulted.store(true, Ordering::SeqCst); return Err(ok_r.unwrap_err()); }
        if do_pull_foods {
            let ok_f = Self::wait_flag_until(&self.device, &self.faulted, &res.foods_flag, deadline);
            if ok_f.is_ok() {
                let data = res.res_foods_stg.slice(..((fn_ * 32) as u64)).get_mapped_range(); food_out.clear(); food_out.extend_from_slice(bytemuck::cast_slice(&data)); drop(data); res.res_foods_stg.unmap();
            } else { self.faulted.store(true, Ordering::SeqCst); return Err(ok_f.unwrap_err()); }
        } else { food_out.clear(); }
        Ok((status_flags, dead_cells, dead_foods))
    }

    pub fn write_resident_cell_pos(&mut self, idx: usize, x: f32, y: f32, vx: f32, vy: f32) {
        if self.is_faulted() { return; }
        let Some(res) = self.resident.as_ref() else { return; };
        if idx >= res.cell_count { return; }
        let offset = (idx * 144) as u64;
        let data: [f32; 4] = [x, y, vx, vy];
        self.queue.write_buffer(&res.res_cells[res.cur_buf], offset, bytemuck::cast_slice(&data));
    }

    pub fn pull_resident(&mut self, cell_out: &mut Vec<GpuResCell>, bond_out: &mut Vec<GpuBond>, food_out: &mut Vec<GpuResFood>, pull_foods: bool) -> Result<(), String> {
        if self.is_faulted() { return Err("GPU device faulted".to_string()); }
        let Some(res) = self.resident.as_mut() else { cell_out.clear(); bond_out.clear(); if pull_foods { food_out.clear(); } return Ok(()); };
        let (cn, fn_, pull_b, cur) = (res.cell_count, res.food_count, res.has_bonds && res.bonds_dirty, res.cur_buf);
        if cn == 0 { cell_out.clear(); bond_out.clear(); if pull_foods { food_out.clear(); } return Ok(()); }
        let pull_f = pull_foods && fn_ > 0;
        let (c_bytes, b_bytes, f_bytes) = ((cn * 144) as u64, (cn * res.bond_stride.max(1) * 24) as u64, (fn_ * 32) as u64);
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("res_pull") });
        enc.copy_buffer_to_buffer(&res.res_cells[cur], 0, &res.res_stg, 0, c_bytes);
        if pull_b { enc.copy_buffer_to_buffer(&res.bonds, 0, &res.bonds_stg, 0, b_bytes); }
        if pull_f { enc.copy_buffer_to_buffer(&res.res_foods, 0, &res.res_foods_stg, 0, f_bytes); }
        self.queue.submit(Some(enc.finish()));
        res.render_flag.store(0, Ordering::Release); let fc = Arc::clone(&res.render_flag);
        res.res_stg.slice(..c_bytes).map_async(wgpu::MapMode::Read, move |r| { fc.store(if r.is_ok() { 1 } else { -1 }, Ordering::Release); });
        if pull_b {
            res.events_flag.store(0, Ordering::Release); let fb = Arc::clone(&res.events_flag);
            res.bonds_stg.slice(..b_bytes).map_async(wgpu::MapMode::Read, move |r| { fb.store(if r.is_ok() { 1 } else { -1 }, Ordering::Release); });
        }
        if pull_f {
            res.foods_flag.store(0, Ordering::Release); let ff = Arc::clone(&res.foods_flag);
            res.res_foods_stg.slice(..f_bytes).map_async(wgpu::MapMode::Read, move |r| { ff.store(if r.is_ok() { 1 } else { -1 }, Ordering::Release); });
        }
        let deadline = std::time::Instant::now() + READBACK_TIMEOUT;
        let _ = self.device.poll(wgpu::Maintain::Poll);
        let ok_c = Self::wait_flag_until(&self.device, &self.faulted, &res.render_flag, deadline);
        if ok_c.is_ok() {
            let data = res.res_stg.slice(..c_bytes).get_mapped_range(); if cell_out.len() != cn { cell_out.resize(cn, bytemuck::Zeroable::zeroed()); } cell_out.copy_from_slice(bytemuck::cast_slice(&data)); drop(data); res.res_stg.unmap();
        } else { self.faulted.store(true, Ordering::SeqCst); return Err(ok_c.unwrap_err()); }
        if pull_b {
            let ok_b = Self::wait_flag_until(&self.device, &self.faulted, &res.events_flag, deadline);
            if ok_b.is_ok() {
                let data = res.bonds_stg.slice(..b_bytes).get_mapped_range(); let b_slice: &[GpuBond] = bytemuck::cast_slice(&data); if bond_out.len() != b_slice.len() { bond_out.resize(b_slice.len(), bytemuck::Zeroable::zeroed()); } bond_out.copy_from_slice(b_slice); drop(data); res.bonds_stg.unmap();
            } else { self.faulted.store(true, Ordering::SeqCst); return Err(ok_b.unwrap_err()); }
        } else { bond_out.clear(); }
        if pull_f {
            let ok_f = Self::wait_flag_until(&self.device, &self.faulted, &res.foods_flag, deadline);
            if ok_f.is_ok() {
                let data = res.res_foods_stg.slice(..f_bytes).get_mapped_range(); food_out.clear(); food_out.extend_from_slice(bytemuck::cast_slice(&data)); drop(data); res.res_foods_stg.unmap();
            } else { self.faulted.store(true, Ordering::SeqCst); return Err(ok_f.unwrap_err()); }
        } else if pull_foods { food_out.clear(); }
        res.cell_count = 0; res.food_count = 0; res.has_bonds = false; res.has_signals = false; res.bonds_dirty = false;
        Ok(())
    }

    pub fn invalidate_resident(&mut self) {
        if let Some(res) = self.resident.as_mut() { res.cell_count = 0; res.food_count = 0; res.has_bonds = false; res.has_signals = false; res.bonds_dirty = false; }
    }
}
pub const RES_FLAG_DEAD: u32 = 1 << 0;
pub const RES_FLAG_SLEEPING: u32 = 1 << 1;
pub const RES_FLAG_PRIORITIZE: u32 = 1 << 2;
pub const RES_FLAG_SPLIT_GT_MAX: u32 = 1 << 3;
pub const RES_FLAG_KERATINIZED: u32 = 1 << 4;
pub const RP_KILL_AT_EDGE: u32 = 1 << 0;
pub const RP_CELL_AGING: u32 = 1 << 1;
pub const RP_CAN_SPAWN: u32 = 1 << 2;
pub const RP_USE_FRICTION: u32 = 1 << 3;
pub const RP_MOBILE_FOOD: u32 = 1 << 4;
pub const RP_HAS_BONDS: u32 = 1 << 5;
pub const RP_HAS_SIGNALS: u32 = 1 << 6;
pub const RP_ZONE_ACTIVE: u32 = 1 << 0;
pub const RP_ZONE_WATER_DENSITY: u32 = 1 << 1;
pub const RP_ZONE_LIGHT: u32 = 1 << 2;
pub const MAX_RES_EVENTS: usize = 4096;

const _: () = assert!(MAX_BONDS == 20);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuBond {
    pub partner: u32,
    pub flags: u32,
    pub angle1: f32,
    pub angle2: f32,
    pub stiffness: f32,
    pub length_offset: f32,
}

impl GpuBond {
    #[inline]
    pub fn empty() -> Self {
        Self { partner: u32::MAX, flags: 0, angle1: 0.0, angle2: 0.0, stiffness: 0.0, length_offset: 0.0 }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuResFood {
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub mass: f32,
    pub coating: f32,
    pub toxicity: f32,
    pub pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuResParams {
    pub cell_count: u32,
    pub food_count: u32,
    pub grid_mask: u32,
    pub max_neighbor_checks: u32,
    pub flags: u32,
    pub dt: f32,
    pub inv_cell_size: f32,
    pub dish_radius: f32,
    pub inv_dish_radius: f32,
    pub viscosity: f32,
    pub gravity: f32,
    pub base_density: f32,
    pub density_gradient: f32,
    pub light_amount: f32,
    pub light_range: f32,
    pub sun_cos: f32,
    pub sun_sin: f32,
    pub salinity: f32,
    pub nitrates: f32,
    pub static_friction: f32,
    pub dynamic_friction: f32,
    pub food_decay: f32,
    pub max_food_r: f32,
    pub bond_stride: u32,
    pub zone_surface_y: f32,
    pub zone_air_density: f32,
    pub zone_air_viscosity: f32,
    pub zone_air_gravity_mult: f32,
    pub zone_water_density: f32,
    pub zone_surface_light: f32,
    pub zone_water_light_falloff: f32,
    pub zone_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuResCell {
    pub x: f32, pub y: f32, pub vx: f32, pub vy: f32,
    pub angle: f32, pub ang_vel: f32, pub spin_angle: f32, pub spin_vel: f32,
    pub radius: f32, pub mass: f32, pub nitrate: f32, pub age: f32,
    pub dna_damage: f32, pub d_dna_damage: f32, pub injury: f32, pub tail_phase: f32,
    pub s0: f32, pub s1: f32, pub s2: f32, pub s3: f32,
    pub lift: f32, pub stiffness: f32, pub split_mass: f32, pub density_or_swim: f32,
    pub cr: f32, pub cg: f32, pub cb: f32, pub target_rgb: u32,
    pub cell_type: u32, pub flags: u32, pub d_lift: f32, pub bond_count: u32,
    pub nutrient_priority: f32, pub myo_contract: f32, pub myo_bend: f32, pub myo_lift: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuRenderOut {
    pub x: f32, pub y: f32, pub radius: f32, pub angle: f32,
    pub mass: f32, pub flags_rgb: u32, pub tail_phase: f32, pub pad0: u32,
}

const _: () = assert!(std::mem::size_of::<GpuBond>() == 24 && std::mem::align_of::<GpuBond>() == 4);
const _: () = assert!(std::mem::size_of::<GpuResFood>() == 32 && std::mem::align_of::<GpuResFood>() == 4);
const _: () = assert!(std::mem::size_of::<GpuResParams>() == 128 && std::mem::align_of::<GpuResParams>() == 4);
const _: () = assert!(std::mem::size_of::<GpuResCell>() == 144 && std::mem::align_of::<GpuResCell>() == 4);
const _: () = assert!(std::mem::size_of::<GpuRenderOut>() == 32 && std::mem::align_of::<GpuRenderOut>() == 4);

#[inline]
pub fn pack_res_food(f: &Food) -> GpuResFood {
    GpuResFood { x: f.x, y: f.y, vx: f.vx, vy: f.vy, mass: f.mass, coating: f.coating, toxicity: f.toxicity, pad0: 0 }
}

#[inline]
pub fn pack_res_cell(c: &Cell) -> GpuResCell {
    let m = &c.genome.modes[c.mode_idx.min(MAX_MODES - 1)];
    let tr = (m.color[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    let tg = (m.color[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    let tb = (m.color[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    let dos = match c.cell_type {
        CellType::Flagellocyte => if m.swim_signal.eq_type == 0 { m.swim_force as f32 } else { c.swim_force_cache as f32 },
        CellType::Buoyocyte => if m.density_signal.eq_type == 0 { m.density as f32 } else { m.eval_density(&c.signal_inputs()) as f32 },
        _ => 0.0,
    };
    let mut fl = ((m.max_connections.min(MAX_BONDS) as u32) << 8) | (((m.secretion_type as u32) & 0xFu32) << 16);
    if c.dead { fl |= RES_FLAG_DEAD; }
    if c.sleeping { fl |= RES_FLAG_SLEEPING; }
    if m.prioritize { fl |= RES_FLAG_PRIORITIZE; }
    if m.split_mass > MAX_MASS { fl |= RES_FLAG_SPLIT_GT_MAX; }
    let gptr = Arc::as_ptr(&c.genome) as usize;
    let gtag = ((gptr.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 52) as u32) & 0xFFFu32;
    fl |= gtag << 20;
    GpuResCell {
        x: c.x as f32, y: c.y as f32, vx: c.vx as f32, vy: c.vy as f32,
        angle: c.angle as f32, ang_vel: c.ang_vel as f32,
        spin_angle: c.spin_angle as f32, spin_vel: c.spin_vel as f32,
        radius: c.radius as f32, mass: c.mass as f32, nitrate: c.nitrate as f32, age: c.age as f32,
        dna_damage: c.dna_damage, d_dna_damage: c.d_dna_damage, injury: c.injury, tail_phase: c.tail_phase,
        s0: c.signals[0] as f32, s1: c.signals[1] as f32, s2: c.signals[2] as f32, s3: c.signals[3] as f32,
        lift: c.lift as f32, stiffness: m.stiffness as f32, split_mass: m.split_mass as f32, density_or_swim: dos,
        cr: c.color[0], cg: c.color[1], cb: c.color[2], target_rgb: tr | (tg << 8) | (tb << 16),
        cell_type: c.cell_type as u32, flags: fl, d_lift: c.d_lift as f32, bond_count: c.bond_count.min(MAX_BONDS) as u32,
        nutrient_priority: m.nutrient_priority as f32, myo_contract: if c.cell_type == CellType::Ciliocyte { let inp = c.signal_inputs(); if c.mirror { m.eval_cilia_right(&inp) as f32 } else { m.eval_cilia_left(&inp) as f32 } } else { c.myo_contract }, myo_bend: if c.cell_type == CellType::Ciliocyte { let inp = c.signal_inputs(); if c.mirror { m.eval_cilia_left(&inp) as f32 } else { m.eval_cilia_right(&inp) as f32 } } else { c.myo_bend }, myo_lift: c.myo_lift,
    }
}

const WGSL_RES_COMMON: &str = r#"
const MIN_R: f32 = 0.013416407864998739;
const MAX_R: f32 = 0.03;
const MASS_TO_RADIUS_DIVISOR: f32 = 400.0;
const MIN_MASS: f32 = 0.072;
const MAX_MASS: f32 = 0.36;
const FOOD_EAT_RATE: f32 = 1.0;
const CELL_REP_K: f32 = 500.0;
const WALL_REPULSION_K: f32 = 500.0;
const PI_F: f32 = 3.14159265;
const TAU_F: f32 = 6.28318530;
const MAX_PHASE: f32 = 0.55850536;
const MAX_BONDS_U: u32 = 20u;
const FLAG_DEAD: u32 = 1u; const FLAG_LIPASE: u32 = 16u; const FLAG_PHAGO_H: u32 = 32u; const FLAG_IS_LIPO: u32 = 64u; const FLAG_IS_DEVOR: u32 = 128u; const FLAG_IS_KER: u32 = 256u; const FLAG_IS_SECRO_1: u32 = 512u; const FLAG_IS_SECRO_2: u32 = 1024u;
const RES_FLAG_DEAD: u32 = 1u; const RES_FLAG_SLEEPING: u32 = 2u; const RES_FLAG_PRIORITIZE: u32 = 4u; const RES_FLAG_SPLIT_GT_MAX: u32 = 8u;
const RP_KILL_AT_EDGE: u32 = 1u; const RP_CELL_AGING: u32 = 2u; const RP_CAN_SPAWN: u32 = 4u; const RP_USE_FRICTION: u32 = 8u;
const RP_MOBILE_FOOD: u32 = 16u; const RP_HAS_BONDS: u32 = 32u; const RP_HAS_SIGNALS: u32 = 64u;
const RP_ZONE_ACTIVE: u32 = 1u; const RP_ZONE_WATER_DENSITY: u32 = 2u; const RP_ZONE_LIGHT: u32 = 4u;
struct GpuBond { partner: u32, flags: u32, angle1: f32, angle2: f32, stiffness: f32, length_offset: f32 };
struct ResFood { x: f32, y: f32, vx: f32, vy: f32, mass: f32, coating: f32, toxicity: f32, pad0: u32 };
struct ResParams {
    cell_count: u32, food_count: u32, grid_mask: u32, max_neighbor_checks: u32,
    flags: u32, dt: f32, inv_cell_size: f32, dish_radius: f32,
    inv_dish_radius: f32, viscosity: f32, gravity: f32, base_density: f32,
    density_gradient: f32, light_amount: f32, light_range: f32, sun_cos: f32,
    sun_sin: f32, salinity: f32, nitrates: f32, static_friction: f32,
    dynamic_friction: f32, food_decay: f32, max_food_r: f32, bond_stride: u32,
    zone_surface_y: f32, zone_air_density: f32, zone_air_viscosity: f32, zone_air_gravity_mult: f32,
    zone_water_density: f32, zone_surface_light: f32, zone_water_light_falloff: f32, zone_flags: u32,
};
struct ResCell {
    x: f32, y: f32, vx: f32, vy: f32, angle: f32, ang_vel: f32, spin_angle: f32, spin_vel: f32,
    radius: f32, mass: f32, nitrate: f32, age: f32, dna_damage: f32, d_dna_damage: f32, injury: f32, tail_phase: f32,
    s0: f32, s1: f32, s2: f32, s3: f32, lift: f32, stiffness: f32, split_mass: f32, density_or_swim: f32,
    cr: f32, cg: f32, cb: f32, target_rgb: u32, cell_type: u32, flags: u32, d_lift: f32, bond_count: u32,
    nutrient_priority: f32, myo_contract: f32, myo_bend: f32, myo_lift: f32,
};
struct HCell { x: f32, y: f32, radius: f32, stiffness: f32, flags: u32 };
struct RenderOut { x: f32, y: f32, radius: f32, angle: f32, mass: f32, flags_rgb: u32, tail_phase: f32, pad0: u32 };
fn is_fin(v: f32) -> bool { return (bitcast<u32>(v) & 0x7F800000u) != 0x7F800000u; }
fn sclamp(v: f32, lo: f32, hi: f32) -> f32 { return select(0.0, clamp(v, lo, hi), is_fin(v)); }
fn hcoords(ix: i32, iy: i32, mask: u32) -> u32 { return ((bitcast<u32>(ix) * 73856093u) ^ (bitcast<u32>(iy) * 19349663u)) & mask; }
fn off3(oi: u32) -> vec2<i32> {
    switch (oi) {
        case 0u: { return vec2<i32>(0, 0); } case 1u: { return vec2<i32>(1, 0); } case 2u: { return vec2<i32>(-1, 0); }
        case 3u: { return vec2<i32>(0, 1); } case 4u: { return vec2<i32>(0, -1); } case 5u: { return vec2<i32>(1, 1); }
        case 6u: { return vec2<i32>(-1, 1); } case 7u: { return vec2<i32>(1, -1); } default: { return vec2<i32>(-1, -1); }
    }
}
fn wrap_ang(a: f32) -> f32 { if (!is_fin(a)) { return 0.0; } let w = a - TAU_F * floor((a + PI_F) / TAU_F); return select(w, PI_F, w <= -PI_F); }
fn wrap_phase(p: f32, mp: f32) -> f32 { if (!is_fin(p)) { return 0.0; } if (p > mp || p < -mp) { return p - mp * floor(p / mp); } return p; }
fn sharing_mass(c: ResCell) -> f32 { return select(c.mass, c.mass * (1.0 / 6.0), c.cell_type == 4u); }
fn eff_priority(c: ResCell) -> f32 {
    var p = c.nutrient_priority;
    if ((c.flags & RES_FLAG_SPLIT_GT_MAX) != 0u && sharing_mass(c) > 0.3456) { p = 0.0; }
    if ((c.flags & RES_FLAG_PRIORITIZE) != 0u && c.mass < 0.0936) { p = p + 462.96296296296276 * (0.0936 - c.mass); }
    return p;
}
fn metab_u(ct: u32) -> f32 {
    switch (ct) {
        case 0u: { return 0.1; } case 1u: { return 0.1; } case 2u: { return 0.25; } case 3u: { return 0.1; }
        case 4u: { return 0.005; } case 5u: { return 0.01; } case 6u: { return 0.02; } case 7u: { return 0.01; }
        case 8u: { return 0.2; } case 9u: { return 0.02; } case 10u: { return 0.01; } case 11u: { return 0.01; }
        case 12u: { return 0.02; } case 13u: { return 0.02; } case 14u: { return 0.03; } case 15u: { return 0.02; }
        case 16u: { return 0.005; } case 17u: { return 0.005; } default: { return 0.1; }
    }
}
"#;

const WGSL_RES_PRE: &str = r#"
@group(0) @binding(0) var<uniform> rp: ResParams;
@group(0) @binding(1) var<storage, read_write> res_cells: array<ResCell>;
@group(0) @binding(2) var<storage, read_write> hcells: array<HCell>;
@group(0) @binding(3) var<storage, read_write> status: array<atomic<u32>>;
@compute @workgroup_size(128) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x; if (i >= rp.cell_count) { return; }
    var c = res_cells[i];
    if ((c.flags & RES_FLAG_DEAD) != 0u) { hcells[i] = HCell(0.0, 0.0, 0.0, 1.0, FLAG_DEAD | select(0u, FLAG_IS_LIPO, c.cell_type == 4u)); return; }
    let dt = rp.dt; var dead = false;
    if (c.age > 5.0 * dt && c.radius > 1e-6) {
        let rm = select(c.mass, min(c.mass, MAX_MASS), c.cell_type == 4u);
        c.radius = min(c.radius + ((rm / MASS_TO_RADIUS_DIVISOR) / c.radius - c.radius) * 5.0 * dt, MAX_R);
    }
    c.spin_vel = select(0.0, clamp(c.spin_vel, -50.0, 50.0), is_fin(c.spin_vel));
    c.spin_angle = wrap_ang(c.spin_angle + c.spin_vel * dt);
    if (!is_fin(c.radius) || c.radius > MAX_R || c.radius < MIN_R || c.mass < MIN_MASS || c.dna_damage > 1.0 || c.injury > 1.0 || !is_fin(c.x) || !is_fin(c.y) || !is_fin(c.mass)) { dead = true; }
    if ((rp.flags & RP_CELL_AGING) == 0u) { c.age = min(c.age, 0.55); } else if (c.age > 240.0) { dead = true; }
    c.x = c.x + c.vx * dt; c.y = c.y + c.vy * dt; c.angle = wrap_ang(c.angle + c.ang_vel * dt);
    let d2 = c.x * c.x + c.y * c.y; let mr = max(rp.dish_radius - c.radius, 0.0);
    if (!is_fin(d2)) { dead = true; } else if (d2 > mr * mr) {
        if ((rp.flags & RP_KILL_AT_EDGE) != 0u) { dead = true; c.mass = 0.0; }
        else {
            let d = max(sqrt(d2), 1e-6); let nx = c.x / d; let ny = c.y / d; c.x = nx * mr; c.y = ny * mr;
            let vn = c.vx * nx + c.vy * ny; if (vn > 0.0) { c.vx = c.vx - 1.2 * vn * nx; c.vy = c.vy - 1.2 * vn * ny; }
        }
    }
    if (dead) {
        c.flags = c.flags | RES_FLAG_DEAD; if ((atomicLoad(&status[0]) & 1u) == 0u) { atomicOr(&status[0], 1u); } atomicAdd(&status[1], 1u); res_cells[i] = c;
        hcells[i] = HCell(0.0, 0.0, 0.0, 1.0, FLAG_DEAD | select(0u, FLAG_IS_LIPO, c.cell_type == 4u)); return;
    }
    let eff_m = select(c.mass, 0.072 + ((c.mass - 0.072) / 2.088) * 0.288, c.cell_type == 4u);
    let max_conn = (c.flags >> 8u) & 0xFFu;
    if ((rp.flags & RP_CAN_SPAWN) != 0u && c.cell_type != 16u && c.age > 0.5 && c.mass > c.split_mass && eff_m > c.split_mass && c.nitrate > 0.2 && c.bond_count <= max_conn) { if ((atomicLoad(&status[0]) & 2u) == 0u) { atomicOr(&status[0], 2u); } }
    let ct_lerp = min(8.0 * dt, 1.0);
    c.cr = c.cr + (f32(c.target_rgb & 255u) * (1.0 / 255.0) - c.cr) * ct_lerp;
    c.cg = c.cg + (f32((c.target_rgb >> 8u) & 255u) * (1.0 / 255.0) - c.cg) * ct_lerp;
    c.cb = c.cb + (f32((c.target_rgb >> 16u) & 255u) * (1.0 / 255.0) - c.cb) * ct_lerp;
    c.d_dna_damage = c.d_dna_damage - 0.05 * c.d_dna_damage * dt;
    c.dna_damage = c.dna_damage + (min(c.d_dna_damage, 10.0) - c.dna_damage) * 0.05 * dt;
    if (c.nitrate < rp.nitrates) { c.nitrate = min(c.nitrate + 1.2 * (rp.nitrates - c.nitrate) * dt, 1.0); }
    c.d_lift = -c.lift * 0.3; c.age = c.age + dt;
    if (c.cell_type == 1u) {
        let thrust = clamp(c.density_or_swim, 0.0, 1.0);
        c.mass = c.mass - thrust * (0.008 + thrust * 0.0409756) * dt;
        c.tail_phase = wrap_phase(c.tail_phase + thrust * dt, MAX_PHASE);
    } else if (c.cell_type == 9u) { c.nitrate = 1.0; }
    else if (c.cell_type == 14u) {
        if (c.nitrate > 0.25) { c.nitrate = max(c.nitrate - 0.45 * dt, 0.25); }
        if (c.nitrate >= 0.20) { c.tail_phase = wrap_phase(c.tail_phase + dt, 1000.0); }
    } else if (c.cell_type == 2u || c.cell_type == 6u || c.cell_type == 16u) {
        if (!is_fin(c.spin_vel)) { c.spin_vel = 0.0; }
        if (is_fin(c.ang_vel)) {
            let dv = c.ang_vel - c.spin_vel; let raw_step = dv * abs(dv) * dt;
            let step = select(dv, select(max(raw_step, dv), min(raw_step, dv), dv >= 0.0), is_fin(raw_step));
            c.spin_vel = clamp(c.spin_vel + step, -50.0, 50.0);
        } else { c.spin_vel = 0.0; }
    } else if (c.cell_type == 17u) {
        c.mass = c.mass - (abs(c.myo_contract) + abs(c.myo_bend)) * dt * 0.001;
    }
    let sal_scale = max(1.38571428571 - 1.28571428571 * rp.salinity, 0.1);
    c.mass = c.mass - metab_u(c.cell_type) * sal_scale * 400.0 * (c.radius + 0.0075) * c.radius * dt;
    if (!is_fin(c.mass) || c.mass < MIN_MASS) {
        c.mass = max(c.mass, 0.0); c.flags = c.flags | RES_FLAG_DEAD; if ((atomicLoad(&status[0]) & 1u) == 0u) { atomicOr(&status[0], 1u); } atomicAdd(&status[1], 1u); res_cells[i] = c;
        hcells[i] = HCell(0.0, 0.0, 0.0, 1.0, FLAG_DEAD | select(0u, FLAG_IS_LIPO, c.cell_type == 4u)); return;
    }
    var hfl = 0u;
    if (c.cell_type == 0u && c.mass < MAX_MASS) { hfl = hfl | FLAG_PHAGO_H; }
    if (c.cell_type == 4u) { hfl = hfl | FLAG_IS_LIPO; }
    if (c.cell_type == 3u) { hfl = hfl | FLAG_IS_DEVOR; }
    if (c.cell_type == 5u) { hfl = hfl | FLAG_IS_KER; }
    if (c.cell_type == 14u && c.nitrate >= 0.2) {
        let st = (c.flags >> 16u) & 0xFu;
        if (st == 1u) { hfl = hfl | FLAG_IS_SECRO_1; }
        else if (st == 2u) { hfl = hfl | FLAG_IS_SECRO_2; }
    }
    res_cells[i] = c; hcells[i] = HCell(c.x, c.y, c.radius, c.stiffness, hfl);
}"#;

const WGSL_RES_GRID: &str = r#"
@group(0) @binding(0) var<uniform> rp: ResParams;
@group(0) @binding(1) var<storage, read> hcells: array<HCell>;
@group(0) @binding(2) var<storage, read_write> heads: array<atomic<i32>>;
@group(0) @binding(3) var<storage, read_write> next: array<i32>;
@compute @workgroup_size(128) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x; if (i >= rp.cell_count) { return; } let c = hcells[i]; if ((c.flags & FLAG_DEAD) != 0u) { return; }
    let fx = floor(c.x * rp.inv_cell_size); let fy = floor(c.y * rp.inv_cell_size);
    if (!is_fin(fx) || !is_fin(fy) || abs(fx) > 1.0e8 || abs(fy) > 1.0e8) { return; }
    next[i] = atomicExchange(&heads[hcoords(i32(fx), i32(fy), rp.grid_mask)], i32(i) + 1);
}"#;

const WGSL_RES_FOOD: &str = r#"
@group(0) @binding(0) var<uniform> rp: ResParams;
@group(0) @binding(1) var<storage, read> src: array<ResCell>;
@group(0) @binding(2) var<storage, read> hcells: array<HCell>;
@group(0) @binding(3) var<storage, read> heads: array<i32>;
@group(0) @binding(4) var<storage, read> next: array<i32>;
@group(0) @binding(5) var<storage, read_write> foods: array<ResFood>;
@group(0) @binding(6) var<storage, read_write> eat_accum: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> status: array<atomic<u32>>;
@compute @workgroup_size(128) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let fi = gid.x; if (fi >= rp.food_count) { return; }
    var f = foods[fi];
    if (!is_fin(f.mass) || f.mass <= 0.0 || !is_fin(f.x) || !is_fin(f.y)) {
        if (f.mass != 0.0 || f.x > -1.0e5) { f.mass = 0.0; f.x = -1.0e6; f.y = -1.0e6; foods[fi] = f; }
        return;
    }
    f.mass = f.mass - rp.food_decay;
    if (!is_fin(f.mass) || f.mass <= 0.0) { f.mass = 0.0; f.x = -1.0e6; f.y = -1.0e6; atomicAdd(&status[2], 1u); foods[fi] = f; return; }
    let mobile = (rp.flags & RP_MOBILE_FOOD) != 0u;
    var vx = select(0.0, f.vx, is_fin(f.vx)); var vy = select(0.0, f.vy, is_fin(f.vy));
    let bx = floor(f.x * rp.inv_cell_size); let by = floor(f.y * rp.inv_cell_size);
    var ate = false;
    if (is_fin(bx) && is_fin(by) && abs(bx) <= 1.0e8 && abs(by) <= 1.0e8) {
        var s0 = 0xFFFFFFFFu; var s1 = 0xFFFFFFFFu; var s2 = 0xFFFFFFFFu; var s3 = 0xFFFFFFFFu; var s4 = 0xFFFFFFFFu; var s5 = 0xFFFFFFFFu; var s6 = 0xFFFFFFFFu; var s7 = 0xFFFFFFFFu; var chk = 0u;
        for (var oi = 0u; oi < 9u; oi = oi + 1u) {
            if ((ate && !mobile) || chk >= rp.max_neighbor_checks) { break; }
            let off = off3(oi); let h = hcoords(i32(bx) + off.x, i32(by) + off.y, rp.grid_mask);
            if (heads[h] <= 0) { continue; } if (h == s0 || h == s1 || h == s2 || h == s3 || h == s4 || h == s5 || h == s6 || h == s7) { continue; } switch (oi) { case 0u: { s0 = h; } case 1u: { s1 = h; } case 2u: { s2 = h; } case 3u: { s3 = h; } case 4u: { s4 = h; } case 5u: { s5 = h; } case 6u: { s6 = h; } case 7u: { s7 = h; } default: {} }
            var cur = heads[h];
            while (cur > 0 && chk < rp.max_neighbor_checks) {
                let ci = u32(cur - 1); if (ci >= rp.cell_count) { break; } cur = next[ci]; chk = chk + 1u;
                let hc = hcells[ci]; if ((hc.flags & FLAG_DEAD) != 0u) { continue; }
                if (!mobile && (hc.flags & (FLAG_PHAGO_H | FLAG_LIPASE)) == 0u) { continue; }
                let dx = hc.x - f.x; let dy = hc.y - f.y; let d2 = dx * dx + dy * dy; let reach = hc.radius + 0.007;
                if (d2 >= reach * reach) { continue; }
                if ((hc.flags & FLAG_LIPASE) != 0u) { f.coating = max(0.0, f.coating - rp.dt); f.toxicity = max(0.0, f.toxicity - rp.dt); }
                if (mobile && d2 < hc.radius * hc.radius && d2 > 1e-12) {
                    let d = sqrt(d2); let push = ((500.0 * (hc.radius - d)) * 3.0) / d;
                    vx = vx - dx * push * rp.dt; vy = vy - dy * push * rp.dt;
                }
                if (!ate && f.coating <= 0.0 && f.toxicity <= 0.0 && (hc.flags & FLAG_PHAGO_H) != 0u) {
                    let src_m = src[ci].mass;
                    if (is_fin(src_m) && is_fin(f.mass)) {
                    let room_u = u32(clamp(MAX_MASS - src_m, 0.0, MAX_MASS) * 1000000.0);
                    let want_u = u32(clamp(min(f.mass, FOOD_EAT_RATE * rp.dt), 0.0, MAX_MASS) * 1000000.0);
                    if (want_u > 0u && room_u > 0u) {
                        var old_e = atomicLoad(&eat_accum[ci]);
                        loop {
                            if (old_e >= room_u) { break; }
                            let take_u = min(want_u, room_u - old_e);
                            let res = atomicCompareExchangeWeak(&eat_accum[ci], old_e, old_e + take_u);
                            if (res.exchanged) { f.mass = max(0.0, f.mass - f32(take_u) * 1.0e-6); ate = true; break; }
                            old_e = res.old_value;
                        }
                        if (ate && !mobile) { break; }
                    }
                    }
                }
            }
        }
    }
    if (mobile) {
        let drag = clamp(0.2 * rp.viscosity * rp.dt, 0.0, 0.95);
        vx = vx * (1.0 - drag); vy = vy * (1.0 - drag); f.x = f.x + vx * rp.dt; f.y = f.y + vy * rp.dt;
        let d2 = f.x * f.x + f.y * f.y;
        if (d2 > rp.max_food_r * rp.max_food_r && rp.max_food_r > 0.0) {
            if ((rp.flags & RP_KILL_AT_EDGE) != 0u) { f.mass = 0.0; }
            else {
                let d = max(sqrt(d2), 1e-5); let nx = f.x / d; let ny = f.y / d;
                f.x = nx * rp.max_food_r; f.y = ny * rp.max_food_r;
                let vn = vx * nx + vy * ny; if (vn > 0.0) { vx = vx - 2.0 * vn * nx; vy = vy - 2.0 * vn * ny; }
            }
        }
        f.vx = vx; f.vy = vy;
    }
    if (f.mass <= 0.0) { f.mass = 0.0; f.x = -1.0e6; f.y = -1.0e6; atomicAdd(&status[2], 1u); }
    foods[fi] = f;
}"#;

const WGSL_RES_POST: &str = r#"
@group(0) @binding(0) var<uniform> rp: ResParams;
@group(0) @binding(1) var<storage, read> src: array<ResCell>;
@group(0) @binding(2) var<storage, read_write> dst: array<ResCell>;
@group(0) @binding(3) var<storage, read> hcells: array<HCell>;
@group(0) @binding(4) var<storage, read> heads: array<i32>;
@group(0) @binding(5) var<storage, read> next: array<i32>;
@group(0) @binding(6) var<storage, read_write> bonds: array<GpuBond>;
@group(0) @binding(7) var<storage, read> eat_accum: array<u32>;
@group(0) @binding(8) var<storage, read_write> status: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read_write> events: array<u32>;
@compute @workgroup_size(128) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x; if (i >= rp.cell_count) { return; }
    let src_i = src[i];
    if ((src_i.flags & RES_FLAG_DEAD) != 0u) { dst[i] = src_i; return; }
    var c = src_i; let dt = rp.dt; let has_food = rp.food_count > 0u;
    if (has_food) {
        let bite_i = f32(eat_accum[i]) * 1.0e-6;
        if (bite_i > 0.0) {
            let old_m = max(c.mass, 1e-9); let new_m = old_m + bite_i;
            c.vx = (c.vx * old_m) / new_m; c.vy = (c.vy * old_m) / new_m; c.mass = new_m;
        }
    }
    let m_body = select(c.mass, min(c.mass, MAX_MASS), c.cell_type == 4u);
    let m_safe = max(m_body, 1e-9);
    var fx = 0.0; var fy = 0.0; var torque = 0.0; var d_lift = c.d_lift;
    var dm = 0.0; var dn = 0.0; var dd = 0.0;
    if (c.cell_type == 1u) { let thrust = clamp(c.density_or_swim, 0.0, 1.0); fx = fx + cos(c.angle) * thrust; fy = fy + sin(c.angle) * thrust; }
    if ((rp.flags & RP_HAS_BONDS) != 0u && c.bond_count > 0u) {
        let old_bc = min(c.bond_count, rp.bond_stride); let base_off = i * rp.bond_stride;
        let prio_i = eff_priority(src_i); let share_i = sharing_mass(src_i); var out_b = 0u;
        for (var b = 0u; b < old_bc; b = b + 1u) {
            let bond = bonds[base_off + b]; let j = bond.partner;
            if (j >= rp.cell_count || j == i) { continue; }
            let other = src[j]; if ((other.flags & RES_FLAG_DEAD) != 0u) { continue; }
            let d_min = min(src_i.radius, other.radius); let d_max = max(src_i.radius, other.radius);
            var d16_i = 0.0; var d16_j = 0.0; var a1 = bond.angle1; var a2 = bond.angle2; var lift_diff = -src_i.lift + other.lift;
            if (src_i.cell_type == 12u) { let cm1 = cos(a1); lift_diff = lift_diff - src_i.myo_lift * cm1; d16_i = cm1 * cm1 * src_i.radius * src_i.myo_contract; a1 = a1 + cm1 * src_i.myo_bend; }
            if (other.cell_type == 12u) { let cm2 = cos(a2); lift_diff = lift_diff + other.myo_lift * cm2; d16_j = cm2 * cm2 * other.radius * other.myo_contract; a2 = a2 + cm2 * other.myo_bend; }
            let d16 = clamp(d_min * 0.4 + select(d16_j + d16_i, d16_i + d16_j, i < j), 0.0, d_min);
            let t1 = src_i.angle + a1; let t2 = other.angle + a2;
            let arm_i = (src_i.radius - d16) + bond.length_offset; let arm_j = (other.radius - d16) + bond.length_offset;
            let r1x = cos(t1) * arm_i; let r1y = sin(t1) * arm_i; let r2x = cos(t2) * arm_j; let r2y = sin(t2) * arm_j;
            let dx = (other.x + r2x) - (src_i.x + r1x); let dy = (other.y + r2y) - (src_i.y + r1y);
            let dist_sq = dx * dx + dy * dy; if (!is_fin(dist_sq) || dist_sq > 4.0 * d_max * d_max) { continue; }
            let v1x = c.vx - src_i.ang_vel * r1y; let v1y = c.vy + src_i.ang_vel * r1x;
            let o_eat = select(0.0, f32(eat_accum[j]) * 1.0e-6, has_food); let o_ms = other.mass + o_eat;
            let m_j = select(o_ms, min(o_ms, MAX_MASS), other.cell_type == 4u);
            var o_vx = other.vx; var o_vy = other.vy;
            if (o_eat > 0.0) { let sc_o = max(other.mass, 1e-9) / o_ms; o_vx = o_vx * sc_o; o_vy = o_vy * sc_o; }
            let v2x = o_vx - other.ang_vel * r2y; let v2y = o_vy + other.ang_vel * r2x;
            let damp = ((25.0 * m_body * m_j) / max(m_body + m_j, 1e-9)) / f32(max(max(old_bc, other.bond_count), 1u));
            let fbx = (v2x - v1x) * damp + dx * (1.0 + (2.0 * dist_sq) / 0.0036) * ((30.0 * MIN_R) / (MIN_R + 2.0 * bond.length_offset));
            let fby = (v2y - v1y) * damp + dy * (1.0 + (2.0 * dist_sq) / 0.0036) * ((30.0 * MIN_R) / (MIN_R + 2.0 * bond.length_offset));
            fx = fx + fbx; fy = fy + fby; d_lift = d_lift + lift_diff;
            let mx = 0.5 * (src_i.x + r1x + other.x + r2x); let my = 0.5 * (src_i.y + r1y + other.y + r2y);
            torque = torque + (-fbx) * (my - src_i.y) + (mx - src_i.x) * fby;
            let cross_v = r1y * r2x - r1x * r2y; torque = torque + sqrt(abs(cross_v)) * sign(cross_v) * d_min * bond.stiffness;
            dm = dm - clamp((eff_priority(other) * share_i) - (sharing_mass(other) * prio_i), -0.1, 0.1) * dt;
            dn = dn - clamp(src_i.nitrate - other.nitrate, -0.6, 0.6) * dt;
            dd = dd + (other.d_dna_damage - src_i.d_dna_damage) * 3.0 * dt;
            if (out_b != b) { bonds[base_off + out_b] = bond; }
            out_b = out_b + 1u;
        }
        if (out_b != old_bc) { if ((atomicLoad(&status[0]) & 8u) == 0u) { atomicOr(&status[0], 8u); } }
        for (var b = out_b; b < old_bc; b = b + 1u) { bonds[base_off + b] = GpuBond(0xFFFFFFFFu, 0u, 0.0, 0.0, 0.0, 0.0); }
        c.bond_count = out_b;
    }
    let hc = hcells[i]; let si = max(hc.stiffness, 0.05);
    let bx = floor(hc.x * rp.inv_cell_size); let by = floor(hc.y * rp.inv_cell_size);
    if (is_fin(bx) && is_fin(by) && abs(bx) <= 1.0e8 && abs(by) <= 1.0e8) {
        var s0 = 0xFFFFFFFFu; var s1 = 0xFFFFFFFFu; var s2 = 0xFFFFFFFFu; var s3 = 0xFFFFFFFFu; var s4 = 0xFFFFFFFFu; var s5 = 0xFFFFFFFFu; var s6 = 0xFFFFFFFFu; var s7 = 0xFFFFFFFFu; var chk = 0u;
        for (var oi = 0u; oi < 9u; oi = oi + 1u) {
            if (chk >= rp.max_neighbor_checks) { break; }
            let off = off3(oi); let h = hcoords(i32(bx) + off.x, i32(by) + off.y, rp.grid_mask);
            if (heads[h] <= 0) { continue; } if (h == s0 || h == s1 || h == s2 || h == s3 || h == s4 || h == s5 || h == s6 || h == s7) { continue; } switch (oi) { case 0u: { s0 = h; } case 1u: { s1 = h; } case 2u: { s2 = h; } case 3u: { s3 = h; } case 4u: { s4 = h; } case 5u: { s5 = h; } case 6u: { s6 = h; } case 7u: { s7 = h; } default: {} }
            var cur = heads[h];
            while (cur > 0 && chk < rp.max_neighbor_checks) {
                let j = u32(cur - 1); if (j >= rp.cell_count) { break; } cur = next[j]; chk = chk + 1u;
                if (j == i) { continue; } let o = hcells[j]; if ((o.flags & FLAG_DEAD) != 0u) { continue; }
                let dx = hc.x - o.x; let dy = hc.y - o.y; let d2 = dx * dx + dy * dy; let sr = hc.radius + o.radius;
                if (is_fin(d2) && d2 > 1e-10 && d2 < sr * sr) {
                    let d = sqrt(d2); let lens = (((-d + hc.radius - o.radius) * (-d - hc.radius + o.radius)) * ((-d + hc.radius + o.radius) * (d + hc.radius + o.radius))) / d2;
                    let fr = sclamp((lens * CELL_REP_K * (1.0 / ((0.5 / si) + (0.5 / max(o.stiffness, 0.05))))) / d, -1.0e6, 1.0e6);
                    fx = sclamp(fx + dx * fr, -1.0e6, 1.0e6); fy = sclamp(fy + dy * fr, -1.0e6, 1.0e6);
                    if (c.cell_type == 3u && (o.flags & FLAG_IS_KER) == 0u) {
                        let o_cell = src[j];
                        let o_bm = select(o_cell.mass, min(o_cell.mass, MAX_MASS), (o.flags & FLAG_IS_LIPO) != 0u);
                        let drain = min(0.72 * dt, max(o_bm - 0.036, 0.0));
                        if (drain > 0.0) {
                            let o_post = max(select(o_cell.mass - drain, min(o_cell.mass - drain, MAX_MASS), (o.flags & FLAG_IS_LIPO) != 0u), 1e-9);
                            dm = dm + drain;
                            if (o_cell.nitrate > 0.0) {
                                dn = dn + min((o_cell.nitrate * drain) / o_post, o_cell.nitrate);
                            }
                            if (o_cell.d_dna_damage > 0.0) {
                                dd = dd + min((o_cell.d_dna_damage * drain) / o_post, o_cell.d_dna_damage);
                            }
                        }
                    }
                    if ((o.flags & FLAG_IS_DEVOR) != 0u && c.cell_type != 5u) {
                        let drain = min(0.72 * dt, max(m_body - 0.036, 0.0));
                        if (drain > 0.0) {
                            let s_post = max(select(c.mass - drain, min(c.mass - drain, MAX_MASS), c.cell_type == 4u), 1e-9);
                            dm = dm - drain;
                            if (c.nitrate > 0.0) {
                                dn = dn - min((c.nitrate * drain) / s_post, c.nitrate);
                            }
                            if (c.d_dna_damage > 0.0) {
                                dd = dd - min((c.d_dna_damage * drain) / s_post, c.d_dna_damage);
                            }
                        }
                    }
                    if ((o.flags & FLAG_IS_SECRO_1) != 0u && c.cell_type != 5u && !(c.cell_type == 14u && ((c.flags >> 16u) & 0xFu) == 1u)) {
                        dd = dd + 60.0 * dt;
                    }
                    if ((o.flags & FLAG_IS_SECRO_2) != 0u && c.cell_type != 5u && !(c.cell_type == 14u && ((c.flags >> 16u) & 0xFu) == 2u)) {
                        c.injury = c.injury + 0.1 * dt;
                    }
                    if (c.cell_type == 7u && c.age >= 0.1 && c.bond_count < 5u && (src_i.flags & 16u) == 0u && (o.flags & FLAG_IS_KER) == 0u && (src[j].flags & 16u) == 0u) {
                        let slot = atomicAdd(&status[3], 1u);
                        if (slot < 4096u) {
                            events[slot * 2u] = (i & 0x3FFFFFFFu) | (1u << 30u);
                            events[slot * 2u + 1u] = j;
                            if ((atomicLoad(&status[0]) & 16u) == 0u) { atomicOr(&status[0], 16u); }
                        }
                    } else if (c.cell_type == 8u && (o.flags & FLAG_IS_KER) == 0u && (((i * 73856093u) ^ (j * 19349663u)) & 7u) == 0u && (src_i.flags >> 20u) != (src[j].flags >> 20u) && (src[j].flags & 16u) == 0u) {
                        let slot = atomicAdd(&status[3], 1u);
                        if (slot < 4096u) {
                            events[slot * 2u] = (i & 0x3FFFFFFFu) | (2u << 30u);
                            events[slot * 2u + 1u] = j;
                            if ((atomicLoad(&status[0]) & 16u) == 0u) { atomicOr(&status[0], 16u); }
                        }
                    } else if (c.cell_type == 14u && ((c.flags >> 16u) & 0xFu) == 3u && c.nitrate >= 0.2 && c.age > 0.5) {
                        let o_bc = src[j].bond_count;
                        if (o_bc > 0u) {
                            let slot = atomicAdd(&status[3], 1u);
                            if (slot < 4096u) {
                                events[slot * 2u] = (i & 0x3FFFFFFFu) | (3u << 30u);
                                events[slot * 2u + 1u] = j;
                                if ((atomicLoad(&status[0]) & 16u) == 0u) { atomicOr(&status[0], 16u); }
                            }
                        }
                    }
                }
            }
        }
    }
    let r1 = c.radius; let r_origin_sq = c.x * c.x + c.y * c.y; let inner_wall = rp.dish_radius - r1;
    if ((rp.flags & RP_KILL_AT_EDGE) == 0u && is_fin(r_origin_sq) && r_origin_sq >= inner_wall * inner_wall && r_origin_sq > 1e-18) {
        let d_origin = sqrt(r_origin_sq);
        let chord = sqrt(max((-d_origin + r1 - rp.dish_radius) * (-d_origin - r1 + rp.dish_radius) * (-d_origin + r1 + rp.dish_radius) * (d_origin + r1 + rp.dish_radius), 0.0)) / d_origin;
        let wf = sclamp((WALL_REPULSION_K / d_origin) * chord * chord * 2.0 * c.stiffness, -1.0e6, 1.0e6);
        fx = fx - c.x * wf; fy = fy - c.y * wf;
        if (c.cell_type == 17u) {
            let nx = c.x / d_origin; let ny = c.y / d_origin;
            let dw_c = rp.dish_radius - d_origin;
            let rx = dw_c * nx; let ry = dw_c * ny;
            let dvx_c = c.vx - ry * c.ang_vel; let dvy_c = c.vy + rx * c.ang_vel;
            let vn = nx * dvx_c + ny * dvy_c;
            let vtx = dvx_c - nx * vn; let vty = dvy_c - ny * vn;
            let ca_c = cos(c.angle); let sa_c = sin(c.angle);
            let cos_p = ca_c * ny - sa_c * nx;
            var d_a = 0.0;
            if (abs(cos_p) > 0.2) {
                let cmd = select(c.myo_bend, c.myo_contract, cos_p > 0.0);
                d_a = 0.075 * cos_p * cmd;
            }
            let err_x = vtx + ny * d_a; let err_y = vty - nx * d_a;
            let i1_c = max(m_safe * r1 * r1 * 0.7, 1e-12);
            let inv_eff = (1.0 / m_safe) + (dw_c * dw_c) / i1_c;
            if (is_fin(dw_c) && is_fin(inv_eff) && inv_eff > 1e-12) {
                let k_eff = ((1.0 / inv_eff) / dt) * 0.9;
                let fxi = -err_x * k_eff; let fyi = -err_y * k_eff;
                let cross_i = (-fxi) * ny + fyi * nx;
                if (is_fin(fxi) && is_fin(fyi) && is_fin(cross_i)) {
                    c.vx = sclamp(c.vx + (dt * fxi) / m_safe, -50.0, 50.0);
                    c.vy = sclamp(c.vy + (dt * fyi) / m_safe, -50.0, 50.0);
                    c.ang_vel = sclamp(c.ang_vel + (dw_c * cross_i * dt) / i1_c, -50.0, 50.0);
                    if (abs(d_a) > 1e-9 || err_x * err_x + err_y * err_y > 1e-12) {
                        c.flags = c.flags & (~RES_FLAG_SLEEPING);
                    }
                }
            }
        }
    }
    if ((rp.zone_flags & RP_ZONE_ACTIVE) != 0u) {
        let y_up = -c.y;
        let sub = clamp((rp.zone_surface_y - (y_up - r1)) / max(2.0 * r1, 1e-9), 0.0, 1.0);
        let thrust_sub = clamp((rp.zone_surface_y - y_up) / max(3.0 * r1, 1e-9), 0.0, 1.0);
        if (c.cell_type == 1u && thrust_sub < 1.0) {
            let air_frac = 1.0 - thrust_sub;
            let sf = clamp(c.density_or_swim, 0.0, 1.0);
            fx = fx - cos(c.angle) * sf * air_frac;
            fy = fy - sin(c.angle) * sf * air_frac;
        }
        let breach = y_up - (rp.zone_surface_y - r1 * 0.5);
        let meniscus_band = max(r1 * 2.5, 1e-6);
        if (breach > 0.0 && breach < meniscus_band && rp.zone_air_gravity_mult > 0.0 && abs(rp.gravity) > 1e-6) {
            let meniscus_fade = 1.0 - (breach / meniscus_band);
            let tension_scale = min(rp.zone_air_gravity_mult, 10.0) * 0.25 * meniscus_fade;
            fy = fy + min(breach, r1) * 18.0 * tension_scale * m_body;
            if (c.vy < 0.0) { fy = fy - c.vy * 4.5 * tension_scale * m_body; }
            if (c.cell_type == 1u) {
                let sa = sin(c.angle); let ca = cos(c.angle);
                if (sa < 0.0) {
                    let turn_dir = select(-1.0, 1.0, ca >= 0.0);
                    torque = torque + turn_dir * (-sa) * 0.0025 * tension_scale;
                }
            }
        }
        let eff_visc = rp.zone_air_viscosity + (rp.viscosity - rp.zone_air_viscosity) * sub;
        let drag = r1 * eff_visc; let drag_factor = drag * max(1.0 - (dt * drag * 0.5) / m_safe, 0.0);
        fx = fx - c.vx * drag_factor; fy = fy - c.vy * drag_factor;
        if (abs(rp.gravity) > 1e-6) {
            let cd = select(0.0, c.density_or_swim, c.cell_type == 6u);
            let eff_water_base = select(rp.base_density, rp.zone_water_density, (rp.zone_flags & RP_ZONE_WATER_DENSITY) != 0u);
            let water_density = eff_water_base + rp.density_gradient * (c.y * rp.inv_dish_radius);
            let water_fy = (cd - water_density) * rp.gravity * m_body;
            let air_fy = (1.0 - rp.zone_air_density) * rp.gravity * rp.zone_air_gravity_mult * m_body;
            fy = fy - (water_fy * sub + air_fy * (1.0 - sub));
        }
        torque = torque - c.ang_vel * r1 * r1 * r1 * eff_visc * 0.5;
    } else {
        let drag = r1 * rp.viscosity; let drag_factor = drag * max(1.0 - (dt * drag * 0.5) / m_safe, 0.0);
        fx = fx - c.vx * drag_factor; fy = fy - c.vy * drag_factor;
        if (abs(rp.gravity) > 1e-6) {
            let cd = select(0.0, c.density_or_swim, c.cell_type == 6u);
            fy = fy - (cd - (rp.base_density + rp.density_gradient * (c.y * rp.inv_dish_radius))) * rp.gravity * m_body;
        }
        torque = torque - c.ang_vel * r1 * r1 * r1 * rp.viscosity * 0.5;
    }
    let r_safe = max(r1, 1e-6); let inertia = max(0.7 * m_safe * r_safe * r_safe, 1e-12);
    c.lift = clamp(c.lift + d_lift * dt * 10.0, -1.0, 1.0); c.d_lift = d_lift;
    let normal_scale = clamp(1.0 - c.lift * 3.0, 0.0, 4.0);
    let dvx = (fx / m_safe) * dt; let dvy = (fy / m_safe) * dt; let dw = (torque * dt) / inertia;
    if (!is_fin(dvx) || !is_fin(dvy) || !is_fin(dw)) { c.vx = 0.0; c.vy = 0.0; c.ang_vel = 0.0; }
    else if ((rp.flags & RP_USE_FRICTION) == 0u) {
        c.flags = c.flags & (~RES_FLAG_SLEEPING);
        c.vx = sclamp(c.vx + dvx, -50.0, 50.0); c.vy = sclamp(c.vy + dvy, -50.0, 50.0); c.ang_vel = sclamp(c.ang_vel + dw, -50.0, 50.0);
    } else {
        var sleeping = (c.flags & RES_FLAG_SLEEPING) != 0u;
        if (sleeping) {
            let lin_t = max(rp.static_friction, 0.0) * normal_scale * dt;
            if ((c.vx * c.vx + c.vy * c.vy) > 1e-8 || (dvx * dvx + dvy * dvy) > lin_t * lin_t || abs(dw) > (lin_t / r_safe) * 0.6666667) { sleeping = false; }
        }
        if (!sleeping) {
            let vx1 = c.vx + dvx; let vy1 = c.vy + dvy; let w1 = c.ang_vel + dw; let spd = sqrt(vx1 * vx1 + vy1 * vy1);
            var c_lin = 1.0; var c_rot = 0.0;
            if (abs(w1) > 1e-12) {
                let ratio = spd / (r_safe * abs(w1)); let r2 = ratio * ratio;
                let tr = ((0.1 * ratio) + r2) / (((0.1 * ratio) + r2) + 0.15); let rot = (1.0 - ((r2 + ratio) / ((ratio + r2) + 5.0))) * 0.65;
                if (is_fin(tr) && is_fin(rot)) { c_lin = tr; c_rot = rot; }
            }
            let df = max(rp.dynamic_friction, 0.0); let dv_f = c_lin * df * normal_scale * dt; let dw_f = (c_rot * df * m_safe * dt) / inertia;
            var stopped = false;
            if (spd <= dv_f || spd <= 1e-12) { c.vx = 0.0; c.vy = 0.0; stopped = true; } else { let sc = (spd - dv_f) / spd; c.vx = vx1 * sc; c.vy = vy1 * sc; }
            if (abs(w1) <= dw_f) { c.ang_vel = 0.0; if (stopped) { sleeping = true; } } else { c.ang_vel = w1 - sign(w1) * dw_f; }
            c.vx = sclamp(c.vx, -50.0, 50.0); c.vy = sclamp(c.vy, -50.0, 50.0); c.ang_vel = sclamp(c.ang_vel, -50.0, 50.0);
        }
        if (sleeping) { c.flags = c.flags | RES_FLAG_SLEEPING; } else { c.flags = c.flags & (~RES_FLAG_SLEEPING); }
    }
    if (rp.light_amount > 1e-4 && c.cell_type == 2u) {
        let dish_r = max(rp.dish_radius, 0.05);
        var light = 0.0;
        if ((rp.zone_flags & RP_ZONE_LIGHT) != 0u) {
            let norm_depth = max((rp.zone_surface_y - (-c.y)) / dish_r, 0.0);
            light = rp.light_amount * rp.zone_surface_light * exp(-norm_depth * rp.zone_water_light_falloff);
        } else {
            let z = clamp(rp.light_range, 0.1, 2.0); let z_eff = min(z, 1.0);
            let px = c.x / dish_r; let py = c.y / dish_r; let ds = 1.0 + (1.0 - z_eff) * (1.0 - min(sqrt(px * px + py * py), 1.0)) / z_eff;
            light = max(((rp.sun_cos * px + rp.sun_sin * py) * (1.0 - z_eff) + z_eff) / (ds * ds), 0.0) * (1.0 + 0.5 * max(z - 1.0, 0.0)) * rp.light_amount;
        }
        let gain = 400.0 * light * c.radius * c.radius * dt; if (is_fin(gain)) { c.mass = min(c.mass + gain, MAX_MASS); }
    }
    let max_m = select(MAX_MASS, MAX_MASS * 6.0, c.cell_type == 4u); let new_mass = c.mass + dm;
    if (!is_fin(new_mass) || new_mass < MIN_MASS) { c.mass = select(0.0, max(new_mass, 0.0), is_fin(new_mass)); c.flags = c.flags | RES_FLAG_DEAD; }
    else { c.mass = min(new_mass, max_m); }
    c.nitrate = clamp(c.nitrate + dn, 0.0, 1.0); c.d_dna_damage = max(c.d_dna_damage + dd, 0.0);
    if (c.nitrate < 0.1) { c.flags = c.flags | RES_FLAG_DEAD; }
    if ((c.flags & RES_FLAG_DEAD) != 0u) { if ((atomicLoad(&status[0]) & 1u) == 0u) { atomicOr(&status[0], 1u); } atomicAdd(&status[1], 1u); }
    else if ((rp.flags & RP_HAS_SIGNALS) != 0u && (rp.flags & RP_HAS_BONDS) == 0u) {
        if (abs(c.s0) >= 1e-5 || abs(c.s1) >= 1e-5 || abs(c.s2) >= 1e-5 || abs(c.s3) >= 1e-5) {
            let h = 0.25 * dt;
            for (var s = 0u; s < 4u; s = s + 1u) {
                c.s0 = clamp(c.s0 + clamp(-c.s0 * 5.0, -20.0, 20.0) * h, -1.0, 1.0);
                c.s1 = clamp(c.s1 + clamp(-c.s1 * 5.0, -20.0, 20.0) * h, -1.0, 1.0);
                c.s2 = clamp(c.s2 + clamp(-c.s2 * 5.0, -20.0, 20.0) * h, -1.0, 1.0);
                c.s3 = clamp(c.s3 + clamp(-c.s3 * 5.0, -20.0, 20.0) * h, -1.0, 1.0);
            }
            if (abs(c.s0) >= 1e-5 || abs(c.s1) >= 1e-5 || abs(c.s2) >= 1e-5 || abs(c.s3) >= 1e-5) { if ((atomicLoad(&status[0]) & 4u) == 0u) { atomicOr(&status[0], 4u); } }
        }
    }
    dst[i] = c;
}"#;

const WGSL_RES_SIG0: &str = r#"
@group(0) @binding(0) var<uniform> rp: ResParams; @group(0) @binding(1) var<storage, read> cells: array<ResCell>;
@group(0) @binding(2) var<storage, read> bonds: array<GpuBond>; @group(0) @binding(3) var<storage, read_write> sig_out: array<vec4<f32>>;
@compute @workgroup_size(128) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x; if (i >= rp.cell_count) { return; } let c = cells[i]; let s_i = vec4<f32>(c.s0, c.s1, c.s2, c.s3);
    if ((c.flags & RES_FLAG_DEAD) != 0u) { sig_out[i] = s_i; return; }
    var rate = vec4<f32>(0.0);
    if (c.cell_type != 4u && c.bond_count > 0u) {
        let bc = min(c.bond_count, rp.bond_stride); let base_off = i * rp.bond_stride;
        for (var b = 0u; b < bc; b = b + 1u) {
            let j = bonds[base_off + b].partner; if (j >= rp.cell_count || j == i) { continue; }
            let oc = cells[j]; if (oc.cell_type != 4u) { rate = rate + (vec4<f32>(oc.s0, oc.s1, oc.s2, oc.s3) - s_i) * 5.0; }
        }
    }
    sig_out[i] = clamp(s_i + clamp(rate - s_i * 5.0, vec4<f32>(-20.0), vec4<f32>(20.0)) * (0.25 * rp.dt), vec4<f32>(-1.0), vec4<f32>(1.0));
}"#;

const WGSL_RES_SIG_MID: &str = r#"
@group(0) @binding(0) var<uniform> rp: ResParams; @group(0) @binding(1) var<storage, read> cells: array<ResCell>;
@group(0) @binding(2) var<storage, read> bonds: array<GpuBond>; @group(0) @binding(3) var<storage, read> sig_in: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> sig_out: array<vec4<f32>>;
@compute @workgroup_size(128) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x; if (i >= rp.cell_count) { return; } let c = cells[i]; let s_i = sig_in[i];
    if ((c.flags & RES_FLAG_DEAD) != 0u) { sig_out[i] = s_i; return; }
    var rate = vec4<f32>(0.0);
    if (c.cell_type != 4u && c.bond_count > 0u) {
        let bc = min(c.bond_count, rp.bond_stride); let base_off = i * rp.bond_stride;
        for (var b = 0u; b < bc; b = b + 1u) {
            let j = bonds[base_off + b].partner; if (j >= rp.cell_count || j == i) { continue; }
            if (cells[j].cell_type != 4u) { rate = rate + (sig_in[j] - s_i) * 5.0; }
        }
    }
    sig_out[i] = clamp(s_i + clamp(rate - s_i * 5.0, vec4<f32>(-20.0), vec4<f32>(20.0)) * (0.25 * rp.dt), vec4<f32>(-1.0), vec4<f32>(1.0));
}"#;

const WGSL_RES_SIG3: &str = r#"
@group(0) @binding(0) var<uniform> rp: ResParams; @group(0) @binding(1) var<storage, read_write> cells: array<ResCell>;
@group(0) @binding(2) var<storage, read> bonds: array<GpuBond>; @group(0) @binding(3) var<storage, read> sig_in: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> hcells: array<HCell>; @group(0) @binding(5) var<storage, read_write> status: array<atomic<u32>>;
@compute @workgroup_size(128) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x; if (i >= rp.cell_count) { return; } var c = cells[i];
    if ((c.flags & RES_FLAG_DEAD) != 0u) { return; }
    let s_i = sig_in[i]; var rate = vec4<f32>(0.0);
    if (c.cell_type != 4u && c.bond_count > 0u) {
        let bc = min(c.bond_count, rp.bond_stride); let base_off = i * rp.bond_stride;
        for (var b = 0u; b < bc; b = b + 1u) {
            let j = bonds[base_off + b].partner; if (j >= rp.cell_count || j == i) { continue; }
            if ((hcells[j].flags & FLAG_IS_LIPO) == 0u) { rate = rate + (sig_in[j] - s_i) * 5.0; }
        }
    }
    let out_s = clamp(s_i + clamp(rate - s_i * 5.0, vec4<f32>(-20.0), vec4<f32>(20.0)) * (0.25 * rp.dt), vec4<f32>(-1.0), vec4<f32>(1.0));
    if (any(abs(out_s) >= vec4<f32>(1e-5))) { if ((atomicLoad(&status[0]) & 4u) == 0u) { atomicOr(&status[0], 4u); } }
    c.s0 = out_s.x; c.s1 = out_s.y; c.s2 = out_s.z; c.s3 = out_s.w; cells[i] = c;
}"#;

const WGSL_RES_RENDER: &str = r#"
@group(0) @binding(0) var<uniform> rp: ResParams; @group(0) @binding(1) var<storage, read> res_cells: array<ResCell>;
@group(0) @binding(2) var<storage, read_write> render_out: array<RenderOut>;
@compute @workgroup_size(128) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x; if (i >= rp.cell_count) { return; } let c = res_cells[i];
    if ((c.flags & RES_FLAG_DEAD) != 0u) { render_out[i] = RenderOut(-1.0e6, -1.0e6, c.radius, c.angle, 0.0, 0x01000000u, c.tail_phase, 0u); return; }
    let r8 = u32(clamp(c.cr, 0.0, 1.0) * 255.0 + 0.5); let g8 = u32(clamp(c.cg, 0.0, 1.0) * 255.0 + 0.5); let b8 = u32(clamp(c.cb, 0.0, 1.0) * 255.0 + 0.5);
    render_out[i] = RenderOut(c.x, c.y, c.radius, c.angle, c.mass, r8 | (g8 << 8u) | (b8 << 16u), c.tail_phase, 0u);
}"#;

fn mk_res_pipe(dev: &wgpu::Device, lbl: &str, body: &str, entries: &[wgpu::BindGroupLayoutEntry]) -> (wgpu::BindGroupLayout, wgpu::ComputePipeline) {
    let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(lbl), entries });
    let pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(lbl), bind_group_layouts: &[&bgl], push_constant_ranges: &[] });
    let sm = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(lbl), source: wgpu::ShaderSource::Wgsl(Cow::Owned(format!("{}{}", WGSL_RES_COMMON, body))) });
    let pipe = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(lbl), layout: Some(&pl), module: &sm, entry_point: "main", compilation_options: Default::default(), cache: None });
    (bgl, pipe)
}

struct ResidentBindGroups {
    pre: [wgpu::BindGroup; 2], grid: wgpu::BindGroup, food: [wgpu::BindGroup; 2], post: [wgpu::BindGroup; 2],
    sig0: [wgpu::BindGroup; 2], sig_ba: [wgpu::BindGroup; 2], sig_ab: [wgpu::BindGroup; 2], sig3: [wgpu::BindGroup; 2], render: [wgpu::BindGroup; 2],
}

struct ResidentEngine {
    p_pre: (wgpu::BindGroupLayout, wgpu::ComputePipeline), p_grid: (wgpu::BindGroupLayout, wgpu::ComputePipeline),
    p_food: (wgpu::BindGroupLayout, wgpu::ComputePipeline), p_post: (wgpu::BindGroupLayout, wgpu::ComputePipeline),
    p_sig0: (wgpu::BindGroupLayout, wgpu::ComputePipeline), p_sig_mid: (wgpu::BindGroupLayout, wgpu::ComputePipeline),
    p_sig3: (wgpu::BindGroupLayout, wgpu::ComputePipeline), p_render: (wgpu::BindGroupLayout, wgpu::ComputePipeline),
    params: wgpu::Buffer, status: wgpu::Buffer, status_stg: wgpu::Buffer,
    res_cells: [wgpu::Buffer; 2], res_stg: wgpu::Buffer, hcells: wgpu::Buffer, grid_heads: wgpu::Buffer, cell_next: wgpu::Buffer,
    bonds: wgpu::Buffer, bonds_stg: wgpu::Buffer, res_foods: wgpu::Buffer, res_foods_stg: wgpu::Buffer, eat_accum: wgpu::Buffer,
    sig_a: wgpu::Buffer, sig_b: wgpu::Buffer, render_out: wgpu::Buffer, render_stg: wgpu::Buffer, events: wgpu::Buffer, events_stg: wgpu::Buffer,
    status_flag: Arc<AtomicI8>, events_flag: Arc<AtomicI8>, render_flag: Arc<AtomicI8>, foods_flag: Arc<AtomicI8>,
    bgs: Option<ResidentBindGroups>,
    cell_cap: usize, bond_slots_cap: usize, bond_stride: usize, food_cap: usize, grid_cap: usize,
    cell_count: usize, food_count: usize, active_grid: usize, cur_buf: usize, has_bonds: bool, has_signals: bool, bonds_dirty: bool,
    cpu_upload: Vec<GpuResCell>, cpu_bonds: Vec<GpuBond>, cpu_foods: Vec<GpuResFood>,
}

impl ResidentEngine {
    fn new(dev: &wgpu::Device) -> Self {
        let p_pre = mk_res_pipe(dev, "r_pre", WGSL_RES_PRE, &[mk_bgl(0, true, true), mk_bgl(1, false, false), mk_bgl(2, false, false), mk_bgl(3, false, false)]);
        let p_grid = mk_res_pipe(dev, "r_grid", WGSL_RES_GRID, &[mk_bgl(0, true, true), mk_bgl(1, false, true), mk_bgl(2, false, false), mk_bgl(3, false, false)]);
        let p_food = mk_res_pipe(dev, "r_food", WGSL_RES_FOOD, &[mk_bgl(0, true, true), mk_bgl(1, false, true), mk_bgl(2, false, true), mk_bgl(3, false, true), mk_bgl(4, false, true), mk_bgl(5, false, false), mk_bgl(6, false, false), mk_bgl(7, false, false)]);
        let p_post = mk_res_pipe(dev, "r_post", WGSL_RES_POST, &[mk_bgl(0, true, true), mk_bgl(1, false, true), mk_bgl(2, false, false), mk_bgl(3, false, true), mk_bgl(4, false, true), mk_bgl(5, false, true), mk_bgl(6, false, false), mk_bgl(7, false, true), mk_bgl(8, false, false), mk_bgl(9, false, false)]);
        let p_sig0 = mk_res_pipe(dev, "r_sig0", WGSL_RES_SIG0, &[mk_bgl(0, true, true), mk_bgl(1, false, true), mk_bgl(2, false, true), mk_bgl(3, false, false)]);
        let p_sig_mid = mk_res_pipe(dev, "r_sigm", WGSL_RES_SIG_MID, &[mk_bgl(0, true, true), mk_bgl(1, false, true), mk_bgl(2, false, true), mk_bgl(3, false, true), mk_bgl(4, false, false)]);
        let p_sig3 = mk_res_pipe(dev, "r_sig3", WGSL_RES_SIG3, &[mk_bgl(0, true, true), mk_bgl(1, false, false), mk_bgl(2, false, true), mk_bgl(3, false, true), mk_bgl(4, false, true), mk_bgl(5, false, false)]);
        let p_render = mk_res_pipe(dev, "r_ren", WGSL_RES_RENDER, &[mk_bgl(0, true, true), mk_bgl(1, false, true), mk_bgl(2, false, false)]);
        let mk = |l: &str, bytes: u64, u| dev.create_buffer(&wgpu::BufferDescriptor { label: Some(l), size: bytes.max(16), usage: u, mapped_at_creation: false });
        let st_rw = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let st_rw_src = st_rw | wgpu::BufferUsages::COPY_SRC;
        let st_src = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let stg = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
        let (ic, ib, ifd, ig) = (16_384usize, 16usize, 65_536usize, 65_536usize);
        let mut s = Self {
            p_pre, p_grid, p_food, p_post, p_sig0, p_sig_mid, p_sig3, p_render,
            params: mk("r_params", 128, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST),
            status: mk("r_status", 16, st_rw_src), status_stg: mk("r_status_s", 16, stg),
            res_cells: [mk("r_cells_0", (ic * 144) as u64, st_rw_src), mk("r_cells_1", (ic * 144) as u64, st_rw_src)],
            res_stg: mk("r_cells_s", (ic * 144) as u64, stg), hcells: mk("r_hcells", (ic * 20) as u64, st_rw),
            grid_heads: mk("r_grid", (ig * 4) as u64, st_rw), cell_next: mk("r_next", (ic * 4) as u64, st_rw),
            bonds: mk("r_bonds", (ib * 24) as u64, st_rw_src), bonds_stg: mk("r_bonds_s", (ib * 24) as u64, stg),
            res_foods: mk("r_foods", (ifd * 32) as u64, st_rw_src), res_foods_stg: mk("r_foods_s", (ifd * 32) as u64, stg),
            eat_accum: mk("r_eat", (ic * 4) as u64, st_rw), sig_a: mk("r_sig_a", (ic * 16) as u64, st_rw), sig_b: mk("r_sig_b", (ic * 16) as u64, st_rw),
            render_out: mk("r_ren_o", (ic * 32) as u64, st_src), render_stg: mk("r_ren_s", (ic * 32) as u64, stg), events: mk("r_ev", (MAX_RES_EVENTS * 8) as u64, st_rw_src), events_stg: mk("r_ev_s", (MAX_RES_EVENTS * 8) as u64, stg),
            status_flag: Arc::new(AtomicI8::new(0)), events_flag: Arc::new(AtomicI8::new(0)), render_flag: Arc::new(AtomicI8::new(0)), foods_flag: Arc::new(AtomicI8::new(0)), bgs: None, cell_cap: ic, bond_slots_cap: ib, bond_stride: 1, food_cap: ifd, grid_cap: ig,
            cell_count: 0, food_count: 0, active_grid: ig, cur_buf: 0, has_bonds: false, has_signals: false, bonds_dirty: false,
            cpu_upload: Vec::with_capacity(ic), cpu_bonds: Vec::new(), cpu_foods: Vec::with_capacity(ifd),
        };
        s.rebuild_bgs(dev);
        s
    }

    fn rebuild_bgs(&mut self, dev: &wgpu::Device) {
        let mk_pre = |i: usize| dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.p_pre.0, entries: &[bg_e(0, &self.params), bg_e(1, &self.res_cells[i]), bg_e(2, &self.hcells), bg_e(3, &self.status)] });
        let mk_food = |i: usize| dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.p_food.0, entries: &[bg_e(0, &self.params), bg_e(1, &self.res_cells[i]), bg_e(2, &self.hcells), bg_e(3, &self.grid_heads), bg_e(4, &self.cell_next), bg_e(5, &self.res_foods), bg_e(6, &self.eat_accum), bg_e(7, &self.status)] });
        let mk_post = |src: usize| dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.p_post.0, entries: &[bg_e(0, &self.params), bg_e(1, &self.res_cells[src]), bg_e(2, &self.res_cells[1 - src]), bg_e(3, &self.hcells), bg_e(4, &self.grid_heads), bg_e(5, &self.cell_next), bg_e(6, &self.bonds), bg_e(7, &self.eat_accum), bg_e(8, &self.status), bg_e(9, &self.events)] });
        let mk_sig0 = |dst: usize| dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.p_sig0.0, entries: &[bg_e(0, &self.params), bg_e(1, &self.res_cells[dst]), bg_e(2, &self.bonds), bg_e(3, &self.sig_b)] });
        let mk_sig_ba = |dst: usize| dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.p_sig_mid.0, entries: &[bg_e(0, &self.params), bg_e(1, &self.res_cells[dst]), bg_e(2, &self.bonds), bg_e(3, &self.sig_b), bg_e(4, &self.sig_a)] });
        let mk_sig_ab = |dst: usize| dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.p_sig_mid.0, entries: &[bg_e(0, &self.params), bg_e(1, &self.res_cells[dst]), bg_e(2, &self.bonds), bg_e(3, &self.sig_a), bg_e(4, &self.sig_b)] });
        let mk_sig3 = |dst: usize| dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.p_sig3.0, entries: &[bg_e(0, &self.params), bg_e(1, &self.res_cells[dst]), bg_e(2, &self.bonds), bg_e(3, &self.sig_b), bg_e(4, &self.hcells), bg_e(5, &self.status)] });
        let mk_ren = |cur: usize| dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.p_render.0, entries: &[bg_e(0, &self.params), bg_e(1, &self.res_cells[cur]), bg_e(2, &self.render_out)] });
        self.bgs = Some(ResidentBindGroups {
            pre: [mk_pre(0), mk_pre(1)],
            grid: dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.p_grid.0, entries: &[bg_e(0, &self.params), bg_e(1, &self.hcells), bg_e(2, &self.grid_heads), bg_e(3, &self.cell_next)] }),
            food: [mk_food(0), mk_food(1)], post: [mk_post(0), mk_post(1)],
            sig0: [mk_sig0(0), mk_sig0(1)], sig_ba: [mk_sig_ba(0), mk_sig_ba(1)], sig_ab: [mk_sig_ab(0), mk_sig_ab(1)], sig3: [mk_sig3(0), mk_sig3(1)], render: [mk_ren(0), mk_ren(1)],
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_caps(&mut self, dev: &wgpu::Device, cn: usize, fn_: usize, gn: usize, has_bonds: bool, bond_stride: usize, max_bind: u64, max_buf: u64) -> Result<(), String> {
        let chk = |n: usize, stride: usize| -> Result<u64, String> {
            let b = n.max(16).checked_mul(stride).ok_or("Resident GPU buffer overflow")? as u64;
            if b > max_bind || b > max_buf { return Err("Resident buffer exceeds adapter limits".to_string()); }
            Ok(b)
        };
        let st_rw = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let st_rw_src = st_rw | wgpu::BufferUsages::COPY_SRC;
        let st_src = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let stg = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
        let mut resized = false;
        if gn > self.grid_cap {
            let sz = chk(gn, 4)?;
            self.grid_heads = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("r_grid"), size: sz, usage: st_rw, mapped_at_creation: false });
            self.grid_cap = gn; resized = true;
        }
        if cn > self.cell_cap {
            let cc = cn.saturating_add(cn / 2).max(cn).next_power_of_two().max(16_384);
            let (s_rc, s_hc, s_nx, s_ro, s_sig) = (chk(cc, 144)?, chk(cc, 20)?, chk(cc, 4)?, chk(cc, 32)?, chk(cc, 16)?);
            self.res_cells = [dev.create_buffer(&wgpu::BufferDescriptor { label: Some("r_cells_0"), size: s_rc, usage: st_rw_src, mapped_at_creation: false }), dev.create_buffer(&wgpu::BufferDescriptor { label: Some("r_cells_1"), size: s_rc, usage: st_rw_src, mapped_at_creation: false })];
            self.res_stg = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("r_cells_s"), size: s_rc, usage: stg, mapped_at_creation: false });
            self.hcells = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("r_hcells"), size: s_hc, usage: st_rw, mapped_at_creation: false });
            self.cell_next = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("r_next"), size: s_nx, usage: st_rw, mapped_at_creation: false });
            self.eat_accum = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("r_eat"), size: s_nx, usage: st_rw, mapped_at_creation: false });
            self.sig_a = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("r_sig_a"), size: s_sig, usage: st_rw, mapped_at_creation: false });
            self.sig_b = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("r_sig_b"), size: s_sig, usage: st_rw, mapped_at_creation: false });
            self.render_out = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("r_ren_o"), size: s_ro, usage: st_src, mapped_at_creation: false });
            self.render_stg = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("r_ren_s"), size: s_ro, usage: stg, mapped_at_creation: false });
            self.cell_cap = cc; resized = true;
        }
        let need_slots = if has_bonds { cn.saturating_mul(bond_stride.max(1)) } else { 0 };
        if need_slots > self.bond_slots_cap {
            let bs = need_slots.next_power_of_two().max(8_192); let s_bd = chk(bs, 24)?;
            self.bonds = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("r_bonds"), size: s_bd, usage: st_rw_src, mapped_at_creation: false });
            self.bonds_stg = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("r_bonds_s"), size: s_bd, usage: stg, mapped_at_creation: false });
            self.bond_slots_cap = bs; resized = true;
        }
        if fn_ > self.food_cap {
            let fc = fn_.saturating_add(fn_ / 4).max(fn_).next_power_of_two().max(16_384); let s_fd = chk(fc, 32)?;
            self.res_foods = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("r_foods"), size: s_fd, usage: st_rw_src, mapped_at_creation: false });
            self.res_foods_stg = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("r_foods_s"), size: s_fd, usage: stg, mapped_at_creation: false });
            self.food_cap = fc; resized = true;
        }
        if resized || self.bgs.is_none() { self.rebuild_bgs(dev); }
        Ok(())
    }
}
