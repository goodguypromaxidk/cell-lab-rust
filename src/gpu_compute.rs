#![allow(dead_code)]

use std::borrow::Cow;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;

use crate::cell::{Cell, Food};
use crate::constants::*;
use crate::genome::CellType;
use crate::spatial_grid::{MAX_HASH_BUCKETS, MIN_HASH_BUCKETS};

pub const FLAG_DEAD: u32 = 1 << 0;
pub const FLAG_SPECIAL: u32 = 1 << 1;
pub const FLAG_CILIO: u32 = 1 << 2;
pub const FLAG_GAMETE: u32 = 1 << 3;
pub const FLAG_LIPASE_SEC: u32 = 1 << 4;
pub const FLAG_PHAGO_HUNGRY: u32 = 1 << 5;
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
    pub flags: u32, pub cell_type: u32, pub mass: f32, pub pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuForceOut { pub fx: f32, pub fy: f32, pub needs_cpu_contacts: u32, pub pad0: u32 }

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuHybridFood {
    pub x: f32, pub y: f32, pub mass: f32, pub coating: f32,
    pub toxicity: f32, pub pad0: u32, pub pad1: u32, pub pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuFoodOut { pub eater_idx: i32, pub new_mass: f32, pub coating: f32, pub toxicity: f32 }

const _: () = assert!(std::mem::size_of::<GpuParams>() == 32 && std::mem::align_of::<GpuParams>() == 4);
const _: () = assert!(std::mem::size_of::<GpuHybridCell>() == 32 && std::mem::align_of::<GpuHybridCell>() == 4);
const _: () = assert!(std::mem::size_of::<GpuForceOut>() == 16 && std::mem::align_of::<GpuForceOut>() == 4);
const _: () = assert!(std::mem::size_of::<GpuHybridFood>() == 32 && std::mem::align_of::<GpuHybridFood>() == 4);
const _: () = assert!(std::mem::size_of::<GpuFoodOut>() == 16 && std::mem::align_of::<GpuFoodOut>() == 4);

const WGSL_COMMON: &str = r#"
const CELL_REP_K: f32 = 500.0;
const FLAG_DEAD: u32 = 1u; const FLAG_SPECIAL: u32 = 2u; const FLAG_CILIO: u32 = 4u;
const FLAG_GAMETE: u32 = 8u; const FLAG_LIPASE: u32 = 16u; const FLAG_PHAGO_H: u32 = 32u;
struct Params {
    cell_count: u32, food_count: u32, grid_mask: u32, max_neighbor_checks: u32,
    dt: f32, inv_cell_size: f32, food_decay: f32, pad0: u32,
};
struct HCell { x: f32, y: f32, radius: f32, stiffness: f32, flags: u32, cell_type: u32, mass: f32, pad0: u32 };
struct FOut { fx: f32, fy: f32, needs_cpu_contacts: u32, pad0: u32 };
struct HFood { x: f32, y: f32, mass: f32, coating: f32, toxicity: f32, pad0: u32, pad1: u32, pad2: u32 };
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
    if ((c.flags & FLAG_DEAD) != 0u) { fout[i] = FOut(0.0, 0.0, 0u, 0u); return; }
    if ((c.flags & (FLAG_SPECIAL | FLAG_CILIO | FLAG_GAMETE)) != 0u) { fout[i] = FOut(0.0, 0.0, 1u, 0u); return; }
    let bx = floor(c.x * p.inv_cell_size); let by = floor(c.y * p.inv_cell_size);
    if (!is_fin(bx) || !is_fin(by) || abs(bx) > 1.0e8 || abs(by) > 1.0e8) { fout[i] = FOut(0.0, 0.0, 0u, 0u); return; }
    let si = max(c.stiffness, 0.05); var fx = 0.0; var fy = 0.0; var need = 0u;
    var seen: array<u32, 9>; var sc = 0u; var chk = 0u;
    for (var oi = 0u; oi < 9u; oi = oi + 1u) {
        if (need != 0u || chk >= p.max_neighbor_checks) { break; }
        let off = off3(oi); let h = hcoords(i32(bx) + off.x, i32(by) + off.y, p.grid_mask);
        var dup = false; for (var sk = 0u; sk < sc; sk = sk + 1u) { if (seen[sk] == h) { dup = true; break; } }
        if (dup) { continue; } seen[sc] = h; sc = sc + 1u;
        var cur = heads[h];
        while (cur > 0 && chk < p.max_neighbor_checks) {
            let j = u32(cur - 1); if (j >= p.cell_count) { break; } cur = next[j]; chk = chk + 1u;
            if (j == i) { continue; } let o = cells[j]; if ((o.flags & FLAG_DEAD) != 0u) { continue; }
            let dx = c.x - o.x; let dy = c.y - o.y; let d2 = dx * dx + dy * dy; let sr = c.radius + o.radius;
            if (is_fin(d2) && d2 > 1e-10 && d2 < sr * sr) {
                if ((o.flags & FLAG_CILIO) != 0u) { need = 1u; break; }
                let d = sqrt(d2); let lens = (((-d + c.radius - o.radius) * (-d - c.radius + o.radius)) * ((-d + c.radius + o.radius) * (d + c.radius + o.radius))) / d2;
                let eff = 1.0 / ((0.5 / si) + (0.5 / max(o.stiffness, 0.05)));
                let fr = sclamp((lens * CELL_REP_K * eff) / d, -1.0e6, 1.0e6);
                fx = sclamp(fx + dx * fr, -1.0e6, 1.0e6); fy = sclamp(fy + dy * fr, -1.0e6, 1.0e6);
            }
        }
    }
    fout[i] = FOut(select(fx, 0.0, need != 0u), select(fy, 0.0, need != 0u), need, 0u);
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
    var found = -1; var seen: array<u32, 9>; var sc = 0u; var chk = 0u;
    for (var oi = 0u; oi < 9u; oi = oi + 1u) {
        if (found >= 0 || chk >= p.max_neighbor_checks) { break; }
        let off = off3(oi); let h = hcoords(i32(bx) + off.x, i32(by) + off.y, p.grid_mask);
        var dup = false; for (var sk = 0u; sk < sc; sk = sk + 1u) { if (seen[sk] == h) { dup = true; break; } }
        if (dup) { continue; } seen[sc] = h; sc = sc + 1u;
        var cur = heads[h];
        while (cur > 0 && chk < p.max_neighbor_checks) {
            let ci = u32(cur - 1); if (ci >= p.cell_count) { break; } cur = next[ci]; chk = chk + 1u;
            let c = cells[ci]; if ((c.flags & FLAG_DEAD) != 0u) { continue; }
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
    let mut fl = 0u32; if c.dead { fl |= FLAG_DEAD; }
    match c.cell_type {
        CellType::Devorocyte | CellType::Glueocyte | CellType::Virocyte => fl |= FLAG_SPECIAL,
        CellType::Secrocyte => { fl |= FLAG_SPECIAL; if c.nitrate >= 0.2 && c.genome.modes[c.mode_idx.min(MAX_MODES - 1)].secretion_type == 2 { fl |= FLAG_LIPASE_SEC; } }
        CellType::Ciliocyte => fl |= FLAG_SPECIAL | FLAG_CILIO, CellType::Gamete => fl |= FLAG_SPECIAL | FLAG_GAMETE,
        CellType::Phagocyte => if c.mass < MAX_MASS { fl |= FLAG_PHAGO_HUNGRY; }, _ => {}
    }
    fl
}
#[inline]
fn pack_cell(c: &Cell) -> GpuHybridCell {
    GpuHybridCell { x: c.x as f32, y: c.y as f32, radius: c.radius as f32, stiffness: c.genome.modes[c.mode_idx.min(MAX_MODES - 1)].stiffness as f32, flags: cell_flags(c), cell_type: c.cell_type as u32, mass: c.mass as f32, pad0: 0 }
}
#[inline]
fn pack_food(f: &Food) -> GpuHybridFood {
    GpuHybridFood { x: f.x, y: f.y, mass: f.mass, coating: f.coating, toxicity: f.toxicity, pad0: 0, pad1: 0, pad2: 0 }
}

struct SlotBufs {
    params: wgpu::Buffer, grid_heads: wgpu::Buffer, cell_next: wgpu::Buffer,
    cells: wgpu::Buffer, force_out: wgpu::Buffer, force_stg: wgpu::Buffer,
    foods: wgpu::Buffer, food_out: wgpu::Buffer, food_stg: wgpu::Buffer,
    bgs: Option<[wgpu::BindGroup; 3]>,
}
pub struct PendingMeta { pub cn: usize, pub fn_: usize }
struct PendingHybrid {
    slot: usize, cn: usize, fn_: usize,
    rx_force: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    rx_food: Option<mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
}

impl SlotBufs {
    fn new(dev: &wgpu::Device, cell_cap: usize, food_cap: usize, grid_cap: usize) -> Self {
        let mk = |l: &str, n: usize, sz: usize, u| dev.create_buffer(&wgpu::BufferDescriptor { label: Some(l), size: (n.max(16) * sz) as u64, usage: u, mapped_at_creation: false });
        let st_rw = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let st_src = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let stg = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
        Self {
            params: mk("params", 1, 32, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST),
            grid_heads: mk("grid", grid_cap, 4, st_rw), cell_next: mk("next", cell_cap, 4, st_rw),
            cells: mk("hc", cell_cap, 32, st_rw), force_out: mk("fo", cell_cap, 16, st_src), force_stg: mk("fo_s", cell_cap, 16, stg),
            foods: mk("hf", food_cap, 32, st_rw), food_out: mk("fdo", food_cap, 16, st_src), food_stg: mk("fdo_s", food_cap, 16, stg),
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
}

impl Drop for GpuComputeEngine { fn drop(&mut self) { self.abort_pending(); } }

impl GpuComputeEngine {
    pub fn try_new() -> Result<Self, String> {
        let prev = panic::take_hook(); panic::set_hook(Box::new(|_| {}));
        let res = panic::catch_unwind(AssertUnwindSafe(Self::try_new_inner));
        panic::set_hook(prev);
        match res { Ok(r) => r, Err(_) => Err("wgpu panicked during initialization".to_string()) }
    }
    fn try_new_inner() -> Result<Self, String> {
        let inst = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::PRIMARY, ..Default::default() });
        let adapter = pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, force_fallback_adapter: false, compatible_surface: None })).ok_or("No Vulkan/DX12/Metal adapter found")?;
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu { return Err(format!("Software adapter '{}' skipped", info.name)); }
        let al = adapter.limits();
        if al.max_storage_buffers_per_shader_stage < 6 || al.max_compute_invocations_per_workgroup < 128 { return Err(format!("Adapter '{}' lacks compute limits", info.name)); }
        let mut req = wgpu::Limits::default();
        req.max_storage_buffer_binding_size = req.max_storage_buffer_binding_size.min(al.max_storage_buffer_binding_size);
        req.max_buffer_size = req.max_buffer_size.min(al.max_buffer_size);
        req.max_compute_workgroups_per_dimension = req.max_compute_workgroups_per_dimension.min(al.max_compute_workgroups_per_dimension);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("cell-lab-hybrid"), required_features: wgpu::Features::empty(), required_limits: req.clone(), memory_hints: wgpu::MemoryHints::Performance }, None)).map_err(|e| format!("request_device: {}", e))?;
        let faulted = Arc::new(AtomicBool::new(false)); let ff = Arc::clone(&faulted);
        device.on_uncaptured_error(Box::new(move |e| { eprintln!("GPU Compute error: {}", e); ff.store(true, Ordering::SeqCst); }));
        let (ic, ifd, ig) = (8_192usize, 8_192usize, 32_768usize);
        Ok(Self {
            adapter_name: format!("{} ({:?})", info.name, info.backend),
            max_bind_bytes: req.max_storage_buffer_binding_size as u64, max_buf_bytes: req.max_buffer_size,
            max_dispatch_x: req.max_compute_workgroups_per_dimension, faulted,
            p_grid: mk_pipe(&device, "h_grid", WGSL_GRID, &[mk_bgl(0, true, true), mk_bgl(1, false, true), mk_bgl(2, false, false), mk_bgl(3, false, false)]),
            p_rep: mk_pipe(&device, "h_rep", WGSL_REP, &[mk_bgl(0, true, true), mk_bgl(1, false, true), mk_bgl(2, false, true), mk_bgl(3, false, true), mk_bgl(4, false, false)]),
            p_food: mk_pipe(&device, "h_food", WGSL_FOOD, &[mk_bgl(0, true, true), mk_bgl(1, false, true), mk_bgl(2, false, true), mk_bgl(3, false, true), mk_bgl(4, false, true), mk_bgl(5, false, false)]),
            slots: [SlotBufs::new(&device, ic, ifd, ig), SlotBufs::new(&device, ic, ifd, ig)],
            slot: 0, pending: None, grid_cap: ig, cell_cap: ic, food_cap: ifd, active_grid: ig,
            cpu_cells: Vec::with_capacity(ic), cpu_foods: Vec::with_capacity(ifd), device, queue,
        })
    }
    pub fn adapter_name(&self) -> &str { &self.adapter_name }
    pub fn is_faulted(&self) -> bool { self.faulted.load(Ordering::Relaxed) }
    pub fn has_pending(&self) -> bool { self.pending.is_some() }
    pub fn pending_meta(&self) -> Option<PendingMeta> { self.pending.as_ref().map(|p| PendingMeta { cn: p.cn, fn_: p.fn_ }) }
    pub fn poll_device(&self) { self.device.poll(wgpu::Maintain::Poll); }
    fn wait_map_async(dev: &wgpu::Device, rx: &mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>) -> Result<(), String> {
        match rx.try_recv() {
            Ok(Ok(())) => return Ok(()),
            Ok(Err(e)) => return Err(format!("map_async error: {}", e)),
            Err(mpsc::TryRecvError::Disconnected) => return Err("map_async channel disconnected".to_string()),
            Err(mpsc::TryRecvError::Empty) => {}
        }
        dev.poll(wgpu::Maintain::Wait);
        let start = std::time::Instant::now();
        loop {
            match rx.try_recv() {
                Ok(Ok(())) => return Ok(()),
                Ok(Err(e)) => return Err(format!("map_async error: {}", e)),
                Err(mpsc::TryRecvError::Disconnected) => return Err("map_async channel disconnected".to_string()),
                Err(mpsc::TryRecvError::Empty) => {
                    if start.elapsed() > std::time::Duration::from_secs(2) {
                        return Err("GPU readback timed out (>2s)".to_string());
                    }
                    dev.poll(wgpu::Maintain::Poll);
                    std::thread::yield_now();
                }
            }
        }
    }
    fn safe_unmap(buf: &wgpu::Buffer) {
        let prev = panic::take_hook(); panic::set_hook(Box::new(|_| {}));
        let _ = panic::catch_unwind(AssertUnwindSafe(|| buf.unmap()));
        panic::set_hook(prev);
    }
    pub fn abort_pending(&mut self) {
        if let Some(p) = self.pending.take() {
            let sb = &self.slots[p.slot];
            let f_ok = Self::wait_map_async(&self.device, &p.rx_force);
            if f_ok.is_ok() { Self::safe_unmap(&sb.force_stg); } else { self.faulted.store(true, Ordering::SeqCst); }
            if let Some(ref rx) = p.rx_food {
                let fd_ok = Self::wait_map_async(&self.device, rx);
                if p.fn_ > 0 && fd_ok.is_ok() { Self::safe_unmap(&sb.food_stg); }
                else if fd_ok.is_err() { self.faulted.store(true, Ordering::SeqCst); }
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
        if need_g || need_c || need_f { self.abort_pending(); }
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
            let (s_n, s_c, s_f) = (self.check_buf(cc, 4)?, self.check_buf(cc, 32)?, self.check_buf(cc, 16)?);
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
            let (s_fd, s_fo) = (self.check_buf(fc, 32)?, self.check_buf(fc, 16)?);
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

    /// Uploads compact buffers, submits grid + repulsion + food compute passes, and initiates async map_async.
    /// Pair with `collect_hybrid` after overlapping CPU work (adhesin springs, bond breakage, zone shade).
    pub fn submit_hybrid(&mut self, cells: &[Cell], foods: &[Food], dt: f64, do_food: bool) -> Result<(), String> {
        if self.is_faulted() { return Err("GPU device faulted".to_string()); }
        if self.pending.is_some() { self.abort_pending(); }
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
        enc.copy_buffer_to_buffer(&sb.force_out, 0, &sb.force_stg, 0, (cn * 16) as u64);
        if fn_ > 0 { enc.copy_buffer_to_buffer(&sb.food_out, 0, &sb.food_stg, 0, (fn_ * 16) as u64); }
        self.queue.submit(Some(enc.finish()));
        let (tf, rx_force) = mpsc::channel();
        sb.force_stg.slice(..((cn * 16) as u64)).map_async(wgpu::MapMode::Read, move |r| { let _ = tf.send(r); });
        let rx_food = (fn_ > 0).then(|| {
            let (t, rx) = mpsc::channel();
            sb.food_stg.slice(..((fn_ * 16) as u64)).map_async(wgpu::MapMode::Read, move |r| { let _ = t.send(r); });
            rx
        });
        self.pending = Some(PendingHybrid { slot: s, cn, fn_, rx_force, rx_food });
        self.slot = 1 - s;
        Ok(())
    }

    pub fn collect_hybrid(&mut self, f_out: &mut Vec<GpuForceOut>, fd_out: &mut Vec<GpuFoodOut>) -> Result<(), String> {
        let Some(p) = self.pending.take() else { f_out.clear(); fd_out.clear(); return Ok(()); };
        let sb = &self.slots[p.slot];
        let ok_f = Self::wait_map_async(&self.device, &p.rx_force);
        if ok_f.is_ok() {
            let data = sb.force_stg.slice(..((p.cn * 16) as u64)).get_mapped_range();
            f_out.clear(); f_out.extend_from_slice(bytemuck::cast_slice(&data)); drop(data);
            sb.force_stg.unmap();
        }
        let ok_fd = if p.fn_ > 0 {
            let res = match p.rx_food {
                Some(ref rx) => Self::wait_map_async(&self.device, rx),
                None => Err("missing food map receiver".to_string()),
            };
            if res.is_ok() {
                let data = sb.food_stg.slice(..((p.fn_ * 16) as u64)).get_mapped_range();
                fd_out.clear(); fd_out.extend_from_slice(bytemuck::cast_slice(&data)); drop(data);
                sb.food_stg.unmap();
            }
            res
        } else { fd_out.clear(); Ok(()) };
        let combined = ok_f.and(ok_fd);
        if combined.is_err() { self.faulted.store(true, Ordering::SeqCst); }
        combined
    }

    pub fn run_hybrid_pass(&mut self, cells: &[Cell], foods: &[Food], dt: f64, do_food: bool, f_out: &mut Vec<GpuForceOut>, fd_out: &mut Vec<GpuFoodOut>) -> Result<(), String> {
        self.submit_hybrid(cells, foods, dt, do_food)?;
        self.collect_hybrid(f_out, fd_out)
    }
}