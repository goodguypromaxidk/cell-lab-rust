use std::sync::{Arc, Mutex};

use rayon::prelude::*;

use crate::cell::{AdhesinBond, Cell, Food};
use crate::constants::*;
use crate::genome::CellType;
use crate::spatial_grid::SpatialHashGrid;
use crate::mods::CellZonePhysics;
use crate::gpu_compute::GpuForceOut;
use crate::world::SubstrateConfig;

const MAX_SENSOR_CHECKS: usize = 32;
const MAX_SHADE_CHECKS: usize = 48;
pub const ZONE_SHADE_K: f64 = 0.95;
const PHYSICS_PAR_THRESHOLD: usize = 800;

#[derive(Clone, Copy, Default)]
pub struct ForceDelta {
    pub fx: f64,
    pub fy: f64,
    pub torque: f64,
    pub d_lift: f64,
    pub shade_depth: f32,
    pub signal_targets: [f32; 4],
    pub write_signals: bool,
    pub broken_mask: u32,
}

#[derive(Clone, Copy, Debug)]
pub enum ContactEvent {
    Devour {
        eater: usize,
        target: usize,
    },
    Glue {
        a: usize,
        b: usize,
    },
    Infect {
        src: usize,
        target: usize,
    },
    Secrete {
        src: usize,
        target: usize,
    },
    Cilia {
        cilio: usize,
        other: usize,
        nx: f64,
        ny: f64,
    },
    CiliaWall {
        cilio: usize,
        nx: f64,
        ny: f64,
        d_origin: f64,
    },
    Fuse {
        a: usize,
        b: usize,
    },
}

pub const HOT_FLAG_DEAD: u8 = 1 << 0;
pub const HOT_FLAG_PHAGO_HUNGRY: u8 = 1 << 1;
pub const HOT_FLAG_SECRO_ACTIVE: u8 = 1 << 2;
pub const HOT_FLAG_LIPASE_SEC: u8 = 1 << 3;
const HOT_PACK_PAR_THRESHOLD: usize = 4_096;

#[inline(always)]
fn hot_cell_flags(c: &Cell) -> u8 {
    let mut fl = 0u8;
    if c.dead { fl |= HOT_FLAG_DEAD; }
    match c.cell_type {
        CellType::Phagocyte if c.mass < MAX_MASS => fl |= HOT_FLAG_PHAGO_HUNGRY,
        CellType::Secrocyte if c.nitrate >= 0.2 => {
            fl |= HOT_FLAG_SECRO_ACTIVE;
            if c.genome.modes[c.mode_idx.min(MAX_MODES - 1)].secretion_type == 2 {
                fl |= HOT_FLAG_LIPASE_SEC;
            }
        }
        _ => {}
    }
    fl
}

/// Contiguous SoA cache of hot read-only per-step cell fields for SpatialHashGrid queries.
pub struct HotCellCache {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub radius: Vec<f32>,
    pub mass: Vec<f32>,
    pub cell_type: Vec<u8>,
    pub flags: Vec<u8>,
    pub len: usize,
}

impl HotCellCache {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            x: Vec::with_capacity(cap),
            y: Vec::with_capacity(cap),
            radius: Vec::with_capacity(cap),
            mass: Vec::with_capacity(cap),
            cell_type: Vec::with_capacity(cap),
            flags: Vec::with_capacity(cap),
            len: 0,
        }
    }

    pub fn pack(&mut self, cells: &[Cell]) {
        let n = cells.len();
        self.len = n;
        if self.x.len() < n {
            self.x.resize(n, 0.0);
            self.y.resize(n, 0.0);
            self.radius.resize(n, 0.0);
            self.mass.resize(n, 0.0);
            self.cell_type.resize(n, 0);
            self.flags.resize(n, 0);
        }
        if n >= HOT_PACK_PAR_THRESHOLD {
            const CHUNK: usize = 1024;
            self.x[..n].par_chunks_mut(CHUNK)
                .zip(self.y[..n].par_chunks_mut(CHUNK))
                .zip(self.radius[..n].par_chunks_mut(CHUNK))
                .zip(self.mass[..n].par_chunks_mut(CHUNK))
                .zip(self.cell_type[..n].par_chunks_mut(CHUNK))
                .zip(self.flags[..n].par_chunks_mut(CHUNK))
                .enumerate()
                .for_each(|(ci, (((((xc, yc), rc), mc), ctc), flc))| {
                    let base = ci * CHUNK;
                    for k in 0..xc.len() {
                        let c = &cells[base + k];
                        xc[k] = c.x;
                        yc[k] = c.y;
                        rc[k] = c.radius as f32;
                        mc[k] = c.mass as f32;
                        ctc[k] = c.cell_type as u8;
                        flc[k] = hot_cell_flags(c);
                    }
                });
        } else {
            for (i, c) in cells.iter().enumerate() {
                self.x[i] = c.x;
                self.y[i] = c.y;
                self.radius[i] = c.radius as f32;
                self.mass[i] = c.mass as f32;
                self.cell_type[i] = c.cell_type as u8;
                self.flags[i] = hot_cell_flags(c);
            }
        }
    }
}

/// Pre-allocated buffers so physics steps never allocate on the heap per frame
pub struct PhysicsScratch {
    pub deltas: Vec<ForceDelta>,
    pub broken_pairs: Vec<(usize, usize)>,
    pub contact_events: Vec<ContactEvent>,
    pub hot: HotCellCache,
}

impl PhysicsScratch {
    pub fn new(capacity: usize) -> Self {
        Self {
            deltas: Vec::with_capacity(capacity),
            broken_pairs: Vec::with_capacity(256),
            contact_events: Vec::with_capacity(256),
            hot: HotCellCache::with_capacity(capacity),
        }
    }
}

#[inline]
fn contact_rand(sim_time_bits: u64, a: usize, b: usize) -> f64 {
    let mut h = sim_time_bits
        ^ (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    ((h >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Smooth radial sensing kernel sampled from `com.saterskog.b.b.a(d)` (`r_norm = d / 0.09`)
#[inline]
fn smell_kernel_a(r_norm: f64) -> f64 {
    const TABLE: [f64; 11] = [
        4.72124, 2.33327, 1.66200, 1.28567, 1.01291, 0.83211, 0.69303, 0.58292, 0.49396, 0.42102,
        0.35557,
    ];
    let t = (r_norm * 10.0).clamp(0.0, 10.0);
    if r_norm > 1.0 {
        return (0.35557 * (-1.15 * (r_norm - 1.0)).exp()).max(0.0);
    }
    let idx = (t.floor() as usize).min(9);
    let frac = t - (idx as f64);
    TABLE[idx] + (TABLE[idx + 1] - TABLE[idx]) * frac
}

/// Smooth radial gradient kernel sampled from `com.saterskog.b.b.b(d)` (`r_norm = d / 0.09`)
#[inline]
fn smell_kernel_b(r_norm: f64) -> f64 {
    const TABLE: [f64; 11] = [
        99.9739, 8.93534, 4.30923, 2.74016, 1.89152, 1.42921, 1.11806, 0.89551, 0.72952, 0.60191,
        0.50155,
    ];
    if r_norm <= 0.01 {
        return 0.0;
    }
    if r_norm > 1.0 {
        return (0.50155 * (-1.25 * (r_norm - 1.0)).exp()).max(0.0);
    }
    let t = (r_norm * 10.0).clamp(0.0, 10.0);
    let idx = (t.floor() as usize).min(9);
    let frac = t - (idx as f64);
    TABLE[idx] + (TABLE[idx + 1] - TABLE[idx]) * frac
}

#[inline]
fn eval_light_at(
    x: f64,
    y: f64,
    dish_radius: f64,
    light_amount: f64,
    light_range: f64,
    sun_cos: f64,
    sun_sin: f64,
    zone_physics: Option<CellZonePhysics>,
) -> f64 {
    if light_amount <= 1e-6 {
        return 0.0;
    }
    if let Some(zp) = zone_physics.filter(|z| z.surface_light.is_some() || z.water_light_falloff.is_some()) {
        let surf_light = zp.surface_light.unwrap_or(1.0).clamp(0.0, 2.0);
        let falloff = zp.water_light_falloff.unwrap_or(0.0).clamp(0.0, 12.0);
        let y_up = -y;
        let norm_depth = ((zp.surface_y - y_up) / dish_radius.max(0.05)).max(0.0);
        return light_amount * surf_light * (-norm_depth * falloff).exp();
    }
    let inv_r = 1.0 / dish_radius.max(0.05);
    let px = x * inv_r;
    let py = y * inv_r;
    let r = (px * px + py * py).sqrt().min(1.0);
    let z = light_range.clamp(0.1, 2.0);
    let z_eff = z.min(1.0);
    let boost = (z - 1.0).max(0.0);
    let ds = 1.0 + (1.0 - z_eff) * (1.0 - r) / z_eff;
    let py_proj = sun_cos * px + sun_sin * py;
    let base_l = ((py_proj * (1.0 - z_eff) + z_eff) / (ds * ds)).max(0.0);
    base_l * (1.0 + 0.5 * boost) * light_amount
}

/// Fast O(1) directional sunward self-shading for zone_physics (y_up = -y).
/// Uses existing cell_grid.query_5x5 with zero extra passes or heap allocations.
#[allow(clippy::too_many_arguments)]
#[inline]
fn compute_zone_shade_depth(
    i: usize,
    n: usize,
    hot: &HotCellCache,
    cell_grid: &SpatialHashGrid,
    cx: f64,
    cy: f64,
    r1: f64,
    sun_cos: f64,
    sun_sin: f64,
) -> f32 {
    if !cx.is_finite() || !cy.is_finite() || !r1.is_finite() {
        return 0.0;
    }
    let to_sun_x = sun_cos;
    let to_sun_y = -sun_sin;
    let mut shade_depth = 0.0_f64;
    cell_grid.query_5x5(cx, cy, MAX_SHADE_CHECKS, |j| {
        if j >= n || j == i || (hot.flags[j] & HOT_FLAG_DEAD) != 0 {
            return false;
        }
        let ox = hot.x[j];
        let oy = hot.y[j];
        let orad = hot.radius[j] as f64;
        if !ox.is_finite() || !oy.is_finite() || !orad.is_finite() {
            return false;
        }
        let dx = ox - cx;
        let dy = oy - cy;
        let along = dx * to_sun_x + dy * to_sun_y;
        if along <= 0.1 * r1 {
            return false;
        }
        let lat = (dx * (-to_sun_y) + dy * to_sun_x).abs();
        let col_w = r1 + orad;
        if lat < col_w && col_w > 1e-9 {
            let overlap = ((col_w - lat) / col_w).clamp(0.0, 1.0);
            let size_w = (orad / MAX_R).clamp(0.35, 1.0);
            shade_depth += overlap * size_w;
        }
        false
    });
    shade_depth.min(20.0) as f32
}

/// Parallel 1:1 port of `CellWorld.java` physics covering all 18 cell types:
/// - Preserves exact adhesin spring/damping/stretch/align constants (`30.0 * MIN_R`, `stretch`, `align_tau`)
///   and exact soft-body cell-cell lens repulsion formula
/// - Myocyte contraction/bending/lift modulation on adhesin joints
/// - Senseocyte & Stereocyte sensing via capped `5x5` spatial hashes (`MAX_SENSOR_CHECKS = 32`)
/// - Devorocyte mass drain, Glueocyte dynamic bonding, Virocyte infection, Secrocyte secretions,
///   Ciliocyte tangential conveyor forces, and Gamete fusion + 50/50 Genome crossover
/// - Buoyancy with base fluid density (`config.density`) + `config.density_gradient`
/// - Viscous drag, gravity, wall collisions, and Coulomb static/dynamic friction
#[allow(dead_code)]
pub fn step_physics(
    cells: &mut [Cell],
    foods: &[Food],
    cell_grid: &SpatialHashGrid,
    food_grid: &SpatialHashGrid,
    dt: f64,
    config: &SubstrateConfig,
    sim_time: f64,
    scratch: &mut PhysicsScratch,
) {
    step_physics_with_zone(cells, foods, cell_grid, food_grid, dt, config, sim_time, scratch, None);
}

#[allow(clippy::too_many_arguments)]
pub fn step_physics_with_zone(
    cells: &mut [Cell], foods: &[Food], cell_grid: &SpatialHashGrid, food_grid: &SpatialHashGrid,
    dt: f64, config: &SubstrateConfig, sim_time: f64, scratch: &mut PhysicsScratch, zone_physics: Option<CellZonePhysics>,
) {
    step_physics_impl(cells, foods, cell_grid, food_grid, dt, config, sim_time, scratch, zone_physics, None, false);
}

#[allow(clippy::too_many_arguments)]
pub fn step_physics_hybrid(
    cells: &mut [Cell], foods: &[Food], cell_grid: &SpatialHashGrid, food_grid: &SpatialHashGrid,
    dt: f64, config: &SubstrateConfig, sim_time: f64, scratch: &mut PhysicsScratch,
    zone_physics: Option<CellZonePhysics>, gpu_forces: &[GpuForceOut],
) {
    step_physics_impl(cells, foods, cell_grid, food_grid, dt, config, sim_time, scratch, zone_physics, Some(gpu_forces), false);
}

#[allow(clippy::too_many_arguments)]
pub fn step_physics_hybrid_nobonds(
    cells: &mut [Cell], foods: &[Food], cell_grid: &SpatialHashGrid, food_grid: &SpatialHashGrid,
    dt: f64, config: &SubstrateConfig, sim_time: f64, scratch: &mut PhysicsScratch,
    zone_physics: Option<CellZonePhysics>, gpu_forces: &[GpuForceOut],
) {
    step_physics_impl(cells, foods, cell_grid, food_grid, dt, config, sim_time, scratch, zone_physics, Some(gpu_forces), true);
}

pub fn eval_adhesin_only(cells: &mut [Cell], scratch: &mut PhysicsScratch, dt: f64) {
    let n = cells.len();
    if n == 0 { return; }
    if scratch.deltas.len() < n { scratch.deltas.resize(n, ForceDelta::default()); }
    scratch.broken_pairs.clear();
    {
        let cells_ref: &[Cell] = cells;
        let eval_one = |i: usize| -> ForceDelta {
            let cell = &cells_ref[i];
            let (mut fx, mut fy, mut torque, mut d_lift, mut broken_mask) = (cell.fx, cell.fy, cell.torque, cell.d_lift, 0u32);
            let bcount = cell.bond_count.min(MAX_BONDS);
            if !cell.dead && bcount > 0 {
                for b in 0..bcount {
                    let bond = cell.bonds[b]; let j = bond.partner;
                    if j >= n || j == i { broken_mask |= 1u32 << b; continue; }
                    let other = &cells_ref[j];
                    let (d_min, d_max) = (cell.radius.min(other.radius), cell.radius.max(other.radius));
                    let (mut d16, mut a1, mut a2, mut ld) = (d_min * 0.4, bond.angle1, bond.angle2, -cell.lift + other.lift);
                    if cell.cell_type == CellType::Myocyte { let c1 = a1.cos(); ld -= (cell.myo_lift as f64) * c1; d16 += c1 * c1 * cell.radius * (cell.myo_contract as f64); a1 += c1 * (cell.myo_bend as f64); }
                    if other.cell_type == CellType::Myocyte { let c2 = a2.cos(); ld += (other.myo_lift as f64) * c2; d16 += c2 * c2 * other.radius * (other.myo_contract as f64); a2 += c2 * (other.myo_bend as f64); }
                    d16 = d16.clamp(0.0, d_min);
                    let (s1, c1) = (cell.angle + a1).sin_cos(); let (s2, c2) = (other.angle + a2).sin_cos();
                    let (arm_i, arm_j) = ((cell.radius - d16) + bond.length_offset as f64, (other.radius - d16) + bond.length_offset as f64);
                    let (r1x, r1y, r2x, r2y) = (c1 * arm_i, s1 * arm_i, c2 * arm_j, s2 * arm_j);
                    let (dx, dy) = ((other.x + r2x) - (cell.x + r1x), (other.y + r2y) - (cell.y + r1y));
                    let dist_sq = dx * dx + dy * dy;
                    if dist_sq > 4.0 * d_max * d_max { broken_mask |= 1u32 << b; continue; }
                    let (v1x, v1y) = (cell.vx - cell.ang_vel * r1y, cell.vy + cell.ang_vel * r1x);
                    let (v2x, v2y) = (other.vx - other.ang_vel * r2y, other.vy + other.ang_vel * r2x);
                    let (mi, mj) = (cell.body_mass(), other.body_mass());
                    let damp = ((25.0 * mi * mj) / (mi + mj).max(1e-9)) / (cell.bond_count.max(other.bond_count).max(1) as f64);
                    let k = (30.0 * MIN_R) / (MIN_R + 2.0 * bond.length_offset as f64);
                    let stretch = 1.0 + (2.0 * dist_sq) / 0.0036;
                    let (fbx, fby) = ((v2x - v1x) * damp + dx * stretch * k, (v2y - v1y) * damp + dy * stretch * k);
                    fx += fbx; fy += fby; d_lift += ld;
                    torque += (-fbx) * (0.5 * (cell.y + r1y + other.y + r2y) - cell.y) + (0.5 * (cell.x + r1x + other.x + r2x) - cell.x) * fby;
                    let cross = r1y * r2x - r1x * r2y;
                    torque += cross.abs().sqrt() * cross.signum() * d_min * (bond.stiffness as f64);
                }
            }
            ForceDelta { fx, fy, torque, d_lift, shade_depth: 0.0, signal_targets: [0.0; 4], write_signals: false, broken_mask }
        };
        if n < PHYSICS_PAR_THRESHOLD { for (i, d) in scratch.deltas[..n].iter_mut().enumerate() { *d = eval_one(i); } }
        else { scratch.deltas[..n].par_iter_mut().enumerate().for_each(|(i, d)| *d = eval_one(i)); }
    }
    for (i, d) in scratch.deltas[..n].iter().enumerate() {
        if d.broken_mask != 0 {
            for b in 0..cells[i].bond_count.min(MAX_BONDS) { if (d.broken_mask & (1u32 << b)) != 0 { scratch.broken_pairs.push((i, cells[i].bonds[b].partner)); } }
        }
    }
    for &(i, j) in &scratch.broken_pairs {
        if i < n { if let Some(p) = (0..cells[i].bond_count.min(MAX_BONDS)).find(|&s| cells[i].bonds[s].partner == j) { cells[i].remove_bond_slot(p); } }
        if j < n { if let Some(p) = (0..cells[j].bond_count.min(MAX_BONDS)).find(|&s| cells[j].bonds[s].partner == i) { cells[j].remove_bond_slot(p); } }
    }
    for (c, d) in cells.iter_mut().zip(scratch.deltas[..n].iter()) {
        c.fx = if d.fx.is_finite() { d.fx.clamp(-1e6, 1e6) } else { 0.0 };
        c.fy = if d.fy.is_finite() { d.fy.clamp(-1e6, 1e6) } else { 0.0 };
        c.torque = if d.torque.is_finite() { d.torque.clamp(-1e6, 1e6) } else { 0.0 };
        let _ = dt; c.d_lift = d.d_lift;
    }
}

#[allow(clippy::too_many_arguments)]
fn step_physics_impl(
    cells: &mut [Cell], foods: &[Food], cell_grid: &SpatialHashGrid, food_grid: &SpatialHashGrid,
    dt: f64, config: &SubstrateConfig, sim_time: f64, scratch: &mut PhysicsScratch,
    zone_physics: Option<CellZonePhysics>, gpu_forces: Option<&[GpuForceOut]>, skip_bonds: bool,
) {
    let n = cells.len();
    if n == 0 {
        return;
    }
    if scratch.hot.len != n {
        scratch.hot.pack(cells);
    }

    if scratch.deltas.len() < n {
        scratch.deltas.resize(n, ForceDelta::default());
    }
    if !skip_bonds {
        scratch.broken_pairs.clear();
    }
    scratch.contact_events.clear();

    let inv_dish_radius = 1.0 / config.dish_radius.max(0.05);
    let (sun_sin, sun_cos) = config.sun_angle.sin_cos();

    // Immutable force + torque + sensing + special contact evaluation
    // (lock-free sequential path when n < PHYSICS_PAR_THRESHOLD to avoid rayon/Mutex overhead)
    let cells_ref: &[Cell] = cells;
    let hot_ref: &HotCellCache = &scratch.hot;
    let mut seq_events = std::mem::take(&mut scratch.contact_events);
    if n < PHYSICS_PAR_THRESHOLD {
        for (i, delta) in scratch.deltas[..n].iter_mut().enumerate() {
            *delta = eval_cell_physics(
                i,
                n,
                cells_ref,
                hot_ref,
                foods,
                cell_grid,
                food_grid,
                dt,
                config,
                inv_dish_radius,
                sun_cos,
                sun_sin,
                zone_physics,
                gpu_forces.and_then(|gf| gf.get(i)),
                gpu_forces.is_some(),
                |evs| seq_events.extend_from_slice(evs),
            );
        }
        scratch.contact_events = seq_events;
    } else {
        let events_lock = Mutex::new(seq_events);
        scratch.deltas[..n]
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, delta)| {
                *delta = eval_cell_physics(
                    i,
                    n,
                    cells_ref,
                    hot_ref,
                    foods,
                    cell_grid,
                    food_grid,
                    dt,
                    config,
                    inv_dish_radius,
                    sun_cos,
                    sun_sin,
                    zone_physics,
                    gpu_forces.and_then(|gf| gf.get(i)),
                    gpu_forces.is_some(),
                    |evs| {
                        if let Ok(mut guard) = events_lock.lock() {
                            guard.extend_from_slice(evs);
                        }
                    },
                );
            });
        scratch.contact_events = events_lock
            .into_inner()
            .unwrap_or_else(|err| err.into_inner());
    }
    // Collect symmetric broken bond pairs before mutating any bond slots
    for (i, d) in scratch.deltas[..n].iter().enumerate() {
        if d.broken_mask != 0 {
            let bcount = cells[i].bond_count.min(MAX_BONDS);
            for b in 0..bcount {
                if (d.broken_mask & (1u32 << b)) != 0 {
                    let partner = cells[i].bonds[b].partner;
                    scratch.broken_pairs.push((i, partner));
                }
            }
        }
    }

    for &(i, j) in &scratch.broken_pairs {
        if i < n {
            let bcount_i = cells[i].bond_count.min(MAX_BONDS);
            if let Some(pos) = (0..bcount_i).find(|&s| cells[i].bonds[s].partner == j) {
                cells[i].remove_bond_slot(pos);
            }
        }
        if j < n {
            let bcount_j = cells[j].bond_count.min(MAX_BONDS);
            if let Some(pos) = (0..bcount_j).find(|&s| cells[j].bonds[s].partner == i) {
                cells[j].remove_bond_slot(pos);
            }
        }
    }

    // Sequential application of Devorocyte, Glueocyte, Virocyte, Secrocyte, Ciliocyte, and Gamete contacts
    let sim_time_bits = sim_time.to_bits();
    let infect_prob = dt * 5.0;
    for &event in &scratch.contact_events {
        match event {
            ContactEvent::Devour { eater, target } => {
                if eater >= n
                    || target >= n
                    || eater == target
                    || cells[eater].dead
                    || cells[target].dead
                    || cells[eater].cell_type != CellType::Devorocyte
                    || Cell::is_keratinized(cells, target)
                {
                    continue;
                }
                let avail = (cells[target].body_mass() - 0.036).max(0.0);
                let drain = (0.72 * dt).min(avail);
                if drain > 0.0 {
                    cells[target].mass -= drain;
                    let max_m = cells[eater].max_mass();
                    cells[eater].mass = (cells[eater].mass + drain).min(max_m);
                    let post_target_m = cells[target].body_mass().max(1e-9);
                    let nit_xfer = ((cells[target].nitrate * drain) / post_target_m)
                        .min(cells[target].nitrate);
                    cells[eater].nitrate = (cells[eater].nitrate + nit_xfer).min(1.0);
                    cells[target].nitrate = (cells[target].nitrate - nit_xfer).max(0.0);
                    let dmg_xfer = ((cells[target].d_dna_damage * (drain as f32))
                        / (post_target_m as f32))
                        .min(cells[target].d_dna_damage);
                    cells[eater].d_dna_damage += dmg_xfer;
                    cells[target].d_dna_damage = (cells[target].d_dna_damage - dmg_xfer).max(0.0);
                    if cells[target].body_mass() < MIN_MASS {
                        cells[target].dead = true;
                    }
                }
            }
            ContactEvent::Glue { a, b } => {
                if a >= n
                    || b >= n
                    || a == b
                    || cells[a].dead
                    || cells[b].dead
                    || cells[a].has_partner(b)
                    || cells[b].has_partner(a)
                {
                    continue;
                }
                let a_is_glue = cells[a].cell_type == CellType::Glueocyte;
                let b_is_glue = cells[b].cell_type == CellType::Glueocyte;
                let a_ker = Cell::is_keratinized(cells, a);
                let b_ker = Cell::is_keratinized(cells, b);
                let a_can_glue = a_is_glue && cells[a].bond_count < 5 && !b_ker;
                let b_can_glue = b_is_glue && cells[b].bond_count < 5 && !a_ker;
                if (!a_can_glue && !b_can_glue)
                    || cells[a].age < 0.1
                    || cells[b].age < 0.1
                    || cells[a].bond_count >= MAX_BONDS
                    || cells[b].bond_count >= MAX_BONDS
                {
                    continue;
                }
                let dx = cells[b].x - cells[a].x;
                let dy = cells[b].y - cells[a].y;
                if dx * dx + dy * dy <= 1e-12 {
                    continue;
                }
                let (stiff, len_off) = (0.5_f32, 0.0_f32);
                let world_angle = dy.atan2(dx);
                let a1 = Cell::wrap_angle(world_angle - cells[a].angle);
                let a2 = Cell::wrap_angle((world_angle + std::f64::consts::PI) - cells[b].angle);

                let sa = cells[a].bond_count;
                let sb = cells[b].bond_count;
                if sa >= MAX_BONDS || sb >= MAX_BONDS {
                    continue;
                }
                cells[a].bonds[sa] = AdhesinBond {
                    partner: b,
                    is_birth_bond: false,
                    angle1: a1,
                    angle2: a2,
                    stiffness: stiff,
                    length_offset: len_off,
                };
                cells[a].bond_count = sa + 1;

                cells[b].bonds[sb] = AdhesinBond {
                    partner: a,
                    is_birth_bond: false,
                    angle1: a2,
                    angle2: a1,
                    stiffness: stiff,
                    length_offset: len_off,
                };
                cells[b].bond_count = sb + 1;
            }
            ContactEvent::Infect { src, target } => {
                if src >= n
                    || target >= n
                    || src == target
                    || cells[src].dead
                    || cells[target].dead
                    || cells[src].cell_type != CellType::Virocyte
                    || Cell::is_keratinized(cells, target)
                {
                    continue;
                }
                if contact_rand(sim_time_bits, src, target) >= infect_prob {
                    continue;
                }
                if Arc::ptr_eq(&cells[src].genome, &cells[target].genome) {
                    continue;
                }
                let copy_mode = cells[src].genome.modes[cells[src].mode_idx.min(MAX_MODES - 1)]
                    .copy_from_mode
                    .min(MAX_MODES - 1);
                let src_m = cells[src].genome.modes[copy_mode];
                let c1 = src_m.child1_mode.min(MAX_MODES - 1);
                let c2 = src_m.child2_mode.min(MAX_MODES - 1);
                let c1_m = cells[src].genome.modes[c1];
                let c2_m = cells[src].genome.modes[c2];
                let c11 = c1_m.child1_mode.min(MAX_MODES - 1);
                let c12 = c1_m.child2_mode.min(MAX_MODES - 1);
                let c21 = c2_m.child1_mode.min(MAX_MODES - 1);
                let c22 = c2_m.child2_mode.min(MAX_MODES - 1);
                let c11_m = cells[src].genome.modes[c11];
                let c12_m = cells[src].genome.modes[c12];
                let c21_m = cells[src].genome.modes[c21];
                let c22_m = cells[src].genome.modes[c22];

                let dst_genome = Arc::make_mut(&mut cells[target].genome);
                dst_genome.modes[copy_mode] = src_m;
                dst_genome.modes[c1] = c1_m;
                dst_genome.modes[c2] = c2_m;
                dst_genome.modes[c11] = c11_m;
                dst_genome.modes[c12] = c12_m;
                dst_genome.modes[c21] = c21_m;
                dst_genome.modes[c22] = c22_m;
                cells[target].tag = match cells[target].tag {
                    0 => 3,
                    1 => 4,
                    2 => 5,
                    other => other,
                };
            }
            ContactEvent::Secrete { src, target } => {
                if src >= n
                    || target >= n
                    || src == target
                    || cells[src].dead
                    || cells[target].dead
                    || cells[src].cell_type != CellType::Secrocyte
                    || cells[src].nitrate < 0.2
                {
                    continue;
                }
                let sec_t = cells[src].genome.modes[cells[src].mode_idx.min(MAX_MODES - 1)]
                    .secretion_type;
                let target_sec = cells[target].genome.modes
                    [cells[target].mode_idx.min(MAX_MODES - 1)]
                .secretion_type;
                let target_is_sec = cells[target].cell_type == CellType::Secrocyte;
                let target_ker = Cell::is_keratinized(cells, target);
                match sec_t {
                    1 => {
                        // Cyanide
                        if !target_ker && !(target_is_sec && target_sec == 1) {
                            cells[target].d_dna_damage += (60.0 * dt) as f32;
                        }
                    }
                    2 => {
                        // Lipase (cell membrane injury)
                        if cells[target].cell_type != CellType::Keratinocyte
                            && !(target_is_sec && target_sec == 2)
                        {
                            cells[target].injury += (0.1 * dt) as f32;
                        }
                    }
                    3 => {
                        // Protease (breaks adhesin links near the Secrocyte)
                        if cells[src].age > 0.5 {
                            let sx = cells[src].x;
                            let sy = cells[src].y;
                            let sr = cells[src].radius;
                            let mut b = 0usize;
                            while b < cells[target].bond_count.min(MAX_BONDS) {
                                let partner = cells[target].bonds[b].partner;
                                let should_break = if partner < n && partner != src {
                                    let px = cells[partner].x;
                                    let py = cells[partner].y;
                                    let pr = cells[partner].radius;
                                    let reach = sr + pr;
                                    (sx - px) * (sx - px) + (sy - py) * (sy - py) <= reach * reach
                                } else {
                                    false
                                };
                                if should_break {
                                    cells[target].remove_bond_slot(b);
                                    if partner < n {
                                        let pb = cells[partner].bond_count.min(MAX_BONDS);
                                        if let Some(slot) = (0..pb)
                                            .find(|&s| cells[partner].bonds[s].partner == target)
                                        {
                                            cells[partner].remove_bond_slot(slot);
                                        }
                                    }
                                } else {
                                    b += 1;
                                }
                            }
                        }
                    }
                    7..=10 => {
                        // -S1..-S4
                        if cells[target].cell_type != CellType::Lipocyte {
                            let ch = ((sec_t - 7) as usize).min(3);
                            cells[target].signals[ch] =
                                (cells[target].signals[ch] - 60.0 * dt).clamp(-1.0, 1.0);
                        }
                    }
                    11..=14 => {
                        // +S1..+S4
                        if cells[target].cell_type != CellType::Lipocyte {
                            let ch = ((sec_t - 11) as usize).min(3);
                            cells[target].signals[ch] =
                                (cells[target].signals[ch] + 60.0 * dt).clamp(-1.0, 1.0);
                        }
                    }
                    _ => {}
                }
            }
            ContactEvent::Cilia { .. } | ContactEvent::CiliaWall { .. } => {
                // Applied post-integration below, matching CellWorld.c(d) -> CellWorld.h()
            }
            ContactEvent::Fuse { a, b } => {
                if a >= n
                    || b >= n
                    || a == b
                    || cells[a].dead
                    || cells[b].dead
                    || cells[a].cell_type != CellType::Gamete
                    || cells[b].cell_type != CellType::Gamete
                    || cells[a].age <= 0.5
                    || cells[b].age <= 0.5
                {
                    continue;
                }
                let dx = cells[a].x - cells[b].x;
                let dy = cells[a].y - cells[b].y;
                let d_sq = dx * dx + dy * dy;
                let d5 = cells[a].radius * cells[a].radius - cells[b].radius * cells[b].radius;
                if d5.abs() <= d_sq - (MIN_R * MIN_R) * 0.01 {
                    continue;
                }
                let (surv, absorb) = if d5 > d_sq {
                    (a, b)
                } else if -d5 > d_sq {
                    (b, a)
                } else if contact_rand(sim_time_bits, a, b) < 0.5 {
                    (a, b)
                } else {
                    (b, a)
                };

                let ms_idx = cells[surv].mode_idx.min(MAX_MODES - 1);
                let donor_modes = cells[absorb].genome.modes;
                let donor_muts = cells[absorb].genome.mutation_count;
                let zygote_mode = cells[surv].genome.modes[ms_idx]
                    .copy_from_mode
                    .min(MAX_MODES - 1);
                let zygote_telo = cells[surv].genome.modes[ms_idx].telomere_limit();

                let dst_g = Arc::make_mut(&mut cells[surv].genome);
                for m in 0..MAX_MODES {
                    if contact_rand(sim_time_bits, surv ^ m, absorb.wrapping_add(m * 31)) < 0.5 {
                        dst_g.modes[m] = donor_modes[m];
                    }
                }
                dst_g.mutation_count = dst_g.mutation_count.max(donor_muts);

                let new_mode = cells[surv].genome.modes[zygote_mode];
                let combined_mass = cells[surv].mass + cells[absorb].mass;
                let combined_nitrate = (cells[surv].nitrate + cells[absorb].nitrate).min(1.0);
                cells[surv].mode_idx = zygote_mode;
                cells[surv].cell_type = new_mode.cell_type;
                cells[surv].swim_force_cache = new_mode.swim_force;
                cells[surv].age = 0.0;
                cells[surv].telomeres = zygote_telo;
                cells[surv].nitrate = combined_nitrate;
                cells[surv].mass = combined_mass.min(MAX_MASS);

                if cells[surv].tag != cells[absorb].tag {
                    cells[surv].tag = 6;
                }
                cells[absorb].dead = true;
                cells[absorb].mass = 0.0;
            }
        }
    }

    // Velocity & angular velocity integration + Coulomb friction (`CellWorld.c(d)`)
    let static_fric = config.static_friction.max(0.0);
    let dynamic_fric = config.dynamic_friction.max(0.0);
    let use_friction = static_fric > 1e-6 || dynamic_fric > 1e-6;
    let deltas_ref = &scratch.deltas[..n];

    if n < PHYSICS_PAR_THRESHOLD {
        for (cell, d) in cells.iter_mut().zip(deltas_ref.iter()) {
            integrate_cell_velocity(cell, d, dt, static_fric, dynamic_fric, use_friction);
        }
    } else {
        cells
            .par_iter_mut()
            .zip(deltas_ref.par_iter())
            .for_each(|(cell, d)| {
                integrate_cell_velocity(cell, d, dt, static_fric, dynamic_fric, use_friction);
            });
    }

    // Rigid-body Ciliocyte tangential conveyor & torque impulses (`CellWorld.h()`)
    for &event in &scratch.contact_events {
        match event {
            ContactEvent::Cilia { cilio: a, other: b, .. } => {
                if a >= n || b >= n || a == b || cells[a].dead || cells[b].dead {
                    continue;
                }
                let (x1, y1, r1, m1) = (cells[a].x, cells[a].y, cells[a].radius, cells[a].body_mass().max(1e-9));
                let (x2, y2, r2, m2) = (cells[b].x, cells[b].y, cells[b].radius, cells[b].body_mass().max(1e-9));
                let dist = ((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2)).sqrt();
                if dist <= 1e-12 {
                    continue;
                }
                let d = (r1 * r1 + dist * dist - r2 * r2) / (2.0 * dist);
                let nx = (x2 - x1) / dist;
                let ny = (y2 - y1) / dist;
                let d4 = d * nx;
                let d5 = d * ny;
                let v2x = cells[b].vx - ((y1 + d5) - y2) * cells[b].ang_vel;
                let v2y = cells[b].vy + ((x1 + d4) - x2) * cells[b].ang_vel;
                let dvx = (cells[a].vx - d5 * cells[a].ang_vel) - v2x;
                let dvy = (cells[a].vy + d4 * cells[a].ang_vel) - v2y;
                let vn = nx * dvx + ny * dvy;
                let vtx = dvx - nx * vn;
                let vty = dvy - ny * vn;
                let mut d_a = 0.0;
                if cells[a].cell_type == CellType::Ciliocyte {
                    let (sa, ca) = cells[a].angle.sin_cos();
                    let cos_p = ca * ny - sa * nx;
                    if cos_p.abs() > 0.2 {
                        let mode = &cells[a].genome.modes[cells[a].mode_idx.min(MAX_MODES - 1)];
                        let inp = cells[a].signal_inputs();
                        let cmd = if (0.0 < cos_p) != cells[a].mirror {
                            mode.eval_cilia_left(&inp)
                        } else {
                            mode.eval_cilia_right(&inp)
                        };
                        d_a += 0.075 * cos_p * cmd;
                    }
                }
                if cells[b].cell_type == CellType::Ciliocyte {
                    let (sb, cb) = cells[b].angle.sin_cos();
                    let cos_p = sb * nx - cb * ny;
                    if cos_p.abs() > 0.2 {
                        let mode = &cells[b].genome.modes[cells[b].mode_idx.min(MAX_MODES - 1)];
                        let inp = cells[b].signal_inputs();
                        let cmd = if (0.0 < cos_p) != cells[b].mirror {
                            mode.eval_cilia_left(&inp)
                        } else {
                            mode.eval_cilia_right(&inp)
                        };
                        d_a += 0.075 * cos_p * cmd;
                    }
                }
                let err_x = vtx + ny * d_a;
                let err_y = vty - nx * d_a;
                let i1 = (m1 * r1 * r1 * 0.7).max(1e-12);
                let i2 = (m2 * r2 * r2 * 0.7).max(1e-12);
                let d_b = dist - d;
                let inv_eff = (1.0 / m1) + (1.0 / m2) + (d * d) / i1 + (d_b * d_b) / i2;
                if !d.is_finite() || !inv_eff.is_finite() || inv_eff <= 1e-12 {
                    continue;
                }
                let k_eff = ((1.0 / inv_eff) / dt) * 0.9;
                let fx_imp = -err_x * k_eff;
                let fy_imp = -err_y * k_eff;
                let cross_imp = (-fx_imp) * ny + fy_imp * nx;
                if !fx_imp.is_finite() || !fy_imp.is_finite() || !cross_imp.is_finite() {
                    continue;
                }
                cells[a].vx = (cells[a].vx + (dt * fx_imp) / m1).clamp(-50.0, 50.0);
                cells[a].vy = (cells[a].vy + (dt * fy_imp) / m1).clamp(-50.0, 50.0);
                cells[a].ang_vel = (cells[a].ang_vel + (d * cross_imp * dt) / i1).clamp(-50.0, 50.0);
                cells[b].vx = (cells[b].vx - (dt * fx_imp) / m2).clamp(-50.0, 50.0);
                cells[b].vy = (cells[b].vy - (dt * fy_imp) / m2).clamp(-50.0, 50.0);
                cells[b].ang_vel = (cells[b].ang_vel + (d_b * cross_imp * dt) / i2).clamp(-50.0, 50.0);
                if d_a.abs() > 1e-9 || err_x * err_x + err_y * err_y > 1e-12 {
                    cells[a].sleeping = false;
                    cells[b].sleeping = false;
                }
            }
            ContactEvent::CiliaWall { cilio: a, nx, ny, d_origin } => {
                if a >= n
                    || cells[a].dead
                    || d_origin <= 1e-12
                    || cells[a].cell_type != CellType::Ciliocyte
                {
                    continue;
                }
                let r1 = cells[a].radius;
                let m1 = cells[a].body_mass().max(1e-9);
                let d = config.dish_radius - d_origin;
                let rx = d * nx;
                let ry = d * ny;
                let dvx = cells[a].vx - ry * cells[a].ang_vel;
                let dvy = cells[a].vy + rx * cells[a].ang_vel;
                let vn = nx * dvx + ny * dvy;
                let vtx = dvx - nx * vn;
                let vty = dvy - ny * vn;
                let mut d_a = 0.0;
                let (sa, ca) = cells[a].angle.sin_cos();
                let cos_p = ca * ny - sa * nx;
                if cos_p.abs() > 0.2 {
                    let mode = &cells[a].genome.modes[cells[a].mode_idx.min(MAX_MODES - 1)];
                    let inp = cells[a].signal_inputs();
                    let cmd = if (0.0 < cos_p) != cells[a].mirror {
                        mode.eval_cilia_left(&inp)
                    } else {
                        mode.eval_cilia_right(&inp)
                    };
                    d_a += 0.075 * cos_p * cmd;
                }
                let err_x = vtx + ny * d_a;
                let err_y = vty - nx * d_a;
                let i1 = (m1 * r1 * r1 * 0.7).max(1e-12);
                let inv_eff = (1.0 / m1) + (d * d) / i1;
                if !d.is_finite() || !inv_eff.is_finite() || inv_eff <= 1e-12 {
                    continue;
                }
                let k_eff = ((1.0 / inv_eff) / dt) * 0.9;
                let fx_imp = -err_x * k_eff;
                let fy_imp = -err_y * k_eff;
                let cross_imp = (-fx_imp) * ny + fy_imp * nx;
                if !fx_imp.is_finite() || !fy_imp.is_finite() || !cross_imp.is_finite() {
                    continue;
                }
                cells[a].vx = (cells[a].vx + (dt * fx_imp) / m1).clamp(-50.0, 50.0);
                cells[a].vy = (cells[a].vy + (dt * fy_imp) / m1).clamp(-50.0, 50.0);
                cells[a].ang_vel = (cells[a].ang_vel + (d * cross_imp * dt) / i1).clamp(-50.0, 50.0);
                if d_a.abs() > 1e-9 || err_x * err_x + err_y * err_y > 1e-12 {
                    cells[a].sleeping = false;
                }
            }
            _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_cell_physics<F: FnMut(&[ContactEvent])>(
    i: usize,
    n: usize,
    cells_ref: &[Cell],
    hot: &HotCellCache,
    foods: &[Food],
    cell_grid: &SpatialHashGrid,
    food_grid: &SpatialHashGrid,
    dt: f64,
    config: &SubstrateConfig,
    inv_dish_radius: f64,
    sun_cos: f64,
    sun_sin: f64,
    zone_physics: Option<CellZonePhysics>,
    gpu_force: Option<&GpuForceOut>,
    skip_bonds: bool,
    mut emit_events: F,
) -> ForceDelta {
    let n_foods = foods.len();
    let dish_radius = config.dish_radius;
    let kill_at_edge = config.kill_at_edge;
    let viscosity = config.viscosity;
    let gravity = config.gravity;
    let base_density = config.density;
    let density_gradient = config.density_gradient;
    let light_amount = config.light_amount;
    let light_range = config.light_range;

    let cell = &cells_ref[i];
    let mut fx = cell.fx;
    let mut fy = cell.fy;
    let mut torque = cell.torque;
    let mut d_lift = cell.d_lift;
    let mut broken_mask = 0u32;
    let mut signal_targets = [0.0_f32; 4];
    let mut write_signals = false;

    let mode_i = &cell.genome.modes[cell.mode_idx.min(MAX_MODES - 1)];
    let stiff_i = mode_i.stiffness;
    let inputs_i = cell.signal_inputs();
    let ctype = cell.cell_type;
    let shade_depth = if zone_physics.is_some() && light_amount > 1e-4 && ctype == CellType::Photocyte {
        compute_zone_shade_depth(i, n, hot, cell_grid, cell.x, cell.y, cell.radius, sun_cos, sun_sin)
    } else {
        0.0
    };

    let is_devor = ctype == CellType::Devorocyte;
    let is_glue = ctype == CellType::Glueocyte;
    let is_viro = ctype == CellType::Virocyte;
    let is_secro = ctype == CellType::Secrocyte;
    let is_cilio = ctype == CellType::Ciliocyte;
    let is_gamete = ctype == CellType::Gamete;
    let is_special = is_devor || is_glue || is_viro || is_secro || is_cilio || is_gamete;

    // 0. Senseocyte & Stereocyte sensing (`CellWorld.d(i)` lines 2210-2295)
    if ctype == CellType::Senseocyte || ctype == CellType::Stereocyte {
        write_signals = true;
        if mode_i.sense_amount.abs() >= 1e-4 {
            let is_stereo = ctype == CellType::Stereocyte;
            let (s_dir, c_dir) = if is_stereo {
                cell.angle.sin_cos()
            } else {
                (0.0, 0.0)
            };
            let cx = cell.x;
            let cy = cell.y;
            let stype = mode_i.sense_type;
            let mut sense_val = 0.0_f64;

            match stype {
                0 => {
                    // Cell color filter: scan nearby cells only
                    let thr_sq = (mode_i.sense_threshold * mode_i.sense_threshold) as f32;
                    cell_grid.query_5x5(cx, cy, MAX_SENSOR_CHECKS, |j| {
                        if j >= n || j == i {
                            return false;
                        }
                        if (hot.flags[j] & HOT_FLAG_DEAD) != 0 {
                            return false;
                        }
                        let dx = cx - hot.x[j];
                        let dy = cy - hot.y[j];
                        let d2_pre = dx * dx + dy * dy;
                        if d2_pre <= 1e-18 || d2_pre >= 0.09 {
                            return false;
                        }
                        let other = &cells_ref[j];
                        let dr = mode_i.sense_color[0] - other.color[0];
                        let dg = mode_i.sense_color[1] - other.color[1];
                        let db = mode_i.sense_color[2] - other.color[2];
                        if dr * dr + dg * dg + db * db >= thr_sq {
                            return false;
                        }
                        let d2 = dx * dx + dy * dy;
                        if d2 > 1e-18 && d2 < 0.09 {
                            let d = d2.sqrt();
                            if !is_stereo {
                                sense_val += other.mass * smell_kernel_a(d / 0.09) * 10.0;
                            } else {
                                sense_val += ((other.mass
                                    * smell_kernel_b(d / 0.09)
                                    * (dx * s_dir - dy * c_dir))
                                    / d)
                                    * 10.0;
                            }
                        }
                        false
                    });
                }
                1 | 2 => {
                    // Food (1) or Coated food (2) via food_grid + Secrocyte smell beacons
                    if n_foods > 0 {
                        food_grid.query_5x5(cx, cy, MAX_SENSOR_CHECKS, |fi| {
                            if fi >= n_foods {
                                return false;
                            }
                            let food = &foods[fi];
                            if food.mass <= 0.0 {
                                return false;
                            }
                            let is_coated = food.coating > 0.0 || food.toxicity > 0.0;
                            if (stype == 1 && is_coated) || (stype == 2 && !is_coated) {
                                return false;
                            }
                            let dx = cx - (food.x as f64);
                            let dy = cy - (food.y as f64);
                            let d2 = dx * dx + dy * dy;
                            if d2 > 1e-18 && d2 < 0.09 {
                                let d = d2.sqrt();
                                let fm = (food.mass as f64) * 10.0;
                                if !is_stereo {
                                    sense_val += fm * smell_kernel_a(d / 0.09);
                                } else {
                                    sense_val += (fm
                                        * smell_kernel_b(d / 0.09)
                                        * (dx * s_dir - dy * c_dir))
                                        / d;
                                }
                            }
                            false
                        });
                    }

                    let target_sec = if stype == 1 { 0 } else { 4 };
                    cell_grid.query_5x5(cx, cy, MAX_SENSOR_CHECKS, |j| {
                        if j >= n || j == i {
                            return false;
                        }
                        if (hot.flags[j] & (HOT_FLAG_DEAD | HOT_FLAG_SECRO_ACTIVE)) != HOT_FLAG_SECRO_ACTIVE {
                            return false;
                        }
                        let dx_p = 0.25 * (cx - hot.x[j]);
                        let dy_p = 0.25 * (cy - hot.y[j]);
                        let d2_p = dx_p * dx_p + dy_p * dy_p;
                        if d2_p <= 1e-18 || d2_p >= 0.09 {
                            return false;
                        }
                        let other = &cells_ref[j];
                        if false {
                            return false;
                        }
                        let sec_t = other.genome.modes[other.mode_idx.min(MAX_MODES - 1)]
                            .secretion_type;
                        if sec_t != target_sec {
                            return false;
                        }
                        let dx = 0.25 * (cx - other.x);
                        let dy = 0.25 * (cy - other.y);
                        let d2 = dx * dx + dy * dy;
                        if d2 > 1e-18 && d2 < 0.09 {
                            let d = d2.sqrt();
                            if !is_stereo {
                                sense_val += other.mass * smell_kernel_a(d / 0.09) * 10.0;
                            } else {
                                sense_val += ((other.mass
                                    * smell_kernel_b(d / 0.09)
                                    * (dx * s_dir - dy * c_dir))
                                    / d)
                                    * 10.0;
                            }
                        }
                        false
                    });
                }
                3 => {
                    // Light: depends only on own position (zero grid queries)
                    if !is_stereo {
                        let mut l_val = eval_light_at(
                            cx,
                            cy,
                            dish_radius,
                            light_amount,
                            light_range,
                            sun_cos,
                            sun_sin,
                            zone_physics,
                        );
                        if zone_physics.is_some() && l_val > 1e-6 {
                            let sd = compute_zone_shade_depth(i, n, hot, cell_grid, cx, cy, cell.radius, sun_cos, sun_sin);
                            l_val *= (-(sd as f64) * ZONE_SHADE_K).exp();
                        }
                        sense_val += l_val * 0.2;
                    } else {
                        let eps = 0.02;
                        let mut lx = eval_light_at(
                            cx - s_dir * eps,
                            cy + c_dir * eps,
                            dish_radius,
                            light_amount,
                            light_range,
                            sun_cos,
                            sun_sin,
                            zone_physics,
                        );
                        let mut rx = eval_light_at(
                            cx + s_dir * eps,
                            cy - c_dir * eps,
                            dish_radius,
                            light_amount,
                            light_range,
                            sun_cos,
                            sun_sin,
                            zone_physics,
                        );
                        if zone_physics.is_some() {
                            if lx > 1e-6 {
                                let sdl = compute_zone_shade_depth(i, n, hot, cell_grid, cx - s_dir * eps, cy + c_dir * eps, cell.radius, sun_cos, sun_sin);
                                lx *= (-(sdl as f64) * ZONE_SHADE_K).exp();
                            }
                            if rx > 1e-6 {
                                let sdr = compute_zone_shade_depth(i, n, hot, cell_grid, cx + s_dir * eps, cy - c_dir * eps, cell.radius, sun_cos, sun_sin);
                                rx *= (-(sdr as f64) * ZONE_SHADE_K).exp();
                            }
                        }
                        sense_val += ((lx - rx) / (2.0 * eps)) * 0.2;
                    }
                    cell_grid.query_5x5(cx, cy, MAX_SENSOR_CHECKS, |j| {
                        if j >= n || j == i {
                            return false;
                        }
                        if (hot.flags[j] & (HOT_FLAG_DEAD | HOT_FLAG_SECRO_ACTIVE)) != HOT_FLAG_SECRO_ACTIVE {
                            return false;
                        }
                        let dx_p = 0.25 * (cx - hot.x[j]);
                        let dy_p = 0.25 * (cy - hot.y[j]);
                        let d2_p = dx_p * dx_p + dy_p * dy_p;
                        if d2_p <= 1e-18 || d2_p >= 0.09 {
                            return false;
                        }
                        let other = &cells_ref[j];
                        if other.genome.modes[other.mode_idx.min(MAX_MODES - 1)].secretion_type != 5 {
                            return false;
                        }
                        let dx = 0.25 * (cx - other.x);
                        let dy = 0.25 * (cy - other.y);
                        let d2 = dx * dx + dy * dy;
                        if d2 > 1e-18 && d2 < 0.09 {
                            let d = d2.sqrt();
                            let bm = other.body_mass();
                            if !is_stereo {
                                sense_val += bm * smell_kernel_a(d / 0.09) * 10.0;
                            } else {
                                sense_val += ((bm
                                    * smell_kernel_b(d / 0.09)
                                    * (dx * s_dir - dy * c_dir))
                                    / d)
                                    * 10.0;
                            }
                        }
                        false
                    });
                }
                4 => {
                    // Velocity: depends only on own velocity (zero grid queries)
                    if !is_stereo {
                        sense_val += (cell.vx * cell.vx + cell.vy * cell.vy).sqrt() * 3.0;
                    } else {
                        sense_val += (cell.vx * s_dir - cell.vy * c_dir) * 3.0;
                    }
                }
                _ => {
                    // Wall (5): depends only on own position (zero grid queries)
                    let d_origin = (cx * cx + cy * cy).sqrt();
                    let wall_sig =
                        (1.0 - (dish_radius - d_origin) / 0.27).clamp(0.0, 1.0);
                    if !is_stereo {
                        sense_val += wall_sig;
                    } else if d_origin > 1e-9 {
                        sense_val += (-wall_sig * (cx * s_dir - cy * c_dir)) / d_origin;
                    }
                    cell_grid.query_5x5(cx, cy, MAX_SENSOR_CHECKS, |j| {
                        if j >= n || j == i {
                            return false;
                        }
                        if (hot.flags[j] & (HOT_FLAG_DEAD | HOT_FLAG_SECRO_ACTIVE)) != HOT_FLAG_SECRO_ACTIVE {
                            return false;
                        }
                        let dx_p = 0.25 * (cx - hot.x[j]);
                        let dy_p = 0.25 * (cy - hot.y[j]);
                        let d2_p = dx_p * dx_p + dy_p * dy_p;
                        if d2_p <= 1e-18 || d2_p >= 0.09 {
                            return false;
                        }
                        let other = &cells_ref[j];
                        if other.genome.modes[other.mode_idx.min(MAX_MODES - 1)].secretion_type != 6 {
                            return false;
                        }
                        let dx = 0.25 * (cx - other.x);
                        let dy = 0.25 * (cy - other.y);
                        let d2 = dx * dx + dy * dy;
                        if d2 > 1e-18 && d2 < 0.09 {
                            let d = d2.sqrt();
                            let bm = other.body_mass();
                            if !is_stereo {
                                sense_val += bm * smell_kernel_a(d / 0.09) * 10.0;
                            } else {
                                sense_val += ((bm
                                    * smell_kernel_b(d / 0.09)
                                    * (dx * s_dir - dy * c_dir))
                                    / d)
                                    * 10.0;
                            }
                        }
                        false
                    });
                }
            }

            if is_stereo && cell.mirror {
                sense_val = -sense_val;
            }
            let out_ch = mode_i.sense_channel.min(3);
            signal_targets[out_ch] =
                (mode_i.sense_amount * sense_val).clamp(-20.0, 20.0) as f32;
        }
    }

    // 1. Adhesin bonds (exact original spring/damping/stretch/align constants + Myocyte offset)
    if !skip_bonds {
    let bcount = cell.bond_count.min(MAX_BONDS);
    for b in 0..bcount {
        let bond = cell.bonds[b];
        let j = bond.partner;
        if j >= n || j == i {
            broken_mask |= 1u32 << b;
            continue;
        }
        let other = &cells_ref[j];
        let d_min = cell.radius.min(other.radius);
        let d_max = cell.radius.max(other.radius);
        let mut d16 = d_min * 0.4;
        let mut angle1 = bond.angle1;
        let mut angle2 = bond.angle2;
        let mut lift_diff = -cell.lift + other.lift;

        if ctype == CellType::Myocyte {
            let c1 = angle1.cos();
            lift_diff -= (cell.myo_lift as f64) * c1;
            d16 += c1 * c1 * cell.radius * (cell.myo_contract as f64);
            angle1 += c1 * (cell.myo_bend as f64);
        }
        if other.cell_type == CellType::Myocyte {
            let c2 = angle2.cos();
            lift_diff += (other.myo_lift as f64) * c2;
            d16 += c2 * c2 * other.radius * (other.myo_contract as f64);
            angle2 += c2 * (other.myo_bend as f64);
        }
        d16 = d16.clamp(0.0, d_min);

        let theta1 = cell.angle + angle1;
        let theta2 = other.angle + angle2;
        let (s1, c1) = theta1.sin_cos();
        let (s2, c2) = theta2.sin_cos();

        let arm_i = (cell.radius - d16) + (bond.length_offset as f64);
        let arm_j = (other.radius - d16) + (bond.length_offset as f64);
        let r1x = c1 * arm_i;
        let r1y = s1 * arm_i;
        let r2x = c2 * arm_j;
        let r2y = s2 * arm_j;

        let dx = (other.x + r2x) - (cell.x + r1x);
        let dy = (other.y + r2y) - (cell.y + r1y);
        let dist_sq = dx * dx + dy * dy;

        if dist_sq > 4.0 * d_max * d_max {
            broken_mask |= 1u32 << b;
            continue;
        }

        let v1x = cell.vx - cell.ang_vel * r1y;
        let v1y = cell.vy + cell.ang_vel * r1x;
        let v2x = other.vx - other.ang_vel * r2y;
        let v2y = other.vy + other.ang_vel * r2x;

        let m_i = cell.body_mass();
        let m_j = other.body_mass();
        let reduced_mass = (25.0 * m_i * m_j) / (m_i + m_j).max(1e-9);
        let max_links = cell.bond_count.max(other.bond_count).max(1) as f64;
        let damp = reduced_mass / max_links;

        let stretch = 1.0 + (2.0 * dist_sq) / 0.0036;
        let spring_k = (30.0 * MIN_R) / (MIN_R + 2.0 * (bond.length_offset as f64));

        let fbx = (v2x - v1x) * damp + dx * stretch * spring_k;
        let fby = (v2y - v1y) * damp + dy * stretch * spring_k;

        fx += fbx;
        fy += fby;
        d_lift += lift_diff;

        let mx = 0.5 * (cell.x + r1x + other.x + r2x);
        let my = 0.5 * (cell.y + r1y + other.y + r2y);
        torque += (-fbx) * (my - cell.y) + (mx - cell.x) * fby;

        let cross = r1y * r2x - r1x * r2y;
        let align_tau =
            cross.abs().sqrt() * cross.signum() * d_min * (bond.stiffness as f64);
        torque += align_tau;
    }
    }

    // 2. Soft-body cell-cell lens repulsion (exact untouched formula) & special contacts
    let cx = cell.x;
    let cy = cell.y;
    let r1 = cell.radius;
    let r1_sq = r1 * r1;
    let mut local_events = [ContactEvent::Devour {
        eater: 0,
        target: 0,
    }; 16];
    let mut local_count = 0usize;

    if let Some(gf) = gpu_force.filter(|g| g.needs_cpu_contacts == 0) {
        if gf.fx.is_finite() && gf.fy.is_finite() {
            fx += gf.fx.clamp(-1.0e6, 1.0e6) as f64;
            fy += gf.fy.clamp(-1.0e6, 1.0e6) as f64;
        }
    } else {
    cell_grid.query_3x3(cx, cy, MAX_NEIGHBOR_CHECKS, |j| {
        if j >= n || j == i {
            return false;
        }
        if cell.dead || (hot.flags[j] & HOT_FLAG_DEAD) != 0 {
            return false;
        }
        let ox = hot.x[j];
        let oy = hot.y[j];
        let dx = cx - ox;
        let dy = cy - oy;
        let dist_sq = dx * dx + dy * dy;
        let sum_r_est = r1 + (hot.radius[j] as f64) + 1e-6;
        if !dist_sq.is_finite() || dist_sq <= 1e-10 || dist_sq >= sum_r_est * sum_r_est {
            return false;
        }
        let other = &cells_ref[j];
        let r2 = other.radius;
        let sum_r = r1 + r2;

        if dist_sq < sum_r * sum_r {
            let dist = dist_sq.sqrt();
            let lens_area_term = ((-dist + r1 - r2)
                * (-dist - r1 + r2)
                * (-dist + r1 + r2)
                * (dist + r1 + r2))
                / dist_sq;
            let mode_j = &other.genome.modes[other.mode_idx.min(MAX_MODES - 1)];
            let stiff_j = mode_j.stiffness.max(0.05);
            let eff_stiff = 1.0 / ((0.5 / stiff_i.max(0.05)) + (0.5 / stiff_j));
            let mut f_rep = (lens_area_term * CELL_REPULSION_K * eff_stiff) / dist;
            if !f_rep.is_finite() {
                f_rep = 0.0;
            } else {
                f_rep = f_rep.clamp(-1e6, 1e6);
            }

            // Ciliocyte normal contact velocity damping (`CellWorld.d(i)`)
            if is_cilio || other.cell_type == CellType::Ciliocyte {
                let m_i = cell.body_mass().max(1e-9);
                let m_j = other.body_mass().max(1e-9);
                let red_m = (m_i * m_j) / (m_i + m_j);
                let nx = (ox - cx) / dist;
                let ny = (oy - cy) / dist;
                let vn = (other.vx - cell.vx) * nx + (other.vy - cell.vy) * ny;
                let f_damp = ((red_m * vn) / dt) * 0.2;
                fx += nx * f_damp;
                fy += ny * f_damp;
            }

            // Compatible Gamete attraction (`CellWorld.d(i)`)
            if is_gamete
                && other.cell_type == CellType::Gamete
                && cell.age > 0.5
                && other.age > 0.5
                && !cell.has_partner(j)
            {
                let comp_i = mode_i.gamete_comp_mode.min(MAX_MODES - 1);
                let comp_j = mode_j.gamete_comp_mode.min(MAX_MODES - 1);
                if cell.mode_idx == comp_j && comp_i == other.mode_idx {
                    f_rep *= -0.6;
                } else if cell.mode_idx == comp_j || comp_i == other.mode_idx {
                    f_rep = 0.0;
                }
            }

            fx += dx * f_rep;
            fy += dy * f_rep;

            if is_special {
                let mut push_ev = |ev: ContactEvent,
                                   buf: &mut [ContactEvent; 16],
                                   cnt: &mut usize| {
                    if *cnt == buf.len() {
                        emit_events(&buf[..*cnt]);
                        *cnt = 0;
                    }
                    buf[*cnt] = ev;
                    *cnt += 1;
                };

                if is_devor && !Cell::is_keratinized(cells_ref, j) {
                    push_ev(
                        ContactEvent::Devour {
                            eater: i,
                            target: j,
                        },
                        &mut local_events,
                        &mut local_count,
                    );
                }
                if is_glue
                    && cell.age >= 0.1
                    && other.age >= 0.1
                    && cell.bond_count < 5
                    && other.bond_count < MAX_BONDS
                    && !Cell::is_keratinized(cells_ref, j)
                    && !cell.has_partner(j)
                {
                    push_ev(
                        ContactEvent::Glue { a: i, b: j },
                        &mut local_events,
                        &mut local_count,
                    );
                }
                // Virocyte: any non-keratinized target (CellWorld.d)
                if is_viro && !Cell::is_keratinized(cells_ref, j) {
                    push_ev(
                        ContactEvent::Infect { src: i, target: j },
                        &mut local_events,
                        &mut local_count,
                    );
                }
                if is_secro && cell.nitrate >= 0.2 {
                    push_ev(
                        ContactEvent::Secrete { src: i, target: j },
                        &mut local_events,
                        &mut local_count,
                    );
                }
                if is_cilio
                    && (i < j || other.cell_type != CellType::Ciliocyte)
                    && !cell.has_partner(j)
                {
                    let nx = (ox - cx) / dist;
                    let ny = (oy - cy) / dist;
                    push_ev(
                        ContactEvent::Cilia {
                            cilio: i,
                            other: j,
                            nx,
                            ny,
                        },
                        &mut local_events,
                        &mut local_count,
                    );
                }
                let fuse_thresh_sq = (r1 * r1 - r2 * r2).abs() + MIN_R * MIN_R * 0.01;
                if is_gamete
                    && i < j
                    && other.cell_type == CellType::Gamete
                    && cell.age > 0.5
                    && other.age > 0.5
                    && dist_sq < fuse_thresh_sq
                    && !cell.has_partner(j)
                {
                    push_ev(
                        ContactEvent::Fuse { a: i, b: j },
                        &mut local_events,
                        &mut local_count,
                    );
                }
            }
        }
        false
    });

    if local_count > 0 {
        emit_events(&local_events[..local_count]);
    }
    }

    // 3. Petri dish circular wall collision (`CellWorld.d(i)` lines 2757-2784)
    let r_origin_sq = cx * cx + cy * cy;
    let inner_wall = dish_radius - r1;
    if !kill_at_edge && r_origin_sq.is_finite() && r_origin_sq >= inner_wall * inner_wall && r_origin_sq > 1e-18 {
        let d_origin = r_origin_sq.sqrt();
        let chord = (((-d_origin + r1 - dish_radius)
            * (-d_origin - r1 + dish_radius)
            * (-d_origin + r1 + dish_radius)
            * (d_origin + r1 + dish_radius))
            .max(0.0)
            .sqrt())
            / d_origin;
        let wall_f = (WALL_REPULSION_K / d_origin) * chord * chord * 2.0 * stiff_i;
        if wall_f.is_finite() {
            let wf = wall_f.clamp(-1e6, 1e6);
            fx -= cx * wf;
            fy -= cy * wf;
        }

        // Ciliocyte tangential wall crawling (resolved post-integration in `CellWorld.h()`)
        if is_cilio {
            emit_events(&[ContactEvent::CiliaWall {
                cilio: i,
                nx: cx / d_origin,
                ny: cy / d_origin,
                d_origin,
            }]);
        }
    }

    // 4. Viscous fluid drag, rotational drag, gravity, base fluid density & density gradient
    //    (1:1 vanilla when zone_physics is None; smooth air/water meniscus when Some)
    let m_body = cell.body_mass();
    if let Some(zone) = zone_physics {
        // Active screen camera maps -cy to top (air) and +cy to bottom (water)
        let y_up = -cy;
        let sub = ((zone.surface_y - (y_up - r1)) / (2.0 * r1).max(1e-9)).clamp(0.0, 1.0);
        // Taper Flagellocyte thrust as it approaches the water-air meniscus so 2-cell swimmers don't rocket out
        let thrust_sub = ((zone.surface_y - y_up) / (3.0 * r1).max(1e-9)).clamp(0.0, 1.0);
        if ctype == CellType::Flagellocyte && thrust_sub < 1.0 {
            let (sa, ca) = cell.angle.sin_cos();
            let air_frac = 1.0 - thrust_sub;
            fx -= ca * cell.swim_force_cache * air_frac;
            fy -= sa * cell.swim_force_cache * air_frac;
        }
        // Micro-scale water surface tension + smooth meniscus deflection so swimmers dive back instead of jamming
        let breach = y_up - (zone.surface_y - r1 * 0.5);
        if breach > 0.0 && zone.air_gravity_mult > 0.0 {
            let tension_scale = zone.air_gravity_mult.min(10.0) * 0.25;
            fy += breach * 18.0 * tension_scale * m_body;
            if cell.vy < 0.0 {
                fy -= cell.vy * 4.5 * tension_scale * m_body;
            }
            if ctype == CellType::Flagellocyte {
                let (sa, ca) = cell.angle.sin_cos();
                // sa < 0 means swimming upward toward air (-y); apply gentle turning torque to arc back into water
                if sa < 0.0 {
                    let turn_dir = if ca >= 0.0 { 1.0 } else { -1.0 };
                    torque += turn_dir * (-sa) * 0.0025 * tension_scale;
                }
            }
        }
        let eff_visc = zone.air_viscosity + (viscosity - zone.air_viscosity) * sub;
        let drag = r1 * eff_visc;
        let drag_factor = drag * (1.0 - (dt * drag * 0.5) / m_body.max(1e-9)).max(0.0);
        fx -= cell.vx * drag_factor;
        fy -= cell.vy * drag_factor;

        if gravity.abs() > 1e-6 {
            let cell_density = if ctype == CellType::Buoyocyte {
                mode_i.eval_density(&inputs_i)
            } else {
                0.0
            };
            let eff_water_base = zone.water_density.unwrap_or(base_density);
            let water_density = eff_water_base + density_gradient * (cy * inv_dish_radius);
            // Active screen camera maps -cy to top (air) and +cy to bottom (water): +fy moves down into water
            let water_fy = (cell_density - water_density) * gravity * m_body;
            let air_fy = (1.0 - zone.air_density) * gravity * zone.air_gravity_mult * m_body;
            fy += water_fy * sub + air_fy * (1.0 - sub);
        }

        torque -= cell.ang_vel * r1_sq * r1 * eff_visc * 0.5;
    } else {
        let drag = r1 * viscosity;
        let drag_factor = drag * (1.0 - (dt * drag * 0.5) / m_body.max(1e-9)).max(0.0);
        fx -= cell.vx * drag_factor;
        fy -= cell.vy * drag_factor;

        if gravity.abs() > 1e-6 {
            let cell_density = if ctype == CellType::Buoyocyte {
                mode_i.eval_density(&inputs_i)
            } else {
                0.0
            };
            // Exact CellWorld.d(i) buoyancy (sign inverted for Rust +y = UP)
            let fluid_density = base_density - density_gradient * (cy * inv_dish_radius);
            fy -= (cell_density - fluid_density) * gravity * m_body;
        }

        torque -= cell.ang_vel * r1_sq * r1 * viscosity * 0.5;
    }

    ForceDelta {
        fx,
        fy,
        torque,
        d_lift,
        shade_depth,
        signal_targets,
        write_signals,
        broken_mask,
    }
}

#[inline]
fn integrate_cell_velocity(
    cell: &mut Cell,
    d: &ForceDelta,
    dt: f64,
    static_fric: f64,
    dynamic_fric: f64,
    use_friction: bool,
) {
    let m = cell.body_mass().max(1e-9);
    let r = cell.radius.max(1e-6);
    let inertia = (0.7 * m * r * r).max(1e-12);

    if d.write_signals {
        cell.signal_targets = [
            d.signal_targets[0] as f64,
            d.signal_targets[1] as f64,
            d.signal_targets[2] as f64,
            d.signal_targets[3] as f64,
        ];
    }
    cell.d_lift = d.d_lift;
    cell.lift = (cell.lift + d.d_lift * dt * 10.0).clamp(-1.0, 1.0);
    let normal_scale = (1.0 - cell.lift * 3.0).clamp(0.0, 4.0);

    let dvx = (d.fx / m) * dt;
    let dvy = (d.fy / m) * dt;
    let dw = (d.torque * dt) / inertia;
    if !dvx.is_finite() || !dvy.is_finite() || !dw.is_finite() {
        cell.vx = 0.0;
        cell.vy = 0.0;
        cell.ang_vel = 0.0;
        cell.fx = 0.0;
        cell.fy = 0.0;
        cell.torque = 0.0;
        return;
    }

    if !use_friction {
        cell.sleeping = false;
        cell.vx += dvx;
        cell.vy += dvy;
        cell.ang_vel += dw;
    } else {
        if cell.sleeping {
            let lin_thresh = static_fric * normal_scale * dt;
            let rot_thresh = lin_thresh / r;
            if (cell.vx * cell.vx + cell.vy * cell.vy) > 1e-8
                || (dvx * dvx + dvy * dvy) > lin_thresh * lin_thresh
                || dw.abs() > rot_thresh * 0.666_666_666_666_666_6
            {
                cell.sleeping = false;
            }
        }
        if !cell.sleeping {
            let vx1 = cell.vx + dvx;
            let vy1 = cell.vy + dvy;
            let w1 = cell.ang_vel + dw;
            let speed = (vx1 * vx1 + vy1 * vy1).sqrt();

            let (c_lin, c_rot) = if w1.abs() > 1e-12 {
                let ratio = speed / (r * w1.abs());
                let r2 = ratio * ratio;
                let tr = ((0.1 * ratio) + r2) / (((0.1 * ratio) + r2) + 0.15);
                let rot = (1.0 - ((r2 + ratio) / ((ratio + r2) + 5.0))) * 0.65;
                if tr.is_finite() && rot.is_finite() {
                    (tr, rot)
                } else {
                    (1.0, 0.0)
                }
            } else {
                (1.0, 0.0)
            };

            let dv_fric = c_lin * dynamic_fric * normal_scale * dt;
            let dw_fric = (c_rot * dynamic_fric * m * dt) / inertia;

            let mut stopped_lin = false;
            if speed <= dv_fric || speed <= 1e-12 {
                cell.vx = 0.0;
                cell.vy = 0.0;
                stopped_lin = true;
            } else {
                let scale = (speed - dv_fric) / speed;
                cell.vx = vx1 * scale;
                cell.vy = vy1 * scale;
            }

            if w1.abs() <= dw_fric {
                cell.ang_vel = 0.0;
                if stopped_lin {
                    cell.sleeping = true;
                }
            } else {
                cell.ang_vel = w1 - w1.signum() * dw_fric;
            }
        }
    }

    cell.vx = if cell.vx.is_finite() { cell.vx.clamp(-50.0, 50.0) } else { 0.0 };
    cell.vy = if cell.vy.is_finite() { cell.vy.clamp(-50.0, 50.0) } else { 0.0 };
    cell.ang_vel = if cell.ang_vel.is_finite() { cell.ang_vel.clamp(-50.0, 50.0) } else { 0.0 };

    // Clear accumulators for next step
    cell.fx = 0.0;
    cell.fy = 0.0;
    cell.torque = 0.0;
}
