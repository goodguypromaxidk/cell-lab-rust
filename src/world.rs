use std::collections::VecDeque;
use std::f64::consts::PI;
use std::sync::Arc;

use rayon::prelude::*;

use crate::cell::{AdhesinBond, Cell, Food};
use crate::constants::*;
use crate::genome::{
    builtin_presets, CellType, Genome, Mode, SignalOutput, SignalParam, NUM_CELL_TYPES,
};
use crate::mods::{CellZonePhysics, LuaCellSnapshot, LuaConfigSnapshot, ModStepEffects, ModWorldContext};
use crate::gpu_compute::{ComputeMode, GpuComputeEngine, GpuFoodOut, GpuForceOut};
use crate::physics::{eval_adhesin_only, step_physics_hybrid_nobonds, step_physics_with_zone, HotCellCache, PhysicsScratch, HOT_FLAG_DEAD, HOT_FLAG_LIPASE_SEC, HOT_FLAG_PHAGO_HUNGRY, ZONE_SHADE_K};

#[derive(Clone, Copy, Default)]
struct StepCellFlags { has_food_sensors: bool, has_photocyte: bool, has_contact_or_sensor: bool }

#[derive(Clone, Copy, Debug)]
struct HybridPending { dt: f64, static_food_gpu: bool, has_food_sensors: bool, built_grid: bool, zone_physics: Option<CellZonePhysics> }
use crate::spatial_grid::SpatialHashGrid;

pub const MAX_MUTATION_EVENTS: usize = 120;
pub const MUTATION_VISUAL_SECS: f32 = 3.5;

/// Visual and log record for a daughter genome mutation occurring during division.
#[derive(Clone, Debug)]
pub struct MutationEvent {
    pub cell_id: u64,
    pub x: f64,
    pub y: f64,
    pub sim_time: f64,
    pub real_age_sec: f32,
    pub summary: String,
}

/// Configurable substrate and plate parameters exposed to the Substrate and New Plate UI.
#[derive(Clone, Copy, Debug)]
pub struct SubstrateConfig {
    pub max_cells: usize,
    pub max_foods: usize,
    pub dish_radius: f64,
    pub viscosity: f64,
    pub gravity: f64,
    pub density: f64,
    pub density_gradient: f64,
    pub nutrient_rate: f64,
    pub nutrient_size: f64,
    pub nutrient_lumpiness: f64,
    pub nutrient_lump_size: f64,
    pub nutrient_coating: f64,
    pub light_amount: f64,
    pub light_range: f64,
    pub light_dir_change: f64,
    pub sun_angle: f64,
    pub salinity: f64,
    pub nitrates: f64,
    pub radiation: f64,
    pub static_friction: f64,
    pub dynamic_friction: f64,
    pub kill_at_edge: bool,
    pub cell_aging: bool,
    pub mobile_food: bool,
    pub contaminate: bool,
    /// Climate drift era duration in simulated hours (0 = Off, 1000 = 1,000 h, 200 = 200 h).
    pub climate_era_hours: u32,
    /// When true, environment drift uses gentle mean-reverting OU micro-drift around drift_anchor.
    pub safe_env_drift: bool,
    pub allowed_cell_types: [bool; NUM_CELL_TYPES],
}

impl Default for SubstrateConfig {
    fn default() -> Self {
        Self {
            max_cells: MAX_CELLS,
            max_foods: MAX_FOODS,
            dish_radius: DISH_RADIUS,
            viscosity: VISCOSITY,
            gravity: GRAVITY,
            density: 0.0,
            density_gradient: 0.0,
            nutrient_rate: FOOD_SPAWN_RATE,
            nutrient_size: FOOD_MASS,
            nutrient_lumpiness: 0.0,
            nutrient_lump_size: 0.03,
            nutrient_coating: 0.0,
            light_amount: 0.0,
            light_range: 0.72,
            light_dir_change: 0.0,
            sun_angle: std::f64::consts::FRAC_PI_2,
            salinity: SALINITY,
            nitrates: NITRATE_ENV,
            radiation: 0.0,
            static_friction: 0.0,
            dynamic_friction: 0.0,
            kill_at_edge: true,
            cell_aging: true,
            mobile_food: false,
            contaminate: false,
            climate_era_hours: 0,
            safe_env_drift: true,
            allowed_cell_types: [true; NUM_CELL_TYPES],
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ClimateTrack {
    param_idx: u8,
    start_val: f64,
    target_val: f64,
}

/// Smooth environmental drift state (1,000 h or 200 h eras; never touches
/// nutrient_coating, radiation, allowed_cell_types, dish_radius, or max_cells in full-range mode).
#[derive(Clone, Debug)]
pub struct ClimateDriftState {
    active: bool,
    elapsed_h: f64,
    duration_h: f64,
    track_count: usize,
    tracks: [ClimateTrack; 2],
}

impl Default for ClimateDriftState {
    fn default() -> Self {
        Self {
            active: false,
            elapsed_h: 0.0,
            duration_h: 1000.0,
            track_count: 0,
            tracks: [
                ClimateTrack { param_idx: 0, start_val: 0.0, target_val: 0.0 },
                ClimateTrack { param_idx: 1, start_val: 0.0, target_val: 0.0 },
            ],
        }
    }
}

const CLIMATE_PARAM_COUNT: usize = 13;

fn climate_param_label(idx: u8) -> &'static str {
    match idx {
        0 => "Light",
        1 => "Light range",
        2 => "Light drift",
        3 => "Nutrients",
        4 => "Lumpiness",
        5 => "Gravity",
        6 => "Density",
        7 => "Dens. grad",
        8 => "Viscosity",
        9 => "Salinity",
        10 => "Nitrates",
        11 => "Static fric",
        _ => "Dyn. fric",
    }
}

fn read_climate_param(cfg: &SubstrateConfig, idx: u8) -> f64 {
    match idx {
        0 => cfg.light_amount,
        1 => cfg.light_range,
        2 => cfg.light_dir_change,
        3 => cfg.nutrient_rate,
        4 => cfg.nutrient_lumpiness,
        5 => cfg.gravity,
        6 => cfg.density,
        7 => cfg.density_gradient,
        8 => cfg.viscosity,
        9 => cfg.salinity,
        10 => cfg.nitrates,
        11 => cfg.static_friction,
        _ => cfg.dynamic_friction,
    }
}

fn write_climate_param(cfg: &mut SubstrateConfig, idx: u8, val: f64) {
    match idx {
        0 => cfg.light_amount = val.clamp(0.0, 2.0),
        1 => cfg.light_range = val.clamp(0.1, 2.0),
        2 => cfg.light_dir_change = val.clamp(0.0, 1.0),
        3 => cfg.nutrient_rate = val.clamp(0.0, 15.0),
        4 => cfg.nutrient_lumpiness = val.clamp(0.0, 100.0),
        5 => cfg.gravity = val.clamp(-1.0, 1.0),
        6 => cfg.density = val.clamp(-3.3, 3.3),
        7 => cfg.density_gradient = val.clamp(0.0, 1.0),
        8 => cfg.viscosity = val.clamp(0.0, 150.0),
        9 => cfg.salinity = val.clamp(0.0, 1.0),
        10 => cfg.nitrates = val.clamp(0.0, 1.0),
        11 => cfg.static_friction = val.clamp(0.0, 8.0),
        _ => cfg.dynamic_friction = val.clamp(0.0, 8.0),
    }
}

fn sample_climate_target(rng: &mut FastRng, idx: u8) -> f64 {
    match idx {
        0 => rng.next_f64() * 2.0,
        1 => 0.1 + rng.next_f64() * 1.9,
        2 => rng.next_f64().powi(2) * 1.0,
        3 => 1.5 + rng.next_f64() * 13.5,
        4 => rng.next_f64().powi(2) * 60.0,
        5 => rng.next_signed() * 1.0,
        6 => rng.next_signed() * 3.0,
        7 => rng.next_f64() * 1.0,
        8 => 10.0 + rng.next_f64() * 140.0,
        9 => rng.next_f64() * 0.95,
        10 => 0.15 + rng.next_f64() * 0.85,
        11 => rng.next_f64().powi(2) * 4.0,
        _ => rng.next_f64().powi(2) * 4.0,
    }
}

#[inline]
fn pct12_or(anchor: f64, near_zero_delta: f64) -> f64 {
    if anchor.abs() < 1e-4 { near_zero_delta } else { anchor.abs() * 0.12 }
}

#[inline]
fn safe_band(anchor: f64, delta: f64, abs_min: f64, abs_max: f64) -> (f64, f64) {
    let lo = (anchor - delta).max(abs_min);
    let hi = (anchor + delta).min(abs_max);
    if lo <= hi {
        (lo, hi)
    } else if anchor < abs_min {
        (abs_min, abs_min)
    } else {
        (abs_max, abs_max)
    }
}

#[inline]
fn ou_micro_step(
    cur: f64,
    anchor: f64,
    delta: f64,
    abs_min: f64,
    abs_max: f64,
    theta_dt: f64,
    noise_scale: f64,
    rng: &mut FastRng,
) -> f64 {
    let (lo, hi) = safe_band(anchor, delta.max(0.0), abs_min, abs_max);
    if hi <= lo || delta <= 0.0 {
        return anchor.clamp(lo, hi);
    }
    let target = anchor.clamp(lo, hi);
    let reversion = theta_dt * (target - cur);
    let diffusion = noise_scale * delta * rng.next_gaussian();
    (cur + reversion + diffusion).clamp(lo, hi)
}

const PAR_THRESHOLD: usize = 800;

#[inline]
fn cell_has_active_signals(c: &Cell) -> bool {
    c.cell_type == CellType::Neurocyte
        || c.signal_targets.iter().any(|&v| v.abs() >= 1e-5)
        || c.signals.iter().any(|&v| v.abs() >= 1e-5)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_single_food(
    f: &mut Food,
    cells_ref: &[Cell],
    hot: &HotCellCache,
    n_cells: usize,
    grid: &SpatialHashGrid,
    decay: f32,
    mobile: bool,
    has_food_grav: bool,
    viscosity: f64,
    gravity: f64,
    zone_phys: Option<CellZonePhysics>,
    kill_at_edge: bool,
    max_food_r: f32,
    max_food_r2: f32,
    dt: f64,
    dt_f32: f32,
) -> i32 {
    if decay > 0.0 {
        f.mass -= decay;
    }
    if f.mass <= 0.0 || !f.x.is_finite() || !f.y.is_finite() || !f.mass.is_finite() {
        f.mass = 0.0;
        return -1;
    }

    let mut vx = if f.vx.is_finite() { f.vx } else { 0.0 };
    let mut vy = if f.vy.is_finite() { f.vy } else { 0.0 };
    let fx = f.x as f64;
    let fy = f.y as f64;
    let mut found = -1i32;

    grid.query_3x3(fx, fy, MAX_NEIGHBOR_CHECKS, |ci| {
        if ci >= n_cells {
            return false;
        }
        let fl = hot.flags[ci];
        if (fl & HOT_FLAG_DEAD) != 0 {
            return false;
        }
        if !mobile && (fl & (HOT_FLAG_PHAGO_HUNGRY | HOT_FLAG_LIPASE_SEC)) == 0 {
            return false;
        }
        let reach_est = (hot.radius[ci] as f64) + 0.007 + 1e-5;
        let dx_est = hot.x[ci] - fx;
        let dy_est = hot.y[ci] - fy;
        if dx_est * dx_est + dy_est * dy_est >= reach_est * reach_est {
            return false;
        }
        let cell = &cells_ref[ci];
        let is_lipase_sec = (fl & HOT_FLAG_LIPASE_SEC) != 0;
        let reach = cell.radius + 0.007;
        let dx = cell.x - fx;
        let dy = cell.y - fy;
        let d2 = dx * dx + dy * dy;
        if d2 >= reach * reach {
            return false;
        }

        if is_lipase_sec {
            f.coating = (f.coating - dt_f32).max(0.0);
            f.toxicity = (f.toxicity - dt_f32).max(0.0);
        }

        if mobile {
            if cell.cell_type == CellType::Ciliocyte && d2 > 1e-12 {
                let d = d2.sqrt();
                let nx = -dx / d;
                let ny = -dy / d;
                let (sa, ca) = cell.angle.sin_cos();
                let cos_proj = ca * ny - sa * nx;
                let mode_c = &cell.genome.modes[cell.mode_idx.min(MAX_MODES - 1)];
                let inputs_c = cell.signal_inputs();
                let speed_cmd = if (0.0 < cos_proj) != cell.mirror {
                    mode_c.eval_cilia_left(&inputs_c)
                } else {
                    mode_c.eval_cilia_right(&inputs_c)
                };
                let d_a = 0.075 * cos_proj * speed_cmd;
                let v_rel = d_a - (vx as f64 - cell.vx) * ny + (vy as f64 - cell.vy) * nx
                    - cell.ang_vel * cell.radius;
                let f_tan = v_rel * 40.0;
                vx += ((-0.12 * nx + ny * f_tan) * dt) as f32;
                vy += ((-0.12 * ny - nx * f_tan) * dt) as f32;
            }
            if d2 < cell.radius * cell.radius && d2 > 1e-12 {
                let d = d2.sqrt();
                let push = ((500.0 * (cell.radius - d)) * 3.0) / d;
                vx += ((-dx * push) * dt) as f32;
                vy += ((-dy * push) * dt) as f32;
            }
        }

        if found < 0
            && f.coating <= 0.0
            && f.toxicity <= 0.0
            && cell.cell_type == CellType::Phagocyte
            && cell.mass < MAX_MASS
        {
            found = ci as i32;
            if !mobile {
                return true;
            }
        }
        false
    });

    if mobile || has_food_grav {
        let y_up = -fy;
        let eff_visc = if let Some(zp) = zone_phys {
            if y_up > zp.surface_y { zp.air_viscosity } else { viscosity }
        } else {
            viscosity
        };
        if let Some(zp) = zone_phys {
            if has_food_grav {
                // Screen camera maps y_up = -fy (top = air, bottom = water; +vy moves downward).
                // Negative food_gravity_mult sinks; positive floats underwater up to surface_y.
                if zp.food_gravity_mult < 0.0 || y_up <= zp.surface_y {
                    vy -= (gravity * zp.food_gravity_mult * 3.2 * dt) as f32;
                } else {
                    vy += (gravity * zp.food_gravity_mult * 2.4 * dt) as f32;
                }
                if zp.food_gravity_mult > 0.0 && (y_up - zp.surface_y).abs() < 0.015 {
                    vy *= 0.88;
                }
            }
        }
        let drag = (0.2 * eff_visc * dt).clamp(0.0, 0.95) as f32;
        vx *= 1.0 - drag;
        vy *= 1.0 - drag;
        f.x += vx * dt_f32;
        f.y += vy * dt_f32;
        let d2 = f.x * f.x + f.y * f.y;
        if d2 > max_food_r2 && max_food_r > 0.0 {
            if kill_at_edge && !has_food_grav {
                f.mass = 0.0;
            } else {
                let d = d2.sqrt().max(1e-5);
                let nx = f.x / d;
                let ny = f.y / d;
                f.x = nx * max_food_r;
                f.y = ny * max_food_r;
                let vn = vx * nx + vy * ny;
                if vn > 0.0 {
                    let bounce = if !mobile && has_food_grav { 1.1 } else { 2.0 };
                    vx -= bounce * vn * nx;
                    vy -= bounce * vn * ny;
                }
            }
        }
        f.vx = vx;
        f.vy = vy;
    }

    found
}

#[inline]
fn eval_cell_nutrient_delta(cells_ref: &[Cell], i: usize, n: usize, dt: f64) -> (f64, f64, f32) {
    let ci = &cells_ref[i];
    let bcount = ci.bond_count.min(MAX_BONDS);
    if bcount == 0 {
        return (0.0, 0.0, 0.0);
    }
    let prio_i = ci.effective_priority();
    let share_i = ci.sharing_mass();
    let nit_i = ci.nitrate;
    let dmg_i = ci.d_dna_damage;
    let dt_f32 = dt as f32;
    let mut dm = 0.0;
    let mut dn = 0.0;
    let mut dd = 0.0_f32;
    for b in 0..bcount {
        let j = ci.bonds[b].partner;
        if j >= n || j == i {
            continue;
        }
        let cj = &cells_ref[j];
        let flow_m =
            ((cj.effective_priority() * share_i) - (cj.sharing_mass() * prio_i)).clamp(-0.1, 0.1);
        let flow_n = (nit_i - cj.nitrate).clamp(-0.6, 0.6);
        dm -= flow_m * dt;
        dn -= flow_n * dt;
        dd += (cj.d_dna_damage - dmg_i) * 3.0 * dt_f32;
    }
    (dm, dn, dd)
}

#[inline]
fn eval_cell_signal_substep(cells_ref: &[Cell], i: usize, n: usize, h: f64) -> [f64; 4] {
    let ci = &cells_ref[i];
    if ci.dead {
        return ci.signals;
    }
    let can_diffuse_i = ci.cell_type != CellType::Lipocyte;
    let bcount = ci.bond_count.min(MAX_BONDS);
    let mut rate = if ci.cell_type == CellType::Neurocyte {
        [0.0; 4]
    } else {
        ci.signal_targets
    };

    if can_diffuse_i {
        for b in 0..bcount {
            let j = ci.bonds[b].partner;
            if j >= n || j == i {
                continue;
            }
            let cj = &cells_ref[j];
            if cj.cell_type != CellType::Lipocyte {
                for k in 0..4 {
                    rate[k] += (cj.signals[k] - ci.signals[k]) * 5.0;
                }
            }
        }
    }

    if ci.cell_type == CellType::Neurocyte {
        let mode = &ci.genome.modes[ci.mode_idx.min(MAX_MODES - 1)];
        let inputs = ci.signal_inputs();
        for o in &mode.neuro_outputs {
            rate[o.channel.min(3)] += o.eval(&inputs);
        }
    }

    let mut out_s = [0.0; 4];
    for k in 0..4 {
        let d6 = (rate[k] - (ci.signals[k] * 5.0)).clamp(-20.0, 20.0);
        out_s[k] = (ci.signals[k] + d6 * h).clamp(-1.0, 1.0);
    }
    out_s
}

// Smart Evolution (viability-guided sandbox mutation) and Mutation Diffing helpers

#[inline]
fn on_off(v: bool) -> &'static str {
    if v { "On" } else { "Off" }
}

#[inline]
fn clamp_step(parent: f64, cand: &mut f64, max_step: f64, lo: f64, hi: f64) {
    if !cand.is_finite() {
        *cand = parent;
        return;
    }
    let d = (*cand - parent).clamp(-max_step, max_step);
    *cand = (parent + d).clamp(lo, hi);
}

#[inline]
fn clamp_step_f32(parent: f32, cand: &mut f32, max_step: f32, lo: f32, hi: f32) {
    if !cand.is_finite() {
        *cand = parent;
        return;
    }
    let d = (*cand - parent).clamp(-max_step, max_step);
    *cand = (parent + d).clamp(lo, hi);
}

#[inline]
fn clamp_angle_step(parent: f64, cand: &mut f64, max_step: f64) {
    if !cand.is_finite() {
        *cand = parent;
        return;
    }
    let d = Cell::wrap_angle(*cand - parent).clamp(-max_step, max_step);
    *cand = Cell::wrap_angle(parent + d);
}

#[inline]
fn clamp_signal_param_step(p: &SignalParam, c: &mut SignalParam) {
    if p.eq_type != c.eq_type {
        return;
    }
    if (c.a - p.a).abs() > 1e-9 { clamp_step(p.a, &mut c.a, 0.6, -8.0, 8.0); }
    if (c.b - p.b).abs() > 1e-9 { clamp_step(p.b, &mut c.b, 0.6, -8.0, 8.0); }
    if (c.c - p.c).abs() > 1e-9 { clamp_step(p.c, &mut c.c, 0.6, -8.0, 8.0); }
}

#[inline]
fn clamp_signal_output_step(p: &SignalOutput, c: &mut SignalOutput) {
    if p.eq_type != c.eq_type {
        return;
    }
    let (lo, hi, step) = if c.eq_type == 0 { (-1.0, 1.0, 0.12) } else { (-8.0, 8.0, 0.6) };
    if (c.a - p.a).abs() > 1e-9 { clamp_step(p.a, &mut c.a, 0.6, -8.0, 8.0); }
    if (c.b - p.b).abs() > 1e-9 { clamp_step(p.b, &mut c.b, step, lo, hi); }
    if (c.c - p.c).abs() > 1e-9 { clamp_step(p.c, &mut c.c, 0.6, -8.0, 8.0); }
}

#[inline]
fn signal_param_changed(p: &SignalParam, c: &SignalParam) -> bool {
    p.eq_type != c.eq_type
        || p.source != c.source
        || (p.a - c.a).abs() > 1e-3
        || (p.b - c.b).abs() > 1e-3
        || (p.c - c.c).abs() > 1e-3
}

#[inline]
fn signal_output_changed(p: &SignalOutput, c: &SignalOutput) -> bool {
    p.channel != c.channel
        || p.eq_type != c.eq_type
        || p.source != c.source
        || (p.a - c.a).abs() > 1e-3
        || (p.b - c.b).abs() > 1e-3
        || (p.c - c.c).abs() > 1e-3
}

fn clamp_fine_grained_mutation(parent: &Genome, cand: &mut Genome) {
    for m in 0..MAX_MODES {
        let pm = &parent.modes[m];
        let cm = &mut cand.modes[m];
        if (cm.split_mass - pm.split_mass).abs() > 1e-9 {
            let hi = if pm.split_mass <= MAX_MASS { MAX_MASS } else { pm.split_mass.max(MAX_MASS + 0.12) };
            clamp_step(pm.split_mass, &mut cm.split_mass, 0.025, MIN_MASS * 1.1, hi);
        }
        if (cm.split_ratio - pm.split_ratio).abs() > 1e-9 {
            clamp_step(pm.split_ratio, &mut cm.split_ratio, 0.08, 0.10, 0.90);
        }
        if Cell::wrap_angle(cm.split_angle - pm.split_angle).abs() > 1e-9 {
            clamp_angle_step(pm.split_angle, &mut cm.split_angle, 0.35);
        }
        if Cell::wrap_angle(cm.child1_angle - pm.child1_angle).abs() > 1e-9 {
            clamp_angle_step(pm.child1_angle, &mut cm.child1_angle, 0.35);
        }
        if Cell::wrap_angle(cm.child2_angle - pm.child2_angle).abs() > 1e-9 {
            clamp_angle_step(pm.child2_angle, &mut cm.child2_angle, 0.35);
        }
        if (cm.nutrient_priority - pm.nutrient_priority).abs() > 1e-9 {
            clamp_step(pm.nutrient_priority, &mut cm.nutrient_priority, 0.6, 0.1, 10.0);
        }
        if (cm.stiffness - pm.stiffness).abs() > 1e-9 {
            clamp_step(pm.stiffness, &mut cm.stiffness, 0.15, 0.5, 2.0);
        }
        if (cm.adhesin_stiffness - pm.adhesin_stiffness).abs() > 1e-9 {
            clamp_step(pm.adhesin_stiffness, &mut cm.adhesin_stiffness, 3.0, 0.5, 35.0);
        }
        if (cm.adhesin_length - pm.adhesin_length).abs() > 1e-9 {
            clamp_step(pm.adhesin_length, &mut cm.adhesin_length, 0.001, 0.0, 0.01);
        }
        if cm.max_connections != pm.max_connections {
            let lo = pm.max_connections.saturating_sub(2).max(1);
            let hi = pm.max_connections.saturating_add(2).min(20);
            cm.max_connections = cm.max_connections.clamp(lo, hi);
        }
        for k in 0..3 {
            if (cm.color[k] - pm.color[k]).abs() > 1e-6 {
                clamp_step_f32(pm.color[k], &mut cm.color[k], 0.12, 0.0, 1.0);
            }
            if (cm.sense_color[k] - pm.sense_color[k]).abs() > 1e-6 {
                clamp_step_f32(pm.sense_color[k], &mut cm.sense_color[k], 0.12, 0.0, 1.0);
            }
        }
        if (cm.swim_force - pm.swim_force).abs() > 1e-9 {
            clamp_step(pm.swim_force, &mut cm.swim_force, 0.12, 0.0, 1.0);
        }
        if (cm.density - pm.density).abs() > 1e-9 {
            clamp_step(pm.density, &mut cm.density, 0.35, -3.3, 3.3);
        }
        if (cm.myocyte_contract - pm.myocyte_contract).abs() > 1e-9 {
            clamp_step(pm.myocyte_contract, &mut cm.myocyte_contract, 0.10, -0.5, 0.5);
        }
        if (cm.myocyte_bend - pm.myocyte_bend).abs() > 1e-9 {
            clamp_step(pm.myocyte_bend, &mut cm.myocyte_bend, 0.15, -1.0, 1.0);
        }
        if (cm.myocyte_lift - pm.myocyte_lift).abs() > 1e-9 {
            clamp_step(pm.myocyte_lift, &mut cm.myocyte_lift, 0.15, -1.0, 1.0);
        }
        if (cm.cilia_left - pm.cilia_left).abs() > 1e-9 {
            clamp_step(pm.cilia_left, &mut cm.cilia_left, 0.15, -1.0, 1.0);
        }
        if (cm.cilia_right - pm.cilia_right).abs() > 1e-9 {
            clamp_step(pm.cilia_right, &mut cm.cilia_right, 0.15, -1.0, 1.0);
        }
        if (cm.sense_amount - pm.sense_amount).abs() > 1e-9 {
            clamp_step(pm.sense_amount, &mut cm.sense_amount, 5.0, -60.0, 60.0);
        }
        if (cm.sense_threshold - pm.sense_threshold).abs() > 1e-9 {
            clamp_step(pm.sense_threshold, &mut cm.sense_threshold, 0.18, 0.0, 3.0_f64.sqrt());
        }
        clamp_signal_param_step(&pm.swim_signal, &mut cm.swim_signal);
        clamp_signal_param_step(&pm.density_signal, &mut cm.density_signal);
        clamp_signal_param_step(&pm.contract_signal, &mut cm.contract_signal);
        clamp_signal_param_step(&pm.bend_signal, &mut cm.bend_signal);
        clamp_signal_param_step(&pm.lift_signal, &mut cm.lift_signal);
        clamp_signal_param_step(&pm.stem_signal1, &mut cm.stem_signal1);
        clamp_signal_param_step(&pm.stem_signal2, &mut cm.stem_signal2);
        let n_out = pm.neuro_outputs.len().min(cm.neuro_outputs.len());
        for slot in 0..n_out {
            clamp_signal_output_step(&pm.neuro_outputs[slot], &mut cm.neuro_outputs[slot]);
        }
    }
}

#[inline]
fn mode_params_finite(m: &Mode) -> bool {
    m.split_mass.is_finite()
        && m.split_ratio.is_finite()
        && m.split_angle.is_finite()
        && m.child1_angle.is_finite()
        && m.child2_angle.is_finite()
        && m.nutrient_priority.is_finite()
        && m.stiffness.is_finite()
        && m.adhesin_stiffness.is_finite()
        && m.adhesin_length.is_finite()
        && m.swim_force.is_finite()
        && m.density.is_finite()
}

fn collect_parent_reachable(parent: &Genome) -> [bool; MAX_MODES] {
    let mut visited = [false; MAX_MODES];
    if parent.initial_mode >= MAX_MODES {
        return visited;
    }
    let mut stack = [0usize; MAX_MODES];
    let mut sp = 1usize;
    stack[0] = parent.initial_mode;
    while sp > 0 {
        sp -= 1;
        let mi = stack[sp];
        if mi >= MAX_MODES || visited[mi] {
            continue;
        }
        visited[mi] = true;
        let m = &parent.modes[mi];
        if m.cell_type == CellType::Virocyte && m.copy_from_mode < MAX_MODES && sp < MAX_MODES {
            stack[sp] = m.copy_from_mode;
            sp += 1;
        }
        if m.cell_type == CellType::Stemocyte {
            if m.stem_path1_mode < MAX_MODES && sp < MAX_MODES {
                stack[sp] = m.stem_path1_mode;
                sp += 1;
            }
            if m.stem_path2_mode < MAX_MODES && sp < MAX_MODES {
                stack[sp] = m.stem_path2_mode;
                sp += 1;
            }
        }
        if m.cell_type == CellType::Gamete {
            if m.copy_from_mode < MAX_MODES && sp < MAX_MODES {
                stack[sp] = m.copy_from_mode;
                sp += 1;
            }
        } else if m.split_mass <= MAX_MASS {
            if m.child1_mode < MAX_MODES && sp < MAX_MODES {
                stack[sp] = m.child1_mode;
                sp += 1;
            }
            if m.child2_mode < MAX_MODES && sp < MAX_MODES {
                stack[sp] = m.child2_mode;
                sp += 1;
            }
        }
    }
    visited
}

#[inline]
fn mode_has_valid_split(m: &Mode) -> bool {
    m.cell_type != CellType::Gamete
        && mode_params_finite(m)
        && m.split_mass > MIN_MASS * 0.5
        && m.split_mass <= MAX_MASS
        && m.split_ratio >= 0.05
        && m.split_ratio <= 0.95
        && m.child1_mode < MAX_MODES
        && m.child2_mode < MAX_MODES
        && m.max_connections >= 1
}

fn reaches_any_productive(cand: &Genome, start: usize, productive: &[bool; MAX_MODES]) -> bool {
    if start >= MAX_MODES {
        return false;
    }
    let mut visited = [false; MAX_MODES];
    let mut stack = [0usize; MAX_MODES];
    let mut sp = 1usize;
    stack[0] = start;
    while sp > 0 {
        sp -= 1;
        let mi = stack[sp];
        if mi >= MAX_MODES || visited[mi] {
            continue;
        }
        if productive[mi] {
            return true;
        }
        visited[mi] = true;
        let m = &cand.modes[mi];
        if m.cell_type == CellType::Stemocyte {
            if m.stem_path1_mode < MAX_MODES && sp < MAX_MODES { stack[sp] = m.stem_path1_mode; sp += 1; }
            if m.stem_path2_mode < MAX_MODES && sp < MAX_MODES { stack[sp] = m.stem_path2_mode; sp += 1; }
            if m.split_mass <= MAX_MASS {
                if m.child1_mode < MAX_MODES && sp < MAX_MODES { stack[sp] = m.child1_mode; sp += 1; }
                if m.child2_mode < MAX_MODES && sp < MAX_MODES { stack[sp] = m.child2_mode; sp += 1; }
            }
        } else if (m.cell_type == CellType::Gamete || m.cell_type == CellType::Virocyte)
            && m.copy_from_mode < MAX_MODES
            && sp < MAX_MODES
        {
            stack[sp] = m.copy_from_mode;
            sp += 1;
        }
    }
    false
}

fn is_genome_viable(cand: &Genome, _parent: &Genome, allowed_types: &[bool; NUM_CELL_TYPES]) -> bool {
    let init_idx = cand.initial_mode;
    if init_idx >= MAX_MODES {
        return false;
    }
    let mut visited = [false; MAX_MODES];
    let mut dividing = [false; MAX_MODES];
    let mut stack = [0usize; MAX_MODES];
    let mut sp = 1usize;
    stack[0] = init_idx;
    while sp > 0 {
        sp -= 1;
        let mi = stack[sp];
        if mi >= MAX_MODES || visited[mi] {
            continue;
        }
        let m = &cand.modes[mi];
        let ct_idx = m.cell_type.idx();
        if ct_idx >= NUM_CELL_TYPES || !allowed_types[ct_idx] || !mode_params_finite(m) {
            return false;
        }
        if m.split_mass <= 0.0 || m.max_connections < 1 {
            return false;
        }
        visited[mi] = true;
        if m.cell_type == CellType::Virocyte {
            if m.copy_from_mode >= MAX_MODES { return false; }
            if sp < MAX_MODES { stack[sp] = m.copy_from_mode; sp += 1; }
        } else if m.cell_type == CellType::Gamete {
            if m.copy_from_mode >= MAX_MODES || m.gamete_comp_mode >= MAX_MODES {
                return false;
            }
            if sp < MAX_MODES { stack[sp] = m.copy_from_mode; sp += 1; }
        } else if m.cell_type == CellType::Stemocyte {
            for next in [m.stem_path1_mode, m.stem_path2_mode] {
                if next >= MAX_MODES { return false; }
                if sp < MAX_MODES { stack[sp] = next; sp += 1; }
            }
        }
        if m.cell_type != CellType::Gamete && m.split_mass <= MAX_MASS {
            if m.child1_mode >= MAX_MODES || m.child2_mode >= MAX_MODES {
                return false;
            }
            dividing[mi] = mode_has_valid_split(m);
            if sp + 2 <= MAX_MODES {
                stack[sp] = m.child1_mode;
                sp += 1;
                stack[sp] = m.child2_mode;
                sp += 1;
            }
        }
    }
    let mut productive = dividing;
    loop {
        let mut changed = false;
        for m in 0..MAX_MODES {
            if !productive[m] { continue; }
            let mode = &cand.modes[m];
            if !reaches_any_productive(cand, mode.child1_mode, &productive)
                && !reaches_any_productive(cand, mode.child2_mode, &productive)
            {
                productive[m] = false;
                changed = true;
            }
        }
        if !changed { break; }
    }
    reaches_any_productive(cand, init_idx, &productive)
}

fn fmt_f64_diff(tag: &str, label: &str, p: f64, c: f64, dec: usize) -> String {
    let s1 = format!("{:.*}", dec, p);
    let s2 = format!("{:.*}", dec, c);
    if s1 != s2 {
        format!("{}: {} {} -> {}", tag, label, s1, s2)
    } else {
        let d = dec + 1;
        format!("{}: {} {:.*} -> {:.*}", tag, label, d, p, d, c)
    }
}

fn fmt_angle_diff(tag: &str, label: &str, p_rad: f64, c_rad: f64) -> String {
    let pd = p_rad.to_degrees();
    let cd = c_rad.to_degrees();
    let s1 = format!("{:.0}", pd);
    let s2 = format!("{:.0}", cd);
    if s1 != s2 {
        format!("{}: {} {} deg -> {} deg", tag, label, s1, s2)
    } else {
        format!("{}: {} {:.1} deg -> {:.1} deg", tag, label, pd, cd)
    }
}

fn diff_genomes(parent: &Genome, child: &Genome) -> Option<String> {
    let mut first: Option<String> = None;
    let mut count = 0usize;
    macro_rules! rec_diff {
        ($mk:expr) => {{
            if first.is_none() {
                first = Some($mk);
            }
            count += 1;
        }};
    }

    if parent.initial_mode != child.initial_mode {
        rec_diff!(format!("Init M{} -> M{}", parent.initial_mode + 1, child.initial_mode + 1));
    }

    for m in 0..MAX_MODES {
        let p = &parent.modes[m];
        let c = &child.modes[m];
        if !p.active && !c.active {
            continue;
        }
        let m_num = m + 1;

        if p.cell_type != c.cell_type {
            rec_diff!(format!("M{}: CellType {} -> {}", m_num, p.cell_type.abbr(), c.cell_type.abbr()));
        }
        if p.active != c.active {
            rec_diff!(format!("M{}: Active {} -> {}", m_num, on_off(p.active), on_off(c.active)));
        }
        if p.child1_mode != c.child1_mode {
            rec_diff!(format!("M{}: Child1 M{} -> M{}", m_num, p.child1_mode + 1, c.child1_mode + 1));
        }
        if p.child2_mode != c.child2_mode {
            rec_diff!(format!("M{}: Child2 M{} -> M{}", m_num, p.child2_mode + 1, c.child2_mode + 1));
        }
        if (p.split_mass - c.split_mass).abs() > 1e-4 {
            rec_diff!(fmt_f64_diff(&format!("M{}", m_num), "Split mass", p.split_mass, c.split_mass, 2));
        }
        if (p.split_ratio - c.split_ratio).abs() > 1e-3 {
            rec_diff!(fmt_f64_diff(&format!("M{}", m_num), "Split ratio", p.split_ratio, c.split_ratio, 2));
        }
        if Cell::wrap_angle(c.split_angle - p.split_angle).abs() > 0.012 {
            rec_diff!(fmt_angle_diff(&format!("M{}", m_num), "Split angle", p.split_angle, c.split_angle));
        }
        if Cell::wrap_angle(c.child1_angle - p.child1_angle).abs() > 0.012 {
            rec_diff!(fmt_angle_diff(&format!("M{}", m_num), "Child1 ang", p.child1_angle, c.child1_angle));
        }
        if Cell::wrap_angle(c.child2_angle - p.child2_angle).abs() > 0.012 {
            rec_diff!(fmt_angle_diff(&format!("M{}", m_num), "Child2 ang", p.child2_angle, c.child2_angle));
        }
        if p.make_adhesin != c.make_adhesin {
            rec_diff!(format!("M{}: Adhesin {} -> {}", m_num, on_off(p.make_adhesin), on_off(c.make_adhesin)));
        }
        if p.keep_adhesin1 != c.keep_adhesin1 {
            rec_diff!(format!("M{}: KeepAdh1 {} -> {}", m_num, on_off(p.keep_adhesin1), on_off(c.keep_adhesin1)));
        }
        if p.keep_adhesin2 != c.keep_adhesin2 {
            rec_diff!(format!("M{}: KeepAdh2 {} -> {}", m_num, on_off(p.keep_adhesin2), on_off(c.keep_adhesin2)));
        }
        if p.child1_mirror != c.child1_mirror {
            rec_diff!(format!("M{}: Mirror1 {} -> {}", m_num, on_off(p.child1_mirror), on_off(c.child1_mirror)));
        }
        if p.child2_mirror != c.child2_mirror {
            rec_diff!(format!("M{}: Mirror2 {} -> {}", m_num, on_off(p.child2_mirror), on_off(c.child2_mirror)));
        }
        if p.prioritize != c.prioritize {
            rec_diff!(format!("M{}: Prioritize {} -> {}", m_num, on_off(p.prioritize), on_off(c.prioritize)));
        }
        if (p.nutrient_priority - c.nutrient_priority).abs() > 1e-3 {
            rec_diff!(fmt_f64_diff(&format!("M{}", m_num), "Priority", p.nutrient_priority, c.nutrient_priority, 2));
        }
        if (p.stiffness - c.stiffness).abs() > 1e-3 {
            rec_diff!(fmt_f64_diff(&format!("M{}", m_num), "Stiffness", p.stiffness, c.stiffness, 2));
        }
        if (p.adhesin_stiffness - c.adhesin_stiffness).abs() > 1e-2 {
            rec_diff!(fmt_f64_diff(&format!("M{}", m_num), "Adh stiff", p.adhesin_stiffness, c.adhesin_stiffness, 1));
        }
        if (p.adhesin_length - c.adhesin_length).abs() > 1e-5 {
            rec_diff!(fmt_f64_diff(&format!("M{}", m_num), "Adh len", p.adhesin_length, c.adhesin_length, 4));
        }
        if p.max_connections != c.max_connections {
            rec_diff!(format!("M{}: Max conn {} -> {}", m_num, p.max_connections, c.max_connections));
        }
        if (p.swim_force - c.swim_force).abs() > 1e-3 {
            rec_diff!(fmt_f64_diff(&format!("M{}", m_num), "Swim force", p.swim_force, c.swim_force, 2));
        }
        if (p.density - c.density).abs() > 1e-2 {
            rec_diff!(fmt_f64_diff(&format!("M{}", m_num), "Density", p.density, c.density, 2));
        }
        if p.copy_from_mode != c.copy_from_mode {
            rec_diff!(format!("M{}: CopyFrom M{} -> M{}", m_num, p.copy_from_mode + 1, c.copy_from_mode + 1));
        }
        if p.stem_path1_mode != c.stem_path1_mode {
            rec_diff!(format!("M{}: Stem1 M{} -> M{}", m_num, p.stem_path1_mode + 1, c.stem_path1_mode + 1));
        }
        if p.stem_path2_mode != c.stem_path2_mode {
            rec_diff!(format!("M{}: Stem2 M{} -> M{}", m_num, p.stem_path2_mode + 1, c.stem_path2_mode + 1));
        }
        if p.gamete_comp_mode != c.gamete_comp_mode {
            rec_diff!(format!("M{}: CompMode M{} -> M{}", m_num, p.gamete_comp_mode + 1, c.gamete_comp_mode + 1));
        }
        if p.telomeres_idx != c.telomeres_idx {
            rec_diff!(format!("M{}: Telomeres {} -> {}", m_num, p.telomeres_idx, c.telomeres_idx));
        }
        if (p.myocyte_contract - c.myocyte_contract).abs() > 1e-3 {
            rec_diff!(fmt_f64_diff(&format!("M{}", m_num), "Contract", p.myocyte_contract, c.myocyte_contract, 2));
        }
        if (p.myocyte_bend - c.myocyte_bend).abs() > 1e-3 {
            rec_diff!(fmt_f64_diff(&format!("M{}", m_num), "Bend", p.myocyte_bend, c.myocyte_bend, 2));
        }
        if (p.myocyte_lift - c.myocyte_lift).abs() > 1e-3 {
            rec_diff!(fmt_f64_diff(&format!("M{}", m_num), "Lift", p.myocyte_lift, c.myocyte_lift, 2));
        }
        if (p.cilia_left - c.cilia_left).abs() > 1e-3 {
            rec_diff!(fmt_f64_diff(&format!("M{}", m_num), "CiliaL", p.cilia_left, c.cilia_left, 2));
        }
        if (p.cilia_right - c.cilia_right).abs() > 1e-3 {
            rec_diff!(fmt_f64_diff(&format!("M{}", m_num), "CiliaR", p.cilia_right, c.cilia_right, 2));
        }
        if p.sense_type != c.sense_type {
            rec_diff!(format!("M{}: SenseType {} -> {}", m_num, p.sense_type, c.sense_type));
        }
        if p.sense_channel != c.sense_channel {
            rec_diff!(format!("M{}: SenseCh S{} -> S{}", m_num, p.sense_channel + 1, c.sense_channel + 1));
        }
        if (p.sense_amount - c.sense_amount).abs() > 1e-2 {
            rec_diff!(fmt_f64_diff(&format!("M{}", m_num), "SenseAmt", p.sense_amount, c.sense_amount, 1));
        }
        if (p.sense_threshold - c.sense_threshold).abs() > 1e-3 {
            rec_diff!(fmt_f64_diff(&format!("M{}", m_num), "SenseThr", p.sense_threshold, c.sense_threshold, 2));
        }
        if (p.sense_color[0] - c.sense_color[0]).abs() > 0.01
            || (p.sense_color[1] - c.sense_color[1]).abs() > 0.01
            || (p.sense_color[2] - c.sense_color[2]).abs() > 0.01
        {
            rec_diff!(format!("M{}: Sense color", m_num));
        }
        if p.secretion_type != c.secretion_type {
            rec_diff!(format!("M{}: Secretion {} -> {}", m_num, p.secretion_type, c.secretion_type));
        }
        if signal_param_changed(&p.swim_signal, &c.swim_signal) { rec_diff!(format!("M{}: Swim signal", m_num)); }
        if signal_param_changed(&p.density_signal, &c.density_signal) { rec_diff!(format!("M{}: Density signal", m_num)); }
        if signal_param_changed(&p.contract_signal, &c.contract_signal) { rec_diff!(format!("M{}: Contract signal", m_num)); }
        if signal_param_changed(&p.bend_signal, &c.bend_signal) { rec_diff!(format!("M{}: Bend signal", m_num)); }
        if signal_param_changed(&p.lift_signal, &c.lift_signal) { rec_diff!(format!("M{}: Lift signal", m_num)); }
        if signal_param_changed(&p.stem_signal1, &c.stem_signal1) { rec_diff!(format!("M{}: Stem sig1", m_num)); }
        if signal_param_changed(&p.stem_signal2, &c.stem_signal2) { rec_diff!(format!("M{}: Stem sig2", m_num)); }
        let n_out = p.neuro_outputs.len().min(c.neuro_outputs.len());
        for slot in 0..n_out {
            if signal_output_changed(&p.neuro_outputs[slot], &c.neuro_outputs[slot]) {
                rec_diff!(format!("M{}: Neuro O{}", m_num, slot + 1));
            }
        }
        if (p.color[0] - c.color[0]).abs() > 0.01
            || (p.color[1] - c.color[1]).abs() > 0.01
            || (p.color[2] - c.color[2]).abs() > 0.01
        {
            rec_diff!(format!(
                "M{}: Color ({:.2},{:.2},{:.2}) -> ({:.2},{:.2},{:.2})",
                m_num, p.color[0], p.color[1], p.color[2], c.color[0], c.color[1], c.color[2]
            ));
        }
    }

    match (first, count) {
        (Some(f), 1) => Some(f),
        (Some(f), n) if n > 1 => Some(format!("{} (+{})", f, n - 1)),
        _ => None,
    }
}

fn activate_reachable_modes(genome: &mut Genome) {
    let reach = collect_parent_reachable(genome);
    for (i, &r) in reach.iter().enumerate() {
        if r {
            genome.modes[i].active = true;
        }
    }
}

fn smart_mutate_genome(
    parent: &Genome,
    rng: &mut FastRng,
    only_point: bool,
    allowed_types: &[bool; NUM_CELL_TYPES],
    tweaks: usize,
) -> Option<(Arc<Genome>, String)> {
    for _ in 0..16 {
        let mut cand = parent.clone();
        for _ in 0..tweaks {
            cand.mutate(rng, only_point, allowed_types);
        }
        clamp_fine_grained_mutation(parent, &mut cand);
        if is_genome_viable(&cand, parent, allowed_types) {
            activate_reachable_modes(&mut cand);
            if let Some(summary) = diff_genomes(parent, &cand) {
                return Some((Arc::new(cand), summary));
            }
        }
    }

    let reach = collect_parent_reachable(parent);
    let mut active_modes = [0usize; MAX_MODES];
    let mut n_active = 0usize;
    for (i, &r) in reach.iter().enumerate() {
        if r {
            active_modes[n_active] = i;
            n_active += 1;
        }
    }
    if n_active == 0 {
        active_modes[0] = parent.initial_mode.min(MAX_MODES - 1);
        n_active = 1;
    }

    for _ in 0..8 {
        let mi = active_modes[rng.next_usize(n_active)];
        let mut cand = parent.clone();
        let m = &mut cand.modes[mi];
        let sign = if rng.next_f64() < 0.5 { -1.0 } else { 1.0 };
        match rng.next_usize(7) {
            0 if m.split_mass <= MAX_MASS => {
                let step = sign * (0.006 + rng.next_f64() * 0.018);
                m.split_mass = (m.split_mass + step).clamp(MIN_MASS * 1.2, MAX_MASS);
            }
            1 => {
                let step = sign * (0.02 + rng.next_f64() * 0.05);
                m.split_ratio = (m.split_ratio + step).clamp(0.12, 0.88);
            }
            2 => {
                let step = sign * (0.05 + rng.next_f64() * 0.25);
                m.split_angle = Cell::wrap_angle(m.split_angle + step);
            }
            3 => {
                let step = sign * (0.05 + rng.next_f64() * 0.25);
                m.child1_angle = Cell::wrap_angle(m.child1_angle + step);
            }
            4 => {
                let step = sign * (0.05 + rng.next_f64() * 0.25);
                m.child2_angle = Cell::wrap_angle(m.child2_angle + step);
            }
            5 => {
                let step = sign * (0.15 + rng.next_f64() * 0.40);
                m.nutrient_priority = (m.nutrient_priority + step).clamp(0.1, 10.0);
            }
            _ => {
                let ch = rng.next_usize(3);
                let step = (sign as f32) * (0.04 + (rng.next_f64() as f32) * 0.07);
                m.color[ch] = (m.color[ch] + step).clamp(0.05, 1.0);
            }
        }
        clamp_fine_grained_mutation(parent, &mut cand);
        if is_genome_viable(&cand, parent, allowed_types) {
            activate_reachable_modes(&mut cand);
            if let Some(summary) = diff_genomes(parent, &cand) {
                cand.mutation_count = cand.mutation_count.saturating_add(1);
                return Some((Arc::new(cand), summary));
            }
        }
    }
    None
}

/// Deterministic fast RNG matching com.saterskog.b.d
pub struct FastRng {
    state: u64,
}

impl FastRng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed.max(0x9E37_79B9_7F4A_7C15) }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    #[inline]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 { 0 } else { (self.next_u64() as usize) % bound }
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    pub fn next_signed(&mut self) -> f64 {
        2.0 * self.next_f64() - 1.0
    }

    pub fn next_gaussian(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    pub fn next_poisson(&mut self, lambda: f64) -> usize {
        if lambda <= 0.0 {
            return 0;
        }
        let exp_neg = (-lambda).exp();
        let mut p = 1.0;
        let mut k = 0usize;
        loop {
            k += 1;
            p *= self.next_f64();
            if p <= exp_neg || k > 64 {
                return k - 1;
            }
        }
    }
}

pub struct World {
    pub cells: Vec<Cell>,
    pub foods: Vec<Food>,
    pub preset_genomes: [Arc<Genome>; 3],
    pub working_genome: Arc<Genome>,
    pub active_preset: usize,
    pub config: SubstrateConfig,
    pub only_point_mutations: bool,
    pub smart_evolution: bool,
    pub track_mutations: bool,
    pub show_mutation_text: bool,
    pub mutation_events: VecDeque<MutationEvent>,
    pub cell_grid: SpatialHashGrid,
    pub food_grid: SpatialHashGrid,
    pub scratch: PhysicsScratch,
    pub rng: FastRng,
    pub time: f64,
    pub inserted_cells: usize,
    pub removed_cells: usize,
    pub climate_drift: ClimateDriftState,
    pub drift_anchor: Option<SubstrateConfig>,
    next_cell_id: u64,
    nutrient_deltas: Vec<(f64, f64, f32)>,
    food_eat_hits: Vec<i32>,
    signal_next: Vec<[f64; 4]>,
    active_signal_cells: Vec<usize>,
    signal_active_gen: Vec<u32>,
    signal_gen: u32,
    contaminant_pool: Vec<Arc<Genome>>,
    contaminant_cursor: usize,
    contaminant_allowed: [bool; NUM_CELL_TYPES],
    pub active_zone_physics: Option<CellZonePhysics>,
    pub record_code_divide_events: bool,
    pub record_code_die_events: bool,
    pub pending_divide_events: Vec<LuaCellSnapshot>,
    pub pending_die_events: Vec<LuaCellSnapshot>,
    pub split_occurred_since_poll: bool,
    pub compute_mode: ComputeMode,
    pub gpu_compute: Option<GpuComputeEngine>,
    pub gpu_adapter_name: String,
    hybrid_force_out: Vec<GpuForceOut>,
    hybrid_food_out: Vec<GpuFoodOut>,
    hybrid_pending: Option<HybridPending>,
    static_food_decay_tick: u8,
}

impl World {
    pub fn new() -> Self {
        Self::new_with_config(SubstrateConfig::default(), true)
    }

    pub fn new_empty(config: SubstrateConfig) -> Self {
        let [p0, p1, p2] = builtin_presets();
        let p0 = Arc::new(p0);
        let p1 = Arc::new(p1);
        let p2 = Arc::new(p2);
        let working_genome = Arc::clone(&p1);
        let contaminant_allowed = config.allowed_cell_types;
        Self {
            cells: Vec::with_capacity(config.max_cells.min(8192).max(128)),
            foods: Vec::with_capacity(config.max_foods.min(8192).max(64)),
            preset_genomes: [p0, p1, p2],
            working_genome,
            active_preset: 1,
            config,
            only_point_mutations: false,
            smart_evolution: false,
            track_mutations: false,
            show_mutation_text: false,
            mutation_events: VecDeque::with_capacity(MAX_MUTATION_EVENTS),
            cell_grid: SpatialHashGrid::new(2.2 * MAX_R, 4096),
            food_grid: SpatialHashGrid::new(2.2 * MAX_R, 4096),
            scratch: PhysicsScratch::new(4096),
            rng: FastRng::new(0xC311_1AB2_0260_0001),
            time: 0.0,
            inserted_cells: 0,
            removed_cells: 0,
            climate_drift: ClimateDriftState::default(),
            drift_anchor: Some(config),
            next_cell_id: 1,
            nutrient_deltas: Vec::with_capacity(4096),
            food_eat_hits: Vec::with_capacity(8192),
            signal_next: Vec::with_capacity(4096),
            active_signal_cells: Vec::with_capacity(4096),
            signal_active_gen: Vec::with_capacity(4096),
            signal_gen: 0,
            contaminant_pool: Vec::with_capacity(16),
            contaminant_cursor: 0,
            contaminant_allowed,
            active_zone_physics: None,
            record_code_divide_events: false,
            record_code_die_events: false,
            pending_divide_events: Vec::new(),
            pending_die_events: Vec::new(),
            split_occurred_since_poll: false,
            compute_mode: ComputeMode::Cpu,
            gpu_compute: None,
            gpu_adapter_name: "CPU Fallback".to_string(),
            hybrid_force_out: Vec::new(),
            hybrid_food_out: Vec::new(),
            hybrid_pending: None,
            static_food_decay_tick: 0,
        }
    }

    pub fn build_mod_context(&self, include_cells: bool) -> ModWorldContext {
        let cfg = &self.config;
        let cells = if include_cells {
            self.cells
                .iter()
                .filter(|c| !c.dead)
                .map(cell_to_lua_snapshot)
                .collect()
        } else {
            Vec::new()
        };
        ModWorldContext {
            time: self.time,
            dish_radius: cfg.dish_radius,
            cell_count: self.cells.len(),
            food_count: self.foods.len(),
            config: LuaConfigSnapshot {
                gravity: cfg.gravity,
                density: cfg.density,
                density_gradient: cfg.density_gradient,
                viscosity: cfg.viscosity,
                light_amount: cfg.light_amount,
                light_range: cfg.light_range,
                nutrient_rate: cfg.nutrient_rate,
                nutrient_size: cfg.nutrient_size,
                nutrient_coating: cfg.nutrient_coating,
                salinity: cfg.salinity,
                nitrates: cfg.nitrates,
                radiation: cfg.radiation,
                static_friction: cfg.static_friction,
                dynamic_friction: cfg.dynamic_friction,
                kill_at_edge: cfg.kill_at_edge,
                cell_aging: cfg.cell_aging,
                mobile_food: cfg.mobile_food,
                contaminate: cfg.contaminate,
            },
            cells,
        }
    }

    pub fn apply_mod_effects(&mut self, fx: &ModStepEffects) {
        /*sync_apply_mod_effects*/ self.sync_from_gpu();
        if let Some(ref patch) = fx.config_patch {
            if let Some(v) = patch.gravity { self.config.gravity = v; }
            if let Some(v) = patch.density { self.config.density = v; }
            if let Some(v) = patch.density_gradient { self.config.density_gradient = v; }
            if let Some(v) = patch.viscosity { self.config.viscosity = v; }
            if let Some(v) = patch.light_amount { self.config.light_amount = v; }
            if let Some(v) = patch.light_range { self.config.light_range = v; }
            if let Some(v) = patch.nutrient_rate { self.config.nutrient_rate = v; }
            if let Some(v) = patch.nutrient_size { self.config.nutrient_size = v; }
            if let Some(v) = patch.nutrient_coating { self.config.nutrient_coating = v; }
            if let Some(v) = patch.salinity { self.config.salinity = v; }
            if let Some(v) = patch.nitrates { self.config.nitrates = v; }
            if let Some(v) = patch.radiation { self.config.radiation = v; }
            if let Some(v) = patch.static_friction { self.config.static_friction = v; }
            if let Some(v) = patch.dynamic_friction { self.config.dynamic_friction = v; }
            if let Some(v) = patch.kill_at_edge { self.config.kill_at_edge = v; }
            if let Some(v) = patch.cell_aging { self.config.cell_aging = v; }
            if let Some(v) = patch.mobile_food { self.config.mobile_food = v; }
            if let Some(v) = patch.contaminate { self.config.contaminate = v; }
            if self.config.climate_era_hours > 0 {
                self.capture_drift_anchor();
            }
        }
        for sp in &fx.food_spawns {
            self.drop_food(sp.x, sp.y, sp.mass);
        }
        if !fx.cell_mutations.is_empty() {
            let mut id_map = std::collections::HashMap::with_capacity(self.cells.len());
            for (idx, c) in self.cells.iter().enumerate() {
                if !c.dead {
                    id_map.insert(c.id, idx);
                }
            }
            for m in &fx.cell_mutations {
                if let Some(&idx) = id_map.get(&m.id) {
                    let c = &mut self.cells[idx];
                    if let Some(vx) = m.vx { c.vx = vx; }
                    if let Some(vy) = m.vy { c.vy = vy; }
                    if let Some(mass) = m.mass { c.mass = mass.clamp(0.0, c.max_mass()); }
                    if let Some(nit) = m.nitrate { c.nitrate = nit.clamp(0.0, 1.0); }
                    if m.dead { c.dead = true; }
                }
            }
        }
    }

    pub fn new_with_config(config: SubstrateConfig, seed_starter: bool) -> Self {
        let mut world = Self::new_empty(config);
        let initial_food = 800usize.min(config.max_foods);
        world.seed_food(initial_food);
        if seed_starter {
            world.spawn_active_preset(0.0, 0.0);
        }
        world
    }

    pub fn push_mutation_event(&mut self, event: MutationEvent) {
        if self.mutation_events.len() >= MAX_MUTATION_EVENTS {
            self.mutation_events.pop_front();
        }
        self.mutation_events.push_back(event);
    }

    pub fn clear_mutation_events(&mut self) {
        self.mutation_events.clear();
    }

    pub fn tick_mutation_events(&mut self, frame_dt: f32) {
        let dt = frame_dt.max(0.0);
        for ev in &mut self.mutation_events {
            if ev.real_age_sec < MUTATION_VISUAL_SECS + 1.0 {
                ev.real_age_sec += dt;
            }
        }
    }

    #[inline]
    fn alloc_cell_id(&mut self) -> u64 {
        let id = self.next_cell_id;
        self.next_cell_id += 1;
        id
    }

    /// Looks up the current slice index of a live cell by its monotonic id.
    #[inline]
    pub fn cell_index_by_id(&self, id: u64) -> Option<usize> {
        self.cells.iter().position(|c| !c.dead && c.id == id)
    }

    /// Loads a genome into the active editor/spawner slot without modifying presets 1..=3.
    #[inline]
    pub fn load_working_genome(&mut self, genome: Arc<Genome>) {
        self.working_genome = genome;
    }

    #[inline]
    pub fn capture_drift_anchor(&mut self) {
        self.drift_anchor = Some(self.config);
    }

    #[inline]
    pub fn radiation_level(&self) -> f64 {
        self.config.radiation
    }

    #[inline]
    pub fn set_radiation_level(&mut self, level: f64) {
        self.config.radiation = level.clamp(0.0, 0.09);
    }

    pub fn set_climate_era_hours(&mut self, hours: u32) {
        let was_off = self.config.climate_era_hours == 0;
        self.config.climate_era_hours = hours;
        if hours == 0 {
            self.climate_drift.active = false;
        } else if was_off || self.drift_anchor.is_none() {
            self.drift_anchor = Some(self.config);
            self.climate_drift.active = false;
            self.climate_drift.track_count = 0;
            self.climate_drift.elapsed_h = 0.0;
            self.climate_drift.duration_h = hours as f64;
        } else if self.climate_drift.active {
            let new_dur = hours as f64;
            let old_dur = self.climate_drift.duration_h.max(1.0);
            self.climate_drift.elapsed_h = (self.climate_drift.elapsed_h / old_dur).clamp(0.0, 1.0) * new_dur;
            self.climate_drift.duration_h = new_dur;
        }
    }

    pub fn set_safe_env_drift(&mut self, enabled: bool) {
        self.config.safe_env_drift = enabled;
        if self.config.climate_era_hours > 0 {
            if enabled {
                self.drift_anchor = Some(self.config);
            }
            self.climate_drift.active = false;
            self.climate_drift.track_count = 0;
            self.climate_drift.elapsed_h = 0.0;
            self.climate_drift.duration_h = self.config.climate_era_hours as f64;
        }
    }

    pub fn climate_status_text(&self) -> String {
        if self.config.climate_era_hours == 0 {
            return "Climate drift: Inactive".to_string();
        }
        if self.config.safe_env_drift {
            return format!(
                "Safe OU micro-drift ({} h)  ({:.0}/{:.0} h)",
                self.config.climate_era_hours,
                self.climate_drift.elapsed_h,
                self.climate_drift.duration_h.max(self.config.climate_era_hours as f64)
            );
        }
        if !self.climate_drift.active || self.climate_drift.track_count == 0 {
            return format!("Climate drift ({} h): Initializing next era...", self.config.climate_era_hours);
        }
        let mut parts = String::new();
        for k in 0..self.climate_drift.track_count.min(2) {
            let t = self.climate_drift.tracks[k];
            if k > 0 {
                parts.push_str(", ");
            }
            parts.push_str(&format!("{} -> {:.2}", climate_param_label(t.param_idx), t.target_val));
        }
        format!("Drift: {}  ({:.0}/{:.0} h)", parts, self.climate_drift.elapsed_h, self.climate_drift.duration_h)
    }

    fn step_safe_environment_drift(&mut self, dt: f64, era_dur: f64) {
        let anchor = *self.drift_anchor.get_or_insert(self.config);
        let theta_dt = ((4.0 / era_dur) * dt).clamp(0.0, 1.0);
        let noise_scale = 0.45 * (2.0 * theta_dt).sqrt();

        self.config.dynamic_friction = ou_micro_step(self.config.dynamic_friction, anchor.dynamic_friction, 0.03, 0.0, 1.0, theta_dt, noise_scale, &mut self.rng);
        self.config.static_friction = ou_micro_step(self.config.static_friction, anchor.static_friction, 0.03, 0.0, 1.0, theta_dt, noise_scale, &mut self.rng);
        self.config.salinity = ou_micro_step(self.config.salinity, anchor.salinity, 0.08, 0.0, 1.0, theta_dt, noise_scale, &mut self.rng);
        self.config.viscosity = ou_micro_step(self.config.viscosity, anchor.viscosity, 6.0, 0.0, 150.0, theta_dt, noise_scale, &mut self.rng);
        self.config.nutrient_rate = ou_micro_step(self.config.nutrient_rate, anchor.nutrient_rate, pct12_or(anchor.nutrient_rate, 0.05), 0.0, 15.0, theta_dt, noise_scale, &mut self.rng);
        self.config.nutrient_size = ou_micro_step(self.config.nutrient_size, anchor.nutrient_size, pct12_or(anchor.nutrient_size, 0.05), 0.02, 1.15, theta_dt, noise_scale, &mut self.rng);
        self.config.nutrient_lumpiness = ou_micro_step(self.config.nutrient_lumpiness, anchor.nutrient_lumpiness, pct12_or(anchor.nutrient_lumpiness, 0.05), 0.0, 100.0, theta_dt, noise_scale, &mut self.rng);
        self.config.nutrient_lump_size = ou_micro_step(self.config.nutrient_lump_size, anchor.nutrient_lump_size, pct12_or(anchor.nutrient_lump_size, 0.05), 0.01, 0.20, theta_dt, noise_scale, &mut self.rng);
        // Lock uncoated food strictly to 0.0 so normal Phagocytes can keep eating;
        // when coated food is explicitly configured (> 0.001), drift gently within +/-0.05.
        if anchor.nutrient_coating <= 0.001 {
            self.config.nutrient_coating = 0.0;
        } else {
            self.config.nutrient_coating = ou_micro_step(self.config.nutrient_coating, anchor.nutrient_coating, 0.05, 0.0, 1.0, theta_dt, noise_scale, &mut self.rng);
        }
        self.config.light_amount = ou_micro_step(self.config.light_amount, anchor.light_amount, pct12_or(anchor.light_amount, 0.08), 0.0, 2.0, theta_dt, noise_scale, &mut self.rng);
        self.config.light_range = ou_micro_step(self.config.light_range, anchor.light_range, pct12_or(anchor.light_range, 0.08), 0.1, 2.0, theta_dt, noise_scale, &mut self.rng);
        self.config.nitrates = ou_micro_step(self.config.nitrates, anchor.nitrates, pct12_or(anchor.nitrates, 0.08), 0.0, 1.0, theta_dt, noise_scale, &mut self.rng);
        self.config.gravity = ou_micro_step(self.config.gravity, anchor.gravity, 0.05, -1.0, 1.0, theta_dt, noise_scale, &mut self.rng);
        self.config.density = ou_micro_step(self.config.density, anchor.density, 0.05, -3.3, 3.3, theta_dt, noise_scale, &mut self.rng);
        self.config.density_gradient = ou_micro_step(self.config.density_gradient, anchor.density_gradient, 0.05, 0.0, 1.0, theta_dt, noise_scale, &mut self.rng);

        self.climate_drift.active = true;
        self.climate_drift.duration_h = era_dur;
        self.climate_drift.elapsed_h += dt;
        if self.climate_drift.elapsed_h >= era_dur {
            self.climate_drift.elapsed_h -= era_dur;
        }
    }

    fn step_climate_drift(&mut self, dt: f64) {
        if self.config.climate_era_hours == 0 {
            self.climate_drift.active = false;
            return;
        }
        let era_dur = self.config.climate_era_hours as f64;
        if self.config.safe_env_drift {
            self.step_safe_environment_drift(dt, era_dur);
            return;
        }
        if self.climate_drift.active && (self.climate_drift.duration_h - era_dur).abs() > 1e-6 {
            let old_dur = self.climate_drift.duration_h.max(1.0);
            self.climate_drift.elapsed_h = (self.climate_drift.elapsed_h / old_dur).clamp(0.0, 1.0) * era_dur;
            self.climate_drift.duration_h = era_dur;
        }
        if !self.climate_drift.active
            || self.climate_drift.track_count == 0
            || self.climate_drift.elapsed_h >= self.climate_drift.duration_h
        {
            let count = (1 + self.rng.next_usize(2)).min(2);
            let p0 = self.rng.next_usize(CLIMATE_PARAM_COUNT) as u8;
            let mut p1 = self.rng.next_usize(CLIMATE_PARAM_COUNT) as u8;
            if p1 == p0 {
                p1 = ((p0 as usize + 1) % CLIMATE_PARAM_COUNT) as u8;
            }
            let s0 = read_climate_param(&self.config, p0);
            let t0 = sample_climate_target(&mut self.rng, p0);
            let s1 = read_climate_param(&self.config, p1);
            let t1 = sample_climate_target(&mut self.rng, p1);
            self.climate_drift = ClimateDriftState {
                active: true,
                elapsed_h: 0.0,
                duration_h: era_dur,
                track_count: count,
                tracks: [
                    ClimateTrack { param_idx: p0, start_val: s0, target_val: t0 },
                    ClimateTrack { param_idx: p1, start_val: s1, target_val: t1 },
                ],
            };
        }
        self.climate_drift.elapsed_h += dt;
        let raw_t = (self.climate_drift.elapsed_h / self.climate_drift.duration_h).clamp(0.0, 1.0);
        let eased = raw_t * raw_t * (3.0 - 2.0 * raw_t);
        for k in 0..self.climate_drift.track_count.min(2) {
            let tr = self.climate_drift.tracks[k];
            let val = tr.start_val + (tr.target_val - tr.start_val) * eased;
            write_climate_param(&mut self.config, tr.param_idx, val);
        }
    }

    pub fn reset_plate(&mut self, config: SubstrateConfig, seed_food_count: usize, seed_starter: bool) {
        /*clr_reset_plate*/ self.reset_gpu_state();
        self.config = config;
        self.cells.clear();
        self.foods.clear();
        self.mutation_events.clear();
        self.time = 0.0;
        self.inserted_cells = 0;
        self.removed_cells = 0;
        self.climate_drift = ClimateDriftState::default();
        self.drift_anchor = Some(config);
        self.contaminant_pool.clear();
        self.contaminant_cursor = 0;
        self.contaminant_allowed = config.allowed_cell_types;
        self.pending_divide_events.clear();
        self.pending_die_events.clear();
        self.split_occurred_since_poll = false;
        self.seed_food(seed_food_count.min(self.config.max_foods));
        if seed_starter {
            self.spawn_active_preset(0.0, 0.0);
        }
    }

    pub fn seed_food(&mut self, count: usize) {
        let max_r = self.config.dish_radius * 0.96;
        let mass = self.config.nutrient_size.max(0.01);
        let coating = self.config.nutrient_coating.clamp(0.0, 1.0);
        for _ in 0..count {
            if self.foods.len() >= self.config.max_foods {
                break;
            }
            let (fx, fy) = self.random_point_in_dish(max_r);
            let mut f = Food::new_coated(fx, fy, mass, coating);
            if self.config.mobile_food {
                f.vx = (self.rng.next_signed() * 0.015) as f32;
                f.vy = (self.rng.next_signed() * 0.015) as f32;
            }
            self.foods.push(f);
        }
    }

    pub fn set_preset(&mut self, idx: usize) {
        self.active_preset = idx.min(2);
        self.working_genome = Arc::clone(&self.preset_genomes[self.active_preset]);
    }

    pub fn preset_label(&self) -> &'static str {
        self.working_genome.name
    }

    pub fn clear(&mut self) {
        /*clr_clear*/ self.reset_gpu_state();
        self.cells.clear();
        self.foods.clear();
        self.mutation_events.clear();
        self.time = 0.0;
        self.inserted_cells = 0;
        self.removed_cells = 0;
        self.climate_drift = ClimateDriftState::default();
        self.drift_anchor = Some(self.config);
        self.contaminant_pool.clear();
        self.contaminant_cursor = 0;
        self.pending_divide_events.clear();
        self.pending_die_events.clear();
        self.split_occurred_since_poll = false;
    }

    pub fn drop_food(&mut self, x: f64, y: f64, mass: f64) {
        /*sync_drop_food*/ self.sync_from_gpu();
        let dr = self.config.dish_radius;
        if self.foods.len() < self.config.max_foods && (x * x + y * y) < dr * dr {
            let jx = x + self.rng.next_gaussian() * 0.008;
            let jy = y + self.rng.next_gaussian() * 0.008;
            if jx * jx + jy * jy < dr * dr {
                let mut f = Food::new_coated(jx, jy, mass, self.config.nutrient_coating);
                if self.config.mobile_food {
                    f.vx = (self.rng.next_signed() * 0.015) as f32;
                    f.vy = (self.rng.next_signed() * 0.015) as f32;
                }
                self.foods.push(f);
            }
        }
    }

    pub fn spawn_active_preset(&mut self, x: f64, y: f64) {
        let angle = self.rng.next_signed() * PI;
        let genome = Arc::clone(&self.working_genome);
        self.spawn_genome_cell(x, y, angle, genome, DEFAULT_SPAWN_MASS);
    }

    pub fn spawn_genome_cell(&mut self, x: f64, y: f64, angle: f64, genome: Arc<Genome>, mass: f64) -> bool {
        /*sync_spawn_genome_cell*/ self.sync_from_gpu();
        let dr = self.config.dish_radius;
        if self.cells.len() >= self.config.max_cells || (x * x + y * y) >= dr * dr {
            return false;
        }
        let init_mode = genome.initial_mode.min(MAX_MODES - 1);
        let init_type = genome.modes[init_mode].cell_type;
        let spawn_mass = if init_type == CellType::Lipocyte {
            (mass * 6.0).min(MAX_MASS * 6.0)
        } else {
            mass.min(MAX_MASS)
        };
        let mutation_tick = self.rng.next_usize(15) as u8;
        let mut cell = Cell::new(x, y, angle, spawn_mass, genome, init_mode, mutation_tick);
        cell.id = self.alloc_cell_id();
        cell.nitrate = self.config.nitrates.max(0.25).min(1.0);
        // Matches q.java: newly placed cells start at 0.1h so Glueocytes stick on contact.
        cell.age = 0.1;
        self.cells.push(cell);
        self.inserted_cells += 1;
        true
    }

    /// Boosts mass and nitrate of the nearest cell within radius (Cell boost tool).
    pub fn boost_near(&mut self, x: f64, y: f64, radius: f64, mass_boost: f64) -> bool {
        /*sync_boost_near*/ self.sync_from_gpu();
        let r2 = radius * radius;
        let mut boosted = false;
        for cell in &mut self.cells {
            if cell.dead {
                continue;
            }
            let dx = cell.x - x;
            let dy = cell.y - y;
            if dx * dx + dy * dy <= (r2 + cell.radius * cell.radius) {
                let max_m = cell.max_mass();
                cell.mass = (cell.mass + mass_boost).min(max_m);
                cell.nitrate = (cell.nitrate + 0.15).min(1.0);
                boosted = true;
            }
        }
        boosted
    }

    /// Immediately removes a cell by index (safe even when simulation is paused/frozen).
    pub fn remove_cell(&mut self, idx: usize) {
        /*sync_remove_cell*/ self.sync_from_gpu();
        if idx >= self.cells.len() {
            return;
        }
        self.cells[idx].dead = true;
        self.cells[idx].mass = 0.0;
        self.removed_cells += 1;
        self.remove_dead_cells();
    }

    fn random_point_in_dish(&mut self, max_r: f64) -> (f64, f64) {
        if max_r <= 1e-9 || !max_r.is_finite() {
            return (0.0, 0.0);
        }
        let max_r2 = max_r * max_r;
        for _ in 0..64 {
            let x = self.rng.next_signed() * max_r;
            let y = self.rng.next_signed() * max_r;
            if x * x + y * y <= max_r2 {
                return (x, y);
            }
        }
        let ang = self.rng.next_f64() * std::f64::consts::TAU;
        let r = self.rng.next_f64().sqrt() * max_r;
        (ang.cos() * r, ang.sin() * r)
    }

    #[inline]
    fn zone_allows_food(y: f64, zone_phys: Option<CellZonePhysics>) -> bool {
        let y_up = -y;
        match zone_phys {
            Some(zp) if zp.food_spawn_zone == 1 => y_up <= zp.surface_y,
            Some(zp) if zp.food_spawn_zone == 2 => y_up > zp.surface_y,
            _ => true,
        }
    }

    fn random_point_in_dish_for_zone(&mut self, max_r: f64, zone_phys: Option<CellZonePhysics>) -> Option<(f64, f64)> {
        if max_r <= 1e-9 || !max_r.is_finite() {
            return None;
        }
        let Some(zp) = zone_phys.filter(|z| z.food_spawn_zone == 1 || z.food_spawn_zone == 2) else {
            return Some(self.random_point_in_dish(max_r));
        };
        let (y_up_lo, y_up_hi) = if zp.food_spawn_zone == 1 {
            (-max_r, zp.surface_y.min(max_r))
        } else {
            (zp.surface_y.max(-max_r), max_r)
        };
        if y_up_hi - y_up_lo <= 1e-9 {
            return None;
        }
        let x_bound = if y_up_lo <= 0.0 && 0.0 <= y_up_hi {
            max_r
        } else {
            let nearest_y = if y_up_hi < 0.0 { y_up_hi } else { y_up_lo };
            (max_r * max_r - nearest_y * nearest_y).max(0.0).sqrt()
        };
        if x_bound <= 1e-9 {
            return None;
        }
        let max_r2 = max_r * max_r;
        for _ in 0..64 {
            let x = self.rng.next_signed() * x_bound;
            let y_up = y_up_lo + self.rng.next_f64() * (y_up_hi - y_up_lo);
            let y = -y_up;
            if x * x + y * y < max_r2 && Self::zone_allows_food(y, Some(zp)) {
                return Some((x, y));
            }
        }
        None
    }

    /// Throttled contamination (1/20 probability, at most 1 cell per step) backed by a
    /// 16-slot reusable Arc<Genome> ring pool so memory and CPU stay flat at 20x Warp.
    fn step_contamination(&mut self) {
        if !self.config.contaminate {
            return;
        }
        let allowed = self.config.allowed_cell_types;
        if !allowed.iter().any(|&b| b) {
            return;
        }
        if self.contaminant_allowed != allowed {
            self.contaminant_pool.clear();
            self.contaminant_cursor = 0;
            self.contaminant_allowed = allowed;
        }
        if self.cells.len() < self.config.max_cells && self.rng.next_usize(20) == 0 {
            if self.contaminant_pool.len() < 16 {
                let g = Arc::new(Genome::random(&mut self.rng, &allowed));
                self.contaminant_pool.push(g);
            } else {
                let refresh_idx = self.contaminant_cursor % 16;
                self.contaminant_pool[refresh_idx] = Arc::new(Genome::random(&mut self.rng, &allowed));
                self.contaminant_cursor = (self.contaminant_cursor + 1) % 16;
            }
            let pick_idx = self.rng.next_usize(self.contaminant_pool.len());
            let g = Arc::clone(&self.contaminant_pool[pick_idx]);
            let max_r = self.config.dish_radius * 0.99;
            let (rx, ry) = self.random_point_in_dish(max_r);
            let ang = self.rng.next_signed() * PI;
            if self.spawn_genome_cell(rx, ry, ang, g, 0.216) {
                if let Some(c) = self.cells.last_mut() {
                    c.tag = 2;
                }
            }
        }
    }

    pub fn init_gpu_compute(&mut self) {
        if self.gpu_compute.is_some() { return; }
        match GpuComputeEngine::try_new() {
            Ok(engine) => {
                self.gpu_adapter_name = engine.adapter_name().to_string();
                eprintln!("GPU Compute: initialized '{}'", self.gpu_adapter_name);
                self.gpu_compute = Some(engine);
            }
            Err(reason) => {
                eprintln!("GPU Compute: unavailable ({}); falling back to ComputeMode::Cpu.", reason);
                self.gpu_adapter_name = "CPU Fallback".to_string();
                self.compute_mode = ComputeMode::Cpu;
                self.gpu_compute = None;
            }
        }
    }
    pub fn has_gpu_compute(&self) -> bool { self.gpu_compute.as_ref().map_or(false, |g| !g.is_faulted()) }
    pub fn gpu_adapter_label(&self) -> &str { if self.has_gpu_compute() { &self.gpu_adapter_name } else { "CPU Fallback" } }
    pub fn reset_gpu_state(&mut self) {
        self.hybrid_pending = None;
        if let Some(ref mut g) = self.gpu_compute {
            g.abort_pending();
        }
        self.hybrid_force_out.clear();
        self.hybrid_food_out.clear();
    }
    pub fn set_compute_mode(&mut self, mode: ComputeMode) -> bool {
        self.reset_gpu_state();
        if mode != ComputeMode::Cpu && !self.has_gpu_compute() { self.compute_mode = ComputeMode::Cpu; return false; }
        self.compute_mode = mode; true
    }
    pub fn sync_from_gpu(&mut self) {
        let Some(p) = self.hybrid_pending.take() else { return; };
        let (dt, zp) = (p.dt, p.zone_physics);
        let collect_err = self.gpu_compute.as_mut().and_then(|g| g.collect_hybrid(&mut self.hybrid_force_out, &mut self.hybrid_food_out).err());
        if let Some(e) = collect_err {
            eprintln!("GPU Compute collect failed ({}); falling back to CPU.", e);
            self.gpu_compute = None; self.gpu_adapter_name = "CPU Fallback".to_string(); self.compute_mode = ComputeMode::Cpu;
            if !p.built_grid { let cr = &self.cells; self.cell_grid.clear_and_insert(cr.len(), |i| (cr[i].x, cr[i].y)); }
            self.scratch.hot.pack(&self.cells);
            if p.static_food_gpu { self.step_food_and_eating(dt); }
            if p.has_food_sensors { let fr = &self.foods; self.food_grid.clear_and_insert(fr.len(), |i| (fr[i].x as f64, fr[i].y as f64)); }
            step_physics_hybrid_nobonds(&mut self.cells, &self.foods, &self.cell_grid, &self.food_grid, dt, &self.config, self.time, &mut self.scratch, zp, &[]);
        } else {
            if p.static_food_gpu {
                if self.hybrid_food_out.len() == self.foods.len() {
                    for (fi, fo) in self.hybrid_food_out.iter().enumerate() {
                        let f = &mut self.foods[fi]; f.mass = fo.new_mass; f.coating = fo.coating; f.toxicity = fo.toxicity;
                        if fo.new_mass > 0.0 && fo.eater_idx >= 0 && (fo.eater_idx as usize) < self.cells.len() { self.cells[fo.eater_idx as usize].eat_food(f, dt); }
                    }
                    self.compact_dead_foods();
                } else {
                    if !p.built_grid { let cr = &self.cells; self.cell_grid.clear_and_insert(cr.len(), |i| (cr[i].x, cr[i].y)); }
                    self.scratch.hot.pack(&self.cells);
                    self.step_food_and_eating(dt);
                }
            }
            let forces_ok = self.hybrid_force_out.len() == self.cells.len();
            let need_cpu = !forces_ok || self.hybrid_force_out.iter().any(|fo| fo.needs_cpu_contacts != 0);
            if !p.built_grid && need_cpu { let cr = &self.cells; self.cell_grid.clear_and_insert(cr.len(), |i| (cr[i].x, cr[i].y)); }
            if p.static_food_gpu && p.has_food_sensors { let fr = &self.foods; self.food_grid.clear_and_insert(fr.len(), |i| (fr[i].x as f64, fr[i].y as f64)); }
            if need_cpu || p.has_food_sensors || (p.built_grid && zp.is_some() && self.config.light_amount > 1e-4) { self.scratch.hot.pack(&self.cells); }
            let forces_slice: &[GpuForceOut] = if forces_ok { &self.hybrid_force_out } else { &[] };
            step_physics_hybrid_nobonds(&mut self.cells, &self.foods, &self.cell_grid, &self.food_grid, dt, &self.config, self.time, &mut self.scratch, zp, forces_slice);
        }
        self.apply_environment_deltas(dt); self.step_adhesin_and_signals(dt); self.remove_dead_cells();
    }
    fn compact_dead_foods(&mut self) {
        let mut i = 0usize;
        while i < self.foods.len() { if self.foods[i].mass <= 0.0 { self.foods.swap_remove(i); } else { i += 1; } }
    }
    fn spawn_ambient_food(&mut self, dt: f64) {
        let cfg = self.config; let food_mass = cfg.nutrient_size.max(0.01);
        let lump = cfg.nutrient_lumpiness.max(0.0); let lump_sz = cfg.nutrient_lump_size.clamp(0.01, 0.20);
        let coating = cfg.nutrient_coating.clamp(0.0, 1.0);
        let lambda = (((cfg.nutrient_rate * cfg.dish_radius * cfg.dish_radius) / food_mass) / (1.0 + lump)) * dt;
        let clusters = self.rng.next_poisson(lambda); let dr2 = cfg.dish_radius * cfg.dish_radius; let zp = self.active_zone_physics;
        for _ in 0..clusters {
            if self.foods.len() >= cfg.max_foods { break; }
            let Some((cx, cy)) = self.random_point_in_dish_for_zone(cfg.dish_radius * 0.99, zp) else { continue; };
            let cn = if lump > 0.0 { 1 + self.rng.next_poisson(lump) } else { 1 };
            for _ in 0..cn {
                if self.foods.len() >= cfg.max_foods { break; }
                let (fx, fy) = if lump > 0.0 { (cx + self.rng.next_gaussian() * lump_sz, cy + self.rng.next_gaussian() * lump_sz) } else { (cx, cy) };
                if fx * fx + fy * fy < dr2 && Self::zone_allows_food(fy, zp) {
                    let mut f = Food::new_coated(fx, fy, food_mass, coating);
                    if cfg.mobile_food { f.vx = (self.rng.next_signed() * 0.015) as f32; f.vy = (self.rng.next_signed() * 0.015) as f32; }
                    self.foods.push(f);
                }
            }
        }
    }
    pub fn step(&mut self, _frame_dt: f64) {
        match self.compute_mode {
            ComputeMode::Cpu => self.step_cpu(),
            ComputeMode::GpuAccelerated => {
                // Below 45,000 combined entities, CPU L1/L2 cache + SoA advances Age fastest;
                // at 45,000–100,000+, offload broadphase, repulsion, and static food to GPU.
                if self.cells.len() + self.foods.len() < 20_000 {
                    self.sync_from_gpu();
                    if let Some(ref mut g) = self.gpu_compute {
                        g.abort_pending();
                    }
                    self.step_cpu();
                } else {
                    self.step_hybrid(SIM_DT);
                }
            }
        }
    }
    fn step_hybrid(&mut self, dt: f64) {
        self.sync_from_gpu();
        if !self.has_gpu_compute() { self.compute_mode = ComputeMode::Cpu; self.step_cpu(); return; }
        if !self.config.dish_radius.is_finite() || self.config.dish_radius <= 0.0 { self.config.dish_radius = DISH_RADIUS; }
        self.time += dt; self.step_climate_drift(dt);
        if self.config.light_dir_change.abs() > 1e-6 { self.config.sun_angle = Cell::wrap_angle(self.config.sun_angle + self.config.light_dir_change * dt); }
        self.spawn_ambient_food(dt); self.step_contamination();
        let cfg = self.config;
        let step_integrate = |c: &mut Cell| {
            c.update_radius_and_vitality(dt);
            if !cfg.cell_aging { c.age = c.age.min(0.55); } else if c.age > 240.0 { c.dead = true; }
            c.x += c.vx * dt; c.y += c.vy * dt; c.angle = Cell::wrap_angle(c.angle + c.ang_vel * dt);
            let d2 = c.x * c.x + c.y * c.y; let mr = (cfg.dish_radius - c.radius).max(0.0);
            if !d2.is_finite() { c.dead = true; }
            else if d2 > mr * mr {
                if cfg.kill_at_edge { c.dead = true; c.mass = 0.0; }
                else { let d = d2.sqrt().max(1e-6); let (nx, ny) = (c.x / d, c.y / d); c.x = nx * mr; c.y = ny * mr; let vn = c.vx * nx + c.vy * ny; if vn > 0.0 { c.vx -= 1.2 * vn * nx; c.vy -= 1.2 * vn * ny; } }
            }
        };
        if self.cells.len() < PAR_THRESHOLD {
            for c in &mut self.cells { step_integrate(c); }
        } else {
            self.cells.par_iter_mut().with_min_len(512).for_each(step_integrate);
        }
        self.remove_dead_cells();
        let scan = self.step_division_and_metabolism_scan(dt);
        self.remove_dead_cells();
        let zp = self.active_zone_physics;
        let hfg = zp.map_or(false, |z| z.food_gravity_mult.abs() > 1e-4 && self.config.gravity.abs() > 1e-6);
        let static_food_gpu = !self.config.mobile_food && !hfg && !self.foods.is_empty();
        if self.cells.is_empty() { self.scratch.hot.len = 0; self.step_food_and_eating(dt); return; }
        let submit_err = self.gpu_compute.as_mut().and_then(|g| g.submit_hybrid(&self.cells, &self.foods, dt, static_food_gpu).err());
        if let Some(e) = submit_err {
            eprintln!("GPU Compute submit failed ({}); falling back to CPU.", e);
            self.gpu_compute = None; self.gpu_adapter_name = "CPU Fallback".to_string(); self.compute_mode = ComputeMode::Cpu;
            let cr = &self.cells; self.cell_grid.clear_and_insert(cr.len(), |i| (cr[i].x, cr[i].y));
            self.scratch.hot.pack(&self.cells);
            self.step_food_and_eating(dt);
            if scan.has_food_sensors { let fr = &self.foods; self.food_grid.clear_and_insert(fr.len(), |i| (fr[i].x as f64, fr[i].y as f64)); }
            step_physics_with_zone(&mut self.cells, &self.foods, &self.cell_grid, &self.food_grid, dt, &self.config, self.time, &mut self.scratch, zp);
            self.apply_environment_deltas(dt); self.step_adhesin_and_signals(dt); self.remove_dead_cells(); return;
        }
        // Overlap CPU adhesin springs + selective grids + mobile food while GPU executes asynchronously;
        // collect_hybrid finishes in sync_from_gpu() on the next substep or end-of-frame sync.
        eval_adhesin_only(&mut self.cells, &mut self.scratch, dt);
        let mut built_grid = false;
        let need_zone_shade = zp.is_some() && self.config.light_amount > 1e-4 && scan.has_photocyte;
        let need_pre_grid = !static_food_gpu || scan.has_food_sensors || need_zone_shade || scan.has_contact_or_sensor;
        if need_pre_grid { let cr = &self.cells; self.cell_grid.clear_and_insert(cr.len(), |i| (cr[i].x, cr[i].y)); built_grid = true; }
        if !static_food_gpu {
            self.scratch.hot.pack(&self.cells);
            self.step_food_and_eating(dt);
            if scan.has_food_sensors { let fr = &self.foods; self.food_grid.clear_and_insert(fr.len(), |i| (fr[i].x as f64, fr[i].y as f64)); }
        }
        self.hybrid_pending = Some(HybridPending { dt, static_food_gpu, has_food_sensors: scan.has_food_sensors, built_grid, zone_physics: zp });
    }
    /// Exact Cell Lab simulation step (CellWorld.b() + CellWorld.a()).
    fn step_cpu(&mut self) {
        let dt = SIM_DT;
        self.time += dt;

        self.step_climate_drift(dt);

        if self.config.light_dir_change.abs() > 1e-6 {
            self.config.sun_angle = Cell::wrap_angle(self.config.sun_angle + self.config.light_dir_change * dt);
        }

        let cfg = self.config;

        // 1. Spawn ambient food (CellWorld.i(d2)) with lumpiness, lump size, coating, and mod food_spawn_zone.
        let food_mass = cfg.nutrient_size.max(0.01);
        let lump = cfg.nutrient_lumpiness.max(0.0);
        let lump_sz = cfg.nutrient_lump_size.clamp(0.01, 0.20);
        let coating = cfg.nutrient_coating.clamp(0.0, 1.0);
        let lambda = (((cfg.nutrient_rate * cfg.dish_radius * cfg.dish_radius) / food_mass) / (1.0 + lump)) * dt;
        let spawn_clusters = self.rng.next_poisson(lambda);
        let dr2 = cfg.dish_radius * cfg.dish_radius;
        let zone_phys = self.active_zone_physics;
        for _ in 0..spawn_clusters {
            if self.foods.len() >= cfg.max_foods {
                break;
            }
            let Some((cx, cy)) = self.random_point_in_dish_for_zone(cfg.dish_radius * 0.99, zone_phys) else {
                continue;
            };
            let cluster_n = if lump > 0.0 { 1 + self.rng.next_poisson(lump) } else { 1 };
            for _ in 0..cluster_n {
                if self.foods.len() >= cfg.max_foods {
                    break;
                }
                let (fx, fy) = if lump > 0.0 {
                    (cx + self.rng.next_gaussian() * lump_sz, cy + self.rng.next_gaussian() * lump_sz)
                } else {
                    (cx, cy)
                };
                if fx * fx + fy * fy < dr2 && Self::zone_allows_food(fy, zone_phys) {
                    let mut f = Food::new_coated(fx, fy, food_mass, coating);
                    if cfg.mobile_food {
                        f.vx = (self.rng.next_signed() * 0.015) as f32;
                        f.vy = (self.rng.next_signed() * 0.015) as f32;
                    }
                    self.foods.push(f);
                }
            }
        }

        // 1b. Throttled random contamination.
        self.step_contamination();

        // 2. Integrate positions, relax radii, handle exact 240h aging and dish boundary.
        let step_integrate_cpu = |cell: &mut Cell| {
            cell.update_radius_and_vitality(dt);
            if !cfg.cell_aging {
                cell.age = cell.age.min(0.55);
            } else if cell.age > 240.0 {
                cell.dead = true;
            }

            cell.x += cell.vx * dt;
            cell.y += cell.vy * dt;
            cell.angle = Cell::wrap_angle(cell.angle + cell.ang_vel * dt);

            let dist2 = cell.x * cell.x + cell.y * cell.y;
            let max_r = (cfg.dish_radius - cell.radius).max(0.0);
            if !dist2.is_finite() {
                cell.dead = true;
            } else if dist2 > max_r * max_r {
                if cfg.kill_at_edge {
                    cell.dead = true;
                    cell.mass = 0.0;
                } else {
                    let dist = dist2.sqrt().max(1e-6);
                    if dist > max_r {
                        let nx = cell.x / dist;
                        let ny = cell.y / dist;
                        cell.x = nx * max_r;
                        cell.y = ny * max_r;
                        let vn = cell.vx * nx + cell.vy * ny;
                        if vn > 0.0 {
                            cell.vx -= 1.2 * vn * nx;
                            cell.vy -= 1.2 * vn * ny;
                        }
                    }
                }
            }
        };
        if self.cells.len() < PAR_THRESHOLD {
            for cell in &mut self.cells { step_integrate_cpu(cell); }
        } else {
            self.cells.par_iter_mut().with_min_len(512).for_each(step_integrate_cpu);
        }

        // 3. Remove dead cells before division (edge-killed cells spawn zero food).
        self.remove_dead_cells();

        // 4. Cell division, daughter mutations, metabolism, thrust, muscles, stemocyte.
        let has_food_sensors = self.step_division_and_metabolism(dt);

        // 5. Cleanup any newborns or depleted cells killed in step 4.
        self.remove_dead_cells();

        // 6. Populate cell spatial hash and run parallel food decay/coating/transport/eating.
        let cells_ref = &self.cells;
        self.cell_grid.clear_and_insert(cells_ref.len(), |i| (cells_ref[i].x, cells_ref[i].y));
        self.scratch.hot.pack(&self.cells);
        self.step_food_and_eating(dt);

        // 6b. Only rebuild food spatial hash when living food-sensing Senseocyte/Stereocyte exist.
        if has_food_sensors {
            let foods_ref = &self.foods;
            self.food_grid.clear_and_insert(foods_ref.len(), |i| (foods_ref[i].x as f64, foods_ref[i].y as f64));
        }

        // 7. Parallel physics step (rayon).
        step_physics_with_zone(&mut self.cells, &self.foods, &self.cell_grid, &self.food_grid, dt, &self.config, self.time, &mut self.scratch, self.active_zone_physics);

        // 8. Photocyte light photosynthesis.
        self.apply_environment_deltas(dt);

        // 9. Single-pass fused parallel adhesin nutrient/nitrate sharing and S1-S4 signals.
        self.step_adhesin_and_signals(dt);

        // 10. Final dead cell cleanup.
        self.remove_dead_cells();
    }

    fn apply_environment_deltas(&mut self, dt: f64) {
        let cfg = self.config;
        if cfg.light_amount <= 1e-4 {
            return;
        }
        let dish_r = cfg.dish_radius.max(0.05);
        let z = cfg.light_range.clamp(0.1, 2.0);
        let z_eff = z.min(1.0);
        let boost = (z - 1.0).max(0.0);
        let (sun_sin, sun_cos) = cfg.sun_angle.sin_cos();
        let zone_phys = self.active_zone_physics;
        let deltas = &self.scratch.deltas;

        for (i, cell) in self.cells.iter_mut().enumerate() {
            if cell.dead || cell.cell_type != CellType::Photocyte {
                continue;
            }
            let mut light = if let Some(zp) = zone_phys.filter(|z| z.surface_light.is_some() || z.water_light_falloff.is_some()) {
                let surf_light = zp.surface_light.unwrap_or(1.0).clamp(0.0, 2.0);
                let falloff = zp.water_light_falloff.unwrap_or(0.0).clamp(0.0, 12.0);
                let y_up = -cell.y;
                let norm_depth = (zp.surface_y - y_up) / dish_r;
                let depth_factor = if norm_depth <= 0.0 || falloff <= 0.0 {
                    surf_light
                } else {
                    surf_light * (-norm_depth * falloff).exp()
                };
                cfg.light_amount * depth_factor
            } else {
                let px = cell.x / dish_r;
                let py = cell.y / dish_r;
                let r = (px * px + py * py).sqrt().min(1.0);
                let ds = 1.0 + (1.0 - z_eff) * (1.0 - r) / z_eff;
                let py_proj = sun_cos * px + sun_sin * py;
                let base_l = ((py_proj * (1.0 - z_eff) + z_eff) / (ds * ds)).max(0.0);
                base_l * (1.0 + 0.5 * boost) * cfg.light_amount
            };
            if zone_phys.is_some() {
                if let Some(d) = deltas.get(i) {
                    if d.shade_depth > 0.0 {
                        light *= (-(d.shade_depth as f64) * ZONE_SHADE_K).exp();
                    }
                }
            }
            let gain = 400.0 * light * cell.radius * cell.radius * dt;
            if gain.is_finite() {
                cell.mass = (cell.mass + gain).min(MAX_MASS);
            }
        }
    }

    fn step_division_and_metabolism(&mut self, dt: f64) -> bool {
        self.step_division_and_metabolism_inner(dt, true, dt).has_food_sensors
    }
    fn step_division_and_metabolism_scan(&mut self, dt: f64) -> StepCellFlags {
        self.step_division_and_metabolism_inner(dt, true, dt)
    }
    fn step_division_and_metabolism_inner(&mut self, dt: f64, apply_metabolism: bool, post_dt: f64) -> StepCellFlags {
        let initial_len = self.cells.len();
        let max_cells = self.config.max_cells;

        let rad = self.config.radiation;
        let only_point = self.only_point_mutations;
        let allowed_types = self.config.allowed_cell_types;
        let smart_evo = self.smart_evolution;
        let track_muts = self.track_mutations;
        let mut_prob = (rad * 10.0).clamp(0.0, 1.0);
        let tweaks = if rad <= 0.0045 {
            1
        } else {
            ((rad / 0.015).round() as usize).clamp(2, 6)
        };
        let mut mut_budget = 48usize;

        let mut i = 0usize;

        while i < initial_len && i < self.cells.len() {
            self.cells[i].try_differentiate_stemocyte();

            let can_split = {
                let c = &self.cells[i];
                let m = &c.genome.modes[c.mode_idx.min(MAX_MODES - 1)];
                let split_thresh = m.split_mass;
                let eff_mass = if c.cell_type == CellType::Lipocyte {
                    0.072 + ((c.mass - 0.072) / 2.088) * 0.288
                } else {
                    c.mass
                };
                !c.dead
                    && c.cell_type != CellType::Gamete
                    && c.mass > split_thresh
                    && eff_mass > split_thresh
                    && c.age > 0.5
                    && c.prev_bond_count <= m.max_connections.min(MAX_BONDS)
                    && c.nitrate > 0.2
                    && self.cells.len() < max_cells
            };

            if can_split {
                let parent_idx = i;
                let child2_idx = self.cells.len();
                let child2_id = self.alloc_cell_id();
                let parent_mode_idx = self.cells[parent_idx].mode_idx.min(MAX_MODES - 1);
                let mode = self.cells[parent_idx].genome.modes[parent_mode_idx];
                let c1_mode_idx = mode.child1_mode.min(MAX_MODES - 1);
                let c2_mode_idx = mode.child2_mode.min(MAX_MODES - 1);

                let mut child2 = self.cells[parent_idx].clone();
                child2.id = child2_id;
                let mut g1_mut_summary: Option<String> = None;
                let mut g2_mut_summary: Option<String> = None;

                // Apply copy-on-write radiation mutations exclusively to daughter genomes on division.
                if rad > 0.0 {
                    let parent_snap = if smart_evo || track_muts {
                        Some(Arc::clone(&child2.genome))
                    } else {
                        None
                    };

                    if mut_budget > 0 && self.rng.next_f64() < mut_prob {
                        mut_budget -= 1;
                        if smart_evo {
                            if let Some(ref base) = parent_snap {
                                if let Some((new_g, summary)) = smart_mutate_genome(
                                    base,
                                    &mut self.rng,
                                    only_point,
                                    &allowed_types,
                                    tweaks,
                                ) {
                                    self.cells[parent_idx].genome = new_g;
                                    if track_muts {
                                        g1_mut_summary = Some(summary);
                                    }
                                }
                            }
                        } else {
                            let g1 = Arc::make_mut(&mut self.cells[parent_idx].genome);
                            for _ in 0..tweaks {
                                g1.mutate(&mut self.rng, only_point, &allowed_types);
                            }
                            if track_muts {
                                if let Some(ref base) = parent_snap {
                                    g1_mut_summary = diff_genomes(base, g1);
                                }
                            }
                        }
                    }

                    if mut_budget > 0 && self.rng.next_f64() < mut_prob {
                        mut_budget -= 1;
                        if smart_evo {
                            if let Some(ref base) = parent_snap {
                                if let Some((new_g, summary)) = smart_mutate_genome(
                                    base,
                                    &mut self.rng,
                                    only_point,
                                    &allowed_types,
                                    tweaks,
                                ) {
                                    child2.genome = new_g;
                                    if track_muts {
                                        g2_mut_summary = Some(summary);
                                    }
                                }
                            }
                        } else {
                            let g2 = Arc::make_mut(&mut child2.genome);
                            for _ in 0..tweaks {
                                g2.mutate(&mut self.rng, only_point, &allowed_types);
                            }
                            if track_muts {
                                if let Some(ref base) = parent_snap {
                                    g2_mut_summary = diff_genomes(base, g2);
                                }
                            }
                        }
                    }
                }

                // Read daughter mode definitions after mutation so cell_type, mass caps and thrust stay consistent.
                let c1_mode = self.cells[parent_idx].genome.modes[c1_mode_idx];
                let c2_mode = child2.genome.modes[c2_mode_idx];
                let parent = &mut self.cells[parent_idx];

                parent.mutation_tick = 0;
                child2.mutation_tick = 0;

                let mirror_sign = if parent.mirror { -1.0 } else { 1.0 };
                let d6 = parent.angle;
                let d7 = d6 + mirror_sign * mode.split_angle;
                let d8 = parent.radius * 0.1;
                let (d_sin, d_cos) = d7.sin_cos();

                let jx1 = ((child2_idx + 1) as f64 * 10.34 + 43.0).sin() * 1e-7;
                let jy1 = ((child2_idx + 1) as f64 * 17.34 + 137.0).sin() * 1e-7;
                let jx2 = ((child2_idx + 1) as f64 * 12.34 + 13.4).sin() * 1e-7;
                let jy2 = ((child2_idx + 1) as f64 * 19.34 + 63.0).sin() * 1e-7;

                let px = parent.x;
                let py = parent.y;

                parent.x = px - (d_cos * d8 + jx1);
                parent.y = py - (d_sin * d8 + jy1);
                child2.x = px + (d_cos * d8 + jx2);
                child2.y = py + (d_sin * d8 + jy2);

                let total_mass = parent.mass;
                let ratio = mode.split_ratio.clamp(0.05, 0.95);
                let c1_max = if c1_mode.cell_type == CellType::Lipocyte { MAX_MASS * 6.0 } else { MAX_MASS };
                let c2_max = if c2_mode.cell_type == CellType::Lipocyte { MAX_MASS * 6.0 } else { MAX_MASS };

                let raw_child2_mass = (ratio * total_mass) - c2_mode.cell_type.cytoskeleton_mass() - ((c2_mode.stiffness - 1.0).max(0.0) * 0.054000005);
                let raw_parent_mass = ((1.0 - ratio) * total_mass) - c1_mode.cell_type.cytoskeleton_mass() - ((c1_mode.stiffness - 1.0).max(0.0) * 0.054000005);

                let child2_lethal = !raw_child2_mass.is_finite() || raw_child2_mass < MIN_MASS;
                let parent_lethal = !raw_parent_mass.is_finite() || raw_parent_mass < MIN_MASS;

                child2.mass = if raw_child2_mass.is_finite() { raw_child2_mass.clamp(0.0, c2_max) } else { 0.0 };
                parent.mass = if raw_parent_mass.is_finite() { raw_parent_mass.clamp(0.0, c1_max) } else { 0.0 };

                for k in 0..4 {
                    let s = parent.signals[k];
                    parent.signals[k] = (s * ratio + 1e-4).clamp(-1.0, 1.0);
                    child2.signals[k] = (s * (1.0 - ratio) + 1e-4).clamp(-1.0, 1.0);
                    parent.signal_targets[k] = 0.0;
                    child2.signal_targets[k] = 0.0;
                }

                child2.dna_damage = parent.dna_damage * ((1.0 - ratio) as f32);
                parent.dna_damage *= ratio as f32;
                child2.injury = parent.injury * ((1.0 - ratio) as f32);
                parent.injury *= ratio as f32;
                child2.nitrate = 0.5 * parent.nitrate;
                parent.nitrate *= 0.5;
                child2.age = 0.0;
                parent.age = 0.0;

                let mut telo_dead = false;
                if parent.telomeres != -1 {
                    parent.telomeres -= 1;
                    child2.telomeres -= 1;
                    if parent.telomeres <= 0 {
                        telo_dead = true;
                    }
                }

                let old_mirror = parent.mirror;
                parent.angle = Cell::wrap_angle(d7 + mirror_sign * mode.child1_angle);
                child2.angle = Cell::wrap_angle(d7 + mirror_sign * mode.child2_angle);
                parent.mirror = old_mirror != mode.child1_mirror;
                child2.mirror = old_mirror != mode.child2_mirror;
                parent.spin_angle += 1.0;
                child2.spin_angle -= 1.0;

                let old_bond_count = parent.bond_count.min(MAX_BONDS);
                let mut old_bonds = [AdhesinBond::default(); MAX_BONDS];
                old_bonds[..old_bond_count].copy_from_slice(&parent.bonds[..old_bond_count]);
                parent.bond_count = 0;
                child2.bond_count = 0;

                if telo_dead {
                    parent.dead = true;
                    child2.dead = true;
                }
                if parent_lethal {
                    parent.dead = true;
                }
                if child2_lethal {
                    child2.dead = true;
                }

                let parent_angle_after = parent.angle;
                let child2_angle_after = child2.angle;
                let parent_d = parent.radius;
                let child2_d = child2.radius;

                self.cells.push(child2);

                let n_cells = self.cells.len();
                for b in 0..old_bond_count {
                    let neighbor = old_bonds[b].partner;
                    if neighbor < n_cells && neighbor != parent_idx && neighbor != child2_idx {
                        let nb_count = self.cells[neighbor].bond_count.min(MAX_BONDS);
                        if let Some(slot) = (0..nb_count).find(|&s| self.cells[neighbor].bonds[s].partner == parent_idx) {
                            self.cells[neighbor].remove_bond_slot(slot);
                        }
                    }
                }

                if mode.keep_adhesin1 || mode.keep_adhesin2 {
                    let ratio_shift = 2.0 * (0.5 - ratio);
                    let mut i9: i32 = -1;
                    let mut i11: i32 = -1;
                    let mut i12: i32 = -1;
                    let mut i13: i32 = -1;
                    let mut d10 = -1.0_f64;
                    let mut d11 = 1.0_f64;
                    let mut d12 = 1.0_f64;
                    let mut d13 = -1.0_f64;

                    for b in 0..old_bond_count {
                        let ob = old_bonds[b];
                        let partner = ob.partner;
                        if partner >= n_cells || partner == parent_idx || partner == child2_idx {
                            continue;
                        }
                        let link_world = ob.angle1 + d6;
                        let d_cos2 = link_world.cos();
                        let d_sin2 = link_world.sin();
                        let d14 = ((d_cos * d_cos2) + (d_sin * d_sin2)) - ratio_shift;
                        if (-0.2..=0.2).contains(&d14) {
                            let d15 = ((self.cells[partner].x - px) * d_cos) + ((self.cells[partner].y - py) * d_sin);
                            if (d_cos2 * (-d_sin)) + (d_sin2 * d_cos) > 0.0 {
                                if d15 > d13 {
                                    d13 = d15;
                                    i13 = b as i32;
                                }
                                if d15 < d12 {
                                    d12 = d15;
                                    i12 = b as i32;
                                }
                            } else {
                                if d15 < d11 {
                                    d11 = d15;
                                    i11 = b as i32;
                                }
                                if d15 > d10 {
                                    d10 = d15;
                                    i9 = b as i32;
                                }
                            }
                        }
                    }

                    for b in 0..old_bond_count {
                        let ob = old_bonds[b];
                        let partner = ob.partner;
                        if partner >= n_cells || partner == parent_idx || partner == child2_idx {
                            continue;
                        }
                        let bi = b as i32;
                        let link_world = ob.angle1 + d6;
                        let d_cos3 = (link_world.cos() * d_cos + link_world.sin() * d_sin) - ratio_shift;

                        if mode.keep_adhesin2
                            && (d_cos3 > 0.2 || (d_cos3 > -0.2 && (bi == i13 || bi == i9)))
                            && self.cells[child2_idx].bond_count < MAX_BONDS
                            && self.cells[partner].bond_count < MAX_BONDS
                            && !self.cells[child2_idx].has_partner(partner)
                            && !self.cells[partner].has_partner(child2_idx)
                        {
                            let a1 = Cell::wrap_angle((ob.angle1 + d6) - child2_angle_after);
                            let a2 = ob.angle2;
                            let slot2 = self.cells[child2_idx].bond_count;
                            self.cells[child2_idx].bonds[slot2] = AdhesinBond {
                                partner,
                                is_birth_bond: ob.is_birth_bond,
                                angle1: a1,
                                angle2: a2,
                                stiffness: ob.stiffness,
                                length_offset: ob.length_offset,
                            };
                            self.cells[child2_idx].bond_count = slot2 + 1;

                            let slotp = self.cells[partner].bond_count;
                            self.cells[partner].bonds[slotp] = AdhesinBond {
                                partner: child2_idx,
                                is_birth_bond: ob.is_birth_bond,
                                angle1: a2,
                                angle2: a1,
                                stiffness: ob.stiffness,
                                length_offset: ob.length_offset,
                            };
                            self.cells[partner].bond_count = slotp + 1;
                        }

                        if mode.keep_adhesin1
                            && (d_cos3 < -0.2 || (d_cos3 < 0.2 && (bi == i12 || bi == i11)))
                            && self.cells[parent_idx].bond_count < MAX_BONDS
                            && self.cells[partner].bond_count < MAX_BONDS
                            && !self.cells[parent_idx].has_partner(partner)
                            && !self.cells[partner].has_partner(parent_idx)
                        {
                            let a1 = Cell::wrap_angle((ob.angle1 + d6) - parent_angle_after);
                            let a2 = ob.angle2;
                            let slot1 = self.cells[parent_idx].bond_count;
                            self.cells[parent_idx].bonds[slot1] = AdhesinBond {
                                partner,
                                is_birth_bond: ob.is_birth_bond,
                                angle1: a1,
                                angle2: a2,
                                stiffness: ob.stiffness,
                                length_offset: ob.length_offset,
                            };
                            self.cells[parent_idx].bond_count = slot1 + 1;

                            let slotp = self.cells[partner].bond_count;
                            self.cells[partner].bonds[slotp] = AdhesinBond {
                                partner: parent_idx,
                                is_birth_bond: ob.is_birth_bond,
                                angle1: a2,
                                angle2: a1,
                                stiffness: ob.stiffness,
                                length_offset: ob.length_offset,
                            };
                            self.cells[partner].bond_count = slotp + 1;
                        }
                    }
                }

                if mode.make_adhesin
                    && self.cells[parent_idx].bond_count < MAX_BONDS
                    && self.cells[child2_idx].bond_count < MAX_BONDS
                {
                    let a1 = Cell::wrap_angle(d7 - parent_angle_after);
                    let a2 = Cell::wrap_angle((PI + d7) - child2_angle_after);
                    let k = mode.adhesin_stiffness as f32;
                    let len_off = mode.adhesin_length as f32;

                    let s1 = self.cells[parent_idx].bond_count;
                    self.cells[parent_idx].bonds[s1] = AdhesinBond {
                        partner: child2_idx,
                        is_birth_bond: true,
                        angle1: a1,
                        angle2: a2,
                        stiffness: k,
                        length_offset: len_off,
                    };
                    self.cells[parent_idx].bond_count = s1 + 1;

                    let s2 = self.cells[child2_idx].bond_count;
                    self.cells[child2_idx].bonds[s2] = AdhesinBond {
                        partner: parent_idx,
                        is_birth_bond: true,
                        angle1: a2,
                        angle2: a1,
                        stiffness: k,
                        length_offset: len_off,
                    };
                    self.cells[child2_idx].bond_count = s2 + 1;
                }

                self.cells[parent_idx].mode_idx = c1_mode_idx;
                self.cells[child2_idx].mode_idx = c2_mode_idx;
                self.cells[parent_idx].cell_type = c1_mode.cell_type;
                self.cells[child2_idx].cell_type = c2_mode.cell_type;
                self.cells[parent_idx].swim_force_cache = c1_mode.swim_force;
                self.cells[child2_idx].swim_force_cache = c2_mode.swim_force;
                self.cells[parent_idx].radius = parent_d;
                self.cells[child2_idx].radius = child2_d;

                for idx in [parent_idx, child2_idx] {
                    if self.cells[idx].cell_type == CellType::Flagellocyte {
                        let bc = self.cells[idx].bond_count.min(MAX_BONDS);
                        for b in 0..bc {
                            if self.cells[idx].bonds[b].angle1.cos() < -0.8 {
                                self.cells[idx].dead = true;
                            }
                        }
                    }
                    if !self.cells[idx].mass.is_finite() || self.cells[idx].mass < MIN_MASS {
                        self.cells[idx].dead = true;
                    }
                }

                if !self.cells[child2_idx].dead || !self.cells[parent_idx].dead {
                    self.split_occurred_since_poll = true;
                }
                if self.record_code_divide_events
                    && !self.cells[child2_idx].dead
                    && self.pending_divide_events.len() < 256
                {
                    self.pending_divide_events
                        .push(cell_to_lua_snapshot(&self.cells[child2_idx]));
                }

                if let Some(summary) = g1_mut_summary {
                    let (id, x, y) = {
                        let c = &self.cells[parent_idx];
                        (c.id, c.x, c.y)
                    };
                    self.push_mutation_event(MutationEvent {
                        cell_id: id,
                        x,
                        y,
                        sim_time: self.time,
                        real_age_sec: 0.0,
                        summary,
                    });
                }
                if let Some(summary) = g2_mut_summary {
                    let (id, x, y) = {
                        let c = &self.cells[child2_idx];
                        (c.id, c.x, c.y)
                    };
                    self.push_mutation_event(MutationEvent {
                        cell_id: id,
                        x,
                        y,
                        sim_time: self.time,
                        real_age_sec: 0.0,
                        summary,
                    });
                }
            }

            i += 1;
        }

        let salinity = self.config.salinity;
        let nitrates = self.config.nitrates;
        let cells = &mut self.cells;
        let step_metab = |cell: &mut Cell, scan: &mut StepCellFlags| {
            if !cell.dead {
                if apply_metabolism {
                    cell.step_metabolism_and_thrust(dt, salinity, nitrates);
                    if !cell.mass.is_finite() || cell.mass < MIN_MASS { cell.mass = cell.mass.max(0.0); cell.dead = true; return; }
                } else {
                    let mode = &cell.genome.modes[cell.mode_idx.min(MAX_MODES - 1)];
                    cell.cell_type = mode.cell_type;
                    let ct = (8.0 * post_dt as f32).min(1.0); for ch in 0..3 { cell.color[ch] += (mode.color[ch] - cell.color[ch]) * ct; }
                    let dmg_t = (0.05 * post_dt as f32).min(1.0); cell.d_dna_damage -= cell.d_dna_damage * dmg_t; cell.dna_damage += (cell.d_dna_damage.min(10.0) - cell.dna_damage) * dmg_t;
                    if cell.cell_type == CellType::Nitrocyte { cell.nitrate = 1.0; } else if cell.nitrate < nitrates { cell.nitrate = (cell.nitrate + 1.2 * (nitrates - cell.nitrate) * post_dt).min(1.0); }
                    cell.swim_force_cache = if cell.cell_type == CellType::Flagellocyte { mode.eval_swim_force(&cell.signal_inputs()) } else { mode.swim_force };
                    if !cell.mass.is_finite() || cell.mass < MIN_MASS || cell.dna_damage > 1.0 || cell.injury > 1.0 { cell.mass = cell.mass.max(0.0); cell.dead = true; return; }
                }

                if cell.cell_type == CellType::Photocyte {
                    scan.has_photocyte = true;
                } else if matches!(cell.cell_type, CellType::Senseocyte | CellType::Stereocyte | CellType::Devorocyte | CellType::Glueocyte | CellType::Virocyte | CellType::Secrocyte | CellType::Ciliocyte | CellType::Gamete) {
                    scan.has_contact_or_sensor = true;
                    if !scan.has_food_sensors && (cell.cell_type == CellType::Senseocyte || cell.cell_type == CellType::Stereocyte) {
                        let m = &cell.genome.modes[cell.mode_idx.min(MAX_MODES - 1)];
                        if (m.sense_type == 1 || m.sense_type == 2) && m.sense_amount.abs() >= 1e-4 {
                            scan.has_food_sensors = true;
                        }
                    }
                }
            }
        };

        if cells.len() < PAR_THRESHOLD {
            let mut scan = StepCellFlags::default();
            for cell in cells.iter_mut() { step_metab(cell, &mut scan); }
            scan
        } else {
            cells
                .par_chunks_mut(512)
                .map(|chunk| {
                    let mut local = StepCellFlags::default();
                    for cell in chunk { step_metab(cell, &mut local); }
                    local
                })
                .reduce(StepCellFlags::default, |a, b| StepCellFlags {
                    has_food_sensors: a.has_food_sensors || b.has_food_sensors,
                    has_photocyte: a.has_photocyte || b.has_photocyte,
                    has_contact_or_sensor: a.has_contact_or_sensor || b.has_contact_or_sensor,
                })
        }
    }

    /// Food decay, Lipase coating stripping, Ciliocyte conveyor drift, and eating lookup
    /// (sequential when n_foods < PAR_THRESHOLD to avoid rayon spin-wait overhead).
    fn step_food_and_eating(&mut self, dt: f64) {
        let n_foods = self.foods.len();
        if n_foods == 0 {
            return;
        }
        if self.food_eat_hits.len() < n_foods {
            self.food_eat_hits.resize(n_foods, -1);
        }

        let n_cells = self.cells.len();
        if self.scratch.hot.len != n_cells {
            self.scratch.hot.pack(&self.cells);
        }
        let mobile = self.config.mobile_food;
        let viscosity = self.config.viscosity;
        let gravity = self.config.gravity;
        let zone_phys = self.active_zone_physics;
        let has_food_grav = zone_phys.map_or(false, |z| z.food_gravity_mult.abs() > 1e-4 && gravity.abs() > 1e-6);
        let static_food = !mobile && !has_food_grav;
        let decay = if static_food {
            self.static_food_decay_tick = self.static_food_decay_tick.wrapping_add(1) & 3;
            if self.static_food_decay_tick == 0 { (FOOD_DECAY_RATE * 4.0 * dt) as f32 } else { 0.0_f32 }
        } else {
            (FOOD_DECAY_RATE * dt) as f32
        };
        if static_food && decay == 0.0 {
            let any_eater_or_lipase = self.scratch.hot.flags[..n_cells]
                .iter()
                .any(|&fl| (fl & HOT_FLAG_DEAD) == 0 && (fl & (HOT_FLAG_PHAGO_HUNGRY | HOT_FLAG_LIPASE_SEC)) != 0);
            if !any_eater_or_lipase {
                return;
            }
        }
        let kill_at_edge = self.config.kill_at_edge;
        let max_food_r = (self.config.dish_radius as f32 - FOOD_RADIUS as f32).max(0.0);
        let max_food_r2 = max_food_r * max_food_r;
        let dt_f32 = dt as f32;

        {
            let cells_ref: &[Cell] = &self.cells;
            let hot_ref: &HotCellCache = &self.scratch.hot;
            let grid = &self.cell_grid;
            let foods = &mut self.foods[..n_foods];
            let hits = &mut self.food_eat_hits[..n_foods];

            if n_foods < PAR_THRESHOLD {
                for (f, hit) in foods.iter_mut().zip(hits.iter_mut()) {
                    *hit = eval_single_food(
                        f, cells_ref, hot_ref, n_cells, grid, decay, mobile, has_food_grav, viscosity, gravity,
                        zone_phys, kill_at_edge, max_food_r, max_food_r2, dt, dt_f32,
                    );
                }
            } else {
                foods
                    .par_iter_mut()
                    .zip(hits.par_iter_mut())
                    .for_each(|(f, hit)| {
                        *hit = eval_single_food(
                            f, cells_ref, hot_ref, n_cells, grid, decay, mobile, has_food_grav, viscosity, gravity,
                            zone_phys, kill_at_edge, max_food_r, max_food_r2, dt, dt_f32,
                        );
                    });
            }
        }

        for fi in 0..n_foods {
            let ci = self.food_eat_hits[fi];
            if ci >= 0 && (ci as usize) < n_cells && self.foods[fi].mass > 0.0 {
                self.cells[ci as usize].eat_food(&mut self.foods[fi], dt);
            }
        }

        let mut i = 0usize;
        while i < self.foods.len() {
            if self.foods[i].mass <= 0.0 {
                self.foods.swap_remove(i);
            } else {
                i += 1;
            }
        }
    }

    /// Exact 1:1 port of `CellWorld.g(double d2)` (adhesin nutrient/nitrate sharing + 4-substep synchronous S1-S4 signal diffusion).
    /// Skips dormant cells via generation-stamped wavefront `active_signal_cells` and runs sequentially when n < PAR_THRESHOLD.
    fn step_adhesin_and_signals(&mut self, dt: f64) {
        let n = self.cells.len();
        if n == 0 {
            return;
        }
        if self.nutrient_deltas.len() < n {
            self.nutrient_deltas.resize(n, (0.0, 0.0, 0.0));
        }
        if self.signal_next.len() < n {
            self.signal_next.resize(n, [0.0; 4]);
        }
        if self.signal_active_gen.len() < n {
            self.signal_active_gen.resize(n, 0);
        }

        // 1. Adhesin nutrient & nitrate sharing (`CellWorld.g` lines 3748-3773)
        if n < PAR_THRESHOLD {
            for i in 0..n {
                self.nutrient_deltas[i] = eval_cell_nutrient_delta(&self.cells, i, n, dt);
            }
        } else {
            let cells_ref: &[Cell] = &self.cells;
            let out_nutrients = &mut self.nutrient_deltas[..n];
            out_nutrients.par_iter_mut().enumerate().for_each(|(i, nut_delta)| {
                *nut_delta = eval_cell_nutrient_delta(cells_ref, i, n, dt);
            });
        }

        for i in 0..n {
            let (dm, dn, dd) = self.nutrient_deltas[i];
            let cell = &mut self.cells[i];
            let max_m = cell.max_mass();
            let new_mass = cell.mass + dm;
            if !new_mass.is_finite() || new_mass < MIN_MASS {
                cell.mass = if new_mass.is_finite() { new_mass.max(0.0) } else { 0.0 };
                cell.dead = true;
            } else {
                cell.mass = new_mass.min(max_m);
            }
            cell.nitrate = (cell.nitrate + dn).clamp(0.0, 1.0);
            cell.d_dna_damage = (cell.d_dna_damage + dd).max(0.0);
            if cell.nitrate < 0.1 {
                cell.dead = true;
            }
        }

        // 2. Seed active signal cells (generation stamps avoid clearing 0..n each tick)
        if self.signal_gen >= u32::MAX - 3 {
            self.signal_active_gen.fill(0);
            self.signal_gen = 2;
        } else {
            self.signal_gen += 2;
        }
        let gen_active = self.signal_gen;
        let gen_expanded = gen_active + 1;

        self.active_signal_cells.clear();
        for i in 0..n {
            if self.cells[i].dead {
                // Dead cells keep their own signals unchanged, but live bonded non-Lipocyte
                // neighbors still read their signals during diffusion.
                if self.cells[i].cell_type != CellType::Lipocyte
                    && self.cells[i].signals.iter().any(|&v| v.abs() >= 1e-5)
                {
                    let bcount = self.cells[i].bond_count.min(MAX_BONDS);
                    for b in 0..bcount {
                        let j = self.cells[i].bonds[b].partner;
                        if j < n
                            && j != i
                            && !self.cells[j].dead
                            && self.cells[j].cell_type != CellType::Lipocyte
                            && self.signal_active_gen[j] < gen_active
                        {
                            self.signal_active_gen[j] = gen_active;
                            self.active_signal_cells.push(j);
                        }
                    }
                }
            } else if cell_has_active_signals(&self.cells[i])
                && self.signal_active_gen[i] < gen_active
            {
                self.signal_active_gen[i] = gen_active;
                self.active_signal_cells.push(i);
            }
        }

        if self.active_signal_cells.is_empty() {
            return;
        }

        // 3. 4 synchronous substeps of S1-S4 diffusion & Neurocyte evaluation (`CellWorld.g` lines 3774-3817)
        let h = 0.25 * dt;
        let mut needs_expand = true;
        for _ in 0..4 {
            if needs_expand && self.active_signal_cells.len() < n {
                let scan_len = self.active_signal_cells.len();
                let mut still_unexpanded = false;
                for idx in 0..scan_len {
                    let i = self.active_signal_cells[idx];
                    if self.signal_active_gen[i] != gen_active {
                        continue;
                    }
                    if self.cells[i].cell_type == CellType::Lipocyte {
                        self.signal_active_gen[i] = gen_expanded;
                        continue;
                    }
                    if !self.cells[i].signals.iter().any(|&v| v.abs() >= 1e-5) {
                        still_unexpanded = true;
                        continue;
                    }
                    self.signal_active_gen[i] = gen_expanded;
                    let bcount = self.cells[i].bond_count.min(MAX_BONDS);
                    for b in 0..bcount {
                        let j = self.cells[i].bonds[b].partner;
                        if j < n
                            && j != i
                            && !self.cells[j].dead
                            && self.cells[j].cell_type != CellType::Lipocyte
                            && self.signal_active_gen[j] < gen_active
                        {
                            self.signal_active_gen[j] = gen_active;
                            self.active_signal_cells.push(j);
                            still_unexpanded = true;
                        }
                    }
                }
                needs_expand = still_unexpanded;
            }

            let active_len = self.active_signal_cells.len();
            if n < PAR_THRESHOLD || active_len < PAR_THRESHOLD {
                for (idx, &i) in self.active_signal_cells.iter().enumerate() {
                    self.signal_next[idx] = eval_cell_signal_substep(&self.cells, i, n, h);
                }
            } else {
                let cells_ref: &[Cell] = &self.cells;
                let active_ref: &[usize] = &self.active_signal_cells;
                let out_signals = &mut self.signal_next[..active_len];
                out_signals
                    .par_iter_mut()
                    .zip(active_ref.par_iter())
                    .for_each(|(out_s, &i)| {
                        *out_s = eval_cell_signal_substep(cells_ref, i, n, h);
                    });
            }

            for (idx, &i) in self.active_signal_cells.iter().enumerate() {
                self.cells[i].signals = self.signal_next[idx];
            }
        }

        for &i in &self.active_signal_cells {
            self.cells[i].signal_targets = [0.0; 4];
        }
    }

    fn remove_dead_cells(&mut self) {
        let dr = self.config.dish_radius;
        let dr2 = dr * dr;
        let mut i = 0usize;
        while i < self.cells.len() {
            if !self.cells[i].dead {
                i += 1;
                continue;
            }

            if self.record_code_die_events && self.pending_die_events.len() < 256 {
                self.pending_die_events
                    .push(cell_to_lua_snapshot(&self.cells[i]));
            }

            let bx = self.cells[i].x;
            let by = self.cells[i].y;
            let bmass = self.cells[i].body_mass();
            let coat = if self.cells[i].cell_type == CellType::Lipocyte { 0.5 } else { 0.0 };
            if bx.is_finite()
                && by.is_finite()
                && bmass.is_finite()
                && bmass > 0.0
                && (bx * bx + by * by) < dr2
                && self.foods.len() < self.config.max_foods
            {
                self.foods.push(Food::new_coated(bx, by, 0.9 * bmass, coat));
            }

            let bcount = self.cells[i].bond_count.min(MAX_BONDS);
            for b in 0..bcount {
                let partner = self.cells[i].bonds[b].partner;
                if partner < self.cells.len() && partner != i {
                    let pb = self.cells[partner].bond_count.min(MAX_BONDS);
                    if let Some(slot) = (0..pb).find(|&s| self.cells[partner].bonds[s].partner == i) {
                        self.cells[partner].remove_bond_slot(slot);
                    }
                }
            }

            let last = self.cells.len() - 1;
            if i != last {
                let last_bcount = self.cells[last].bond_count.min(MAX_BONDS);
                for b in 0..last_bcount {
                    let partner = self.cells[last].bonds[b].partner;
                    if partner < self.cells.len() && partner != last && partner != i {
                        let pb = self.cells[partner].bond_count.min(MAX_BONDS);
                        for s in 0..pb {
                            if self.cells[partner].bonds[s].partner == last {
                                self.cells[partner].bonds[s].partner = i;
                            }
                        }
                    }
                }
            }

            self.cells.swap_remove(i);
        }
    }
}


#[inline]
fn cell_to_lua_snapshot(c: &Cell) -> LuaCellSnapshot {
    LuaCellSnapshot {
        id: c.id,
        x: c.x,
        y: c.y,
        vx: c.vx,
        vy: c.vy,
        radius: c.radius,
        mass: c.mass,
        nitrate: c.nitrate,
        age: c.age,
        angle: c.angle,
        mode: c.mode_idx,
        cell_type: c.cell_type.name(),
        color: c.color,
        bond_count: c.bond_count,
    }
}