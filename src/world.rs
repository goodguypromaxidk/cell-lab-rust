use std::collections::VecDeque;
use std::f64::consts::PI;
use std::sync::Arc;

use rayon::prelude::*;

use crate::cell::{AdhesinBond, BondRow, Cell, Food};
use crate::constants::*;
use crate::genome::{
    builtin_presets, CellType, Genome, Mode, SignalOutput, SignalParam, NUM_CELL_TYPES,
};
use crate::mods::{CellZonePhysics, LuaCellSnapshot, LuaConfigSnapshot, ModStepEffects, ModWorldContext};
use crate::gpu_compute::{
    ComputeMode, GpuBond, GpuComputeEngine, GpuFoodOut, GpuForceOut, GpuRenderOut, GpuResCell,
    GpuResFood, GpuResParams, RES_FLAG_DEAD, RES_FLAG_SLEEPING, RP_CAN_SPAWN, RP_CELL_AGING,
    RP_HAS_BONDS, RP_HAS_SIGNALS, RP_KILL_AT_EDGE, RP_MOBILE_FOOD, RP_USE_FRICTION,
    RP_ZONE_ACTIVE, RP_ZONE_LIGHT, RP_ZONE_WATER_DENSITY,
};
use crate::physics::{
    copy_viral_modes_cached, eval_adhesin_only, step_physics_hybrid_nobonds,
    step_physics_hybrid_nobonds_independent, step_physics_with_zone, viral_modes_match,
    HotCellCache, PhysicsScratch, HOT_FLAG_DEAD, HOT_FLAG_LIPASE_SEC, HOT_FLAG_PHAGO_HUNGRY,
    ZONE_SHADE_K,
};
use crate::spatial_grid::SpatialHashGrid;

#[derive(Clone, Copy, Default)]
struct StepCellFlags {
    has_food_sensors: bool,
    has_cell_sensors: bool,
    has_cilio_or_sensor: bool,
    has_photocyte: bool,
    has_contact_or_sensor: bool,
    has_dead: bool,
    has_bonds: bool,
    has_food_eater_or_lipase: bool,
}

#[derive(Clone, Copy, Debug)]
struct HybridPending {
    dt: f64,
    static_food_gpu: bool,
    has_food_sensors: bool,
    has_cell_sensors: bool,
    has_cilio_or_sensor: bool,
    has_contact_or_sensor: bool,
    built_grid: bool,
    zone_physics: Option<CellZonePhysics>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SyncTimings {
    pub collect_ms: f64,
    pub food_ms: f64,
    pub grid_ms: f64,
    pub phys_cpu_ms: f64,
    pub post_ms: f64,
    pub total_ms: f64,
    pub cpu_fallback_cells: usize,
}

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

const PAR_THRESHOLD: usize = 1024;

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
fn eval_cell_nutrient_delta_cached(
    cells_ref: &[Cell],
    bonds_ref: &[BondRow],
    share_cache: &[(f64, f64)],
    i: usize,
    n: usize,
    dt: f64,
) -> (f64, f64, f32) {
    let ci = &cells_ref[i];
    let bcount = ci.bond_count.min(MAX_BONDS);
    if bcount == 0 {
        return (0.0, 0.0, 0.0);
    }
    let row = &bonds_ref[i];
    let (prio_i, share_i) = share_cache[i];
    let nit_i = ci.nitrate;
    let dmg_i = ci.d_dna_damage;
    let dt_f32 = dt as f32;
    let mut dm = 0.0;
    let mut dn = 0.0;
    let mut dd = 0.0_f32;
    for b in 0..bcount {
        let j = row[b].partner as usize;
        if j >= n || j == i {
            continue;
        }
        let cj = &cells_ref[j];
        let (prio_j, share_j) = share_cache[j];
        let flow_m = ((prio_j * share_i) - (share_j * prio_i)).clamp(-0.1, 0.1);
        let flow_n = (nit_i - cj.nitrate).clamp(-0.6, 0.6);
        dm -= flow_m * dt;
        dn -= flow_n * dt;
        dd += (cj.d_dna_damage - dmg_i) * 3.0 * dt_f32;
    }
    (dm, dn, dd)
}

#[inline]
fn eval_cell_signal_substep(
    cells_ref: &[Cell],
    bonds_ref: &[BondRow],
    i: usize,
    n: usize,
    h: f64,
) -> [f64; 4] {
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

    if can_diffuse_i && bcount > 0 {
        let row = &bonds_ref[i];
        for b in 0..bcount {
            let j = row[b].partner as usize;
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
        let extra = ci.extra_signals.as_deref();
        for o in &mode.neuro_outputs {
            let raw = if o.eq_type == 0 {
                o.b as f64
            } else {
                let x = crate::genome::eval_source_value(o.source as usize, &inputs, extra);
                if o.eq_type == 1 {
                    x * (o.a as f64) + (o.b as f64)
                } else if x < (o.c as f64) {
                    o.a as f64
                } else {
                    o.b as f64
                }
            };
            rate[o.channel.min(3) as usize] += raw.clamp(-1.0, 1.0) * 20.0;
        }
    }

    let mut out_s = [0.0; 4];
    for k in 0..4 {
        let d6 = (rate[k] - (ci.signals[k] * 5.0)).clamp(-20.0, 20.0);
        out_s[k] = (ci.signals[k] + d6 * h).clamp(-1.0, 1.0);
    }
    out_s
}

#[inline]
fn eval_cell_signal_substep_buf(
    cells_ref: &[Cell],
    bonds_ref: &[BondRow],
    sig_buf: &[[f64; 4]],
    i: usize,
    n: usize,
    h: f64,
) -> [f64; 4] {
    let ci = &cells_ref[i];
    let s_i = sig_buf[i];
    let bcount = ci.bond_count.min(MAX_BONDS);
    if ci.dead || bcount == 0 {
        return s_i;
    }
    let can_diffuse_i = ci.cell_type != CellType::Lipocyte;
    let mut rate = if ci.cell_type == CellType::Neurocyte { [0.0; 4] } else { ci.signal_targets };
    if can_diffuse_i {
        let row = &bonds_ref[i];
        for b in 0..bcount {
            let j = row[b].partner as usize;
            if j >= n || j == i { continue; }
            if cells_ref[j].cell_type != CellType::Lipocyte {
                let s_j = sig_buf[j];
                for k in 0..4 { rate[k] += (s_j[k] - s_i[k]) * 5.0; }
            }
        }
    }
    if ci.cell_type == CellType::Neurocyte {
        let mode = &ci.genome.modes[ci.mode_idx.min(MAX_MODES - 1)];
        let inputs = [
            s_i[0], s_i[1], s_i[2], s_i[3],
            (ci.body_mass() / MAX_MASS).clamp(0.0, 1.0),
            (ci.age * (1.0 / 240.0)).clamp(0.0, 2.0),
            ci.nitrate.clamp(0.0, 1.0),
            (bcount as f64) / (MAX_BONDS as f64),
        ];
        for o in &mode.neuro_outputs { rate[o.channel.min(3) as usize] += o.eval(&inputs); }
    }
    let mut out_s = [0.0; 4];
    for k in 0..4 {
        let d6 = (rate[k] - (s_i[k] * 5.0)).clamp(-20.0, 20.0);
        out_s[k] = (s_i[k] + d6 * h).clamp(-1.0, 1.0);
    }
    out_s
}

#[inline]
fn step_cell_metabolism_fast(cell: &mut Cell, dt: f64, salinity_scale: f64, nitrate_env: f64) {
    let mode = &cell.genome.modes[cell.mode_idx.min(MAX_MODES - 1)];
    let ctype = mode.cell_type;
    cell.cell_type = ctype;

    if cell.color != mode.color {
        let ct = (8.0 * dt as f32).min(1.0);
        for c in 0..3 {
            cell.color[c] += (mode.color[c] - cell.color[c]) * ct;
        }
    }

    if cell.d_dna_damage != 0.0 || cell.dna_damage != 0.0 {
        let dt32 = dt as f32;
        cell.d_dna_damage -= 0.05 * cell.d_dna_damage * dt32;
        cell.dna_damage += (cell.d_dna_damage.min(10.0) - cell.dna_damage) * 0.05 * dt32;
    }

    if cell.nitrate < nitrate_env {
        cell.nitrate = (cell.nitrate + 1.2 * (nitrate_env - cell.nitrate) * dt).min(1.0);
    }

    cell.d_lift = -cell.lift * 0.3;
    cell.age += dt;

    let max_phase = (20.0 * std::f64::consts::PI / TAIL_PHASE_TO_RAD) as f32;
    match ctype {
        CellType::Flagellocyte => {
            let thrust = if mode.swim_signal.eq_type == 0 {
                mode.swim_force.clamp(0.0, 1.0)
            } else if mode.swim_signal.source >= 8 && crate::constants::extended_limits_enabled() {
                let sig = cell.get_signal((mode.swim_signal.source - 4) as usize) as f32;
                let p = &mode.swim_signal;
                let norm = match p.eq_type {
                    1 => (p.a * sig + p.b).clamp(-1.0, 1.0),
                    2 => if sig < p.c { p.a } else { p.b },
                    _ => p.b,
                };
                (((norm + 1.0) * 0.5).clamp(0.0, 1.0)) as f64
            } else {
                let inputs = cell.signal_inputs();
                mode.eval_swim_force(&inputs)
            };
            cell.swim_force_cache = thrust;
            cell.mass -= thrust * (0.008 + thrust * 0.0409756) * dt;
            cell.tail_phase += (thrust * dt) as f32;
            if !cell.tail_phase.is_finite() {
                cell.tail_phase = 0.0;
            } else if cell.tail_phase > max_phase || cell.tail_phase < -max_phase {
                cell.tail_phase = cell.tail_phase.rem_euclid(max_phase);
            }
            let (sa, ca) = cell.angle.sin_cos();
            cell.fx += ca * thrust;
            cell.fy += sa * thrust;
        }
        CellType::Myocyte => {
            if dt > 0.0 {
                let (contract, bend, lift) = if mode.contract_signal.eq_type == 0
                    && mode.bend_signal.eq_type == 0
                    && mode.lift_signal.eq_type == 0
                {
                    let mirror_sign = if cell.mirror { -1.0 } else { 1.0 };
                    (
                        mode.myocyte_contract.clamp(-0.5, 0.5) as f32,
                        (mode.myocyte_bend.clamp(-1.0, 1.0) * mirror_sign) as f32,
                        mode.myocyte_lift.clamp(-1.0, 1.0) as f32,
                    )
                } else {
                    let inputs = cell.signal_inputs();
                    let extra = cell.extra_signals.as_deref();
                    let eval_p = |p: &crate::genome::SignalParam, lo: f64, hi: f64| -> f64 {
                        let raw = if p.eq_type == 0 {
                            p.b as f64
                        } else {
                            let x = crate::genome::eval_source_value(p.source as usize, &inputs, extra);
                            if p.eq_type == 1 { x * (p.a as f64) + (p.b as f64) }
                            else if x < (p.c as f64) { p.a as f64 }
                            else { p.b as f64 }
                        };
                        let norm = raw.clamp(-1.0, 1.0);
                        lo + (norm + 1.0) * 0.5 * (hi - lo)
                    };
                    let mirror_sign = if cell.mirror { -1.0 } else { 1.0 };
                    (
                        eval_p(&mode.contract_signal, -0.5, 0.5) as f32,
                        (eval_p(&mode.bend_signal, -1.0, 1.0) * mirror_sign) as f32,
                        eval_p(&mode.lift_signal, -1.0, 1.0) as f32,
                    )
                };
                let dc = contract - cell.myo_contract;
                let db = bend - cell.myo_bend;
                let dl = lift - cell.myo_lift;
                cell.mass -= (8.0e-5 / dt) * ((dc * dc + db * db + dl * dl) as f64);
                cell.myo_contract = contract;
                cell.myo_bend = bend;
                cell.myo_lift = lift;
            }
        }
        CellType::Nitrocyte => {
            cell.nitrate = 1.0;
        }
        CellType::Photocyte | CellType::Buoyocyte | CellType::Gamete => {
            if !cell.spin_vel.is_finite() {
                cell.spin_vel = 0.0;
            }
            if cell.ang_vel.is_finite() {
                let dv = cell.ang_vel - cell.spin_vel;
                let raw_step = dv * dv.abs() * dt;
                let step = if raw_step.is_finite() {
                    if dv >= 0.0 { raw_step.min(dv) } else { raw_step.max(dv) }
                } else {
                    dv
                };
                cell.spin_vel = (cell.spin_vel + step).clamp(-50.0, 50.0);
            } else {
                cell.spin_vel = 0.0;
            }
        }
        CellType::Ciliocyte => {
            let (cl_v, cr_v) = if mode.bend_signal.eq_type == 0 && mode.lift_signal.eq_type == 0 {
                (mode.cilia_left.clamp(-1.0, 1.0), mode.cilia_right.clamp(-1.0, 1.0))
            } else {
                let inputs = cell.signal_inputs();
                let extra = cell.extra_signals.as_deref();
                let eval_c = |p: &crate::genome::SignalParam| -> f64 {
                    let raw = if p.eq_type == 0 {
                        p.b as f64
                    } else {
                        let x = crate::genome::eval_source_value(p.source as usize, &inputs, extra);
                        if p.eq_type == 1 { x * (p.a as f64) + (p.b as f64) }
                        else if x < (p.c as f64) { p.a as f64 }
                        else { p.b as f64 }
                    };
                    raw.clamp(-1.0, 1.0)
                };
                (eval_c(&mode.bend_signal), eval_c(&mode.lift_signal))
            };
            let cl = cl_v * dt;
            let cr = cr_v * dt;
            cell.mass -= (cl.abs() + cr.abs()) * 0.001;
            cell.tail_phase += (cl * 0.3) as f32;
            cell.cilia_phase_r += (cr * 0.3) as f32;
            if !cell.tail_phase.is_finite() {
                cell.tail_phase = 0.0;
            } else if cell.tail_phase > max_phase || cell.tail_phase < -max_phase {
                cell.tail_phase = cell.tail_phase.rem_euclid(max_phase);
            }
            if !cell.cilia_phase_r.is_finite() {
                cell.cilia_phase_r = 0.0;
            } else if cell.cilia_phase_r > max_phase || cell.cilia_phase_r < -max_phase {
                cell.cilia_phase_r = cell.cilia_phase_r.rem_euclid(max_phase);
            }
        }
        CellType::Secrocyte => {
            if cell.nitrate > 0.25 {
                cell.nitrate = (cell.nitrate - 0.45 * dt).max(0.25);
            }
            if cell.nitrate >= 0.20 {
                cell.tail_phase += dt as f32;
                if !cell.tail_phase.is_finite() {
                    cell.tail_phase = 0.0;
                } else if cell.tail_phase > 1000.0 || cell.tail_phase < -1000.0 {
                    cell.tail_phase = cell.tail_phase.rem_euclid(1000.0);
                }
            }
        }
        _ => {
            cell.swim_force_cache = mode.swim_force;
        }
    }

    let basal = ctype.metabolism_u()
        * salinity_scale
        * 400.0
        * (cell.radius + 0.0075)
        * cell.radius
        * dt;
    cell.mass -= basal;
}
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
    if p.eq_type != c.eq_type { return; }
    if (c.a - p.a).abs() > 1e-6 { clamp_step_f32(p.a, &mut c.a, 0.6, -8.0, 8.0); }
    if (c.b - p.b).abs() > 1e-6 { clamp_step_f32(p.b, &mut c.b, 0.6, -8.0, 8.0); }
    if (c.c - p.c).abs() > 1e-6 { clamp_step_f32(p.c, &mut c.c, 0.6, -8.0, 8.0); }
}

#[inline]
fn clamp_signal_output_step(p: &SignalOutput, c: &mut SignalOutput) {
    if p.eq_type != c.eq_type { return; }
    let (lo, hi, step) = if c.eq_type == 0 { (-1.0, 1.0, 0.12) } else { (-8.0, 8.0, 0.6) };
    if (c.a - p.a).abs() > 1e-6 { clamp_step_f32(p.a, &mut c.a, 0.6, -8.0, 8.0); }
    if (c.b - p.b).abs() > 1e-6 { clamp_step_f32(p.b, &mut c.b, step, lo, hi); }
    if (c.c - p.c).abs() > 1e-6 { clamp_step_f32(p.c, &mut c.c, 0.6, -8.0, 8.0); }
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
        if !pm.active && !cm.active {
            continue;
        }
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
    for _ in 0..8 {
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

    for _ in 0..4 {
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
    pub bonds: Vec<BondRow>,
    pub foods: Vec<Food>,
    pub preset_genomes: [Arc<Genome>; 3],
    pub working_genome: Arc<Genome>,
    pub active_preset: usize,
    pub config: SubstrateConfig,
    pub only_point_mutations: bool,
    pub smart_evolution: bool,
    pub track_mutations: bool,
    pub show_mutation_text: bool,
    pub is_preview: bool,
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
    signal_ping: Vec<[f64; 4]>,
    active_signal_cells: Vec<usize>,
    signal_active_gen: Vec<u32>,
    signal_gen: u32,
    bonded_indices: Vec<usize>,
    dead_chunks: Vec<Vec<usize>>,
    dead_indices: Vec<usize>,
    dead_remap: Vec<u32>,
    split_chunks: Vec<Vec<usize>>,
    bonded_chunks: Vec<Vec<usize>>,
    signal_seed_chunks: Vec<Vec<usize>>,
    share_cache: Vec<(f64, f64)>,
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
    pub gpu_fallback_reason: Option<String>,
    pub gpu_pass_ran_since_poll: bool,
    pub last_sync_timings: SyncTimings,
    pub last_cull_ms: f64,
    pub last_div_ms: f64,
    pub last_sub_ms: f64,
    pub last_adh_ms: f64,
    resident_active: bool,
    res_has_bonds: bool,
    res_has_signals: bool,
    res_bond_stride: usize,
    res_dead_accum: usize,
    res_dead_food_accum: usize,
    res_ineligible_cooldown: u16,
    res_batch_streak: u16,
    res_thrash_level: u8,
    res_last_was_ev: bool,
    res_render_buf: Vec<GpuRenderOut>,
    res_pull_buf: Vec<GpuResCell>,
    res_bond_pull_buf: Vec<GpuBond>,
    res_food_pull_buf: Vec<GpuResFood>,
    res_free_food_slots: Vec<usize>,
    res_food_updates: Vec<(usize, Food)>,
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
            bonds: Vec::with_capacity(config.max_cells.min(8192).max(128)),
            foods: Vec::with_capacity(config.max_foods.min(8192).max(64)),
            preset_genomes: [p0, p1, p2],
            working_genome,
            active_preset: 1,
            config,
            is_preview: false,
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
            signal_ping: Vec::with_capacity(4096),
            active_signal_cells: Vec::with_capacity(4096),
            signal_active_gen: Vec::with_capacity(4096),
            signal_gen: 0,
            bonded_indices: Vec::with_capacity(4096),
            dead_chunks: Vec::new(),
            dead_indices: Vec::with_capacity(256),
            dead_remap: Vec::new(),
            split_chunks: Vec::new(),
            bonded_chunks: Vec::new(),
            signal_seed_chunks: Vec::new(),
            share_cache: Vec::with_capacity(4096),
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
            gpu_fallback_reason: None,
            gpu_pass_ran_since_poll: false,
            last_sync_timings: SyncTimings::default(),
            last_cull_ms: 0.0,
            last_div_ms: 0.0,
            last_sub_ms: 0.0,
            last_adh_ms: 0.0,
            resident_active: false,
            res_has_bonds: false,
            res_has_signals: false,
            res_bond_stride: 1,
            res_dead_accum: 0,
            res_dead_food_accum: 0,
            res_ineligible_cooldown: 0,
            res_batch_streak: 0,
            res_thrash_level: 0,
            res_last_was_ev: false,
            res_render_buf: Vec::new(),
            res_pull_buf: Vec::new(),
            res_bond_pull_buf: Vec::new(),
            res_food_pull_buf: Vec::new(),
            res_free_food_slots: Vec::new(),
            res_food_updates: Vec::new(),
        }
    }

    #[inline]
    pub fn has_any_smart_or_injured_cell(&self) -> bool {
        self.cells.iter().any(|c| {
            !c.dead
                && (matches!(
                    c.cell_type,
                    CellType::Neurocyte | CellType::Senseocyte | CellType::Stereocyte
                ) || c.injury > 0.05)
        })
    }

    pub fn build_mod_context(&self, include_cells: bool) -> ModWorldContext {
        self.build_mod_context_filtered(include_cells, false)
    }

    pub fn build_mod_context_filtered(&self, include_cells: bool, smart_only: bool) -> ModWorldContext {
        let cfg = &self.config;
        let cells = if include_cells {
            self.cells
                .iter()
                .filter(|c| {
                    !c.dead
                        && (!smart_only
                            || matches!(
                                c.cell_type,
                                CellType::Neurocyte | CellType::Senseocyte | CellType::Stereocyte
                            )
                            || c.injury > 0.05)
                })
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
        let has_work = fx.config_patch.is_some()
            || !fx.food_spawns.is_empty()
            || !fx.cell_mutations.is_empty();
        if !has_work {
            return;
        }
        // Only tear down GPU resident mode for structural changes (config, food, death, velocity).
        // Pure smart-cell signal/mass/injury tweaks keep resident batching alive.
        let needs_gpu_sync = !self.resident_active
            || fx.config_patch.is_some()
            || !fx.food_spawns.is_empty()
            || !fx.cell_mutations.is_empty();
        if needs_gpu_sync {
            self.sync_from_gpu();
        }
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
                    for i in 0..4 {
                        if let Some(sv) = m.signals[i] { c.signals[i] = sv.clamp(-10.0, 10.0); }
                    }
                    if let Some(inj) = m.injury { c.injury = inj.clamp(0.0, 10.0); }
                    if let Some(dna) = m.dna_damage { c.dna_damage = dna.clamp(0.0, 10.0); }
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

    #[inline]
    pub fn cell_index_by_id(&self, id: u64) -> Option<usize> {
        self.cells.iter().position(|c| !c.dead && c.id == id)
    }

    #[inline]
    pub fn cell_index_by_id_cached(&self, target: &mut Option<(u64, usize)>) -> Option<usize> {
        let (id, hint_idx) = (*target)?;
        if let Some(c) = self.cells.get(hint_idx) {
            if !c.dead && c.id == id {
                return Some(hint_idx);
            }
        }
        if let Some(idx) = self.cell_index_by_id(id) {
            *target = Some((id, idx));
            Some(idx)
        } else {
            None
        }
    }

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
        self.reset_gpu_state();
        self.config = config;
        self.cells.clear();
        self.bonds.clear();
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
        self.reset_gpu_state();
        self.cells.clear();
        self.bonds.clear();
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
        self.sync_from_gpu();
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
        self.sync_from_gpu();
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
        cell.age = 0.1;
        self.cells.push(cell);
        self.bonds.push([AdhesinBond::default(); MAX_BONDS]);
        self.inserted_cells += 1;
        true
    }

    pub fn boost_near(&mut self, x: f64, y: f64, radius: f64, mass_boost: f64) -> bool {
        self.sync_from_gpu();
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

    pub fn remove_cell(&mut self, idx: usize) {
        self.sync_from_gpu();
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
    pub fn is_resident_active(&self) -> bool { self.resident_active }
    fn invalidate_resident(&mut self) {
        self.resident_active = false;
        self.res_has_bonds = false;
        self.res_has_signals = false;
        self.res_dead_accum = 0;
        self.res_dead_food_accum = 0;
        self.res_ineligible_cooldown = 0;
        self.res_batch_streak = 0;
        self.res_thrash_level = 0;
        self.res_last_was_ev = false;
        self.res_free_food_slots.clear();
        self.res_food_updates.clear();
        if let Some(ref mut g) = self.gpu_compute { g.invalidate_resident(); }
    }
    pub fn sync_resident_to_cpu(&mut self) { self.sync_resident_to_cpu_ex(true, None); }
    fn sync_resident_to_cpu_ex(&mut self, pull_foods: bool, pending_events: Option<&[[u32; 2]]>) {
        if !self.resident_active { return; }
        let pull_err = self.gpu_compute.as_mut().and_then(|g| {
            g.pull_resident(&mut self.res_pull_buf, &mut self.res_bond_pull_buf, &mut self.res_food_pull_buf, pull_foods).err()
        });
        let had_bonds = self.res_has_bonds;
        self.resident_active = false; self.res_has_bonds = false; self.res_has_signals = false;
        self.res_dead_accum = 0; self.res_dead_food_accum = 0;
        if let Some(e) = pull_err {
            eprintln!("GPU Resident pull failed ({}); falling back to CPU.", e);
            self.gpu_fallback_reason = Some(e); self.gpu_compute = None;
            self.gpu_adapter_name = "CPU Fallback".to_string(); self.compute_mode = ComputeMode::Cpu;
            return;
        }
        let n = self.cells.len();
        let any_dead = if self.res_pull_buf.len() == n {
            let pull_ref: &[GpuResCell] = &self.res_pull_buf;
            let apply_one = |(c, rc): (&mut Cell, &GpuResCell)| -> bool {
                c.x = rc.x as f64; c.y = rc.y as f64; c.vx = rc.vx as f64; c.vy = rc.vy as f64;
                c.angle = rc.angle as f64; c.ang_vel = rc.ang_vel as f64;
                c.spin_angle = rc.spin_angle as f64; c.spin_vel = rc.spin_vel as f64;
                c.radius = rc.radius as f64; c.mass = rc.mass as f64; c.nitrate = rc.nitrate as f64; c.age = rc.age as f64;
                c.dna_damage = rc.dna_damage; c.d_dna_damage = rc.d_dna_damage; c.injury = rc.injury; c.tail_phase = rc.tail_phase;
                c.signals = [rc.s0 as f64, rc.s1 as f64, rc.s2 as f64, rc.s3 as f64];
                c.lift = rc.lift as f64; c.d_lift = rc.d_lift as f64; c.color = [rc.cr, rc.cg, rc.cb];
                let bc = (rc.bond_count as usize).min(MAX_BONDS);
                c.bond_count = bc; c.prev_bond_count = bc;
                c.dead = (rc.flags & RES_FLAG_DEAD) != 0; c.sleeping = (rc.flags & RES_FLAG_SLEEPING) != 0;
                c.fx = 0.0; c.fy = 0.0; c.torque = 0.0;
                c.dead
            };
            if n < PAR_THRESHOLD {
                let mut d = false;
                for item in self.cells.iter_mut().zip(pull_ref.iter()) { d |= apply_one(item); }
                d
            } else {
                self.cells.par_iter_mut().zip(pull_ref.par_iter()).with_min_len(2048).map(apply_one).reduce(|| false, |a, b| a || b)
            }
        } else { false };
        let bstride = self.res_bond_stride.max(1);
        if had_bonds && self.res_pull_buf.len() == n && !self.res_bond_pull_buf.is_empty() && self.res_bond_pull_buf.len() >= n * bstride {
            let bond_pull_ref: &[GpuBond] = &self.res_bond_pull_buf;
            let apply_brow = |(i, (c, row)): (usize, (&mut Cell, &mut BondRow))| {
                let bc = c.bond_count.min(bstride);
                if bc == 0 { return; }
                let src = &bond_pull_ref[i * bstride..i * bstride + bc];
                let mut out_b = 0usize;
                for b in 0..bc {
                    let gb = src[b];
                    if gb.partner == u32::MAX || gb.partner as usize >= n || gb.partner as usize == i { continue; }
                    row[out_b] = AdhesinBond { partner: gb.partner, is_birth_bond: (gb.flags & 1) != 0, angle1: gb.angle1, angle2: gb.angle2, stiffness: gb.stiffness, length_offset: gb.length_offset };
                    out_b += 1;
                }
                for b in out_b..MAX_BONDS { row[b] = AdhesinBond::default(); }
                c.bond_count = out_b; c.prev_bond_count = out_b;
            };
            if n < 1024 {
                for item in self.cells.iter_mut().zip(self.bonds.iter_mut()).enumerate() { apply_brow(item); }
            } else {
                self.cells.par_iter_mut().zip(self.bonds.par_iter_mut()).enumerate().with_min_len(256).for_each(apply_brow);
            }
            for i in 0..n {
                let mut b = 0usize;
                while b < self.cells[i].bond_count.min(MAX_BONDS) {
                    let p = self.bonds[i][b].partner as usize;
                    let too_far = if p < n && p != i {
                        let (ci, cp) = (&self.cells[i], &self.cells[p]);
                        let d_max = ci.radius.max(cp.radius);
                        let max_c = ci.radius + cp.radius + 2.0 * d_max + 0.025;
                        let dx = cp.x - ci.x;
                        let dy = cp.y - ci.y;
                        dx * dx + dy * dy > max_c * max_c
                    } else {
                        false
                    };
                    if p >= n || p == i || too_far || !self.cells[p].has_partner(&self.bonds[p], i) {
                        self.cells[i].remove_bond_slot(&mut self.bonds[i], b);
                        if p < n && p != i {
                            let pb = self.cells[p].bond_count.min(MAX_BONDS);
                            if let Some(ps) = (0..pb).find(|&s| self.bonds[p][s].partner as usize == i) {
                                self.cells[p].remove_bond_slot(&mut self.bonds[p], ps);
                            }
                        }
                    } else { b += 1; }
                }
                self.cells[i].prev_bond_count = self.cells[i].bond_count;
            }
        }
        if pull_foods && !self.res_food_pull_buf.is_empty() {
            let pulled_len = self.res_food_pull_buf.len().min(self.foods.len());
            let fp_ref: &[GpuResFood] = &self.res_food_pull_buf[..pulled_len];
            let apply_f = |(f, gf): (&mut Food, &GpuResFood)| {
                f.x = gf.x; f.y = gf.y; f.vx = gf.vx; f.vy = gf.vy; f.mass = gf.mass; f.coating = gf.coating; f.toxicity = gf.toxicity;
            };
            if pulled_len < PAR_THRESHOLD {
                for item in self.foods[..pulled_len].iter_mut().zip(fp_ref.iter()) { apply_f(item); }
            } else {
                self.foods[..pulled_len].par_iter_mut().zip(fp_ref.par_iter()).with_min_len(1024).for_each(apply_f);
            }
            self.compact_dead_foods();
        }
        if let Some(evs) = pending_events {
            self.apply_res_contact_events(evs);
        }
        if any_dead { self.remove_dead_cells(); }
    }
    fn apply_res_contact_events(&mut self, events: &[[u32; 2]]) {
        let n = self.cells.len();
        for &[packed, b_u32] in events {
            let kind = packed >> 30;
            let a = (packed & 0x3FFF_FFFF) as usize;
            let b = b_u32 as usize;
            if a >= n || b >= n || a == b || self.cells[a].dead || self.cells[b].dead {
                continue;
            }
            match kind {
                1 => {
                    if self.cells[a].cell_type != CellType::Glueocyte
                        || Cell::is_keratinized(&self.cells, &self.bonds, a)
                        || Cell::is_keratinized(&self.cells, &self.bonds, b)
                        || self.cells[a].bond_count >= 5
                        || self.cells[b].bond_count >= MAX_BONDS
                        || self.cells[a].age < 0.1
                        || self.cells[b].age < 0.1
                        || self.cells[a].has_partner(&self.bonds[a], b)
                        || self.cells[b].has_partner(&self.bonds[b], a)
                    {
                        continue;
                    }
                    let dx = self.cells[b].x - self.cells[a].x;
                    let dy = self.cells[b].y - self.cells[a].y;
                    if dx * dx + dy * dy <= 1e-12 { continue; }
                    let world_angle = dy.atan2(dx);
                    let a1 = Cell::wrap_angle(world_angle - self.cells[a].angle);
                    let a2 = Cell::wrap_angle((world_angle + PI) - self.cells[b].angle);
                    let sa = self.cells[a].bond_count;
                    let sb = self.cells[b].bond_count;
                    self.bonds[a][sa] = AdhesinBond { partner: b as u32, is_birth_bond: false, angle1: a1 as f32, angle2: a2 as f32, stiffness: 0.5, length_offset: 0.0 };
                    self.cells[a].bond_count = sa + 1;
                    self.bonds[b][sb] = AdhesinBond { partner: a as u32, is_birth_bond: false, angle1: a2 as f32, angle2: a1 as f32, stiffness: 0.5, length_offset: 0.0 };
                    self.cells[b].bond_count = sb + 1;
                }
                2 => {
                    if self.cells[a].cell_type != CellType::Virocyte
                        || Cell::is_keratinized(&self.cells, &self.bonds, b)
                        || Arc::ptr_eq(&self.cells[a].genome, &self.cells[b].genome)
                    {
                        continue;
                    }
                    let copy_mode = self.cells[a].genome.modes[self.cells[a].mode_idx.min(MAX_MODES - 1)]
                        .copy_from_mode
                        .min(MAX_MODES - 1);
                    if !viral_modes_match(&self.cells[a].genome, &self.cells[b].genome, copy_mode) {
                        let src_g = Arc::clone(&self.cells[a].genome);
                        copy_viral_modes_cached(&src_g, &mut self.cells[b].genome, copy_mode);
                    }
                    self.cells[b].tag = match self.cells[b].tag {
                        0 => 3,
                        1 => 4,
                        2 => 5,
                        other => other,
                    };
                }
                3 => {
                    if self.cells[a].cell_type != CellType::Secrocyte
                        || self.cells[a].nitrate < 0.2
                        || self.cells[a].age <= 0.5
                        || self.cells[b].bond_count == 0
                    {
                        continue;
                    }
                    let sx = self.cells[a].x;
                    let sy = self.cells[a].y;
                    let sr = self.cells[a].radius;
                    let mut slot_b = 0usize;
                    while slot_b < self.cells[b].bond_count.min(MAX_BONDS) {
                        let partner = self.bonds[b][slot_b].partner as usize;
                        let should_break = if partner < n && partner != a {
                            let px = self.cells[partner].x;
                            let py = self.cells[partner].y;
                            let pr = self.cells[partner].radius;
                            let reach = sr + pr;
                            (sx - px) * (sx - px) + (sy - py) * (sy - py) <= reach * reach
                        } else {
                            false
                        };
                        if should_break {
                            self.cells[b].remove_bond_slot(&mut self.bonds[b], slot_b);
                            if partner < n {
                                let pb = self.cells[partner].bond_count.min(MAX_BONDS);
                                if let Some(pslot) = (0..pb).find(|&s| self.bonds[partner][s].partner as usize == b) {
                                    self.cells[partner].remove_bond_slot(&mut self.bonds[partner], pslot);
                                }
                            }
                        } else {
                            slot_b += 1;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    pub fn step_empty_dish_batch(&mut self, batch_k: usize) -> usize {
        if batch_k == 0 || !self.cells.is_empty() || self.config.mobile_food {
            return 0;
        }
        if self.hybrid_pending.is_some() {
            self.sync_from_gpu();
        }
        let total_dt = (batch_k as f64) * SIM_DT;
        self.time += total_dt;
        self.step_climate_drift(total_dt);
        if self.config.light_dir_change.abs() > 1e-6 {
            self.config.sun_angle = Cell::wrap_angle(self.config.sun_angle + self.config.light_dir_change * total_dt);
        }
        self.spawn_ambient_food(total_dt);
        let decay = (FOOD_DECAY_RATE * total_dt) as f32;
        if decay > 0.0 && !self.foods.is_empty() {
            let any_dead = if self.foods.len() < PAR_THRESHOLD {
                let mut d = false;
                for f in &mut self.foods {
                    f.mass -= decay;
                    if !f.mass.is_finite() || f.mass <= 0.0 { f.mass = 0.0; d = true; }
                }
                d
            } else {
                let dead_flag = std::sync::atomic::AtomicBool::new(false);
                self.foods.par_iter_mut().with_min_len(4096).for_each(|f| {
                    f.mass -= decay;
                    if !f.mass.is_finite() || f.mass <= 0.0 {
                        f.mass = 0.0;
                        dead_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                });
                dead_flag.load(std::sync::atomic::Ordering::Relaxed)
            };
            if any_dead {
                self.compact_dead_foods();
            }
        }
        if self.config.contaminate {
            for _ in 0..batch_k {
                self.step_contamination();
                if !self.cells.is_empty() { break; }
            }
        }
        batch_k
    }

    pub fn push_resident_cell_pos(&mut self, idx: usize) {
        if !self.resident_active || idx >= self.cells.len() { return; }
        let c = &self.cells[idx];
        if let Some(ref mut g) = self.gpu_compute {
            g.write_resident_cell_pos(idx, c.x as f32, c.y as f32, c.vx as f32, c.vy as f32);
        }
    }

    pub fn can_run_resident_batch(&self) -> bool {
        self.compute_mode == ComputeMode::GpuAccelerated
            && self.has_gpu_compute()
            && self.hybrid_pending.is_none()
            && (self.cells.len() >= 1_500 || (self.cells.len() >= 512 && self.foods.len() >= 12_000))
            && (!self.config.contaminate || self.cells.len() >= self.config.max_cells) // step_contamination is a no-op at max_cells
            && self.config.radiation <= 0.0
            && self.config.climate_era_hours == 0
            && !self.record_code_divide_events && !self.record_code_die_events
            && (self.resident_active || self.res_ineligible_cooldown == 0)
    }
    pub fn step_resident_batch(&mut self, batch_k: usize) -> usize {
        if batch_k == 0 || !self.can_run_resident_batch() { return 0; }
        let cfg = self.config;
        let batch_k = if cfg.light_dir_change.abs() > 0.05 { batch_k.min(2) } else { batch_k };
        let spawn_gap = (cfg.max_cells / 100).min(256);
        let can_spawn_res = self.cells.len() < cfg.max_cells.saturating_sub(spawn_gap);
        if !self.resident_active {
            let mut eligible = true;
            let mut any_dead = false;
            let mut any_split_ready = false;
            for c in &self.cells {
                if c.dead { any_dead = true; continue; }
                let m = &c.genome.modes[c.mode_idx.min(MAX_MODES - 1)];
                let ok_t = match c.cell_type {
                    CellType::Phagocyte | CellType::Photocyte | CellType::Lipocyte | CellType::Keratinocyte | CellType::Nitrocyte | CellType::Devorocyte => true,
                    CellType::Flagellocyte | CellType::Buoyocyte | CellType::Myocyte | CellType::Gamete => true,
                    CellType::Stemocyte => true,
                    CellType::Neurocyte => true,
                    CellType::Secrocyte => true,
                    CellType::Glueocyte | CellType::Virocyte => true,
                    CellType::Stereocyte | CellType::Senseocyte | CellType::Ciliocyte => true,
                };
                if !ok_t { eligible = false; break; }
                if can_spawn_res && c.cell_type != CellType::Gamete && c.age > 0.5 && c.nitrate > 0.2 {
                    let eff_m = if c.cell_type == CellType::Lipocyte { 0.072 + ((c.mass - 0.072) / 2.088) * 0.288 } else { c.mass };
                    if c.mass > m.split_mass && eff_m > m.split_mass && c.prev_bond_count <= m.max_connections.min(MAX_BONDS) {
                        any_split_ready = true; break;
                    }
                }
            }
            if any_dead { self.remove_dead_cells(); if self.cells.len() < 3_000 && !(self.cells.len() >= 512 && self.foods.len() >= 12_000) { return 0; } }
            if !eligible { self.res_ineligible_cooldown = 60; return 0; }
            if any_split_ready { self.res_thrash_level = self.res_thrash_level.saturating_add(1).min(3); self.res_ineligible_cooldown = (3u16 << self.res_thrash_level).min(24); return 0; }
            match self.gpu_compute.as_mut().unwrap().upload_resident(&self.cells, &self.bonds, &self.foods) {
                Ok((hb, hs, bs)) => { self.resident_active = true; self.res_has_bonds = hb; self.res_has_signals = hs; self.res_bond_stride = bs; self.res_dead_accum = 0; self.res_dead_food_accum = 0; self.res_batch_streak = 0; }
                Err(e) => {
                    eprintln!("GPU Resident upload failed ({}); falling back to CPU.", e);
                    self.gpu_fallback_reason = Some(e); self.gpu_compute = None;
                    self.gpu_adapter_name = "CPU Fallback".to_string(); self.compute_mode = ComputeMode::Cpu;
                    return 0;
                }
            }
        }
        if cfg.nutrient_rate > 0.0 {
            if self.foods.len() < cfg.max_foods {
                let old_fn = self.foods.len();
                for _ in 0..batch_k { if self.foods.len() >= cfg.max_foods { break; } self.spawn_ambient_food(SIM_DT); }
                if self.foods.len() > old_fn {
                    if let Err(e) = self.gpu_compute.as_mut().unwrap().append_resident_foods(&self.foods[old_fn..], old_fn) {
                        eprintln!("GPU Resident food append failed ({}); syncing to CPU.", e);
                        self.sync_resident_to_cpu(); self.res_ineligible_cooldown = 30; return 0;
                    }
                }
            } else if !self.res_free_food_slots.is_empty() {
                let food_mass = cfg.nutrient_size.max(0.01);
                let lump = cfg.nutrient_lumpiness.max(0.0);
                let lump_sz = cfg.nutrient_lump_size.clamp(0.01, 0.20);
                let coating = cfg.nutrient_coating.clamp(0.0, 1.0);
                let lambda = (((cfg.nutrient_rate * cfg.dish_radius * cfg.dish_radius) / food_mass) / (1.0 + lump)) * SIM_DT * (batch_k as f64);
                let clusters = self.rng.next_poisson(lambda);
                let dr2 = cfg.dish_radius * cfg.dish_radius;
                let zp = self.active_zone_physics;
                self.res_food_updates.clear();
                for _ in 0..clusters {
                    if self.res_free_food_slots.is_empty() { break; }
                    let Some((cx, cy)) = self.random_point_in_dish_for_zone(cfg.dish_radius * 0.99, zp) else { continue; };
                    let cn = if lump > 0.0 { 1 + self.rng.next_poisson(lump) } else { 1 };
                    for _ in 0..cn {
                        let Some(slot) = self.res_free_food_slots.pop() else { break; };
                        if slot >= self.foods.len() || self.foods[slot].mass > 0.0 { continue; }
                        let (fx, fy) = if lump > 0.0 { (cx + self.rng.next_gaussian() * lump_sz, cy + self.rng.next_gaussian() * lump_sz) } else { (cx, cy) };
                        if fx * fx + fy * fy < dr2 && Self::zone_allows_food(fy, zp) {
                            let mut f = Food::new_coated(fx, fy, food_mass, coating);
                            if cfg.mobile_food { f.vx = (self.rng.next_signed() * 0.015) as f32; f.vy = (self.rng.next_signed() * 0.015) as f32; }
                            self.foods[slot] = f;
                            self.res_food_updates.push((slot, f));
                            self.res_dead_food_accum = self.res_dead_food_accum.saturating_sub(1);
                        } else { self.res_free_food_slots.push(slot); }
                    }
                }
                if !self.res_food_updates.is_empty() {
                    if let Err(e) = self.gpu_compute.as_mut().unwrap().write_resident_food_slots(&self.res_food_updates) {
                        eprintln!("GPU Resident food slot write failed ({}); syncing to CPU.", e);
                        self.sync_resident_to_cpu(); self.res_ineligible_cooldown = 30; return 0;
                    }
                }
            }
        }
        let (sun_sin, sun_cos) = cfg.sun_angle.sin_cos();
        let mut pflags = 0u32;
        if cfg.kill_at_edge { pflags |= RP_KILL_AT_EDGE; }
        if cfg.cell_aging { pflags |= RP_CELL_AGING; }
        if can_spawn_res { pflags |= RP_CAN_SPAWN; }
        if cfg.static_friction > 1e-6 || cfg.dynamic_friction > 1e-6 { pflags |= RP_USE_FRICTION; }
        if cfg.mobile_food { pflags |= RP_MOBILE_FOOD; }
        if self.res_has_bonds { pflags |= RP_HAS_BONDS; }
        if self.res_has_signals { pflags |= RP_HAS_SIGNALS; }
        let params = GpuResParams {
            cell_count: self.cells.len() as u32, food_count: self.foods.len() as u32, grid_mask: 0, max_neighbor_checks: MAX_NEIGHBOR_CHECKS as u32,
            flags: pflags, dt: SIM_DT as f32, inv_cell_size: (1.0 / (2.2 * MAX_R)) as f32, dish_radius: cfg.dish_radius as f32,
            inv_dish_radius: (1.0 / cfg.dish_radius.max(0.05)) as f32, viscosity: cfg.viscosity as f32, gravity: cfg.gravity as f32,
            base_density: cfg.density as f32, density_gradient: cfg.density_gradient as f32, light_amount: cfg.light_amount as f32,
            light_range: cfg.light_range as f32, sun_cos: sun_cos as f32, sun_sin: sun_sin as f32, salinity: cfg.salinity as f32,
            nitrates: cfg.nitrates as f32, static_friction: cfg.static_friction.max(0.0) as f32, dynamic_friction: cfg.dynamic_friction.max(0.0) as f32,
            food_decay: (FOOD_DECAY_RATE * SIM_DT) as f32, max_food_r: (cfg.dish_radius as f32 - FOOD_RADIUS as f32).max(0.0), bond_stride: self.res_bond_stride.max(1) as u32,
            zone_surface_y: self.active_zone_physics.as_ref().map_or(0.0, |z| z.surface_y as f32),
            zone_air_density: self.active_zone_physics.as_ref().map_or(0.0, |z| z.air_density as f32),
            zone_air_viscosity: self.active_zone_physics.as_ref().map_or(0.0, |z| z.air_viscosity as f32),
            zone_air_gravity_mult: self.active_zone_physics.as_ref().map_or(0.0, |z| z.air_gravity_mult as f32),
            zone_water_density: self.active_zone_physics.as_ref().and_then(|z| z.water_density).map_or(0.0, |v| v as f32),
            zone_surface_light: self.active_zone_physics.as_ref().and_then(|z| if z.surface_light.is_some() || z.water_light_falloff.is_some() { Some(z.surface_light.unwrap_or(1.0).clamp(0.0, 2.0) as f32) } else { None }).unwrap_or(0.0),
            zone_water_light_falloff: self.active_zone_physics.as_ref().and_then(|z| if z.surface_light.is_some() || z.water_light_falloff.is_some() { Some(z.water_light_falloff.unwrap_or(0.0).clamp(0.0, 12.0) as f32) } else { None }).unwrap_or(0.0),
            zone_flags: self.active_zone_physics.as_ref().map_or(0, |z| {
                let mut f = RP_ZONE_ACTIVE;
                if z.water_density.is_some() { f |= RP_ZONE_WATER_DENSITY; }
                if z.surface_light.is_some() || z.water_light_falloff.is_some() { f |= RP_ZONE_LIGHT; }
                f
            }),
        };
        let mut res_events: Vec<[u32; 2]> = Vec::new();
        self.static_food_decay_tick = self.static_food_decay_tick.wrapping_add(1);
        let pull_foods = cfg.mobile_food || (self.static_food_decay_tick & 7) == 0;
        let (status_flags, dead_count, dead_food_count) = match self.gpu_compute.as_mut().unwrap().run_resident_batch(batch_k, params, &mut self.res_render_buf, &mut self.res_food_pull_buf, &mut res_events, pull_foods) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("GPU Resident batch failed ({}); falling back to CPU.", e);
                self.gpu_fallback_reason = Some(e); self.resident_active = false;
                self.res_has_bonds = false; self.res_has_signals = false; self.res_dead_accum = 0; self.res_dead_food_accum = 0;
                self.gpu_compute = None; self.gpu_adapter_name = "CPU Fallback".to_string(); self.compute_mode = ComputeMode::Cpu;
                return 0;
            }
        };
        self.gpu_pass_ran_since_poll = true; self.time += (batch_k as f64) * SIM_DT; if cfg.light_dir_change.abs() > 1e-6 { self.config.sun_angle = Cell::wrap_angle(self.config.sun_angle + cfg.light_dir_change * (batch_k as f64) * SIM_DT); }
        self.res_dead_accum = self.res_dead_accum.saturating_add(dead_count as usize);
        self.res_dead_food_accum = self.res_dead_food_accum.saturating_add(dead_food_count as usize);
        let split_ready = (status_flags & 2u32) != 0;
        let has_ev = !res_events.is_empty();
        let dead_thresh = (self.cells.len() / 20).clamp(256, 2500);
        if split_ready || has_ev || self.res_dead_accum >= dead_thresh {
            self.sync_resident_to_cpu_ex(true, if has_ev { Some(&res_events) } else { None });
            self.res_last_was_ev = has_ev;
            if self.res_batch_streak <= 2 {
                self.res_thrash_level = self.res_thrash_level.saturating_add(1).min(5);
                self.res_ineligible_cooldown = if has_ev {
                    (8u16 << self.res_thrash_level).min(180)
                } else {
                    (3u16 << self.res_thrash_level).min(24)
                };
            } else {
                self.res_thrash_level = 0;
                self.res_ineligible_cooldown = if has_ev { 12 } else { 4 };
            }
            self.res_batch_streak = 0;
            return batch_k;
        }
        if self.res_render_buf.len() == self.cells.len() {
            let ro_ref: &[GpuRenderOut] = &self.res_render_buf;
            let apply_ro = |(c, ro): (&mut Cell, &GpuRenderOut)| {
                if (ro.flags_rgb & 0x0100_0000u32) != 0 { c.dead = true; c.x = -1.0e6; c.y = -1.0e6; c.mass = 0.0; }
                else {
                    c.x = ro.x as f64; c.y = ro.y as f64; c.radius = ro.radius as f64; c.angle = ro.angle as f64; c.mass = ro.mass as f64;
                    c.tail_phase = ro.tail_phase;
                    c.color[0] = ((ro.flags_rgb & 255u32) as f32) * (1.0 / 255.0);
                    c.color[1] = (((ro.flags_rgb >> 8) & 255u32) as f32) * (1.0 / 255.0);
                    c.color[2] = (((ro.flags_rgb >> 16) & 255u32) as f32) * (1.0 / 255.0);
                }
            };
            if self.cells.len() < PAR_THRESHOLD { for item in self.cells.iter_mut().zip(ro_ref.iter()) { apply_ro(item); } }
            else { self.cells.par_iter_mut().zip(ro_ref.par_iter()).with_min_len(4096).for_each(apply_ro); }
        }
        if pull_foods && self.res_food_pull_buf.len() == self.foods.len() && !self.foods.is_empty() {
            let fp_ref: &[GpuResFood] = &self.res_food_pull_buf;
            let apply_f = |(f, gf): (&mut Food, &GpuResFood)| { f.x = gf.x; f.y = gf.y; f.vx = gf.vx; f.vy = gf.vy; f.mass = gf.mass; f.coating = gf.coating; f.toxicity = gf.toxicity; };
            if self.foods.len() < PAR_THRESHOLD { for item in self.foods.iter_mut().zip(fp_ref.iter()) { apply_f(item); } }
            else { self.foods.par_iter_mut().zip(fp_ref.par_iter()).with_min_len(4096).for_each(apply_f); }
            if self.foods.len() >= cfg.max_foods && cfg.nutrient_rate > 0.0 {
                self.res_free_food_slots.clear();
                for (fi, f) in self.foods.iter().enumerate() {
                    if f.mass <= 0.0 { self.res_free_food_slots.push(fi); if self.res_free_food_slots.len() >= 4096 { break; } }
                }
            }
            if self.res_free_food_slots.is_empty() && self.res_dead_food_accum >= (cfg.max_foods / 4).clamp(8192, 24_576) && self.foods.len() >= cfg.max_foods {
                self.compact_dead_foods();
                self.res_dead_food_accum = 0;
                self.res_free_food_slots.clear();
                if let Err(e) = self.gpu_compute.as_mut().unwrap().reupload_resident_foods(&self.foods) {
                    eprintln!("GPU Resident food compact failed ({}); syncing to CPU.", e);
                    self.sync_resident_to_cpu_ex(false, None);
                    self.res_ineligible_cooldown = 4;
                }
            }
        }
        self.res_batch_streak = self.res_batch_streak.saturating_add(1);
        if self.res_batch_streak >= 8 {
            self.res_thrash_level = 0;
        }
        batch_k
    }
    pub fn reset_gpu_state(&mut self) {
        self.hybrid_pending = None;
        self.invalidate_resident();
        if let Some(ref mut g) = self.gpu_compute {
            g.abort_pending();
        }
        self.hybrid_force_out.clear();
        self.hybrid_food_out.clear();
    }
    pub fn set_compute_mode(&mut self, mode: ComputeMode) -> bool {
        self.sync_resident_to_cpu();
        self.reset_gpu_state();
        self.gpu_fallback_reason = None;
        self.gpu_pass_ran_since_poll = false;
        if mode != ComputeMode::Cpu && !self.has_gpu_compute() { self.compute_mode = ComputeMode::Cpu; return false; }
        self.compute_mode = mode; true
    }
    pub fn sync_from_gpu(&mut self) {
        self.sync_resident_to_cpu();
        self.sync_hybrid_only();
    }
    pub fn sync_hybrid_only(&mut self) {
        let Some(p) = self.hybrid_pending.take() else { return; };
        let sync_t0 = std::time::Instant::now();
        let mut tm = SyncTimings::default();
        let (dt, zp) = (p.dt, p.zone_physics);

        let t_collect = std::time::Instant::now();
        let collect_err = self.gpu_compute.as_mut().and_then(|g| g.collect_hybrid(&mut self.hybrid_force_out, &mut self.hybrid_food_out).err());
        tm.collect_ms = t_collect.elapsed().as_secs_f64() * 1000.0;

        if let Some(e) = collect_err {
            eprintln!("GPU Compute collect failed ({}); falling back to CPU.", e);
            self.gpu_fallback_reason = Some(e);
            self.gpu_compute = None; self.gpu_adapter_name = "CPU Fallback".to_string(); self.compute_mode = ComputeMode::Cpu;
            tm.cpu_fallback_cells = self.cells.len();
            let t_grid = std::time::Instant::now();
            if !p.built_grid { let cr = &self.cells; self.cell_grid.clear_and_insert(cr.len(), |i| (cr[i].x, cr[i].y)); }
            self.scratch.hot.pack(&self.cells);
            tm.grid_ms += t_grid.elapsed().as_secs_f64() * 1000.0;
            let t_food = std::time::Instant::now();
            if p.static_food_gpu { self.step_food_and_eating(dt); }
            tm.food_ms += t_food.elapsed().as_secs_f64() * 1000.0;
            let t_grid2 = std::time::Instant::now();
            if p.has_food_sensors { let fr = &self.foods; self.food_grid.clear_and_insert(fr.len(), |i| (fr[i].x as f64, fr[i].y as f64)); }
            tm.grid_ms += t_grid2.elapsed().as_secs_f64() * 1000.0;
            let t_phys = std::time::Instant::now();
            step_physics_hybrid_nobonds(&mut self.cells, &mut self.bonds, &self.foods, &self.cell_grid, &self.food_grid, dt, &self.config, self.time, &mut self.scratch, zp, &[]);
            tm.phys_cpu_ms = t_phys.elapsed().as_secs_f64() * 1000.0;
        } else {
            let t_food = std::time::Instant::now();
            if p.static_food_gpu {
                if self.hybrid_food_out.len() == self.foods.len() {
                    let n_foods = self.foods.len();
                    let n_cells = self.cells.len();
                    let mut any_dead_food = false;
                    if n_foods < PAR_THRESHOLD {
                        for (fi, fo) in self.hybrid_food_out.iter().enumerate() {
                            let f = &mut self.foods[fi];
                            f.mass = fo.new_mass;
                            f.coating = fo.coating;
                            f.toxicity = fo.toxicity;
                            if fo.new_mass <= 0.0 {
                                any_dead_food = true;
                            } else if fo.eater_idx >= 0 && (fo.eater_idx as usize) < n_cells {
                                if self.cells[fo.eater_idx as usize].eat_food(f, dt) {
                                    any_dead_food = true;
                                }
                            }
                        }
                    } else {
                        if self.food_eat_hits.len() < n_foods {
                            self.food_eat_hits.resize(n_foods, -1);
                        }
                        const FOOD_CHUNK: usize = 2048;
                        any_dead_food = self.foods[..n_foods]
                            .par_chunks_mut(FOOD_CHUNK)
                            .zip(self.hybrid_food_out[..n_foods].par_chunks(FOOD_CHUNK))
                            .zip(self.food_eat_hits[..n_foods].par_chunks_mut(FOOD_CHUNK))
                            .map(|((fchunk, ochunk), hchunk)| {
                                let mut dead = false;
                                for ((f, fo), h) in fchunk.iter_mut().zip(ochunk.iter()).zip(hchunk.iter_mut()) {
                                    f.mass = fo.new_mass;
                                    f.coating = fo.coating;
                                    f.toxicity = fo.toxicity;
                                    if fo.new_mass <= 0.0 {
                                        dead = true;
                                        *h = -1;
                                    } else if fo.eater_idx >= 0 && (fo.eater_idx as usize) < n_cells {
                                        *h = fo.eater_idx;
                                    } else {
                                        *h = -1;
                                    }
                                }
                                dead
                            })
                            .reduce(|| false, |a, b| a || b);
                        for fi in 0..n_foods {
                            let ci = self.food_eat_hits[fi];
                            if ci >= 0 && (ci as usize) < n_cells {
                                if self.cells[ci as usize].eat_food(&mut self.foods[fi], dt) {
                                    any_dead_food = true;
                                }
                            }
                        }
                    }
                    if any_dead_food {
                        self.compact_dead_foods();
                    }
                } else {
                    if !p.built_grid { let cr = &self.cells; self.cell_grid.clear_and_insert(cr.len(), |i| (cr[i].x, cr[i].y)); }
                    self.scratch.hot.pack(&self.cells);
                    self.step_food_and_eating(dt);
                }
            }
            tm.food_ms = t_food.elapsed().as_secs_f64() * 1000.0;

            let t_grid = std::time::Instant::now();
            let forces_ok = self.hybrid_force_out.len() == self.cells.len();
            let cpu_fb = if forces_ok {
                if self.hybrid_force_out.len() < PAR_THRESHOLD {
                    self.hybrid_force_out.iter().filter(|fo| (fo.needs_cpu_contacts & 1) != 0).count()
                } else {
                    self.hybrid_force_out.par_iter().with_min_len(1024).filter(|fo| (fo.needs_cpu_contacts & 1) != 0).count()
                }
            } else {
                self.cells.len()
            };
            tm.cpu_fallback_cells = cpu_fb;
            let need_cpu = !forces_ok || cpu_fb > 0;
            let run_independent = forces_ok && cpu_fb == 0 && !p.has_cilio_or_sensor && zp.is_none();
            let need_cg = !p.built_grid && need_cpu;
            let need_fg = p.static_food_gpu && p.has_food_sensors;
            let need_hot = !run_independent;
            if need_cg || need_fg || need_hot {
                let cr = &self.cells;
                let fr = &self.foods;
                let cg = &mut self.cell_grid;
                let fg = &mut self.food_grid;
                let hot = &mut self.scratch.hot;
                rayon::join(
                    || {
                        if need_cg { cg.clear_and_insert(cr.len(), |i| (cr[i].x, cr[i].y)); }
                        if need_hot { hot.pack(cr); }
                    },
                    || {
                        if need_fg { fg.clear_and_insert(fr.len(), |i| (fr[i].x as f64, fr[i].y as f64)); }
                    },
                );
            }
            tm.grid_ms = t_grid.elapsed().as_secs_f64() * 1000.0;

            let t_phys = std::time::Instant::now();
            let forces_slice: &[GpuForceOut] = if forces_ok { &self.hybrid_force_out } else { &[] };
            if run_independent {
                step_physics_hybrid_nobonds_independent(&mut self.cells, dt, &self.config, forces_slice);
            } else {
                step_physics_hybrid_nobonds(&mut self.cells, &mut self.bonds, &self.foods, &self.cell_grid, &self.food_grid, dt, &self.config, self.time, &mut self.scratch, zp, forces_slice);
            }
            tm.phys_cpu_ms = t_phys.elapsed().as_secs_f64() * 1000.0;
        }

        let t_post = std::time::Instant::now();
        self.apply_environment_deltas(dt);
        if self.step_adhesin_and_signals(dt) {
            self.remove_dead_at_collected();
        }
        tm.post_ms = t_post.elapsed().as_secs_f64() * 1000.0;
        tm.total_ms = sync_t0.elapsed().as_secs_f64() * 1000.0;
        self.last_sync_timings = tm;
    }
    #[inline]
    fn compact_dead_foods(&mut self) {
        let mut i = 0usize;
        while i < self.foods.len() {
            if self.foods[i].mass > 0.0 { i += 1; } else { self.foods.swap_remove(i); }
        }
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
        if self.resident_active {
            self.sync_resident_to_cpu();
        }
        if self.res_ineligible_cooldown > 0 {
            let spawn_gap = (self.config.max_cells / 100).min(256);
            if !self.res_last_was_ev && self.cells.len() >= self.config.max_cells.saturating_sub(spawn_gap) {
                self.res_ineligible_cooldown = 0;
                self.res_thrash_level = 0;
            } else {
                self.res_ineligible_cooldown -= 1;
            }
        }
        match self.compute_mode {
            ComputeMode::Cpu => self.step_cpu(),
            ComputeMode::GpuAccelerated => {
                let cn = self.cells.len();
                let total = cn + self.foods.len();
                let use_gpu = if self.hybrid_pending.is_some() {
                    cn >= 64 && total >= 6_000
                } else {
                    cn >= 128 && total >= 8_000
                };
                if !use_gpu {
                    if self.hybrid_pending.is_some() {
                        self.sync_from_gpu();
                    }
                    if let Some(ref mut g) = self.gpu_compute {
                        if g.has_pending() {
                            g.abort_pending();
                        }
                    }
                    self.step_cpu();
                } else {
                    self.step_hybrid(SIM_DT);
                }
            }
        }
    }
    fn integrate_positions_and_cull(&mut self, dt: f64) {
        let cfg = self.config;
        let step_one = |c: &mut Cell| -> bool {
            c.update_radius_and_vitality(dt);
            if !cfg.cell_aging {
                c.age = c.age.min(0.55);
            } else if c.age > 240.0 {
                c.dead = true;
            }
            c.x += c.vx * dt;
            c.y += c.vy * dt;
            c.angle = Cell::wrap_angle(c.angle + c.ang_vel * dt);
            let d2 = c.x * c.x + c.y * c.y;
            let mr = (cfg.dish_radius - c.radius).max(0.0);
            if !d2.is_finite() {
                c.dead = true;
            } else if d2 > mr * mr {
                if cfg.kill_at_edge {
                    c.dead = true;
                    c.mass = 0.0;
                } else {
                    let d = d2.sqrt().max(1e-6);
                    if d > mr {
                        let (nx, ny) = (c.x / d, c.y / d);
                        c.x = nx * mr;
                        c.y = ny * mr;
                        let vn = c.vx * nx + c.vy * ny;
                        if vn > 0.0 {
                            c.vx -= 1.2 * vn * nx;
                            c.vy -= 1.2 * vn * ny;
                        }
                    }
                }
            }
            c.dead
        };
        let n = self.cells.len();
        self.dead_indices.clear();
        if n < PAR_THRESHOLD {
            for (idx, c) in self.cells.iter_mut().enumerate() {
                if step_one(c) {
                    self.dead_indices.push(idx);
                }
            }
        } else {
            const CHUNK: usize = 512;
            let num_chunks = (n + CHUNK - 1) / CHUNK;
            if self.dead_chunks.len() < num_chunks {
                self.dead_chunks.resize_with(num_chunks, Vec::new);
            }
            for ch in &mut self.dead_chunks[..num_chunks] {
                ch.clear();
            }
            self.cells
                .par_chunks_mut(CHUNK)
                .zip(self.dead_chunks[..num_chunks].par_iter_mut())
                .enumerate()
                .for_each(|(ci, (ch, dc))| {
                    let base = ci * CHUNK;
                    for (k, c) in ch.iter_mut().enumerate() {
                        if step_one(c) {
                            dc.push(base + k);
                        }
                    }
                });
            for ch in &self.dead_chunks[..num_chunks] {
                if !ch.is_empty() {
                    self.dead_indices.extend_from_slice(ch);
                }
            }
        }
        if !self.dead_indices.is_empty() {
            self.remove_dead_at_collected();
        }
    }
    fn step_hybrid(&mut self, dt: f64) {
        self.sync_from_gpu();
        if !self.has_gpu_compute() { self.compute_mode = ComputeMode::Cpu; self.step_cpu(); return; }
        if !self.config.dish_radius.is_finite() || self.config.dish_radius <= 0.0 { self.config.dish_radius = DISH_RADIUS; }
        self.scratch.hot.len = 0;
        self.time += dt; self.step_climate_drift(dt);
        if self.config.light_dir_change.abs() > 1e-6 { self.config.sun_angle = Cell::wrap_angle(self.config.sun_angle + self.config.light_dir_change * dt); }
        self.spawn_ambient_food(dt); self.step_contamination();
        let t_cull = std::time::Instant::now();
        self.integrate_positions_and_cull(dt);
        self.last_cull_ms = t_cull.elapsed().as_secs_f64() * 1000.0;
        let t_div = std::time::Instant::now();
        let scan = self.step_division_and_metabolism_scan(dt);
        if scan.has_dead { self.remove_dead_at_collected(); }
        self.last_div_ms = t_div.elapsed().as_secs_f64() * 1000.0;
        let zp = self.active_zone_physics;
        let hfg = zp.map_or(false, |z| z.food_gravity_mult.abs() > 1e-4 && self.config.gravity.abs() > 1e-6);
        let static_food = !self.config.mobile_food && !hfg && !self.foods.is_empty();
        let static_food_gpu = static_food && scan.has_food_eater_or_lipase;
        let static_food_decay_only = static_food && !scan.has_food_eater_or_lipase;
        if self.cells.is_empty() { self.scratch.hot.len = 0; self.step_food_and_eating(dt); return; }
        let t_sub = std::time::Instant::now();
        let submit_err = self.gpu_compute.as_mut().and_then(|g| g.submit_hybrid(&self.cells, &self.foods, dt, static_food_gpu).err());
        self.last_sub_ms = t_sub.elapsed().as_secs_f64() * 1000.0;
        if let Some(e) = submit_err {
            eprintln!("GPU Compute submit failed ({}); falling back to CPU.", e);
            self.gpu_fallback_reason = Some(e);
            self.gpu_compute = None; self.gpu_adapter_name = "CPU Fallback".to_string(); self.compute_mode = ComputeMode::Cpu;
            let cr = &self.cells; self.cell_grid.clear_and_insert(cr.len(), |i| (cr[i].x, cr[i].y));
            self.scratch.hot.pack(&self.cells);
            self.step_food_and_eating(dt);
            if scan.has_food_sensors { let fr = &self.foods; self.food_grid.clear_and_insert(fr.len(), |i| (fr[i].x as f64, fr[i].y as f64)); }
            step_physics_with_zone(&mut self.cells, &mut self.bonds, &self.foods, &self.cell_grid, &self.food_grid, dt, &self.config, self.time, &mut self.scratch, zp);
            self.apply_environment_deltas(dt);
            if self.step_adhesin_and_signals(dt) { self.remove_dead_at_collected(); }
            return;
        }
        self.gpu_pass_ran_since_poll = true;
        let t_adh = std::time::Instant::now();
        if scan.has_bonds {
            eval_adhesin_only(&mut self.cells, &mut self.bonds, &mut self.scratch, dt);
        } else {
            self.scratch.broken_pairs.clear();
        }
        self.last_adh_ms = t_adh.elapsed().as_secs_f64() * 1000.0;
        let mut built_grid = false;
        let need_zone_shade = zp.is_some() && self.config.light_amount > 1e-4 && scan.has_photocyte;
        let need_pre_grid = (!static_food_gpu && !static_food_decay_only) || scan.has_food_sensors || scan.has_cell_sensors || scan.has_contact_or_sensor || need_zone_shade;
        if need_pre_grid { let cr = &self.cells; self.cell_grid.clear_and_insert(cr.len(), |i| (cr[i].x, cr[i].y)); built_grid = true; }
        if static_food_decay_only {
            let decay_mask: u8 = if self.cells.is_empty() { 15 } else { 3 };
            let decay_mult: f64 = if self.cells.is_empty() { 16.0 } else { 4.0 };
            self.static_food_decay_tick = self.static_food_decay_tick.wrapping_add(1) & decay_mask;
            if self.static_food_decay_tick == 0 {
                let decay = (FOOD_DECAY_RATE * decay_mult * dt) as f32;
                let any_dead = if self.foods.len() < PAR_THRESHOLD {
                    let mut d = false;
                    for f in &mut self.foods {
                        f.mass -= decay;
                        if !f.mass.is_finite() || f.mass <= 0.0 { f.mass = 0.0; d = true; }
                    }
                    d
                } else {
                    let dead_flag = std::sync::atomic::AtomicBool::new(false);
                    self.foods.par_iter_mut().with_min_len(4096).for_each(|f| {
                        f.mass -= decay;
                        if !f.mass.is_finite() || f.mass <= 0.0 {
                            f.mass = 0.0;
                            dead_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                    });
                    dead_flag.load(std::sync::atomic::Ordering::Relaxed)
                };
                if any_dead {
                    self.compact_dead_foods();
                }
            }
            if scan.has_food_sensors {
                let fr = &self.foods;
                self.food_grid.clear_and_insert(fr.len(), |i| (fr[i].x as f64, fr[i].y as f64));
            }
        } else if !static_food_gpu {
            self.scratch.hot.pack(&self.cells);
            self.step_food_and_eating(dt);
            if scan.has_food_sensors { let fr = &self.foods; self.food_grid.clear_and_insert(fr.len(), |i| (fr[i].x as f64, fr[i].y as f64)); }
        }
        self.hybrid_pending = Some(HybridPending {
            dt,
            static_food_gpu,
            has_food_sensors: scan.has_food_sensors,
            has_cell_sensors: scan.has_cell_sensors,
            has_cilio_or_sensor: scan.has_cilio_or_sensor,
            has_contact_or_sensor: scan.has_contact_or_sensor,
            built_grid,
            zone_physics: zp,
        });
    }
    fn step_cpu(&mut self) {
        let dt = SIM_DT;
        self.scratch.hot.len = 0;
        self.time += dt;
        self.step_climate_drift(dt);
        if self.config.light_dir_change.abs() > 1e-6 {
            self.config.sun_angle = Cell::wrap_angle(self.config.sun_angle + self.config.light_dir_change * dt);
        }
        self.spawn_ambient_food(dt);
        self.step_contamination();
        self.integrate_positions_and_cull(dt);
        let scan = self.step_division_and_metabolism_scan(dt);
        if scan.has_dead { self.remove_dead_at_collected(); }
        {
            let cr = &self.cells;
            let cg = &mut self.cell_grid;
            let hot = &mut self.scratch.hot;
            rayon::join(
                || cg.clear_and_insert(cr.len(), |i| (cr[i].x, cr[i].y)),
                || hot.pack(cr),
            );
        }
        self.step_food_and_eating(dt);
        if scan.has_food_sensors {
            let foods_ref = &self.foods;
            self.food_grid.clear_and_insert(foods_ref.len(), |i| (foods_ref[i].x as f64, foods_ref[i].y as f64));
        }
        step_physics_with_zone(&mut self.cells, &mut self.bonds, &self.foods, &self.cell_grid, &self.food_grid, dt, &self.config, self.time, &mut self.scratch, self.active_zone_physics);
        self.apply_environment_deltas(dt);
        if self.step_adhesin_and_signals(dt) { self.remove_dead_at_collected(); }
    }
    fn apply_environment_deltas(&mut self, dt: f64) {
        let cfg = self.config;
        if cfg.light_amount <= 1e-4 {
            return;
        }
        let dish_r = cfg.dish_radius.max(0.05);
        let inv_dish_r = 1.0 / dish_r;
        let z = cfg.light_range.clamp(0.1, 2.0);
        let z_eff = z.min(1.0);
        let boost = (z - 1.0).max(0.0);
        let (sun_sin, sun_cos) = cfg.sun_angle.sin_cos();
        let zone_phys = self.active_zone_physics;
        let deltas = &self.scratch.deltas;

        let apply_light = |(i, cell): (usize, &mut Cell)| {
            if cell.dead || cell.cell_type != CellType::Photocyte {
                return;
            }
            let mut light = if let Some(zp) = zone_phys.filter(|z| z.surface_light.is_some() || z.water_light_falloff.is_some()) {
                let surf_light = zp.surface_light.unwrap_or(1.0).clamp(0.0, 2.0);
                let falloff = zp.water_light_falloff.unwrap_or(0.0).clamp(0.0, 12.0);
                let y_up = -cell.y;
                let norm_depth = (zp.surface_y - y_up) * inv_dish_r;
                let depth_factor = if norm_depth <= 0.0 || falloff <= 0.0 {
                    surf_light
                } else {
                    surf_light * (-norm_depth * falloff).exp()
                };
                cfg.light_amount * depth_factor
            } else {
                let px = cell.x * inv_dish_r;
                let py = cell.y * inv_dish_r;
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
        };
        if self.cells.len() < PAR_THRESHOLD {
            for item in self.cells.iter_mut().enumerate() {
                apply_light(item);
            }
        } else {
            self.cells.par_iter_mut().enumerate().with_min_len(2048).for_each(apply_light);
        }
    }

    #[allow(dead_code)]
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
        let mut_prob = 0.0_f64;
        let tweaks = if rad <= 0.0045 {
            1
        } else {
            ((rad / 0.015).round() as usize).clamp(2, 6)
        };
        let mut mut_budget = if smart_evo { if initial_len >= 20_000 { 4usize } else { 6usize } } else if initial_len >= 50_000 { 16usize } else { 24usize };

        let mut split_indices: Vec<usize> = Vec::new();
        if initial_len >= max_cells {
            if initial_len < PAR_THRESHOLD {
                for c in &mut self.cells[..initial_len] {
                    if c.cell_type == CellType::Stemocyte { c.try_differentiate_stemocyte(); }
                }
            } else {
                self.cells[..initial_len].par_iter_mut().with_min_len(2048).for_each(|c| {
                    if c.cell_type == CellType::Stemocyte { c.try_differentiate_stemocyte(); }
                });
            }
        } else if initial_len < PAR_THRESHOLD {
            for (idx, c) in self.cells[..initial_len].iter_mut().enumerate() {
                c.try_differentiate_stemocyte();
                if !c.dead && c.cell_type != CellType::Gamete && c.age > 0.5 && c.nitrate > 0.2 {
                    let m = &c.genome.modes[c.mode_idx.min(MAX_MODES - 1)];
                    let eff_m = if c.cell_type == CellType::Lipocyte { 0.072 + ((c.mass - 0.072) / 2.088) * 0.288 } else { c.mass };
                    if c.mass > m.split_mass && eff_m > m.split_mass && c.prev_bond_count <= m.max_connections.min(MAX_BONDS) {
                        split_indices.push(idx);
                    }
                }
            }
        } else {
            const SPLIT_CHUNK: usize = 1024;
            let n_chunks = (initial_len + SPLIT_CHUNK - 1) / SPLIT_CHUNK;
            if self.split_chunks.len() < n_chunks {
                self.split_chunks.resize_with(n_chunks, Vec::new);
            }
            for ch in &mut self.split_chunks[..n_chunks] {
                ch.clear();
            }
            self.cells[..initial_len]
                .par_chunks_mut(SPLIT_CHUNK)
                .zip(self.split_chunks[..n_chunks].par_iter_mut())
                .enumerate()
                .for_each(|(ci, (ch, out_idx))| {
                    let base = ci * SPLIT_CHUNK;
                    for (k, c) in ch.iter_mut().enumerate() {
                        c.try_differentiate_stemocyte();
                        if !c.dead && c.cell_type != CellType::Gamete && c.age > 0.5 && c.nitrate > 0.2 {
                            let m = &c.genome.modes[c.mode_idx.min(MAX_MODES - 1)];
                            let eff_m = if c.cell_type == CellType::Lipocyte { 0.072 + ((c.mass - 0.072) / 2.088) * 0.288 } else { c.mass };
                            if c.mass > m.split_mass && eff_m > m.split_mass && c.prev_bond_count <= m.max_connections.min(MAX_BONDS) {
                                out_idx.push(base + k);
                            }
                        }
                    }
                });
            for ch in &self.split_chunks[..n_chunks] {
                if !ch.is_empty() {
                    split_indices.extend_from_slice(ch);
                }
            }
        }

        let mut planned_muts: Vec<(usize, u64)> = Vec::new();
        let mut split_mut_slot: Vec<(i32, i32)> = Vec::new();
        let mut mut_results: Vec<Option<(Arc<Genome>, Option<String>)>> = Vec::new();
        if rad > 0.0 && mut_budget > 0 && !split_indices.is_empty() {
            let mut room_left = max_cells.saturating_sub(initial_len);
            split_mut_slot.resize(split_indices.len(), (-1, -1));
            for (si, &cell_idx) in split_indices.iter().enumerate() {
                if self.cells[cell_idx].dead { continue; }
                if room_left == 0 { break; }
                room_left -= 1;
                if mut_budget > 0 && self.rng.next_f64() < mut_prob {
                    mut_budget -= 1;
                    split_mut_slot[si].0 = planned_muts.len() as i32;
                    planned_muts.push((cell_idx, self.rng.next_u64()));
                }
                if mut_budget > 0 && self.rng.next_f64() < mut_prob {
                    mut_budget -= 1;
                    split_mut_slot[si].1 = planned_muts.len() as i32;
                    planned_muts.push((cell_idx, self.rng.next_u64()));
                }
                if mut_budget == 0 { break; }
            }
            if !planned_muts.is_empty() {
                let cells_ref = &self.cells;
                mut_results.resize_with(planned_muts.len(), || None);
                let run_mut = |(slot, &(cell_idx, seed)): (&mut Option<(Arc<Genome>, Option<String>)>, &(usize, u64))| {
                    let mut local_rng = FastRng::new(seed);
                    let base = &cells_ref[cell_idx].genome;
                    if smart_evo {
                        if let Some((new_g, summary)) = smart_mutate_genome(
                            base,
                            &mut local_rng,
                            only_point,
                            &allowed_types,
                            tweaks,
                        ) {
                            *slot = Some((new_g, track_muts.then_some(summary)));
                        }
                    } else {
                        let mut g = (**base).clone();
                        for _ in 0..tweaks {
                            g.mutate(&mut local_rng, only_point, &allowed_types);
                        }
                        let summary = track_muts.then(|| diff_genomes(base, &g)).flatten();
                        *slot = Some((Arc::new(g), summary));
                    }
                };
                if planned_muts.len() < 2 {
                    for item in mut_results.iter_mut().zip(planned_muts.iter()) { run_mut(item); }
                } else {
                    mut_results.par_iter_mut().zip(planned_muts.par_iter()).for_each(run_mut);
                }
            }
        }

        for (si, &i) in split_indices.iter().enumerate() {
            if self.cells.len() >= max_cells { break; }
            if self.cells[i].dead { continue; }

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

            if !split_mut_slot.is_empty() {
                let (s1, s2) = split_mut_slot[si];
                if s1 >= 0 {
                    if let Some((ng, sum)) = mut_results[s1 as usize].take() {
                        self.cells[parent_idx].genome = ng;
                        g1_mut_summary = sum;
                    }
                }
                if s2 >= 0 {
                    if let Some((ng, sum)) = mut_results[s2 as usize].take() {
                        child2.genome = ng;
                        g2_mut_summary = sum;
                    }
                }
            }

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

            let seed_neuro = mode.cell_type == CellType::Neurocyte
                || c1_mode.cell_type == CellType::Neurocyte
                || c2_mode.cell_type == CellType::Neurocyte;
            for k in 0..4 {
                let s = parent.signals[k];
                let bias = if seed_neuro || s.abs() >= 1e-6 { 1e-4 } else { 0.0 };
                parent.signals[k] = (s * ratio + bias).clamp(-1.0, 1.0);
                child2.signals[k] = (s * (1.0 - ratio) + bias).clamp(-1.0, 1.0);
                parent.signal_targets[k] = 0.0;
                child2.signal_targets[k] = 0.0;
            }

            if let (Some(ref mut ps), Some(ref mut cs)) = (&mut parent.extra_signals, &mut child2.extra_signals) {
                for k in 0..96 {
                    let s = ps[k];
                    if s.abs() > 1e-12 {
                        ps[k] = (s * (1.0 - ratio)).clamp(-10.0, 10.0);
                        cs[k] = (s * ratio).clamp(-10.0, 10.0);
                    }
                }
            }
            parent.extra_signal_targets = None;
            child2.extra_signal_targets = None;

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
            old_bonds[..old_bond_count].copy_from_slice(&self.bonds[parent_idx][..old_bond_count]);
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
            self.bonds.push([AdhesinBond::default(); MAX_BONDS]);

            let n_cells = self.cells.len();
            for b in 0..old_bond_count {
                let neighbor = old_bonds[b].partner as usize;
                if neighbor < n_cells && neighbor != parent_idx && neighbor != child2_idx {
                    let nb_count = self.cells[neighbor].bond_count.min(MAX_BONDS);
                    if let Some(slot) = (0..nb_count).find(|&s| self.bonds[neighbor][s].partner as usize == parent_idx) {
                        self.cells[neighbor].remove_bond_slot(&mut self.bonds[neighbor], slot);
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
                    let partner = ob.partner as usize;
                    if partner >= n_cells || partner == parent_idx || partner == child2_idx { continue; }
                    let link_world = ob.angle1 as f64 + d6;
                    let (d_sin2, d_cos2) = link_world.sin_cos();
                    let d14 = ((d_cos * d_cos2) + (d_sin * d_sin2)) - ratio_shift;
                    if (-0.2..=0.2).contains(&d14) {
                        let d15 = ((self.cells[partner].x - px) * d_cos) + ((self.cells[partner].y - py) * d_sin);
                        if (d_cos2 * (-d_sin)) + (d_sin2 * d_cos) > 0.0 {
                            if d15 > d13 { d13 = d15; i13 = b as i32; }
                            if d15 < d12 { d12 = d15; i12 = b as i32; }
                        } else {
                            if d15 < d11 { d11 = d15; i11 = b as i32; }
                            if d15 > d10 { d10 = d15; i9 = b as i32; }
                        }
                    }
                }
                for b in 0..old_bond_count {
                    let ob = old_bonds[b];
                    let partner = ob.partner as usize;
                    if partner >= n_cells || partner == parent_idx || partner == child2_idx { continue; }
                    let bi = b as i32;
                    let link_world = ob.angle1 as f64 + d6;
                    let (lsin, lcos) = link_world.sin_cos();
                    let d_cos3 = (lcos * d_cos + lsin * d_sin) - ratio_shift;
                    if mode.keep_adhesin2 && (d_cos3 > 0.2 || (d_cos3 > -0.2 && (bi == i13 || bi == i9)))
                        && self.cells[child2_idx].bond_count < MAX_BONDS && self.cells[partner].bond_count < MAX_BONDS
                        && !self.cells[child2_idx].has_partner(&self.bonds[child2_idx], partner) && !self.cells[partner].has_partner(&self.bonds[partner], child2_idx)
                    {
                        let a1 = Cell::wrap_angle(link_world - child2_angle_after) as f32; let a2 = ob.angle2;
                        let s2 = self.cells[child2_idx].bond_count;
                        self.bonds[child2_idx][s2] = AdhesinBond { partner: partner as u32, is_birth_bond: ob.is_birth_bond, angle1: a1, angle2: a2, stiffness: ob.stiffness, length_offset: ob.length_offset };
                        self.cells[child2_idx].bond_count = s2 + 1;
                        let sp = self.cells[partner].bond_count;
                        self.bonds[partner][sp] = AdhesinBond { partner: child2_idx as u32, is_birth_bond: ob.is_birth_bond, angle1: a2, angle2: a1, stiffness: ob.stiffness, length_offset: ob.length_offset };
                        self.cells[partner].bond_count = sp + 1;
                    }
                    if mode.keep_adhesin1 && (d_cos3 < -0.2 || (d_cos3 < 0.2 && (bi == i12 || bi == i11)))
                        && self.cells[parent_idx].bond_count < MAX_BONDS && self.cells[partner].bond_count < MAX_BONDS
                        && !self.cells[parent_idx].has_partner(&self.bonds[parent_idx], partner) && !self.cells[partner].has_partner(&self.bonds[partner], parent_idx)
                    {
                        let a1 = Cell::wrap_angle(link_world - parent_angle_after) as f32; let a2 = ob.angle2;
                        let s1 = self.cells[parent_idx].bond_count;
                        self.bonds[parent_idx][s1] = AdhesinBond { partner: partner as u32, is_birth_bond: ob.is_birth_bond, angle1: a1, angle2: a2, stiffness: ob.stiffness, length_offset: ob.length_offset };
                        self.cells[parent_idx].bond_count = s1 + 1;
                        let sp = self.cells[partner].bond_count;
                        self.bonds[partner][sp] = AdhesinBond { partner: parent_idx as u32, is_birth_bond: ob.is_birth_bond, angle1: a2, angle2: a1, stiffness: ob.stiffness, length_offset: ob.length_offset };
                        self.cells[partner].bond_count = sp + 1;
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
                self.bonds[parent_idx][s1] = AdhesinBond { partner: child2_idx as u32, is_birth_bond: true, angle1: a1 as f32, angle2: a2 as f32, stiffness: k, length_offset: len_off };
                self.cells[parent_idx].bond_count = s1 + 1;
                let s2 = self.cells[child2_idx].bond_count;
                self.bonds[child2_idx][s2] = AdhesinBond { partner: parent_idx as u32, is_birth_bond: true, angle1: a2 as f32, angle2: a1 as f32, stiffness: k, length_offset: len_off };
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
                        if self.bonds[idx][b].angle1.cos() < -0.8 {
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

        let salinity_scale = (1.38571428571 - 1.28571428571 * self.config.salinity).max(0.1);
        let nitrates = self.config.nitrates;
        let kill_at_edge = self.config.kill_at_edge;
        let is_preview = self.is_preview;
        let step_metab = |cell: &mut Cell, scan: &mut StepCellFlags| {
            if cell.dead {
                scan.has_dead = true;
                return;
            }
            if apply_metabolism {
                if is_preview && matches!(cell.cell_type, CellType::Phagocyte | CellType::Photocyte | CellType::Devorocyte | CellType::Glueocyte) {
                    cell.mass += 280.0 * cell.radius * cell.radius * dt;
                }
                step_cell_metabolism_fast(cell, dt, salinity_scale, nitrates);
                if !cell.mass.is_finite() || cell.mass < MIN_MASS {
                    cell.mass = cell.mass.max(0.0);
                    cell.dead = true;
                    scan.has_dead = true;
                    return;
                }
            } else {
                let mode = &cell.genome.modes[cell.mode_idx.min(MAX_MODES - 1)];
                cell.cell_type = mode.cell_type;
                if cell.color != mode.color {
                    let ct = (8.0 * post_dt as f32).min(1.0);
                    for ch in 0..3 { cell.color[ch] += (mode.color[ch] - cell.color[ch]) * ct; }
                }
                if cell.d_dna_damage != 0.0 || cell.dna_damage != 0.0 {
                    let dmg_t = (0.05 * post_dt as f32).min(1.0);
                    cell.d_dna_damage -= cell.d_dna_damage * dmg_t;
                    cell.dna_damage += (cell.d_dna_damage.min(10.0) - cell.dna_damage) * dmg_t;
                }
                if cell.cell_type == CellType::Nitrocyte {
                    cell.nitrate = 1.0;
                } else if cell.nitrate < nitrates {
                    cell.nitrate = (cell.nitrate + 1.2 * (nitrates - cell.nitrate) * post_dt).min(1.0);
                }
                cell.swim_force_cache = if cell.cell_type == CellType::Flagellocyte {
                    if mode.swim_signal.source >= 8 && crate::constants::extended_limits_enabled() {
                        let sig = cell.get_signal((mode.swim_signal.source - 4) as usize) as f32;
                        let p = &mode.swim_signal;
                        let norm = match p.eq_type {
                            1 => (p.a * sig + p.b).clamp(-1.0, 1.0),
                            2 => if sig < p.c { p.a } else { p.b },
                            _ => p.b,
                        };
                        (((norm + 1.0) * 0.5).clamp(0.0, 1.0)) as f64
                    } else {
                        mode.eval_swim_force(&cell.signal_inputs())
                    }
                } else {
                    mode.swim_force
                };
                if !cell.mass.is_finite() || cell.mass < MIN_MASS || cell.dna_damage > 1.0 || cell.injury > 1.0 {
                    cell.mass = cell.mass.max(0.0);
                    cell.dead = true;
                    scan.has_dead = true;
                    return;
                }
            }
            if cell.bond_count > 0 {
                scan.has_bonds = true;
            }
            if (cell.cell_type == CellType::Phagocyte && cell.mass < MAX_MASS)
                || (cell.cell_type == CellType::Secrocyte
                    && cell.nitrate >= 0.2
                    && cell.genome.modes[cell.mode_idx.min(MAX_MODES - 1)].secretion_type == 2)
            {
                scan.has_food_eater_or_lipase = true;
            }
            if cell.cell_type == CellType::Photocyte {
                scan.has_photocyte = true;
            } else if matches!(
                cell.cell_type,
                CellType::Senseocyte
                    | CellType::Stereocyte
                    | CellType::Devorocyte
                    | CellType::Glueocyte
                    | CellType::Virocyte
                    | CellType::Secrocyte
                    | CellType::Ciliocyte
                    | CellType::Gamete
            ) {
                scan.has_contact_or_sensor = true;
                if cell.cell_type == CellType::Ciliocyte && !kill_at_edge {
                    scan.has_cilio_or_sensor = true;
                } else if cell.cell_type == CellType::Senseocyte || cell.cell_type == CellType::Stereocyte {
                    scan.has_cilio_or_sensor = true;
                    let m = &cell.genome.modes[cell.mode_idx.min(MAX_MODES - 1)];
                    if m.sense_amount.abs() >= 1e-4 {
                        if m.sense_type == 1 || m.sense_type == 2 {
                            scan.has_food_sensors = true;
                            scan.has_cell_sensors = true;
                        } else if m.sense_type != 4 {
                            scan.has_cell_sensors = true;
                        }
                    }
                }
            }
        };

        self.dead_indices.clear();
        let scan = if self.cells.len() < PAR_THRESHOLD {
            let mut scan = StepCellFlags::default();
            for (idx, cell) in self.cells.iter_mut().enumerate() {
                step_metab(cell, &mut scan);
                if cell.dead {
                    self.dead_indices.push(idx);
                }
            }
            scan
        } else {
            const METAB_CHUNK: usize = 512;
            let n = self.cells.len();
            let num_chunks = (n + METAB_CHUNK - 1) / METAB_CHUNK;
            if self.dead_chunks.len() < num_chunks {
                self.dead_chunks.resize_with(num_chunks, Vec::new);
            }
            for ch in &mut self.dead_chunks[..num_chunks] {
                ch.clear();
            }
            let scan = self.cells
                .par_chunks_mut(METAB_CHUNK)
                .zip(self.dead_chunks[..num_chunks].par_iter_mut())
                .enumerate()
                .map(|(ci, (chunk, dc))| {
                    let base = ci * METAB_CHUNK;
                    let mut local = StepCellFlags::default();
                    for (k, cell) in chunk.iter_mut().enumerate() {
                        step_metab(cell, &mut local);
                        if cell.dead {
                            dc.push(base + k);
                        }
                    }
                    local
                })
                .reduce(StepCellFlags::default, |a, b| StepCellFlags {
                    has_food_sensors: a.has_food_sensors || b.has_food_sensors,
                    has_cell_sensors: a.has_cell_sensors || b.has_cell_sensors,
                    has_cilio_or_sensor: a.has_cilio_or_sensor || b.has_cilio_or_sensor,
                    has_photocyte: a.has_photocyte || b.has_photocyte,
                    has_contact_or_sensor: a.has_contact_or_sensor || b.has_contact_or_sensor,
                    has_dead: a.has_dead || b.has_dead,
                    has_bonds: a.has_bonds || b.has_bonds,
                    has_food_eater_or_lipase: a.has_food_eater_or_lipase || b.has_food_eater_or_lipase,
                });
            for ch in &self.dead_chunks[..num_chunks] {
                if !ch.is_empty() {
                    self.dead_indices.extend_from_slice(ch);
                }
            }
            scan
        };
        if apply_metabolism && rad > 0.0 {
            let p_rad = (((rad * dt) * 40.0) * 15.0) / 3.0;
            let n_cells = self.cells.len();
            for ci in 0..n_cells {
                if self.cells[ci].dead {
                    continue;
                }
                self.cells[ci].mutation_tick = self.cells[ci].mutation_tick.wrapping_add(1);
                if self.cells[ci].mutation_tick < 15 {
                    continue;
                }
                self.cells[ci].mutation_tick = 0;
                if self.rng.next_f64() >= p_rad {
                    continue;
                }
                for _ in 0..3 {
                    if self.rng.next_usize(5) == 0 {
                        continue;
                    }
                    let mut_summary = if smart_evo {
                        smart_mutate_genome(
                            &self.cells[ci].genome,
                            &mut self.rng,
                            only_point,
                            &allowed_types,
                            1,
                        )
                    } else {
                        let base = Arc::clone(&self.cells[ci].genome);
                        let mut g = (*base).clone();
                        g.mutate(&mut self.rng, only_point, &allowed_types);
                        let sum = track_muts
                            .then(|| diff_genomes(&base, &g))
                            .flatten()
                            .unwrap_or_default();
                        Some((Arc::new(g), sum))
                    };
                    if let Some((new_g, sum)) = mut_summary {
                        self.cells[ci].genome = new_g;
                        if track_muts && !sum.is_empty() {
                            let (id, x, y) = (self.cells[ci].id, self.cells[ci].x, self.cells[ci].y);
                            self.push_mutation_event(MutationEvent {
                                cell_id: id,
                                x,
                                y,
                                sim_time: self.time,
                                real_age_sec: 0.0,
                                summary: sum,
                            });
                        }
                    }
                }
            }
        }
        scan
    }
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
            self.static_food_decay_tick = self.static_food_decay_tick.wrapping_add(1) & 15;
            if self.static_food_decay_tick == 0 { (FOOD_DECAY_RATE * 16.0 * dt) as f32 } else { 0.0_f32 }
        } else {
            (FOOD_DECAY_RATE * dt) as f32
        };
        let mut eater_aabb: Option<(f32, f32, f32, f32)> = None;
        if static_food && decay == 0.0 {
            let mut min_x = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            let mut any_eater_or_lipase = false;
            for ci in 0..n_cells {
                let fl = self.scratch.hot.flags[ci];
                if (fl & HOT_FLAG_DEAD) == 0 && (fl & (HOT_FLAG_PHAGO_HUNGRY | HOT_FLAG_LIPASE_SEC)) != 0 {
                    any_eater_or_lipase = true;
                    if n_cells <= 256 {
                        let reach = self.scratch.hot.radius[ci] + 0.0071_f32;
                        let cx = self.scratch.hot.x[ci] as f32;
                        let cy = self.scratch.hot.y[ci] as f32;
                        if cx - reach < min_x { min_x = cx - reach; }
                        if cx + reach > max_x { max_x = cx + reach; }
                        if cy - reach < min_y { min_y = cy - reach; }
                        if cy + reach > max_y { max_y = cy + reach; }
                    } else {
                        break;
                    }
                }
            }
            if !any_eater_or_lipase {
                return;
            }
            if n_cells <= 256 {
                eater_aabb = Some((min_x, max_x, min_y, max_y));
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
                    if let Some((min_x, max_x, min_y, max_y)) = eater_aabb {
                        if f.x < min_x || f.x > max_x || f.y < min_y || f.y > max_y {
                            *hit = -1;
                            continue;
                        }
                    }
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
                        if let Some((min_x, max_x, min_y, max_y)) = eater_aabb {
                            if f.x < min_x || f.x > max_x || f.y < min_y || f.y > max_y {
                                *hit = -1;
                                return;
                            }
                        }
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

    fn step_adhesin_and_signals(&mut self, dt: f64) -> bool {
        let n = self.cells.len();
        if n == 0 {
            return false;
        }
        let h = 0.25 * dt;

        let step_unbonded = |cell: &mut Cell, idx: usize, lb: &mut Vec<usize>, ld: &mut Vec<usize>| {
            if cell.bond_count > 0 {
                lb.push(idx);
                return;
            }
            let max_m = cell.max_mass();
            let nm = cell.mass;
            if !nm.is_finite() || nm < MIN_MASS {
                cell.mass = if nm.is_finite() { nm.max(0.0) } else { 0.0 };
                cell.dead = true;
            } else {
                cell.mass = nm.min(max_m);
            }
            cell.nitrate = cell.nitrate.clamp(0.0, 1.0);
            cell.d_dna_damage = cell.d_dna_damage.max(0.0);
            if cell.nitrate < 0.1 {
                cell.dead = true;
            }
            if cell.dead {
                ld.push(idx);
            } else if cell_has_active_signals(cell) {
                if cell.cell_type == CellType::Neurocyte {
                    let mode = &cell.genome.modes[cell.mode_idx.min(MAX_MODES - 1)];
                    for _ in 0..4 {
                        let inputs = cell.signal_inputs();
                        let mut rate = [0.0; 4];
                        for o in &mode.neuro_outputs {
                            rate[o.channel.min(3) as usize] += o.eval(&inputs);
                        }
                        for k in 0..4 {
                            let d6 = (rate[k] - (cell.signals[k] * 5.0)).clamp(-20.0, 20.0);
                            cell.signals[k] = (cell.signals[k] + d6 * h).clamp(-1.0, 1.0);
                        }
                    }
                } else {
                    let rate = cell.signal_targets;
                    for _ in 0..4 {
                        for k in 0..4 {
                            let d6 = (rate[k] - (cell.signals[k] * 5.0)).clamp(-20.0, 20.0);
                            cell.signals[k] = (cell.signals[k] + d6 * h).clamp(-1.0, 1.0);
                        }
                    }
                }
                cell.signal_targets = [0.0; 4];
            }
        };

        if crate::constants::extended_limits_enabled() {
            let ex_dt: f64 = 0.02;
            // Produce S5..S100 from Stereocyte/Senseocyte when sense_channel >= 4
            let n_prod = self.cells.len();
            for i in 0..n_prod {
                if self.cells[i].dead { continue; }
                let ct = self.cells[i].cell_type;
                if ct != CellType::Stereocyte && ct != CellType::Senseocyte { continue; }
                let mode = self.cells[i].genome.modes[self.cells[i].mode_idx.min(MAX_MODES - 1)];
                let out_ch = mode.sense_channel;
                if out_ch < 4 || out_ch >= crate::constants::MAX_SIGNALS { continue; }
                let cx = self.cells[i].x;
                let cy = self.cells[i].y;
                let (sin_a, cos_a) = self.cells[i].angle.sin_cos();
                let is_stereo = ct == CellType::Stereocyte;
                let sense_r = 0.25_f64;
                let sense_r2 = sense_r * sense_r;
                let mut sense_val = 0.0_f64;
                if mode.sense_type == 1 {
                    // Food sensing (matches Stereocyte left-vs-right gradient or Senseocyte total)
                    for f in &self.foods {
                        let dx = f.x as f64 - cx;
                        if dx.abs() >= sense_r { continue; }
                        let dy = f.y as f64 - cy;
                        if dy.abs() >= sense_r { continue; }
                        let d2 = dx * dx + dy * dy;
                        if d2 > 1e-10 && d2 < sense_r2 {
                            let inv = 1.0 - (d2.sqrt() / sense_r);
                            if is_stereo {
                                let side = -dx * sin_a + dy * cos_a;
                                sense_val += side / d2.sqrt() * inv;
                            } else {
                                sense_val += inv;
                            }
                        }
                    }
                } else if mode.sense_type == 0 {
                    // Cell color-matching sensing (skip own genome so indicators never self-trigger)
                    let own_ptr = Arc::as_ptr(&self.cells[i].genome);
                    let [tr, tg, tb] = mode.sense_color;
                    let thr = mode.sense_threshold.max(0.0);
                    for j in 0..n_prod {
                        if j == i || self.cells[j].dead { continue; }
                        if Arc::as_ptr(&self.cells[j].genome) == own_ptr { continue; }
                        let dx = self.cells[j].x - cx;
                        if dx.abs() >= sense_r { continue; }
                        let dy = self.cells[j].y - cy;
                        if dy.abs() >= sense_r { continue; }
                        let d2 = dx * dx + dy * dy;
                        if d2 < sense_r2 {
                            let [cr, cg, cb] = self.cells[j].color;
                            let dr = (cr - tr) as f64;
                            let dg = (cg - tg) as f64;
                            let db = (cb - tb) as f64;
                            let color_dist = (dr * dr + dg * dg + db * db).sqrt();
                            if color_dist <= thr {
                                sense_val += 1.0 - (d2.sqrt() / sense_r);
                            }
                        }
                    }
                } else {
                    // Cell/wall fallback proximity
                    let dist_wall = (self.config.dish_radius - (cx * cx + cy * cy).sqrt()).max(0.0);
                    if dist_wall < sense_r {
                        sense_val = 1.0 - dist_wall / sense_r;
                    }
                }
                if is_stereo && self.cells[i].mirror {
                    sense_val = -sense_val;
                }
                let target = (mode.sense_amount * sense_val).clamp(-1.0, 1.0);
                if target.abs() > 1e-4 {
                    let cur = self.cells[i].get_signal(out_ch);
                    let next = (cur + (target - cur) * (ex_dt * 10.0).min(1.0)).clamp(-1.0, 1.0);
                    self.cells[i].set_signal(out_ch, next);
                }
            }
            // Update S5..S100 from Neurocyte outputs (summed per channel before integration)
            let n_neu = self.cells.len();
            for i in 0..n_neu {
                if self.cells[i].dead || self.cells[i].cell_type != CellType::Neurocyte {
                    continue;
                }
                let mode = &self.cells[i].genome.modes[self.cells[i].mode_idx.min(MAX_MODES - 1)];
                let inputs = self.cells[i].signal_inputs();
                let extra_ref = self.cells[i].extra_signals.as_deref();
                let mut acc: [(usize, f64); 4] = [(usize::MAX, 0.0); 4];
                let mut acc_len = 0usize;
                for o in &mode.neuro_outputs {
                    let out_ch = o.channel as usize;
                    if out_ch < 4 || out_ch >= crate::constants::MAX_SIGNALS {
                        continue;
                    }
                    let raw = if o.eq_type == 0 {
                        o.b as f64
                    } else {
                        let x = crate::genome::eval_source_value(o.source as usize, &inputs, extra_ref);
                        if o.eq_type == 1 {
                            x * (o.a as f64) + (o.b as f64)
                        } else if x < (o.c as f64) {
                            o.a as f64
                        } else {
                            o.b as f64
                        }
                    };
                    let contrib = raw.clamp(-1.0, 1.0) * 20.0;
                    if let Some(slot) = acc[..acc_len].iter_mut().find(|(ch, _)| *ch == out_ch) {
                        slot.1 += contrib;
                    } else {
                        acc[acc_len] = (out_ch, contrib);
                        acc_len += 1;
                    }
                }
                for &(out_ch, rate) in &acc[..acc_len] {
                    let cur = self.cells[i].get_signal(out_ch);
                    let d6 = (rate - cur * 5.0).clamp(-20.0, 20.0);
                    let next = (cur + d6 * ex_dt).clamp(-1.0, 1.0);
                    self.cells[i].set_signal(out_ch, next);
                }
            }
            // Decay active S5..S100 channels
            for cell in &mut self.cells {
                if cell.dead { continue; }
                if let Some(ref mut ex) = cell.extra_signals {
                    let decay = (-0.8 * ex_dt).exp();
                    for v in ex.iter_mut() {
                        if v.abs() > 1e-6 {
                            *v = (*v * decay).clamp(-1.0, 1.0);
                        } else {
                            *v = 0.0;
                        }
                    }
                }
            }
            // Diffuse S5..S100 across bonded cells
            let n_ex = self.cells.len();
            for i in 0..n_ex {
                if self.cells[i].dead || self.cells[i].bond_count == 0 { continue; }
                let bcount = self.cells[i].bond_count.min(MAX_BONDS);
                for b in 0..bcount {
                    let j = self.bonds[i][b].partner as usize;
                    if j <= i || j >= n_ex || self.cells[j].dead { continue; }
                    if self.cells[i].extra_signals.is_none() && self.cells[j].extra_signals.is_none() {
                        continue;
                    }
                    let (left, right) = self.cells.split_at_mut(j);
                    let ca = &mut left[i];
                    let cb = &mut right[0];
                    let ea = ca.extra_signals.get_or_insert_with(|| Box::new([0.0; 96]));
                    let eb = cb.extra_signals.get_or_insert_with(|| Box::new([0.0; 96]));
                    for k in 0..96 {
                        let diff = (eb[k] - ea[k]) * 0.5 * 0.85;
                        if diff.abs() > 1e-8 {
                            ea[k] = (ea[k] + diff).clamp(-1.0, 1.0);
                            eb[k] = (eb[k] - diff).clamp(-1.0, 1.0);
                        }
                    }
                }
            }
        }

        self.bonded_indices.clear();
        self.dead_indices.clear();
        if n < PAR_THRESHOLD {
            let mut lb = std::mem::take(&mut self.bonded_indices);
            let mut ld = std::mem::take(&mut self.dead_indices);
            for (i, cell) in self.cells.iter_mut().enumerate() {
                step_unbonded(cell, i, &mut lb, &mut ld);
            }
            self.bonded_indices = lb;
            self.dead_indices = ld;
        } else {
            const UC: usize = 1024;
            let nc = (n + UC - 1) / UC;
            if self.bonded_chunks.len() < nc {
                self.bonded_chunks.resize_with(nc, Vec::new);
            }
            if self.dead_chunks.len() < nc {
                self.dead_chunks.resize_with(nc, Vec::new);
            }
            for ch in &mut self.bonded_chunks[..nc] { ch.clear(); }
            for ch in &mut self.dead_chunks[..nc] { ch.clear(); }

            self.cells
                .par_chunks_mut(UC)
                .zip(self.bonded_chunks[..nc].par_iter_mut())
                .zip(self.dead_chunks[..nc].par_iter_mut())
                .enumerate()
                .for_each(|(ci, ((ch, lb), ld))| {
                    let base = ci * UC;
                    for (k, cell) in ch.iter_mut().enumerate() {
                        step_unbonded(cell, base + k, lb, ld);
                    }
                });
            for ch in &self.bonded_chunks[..nc] {
                if !ch.is_empty() {
                    self.bonded_indices.extend_from_slice(ch);
                }
            }
            for ch in &self.dead_chunks[..nc] {
                if !ch.is_empty() {
                    self.dead_indices.extend_from_slice(ch);
                }
            }
        }

        let bonded_count = self.bonded_indices.len();
        if bonded_count == 0 {
            return !self.dead_indices.is_empty();
        }

        if self.signal_next.len() < n {
            self.signal_next.resize(n, [0.0; 4]);
        }
        if self.signal_active_gen.len() < n {
            self.signal_active_gen.resize(n, 0);
        }
        if self.signal_gen >= u32::MAX - 3 {
            self.signal_active_gen.fill(0);
            self.signal_gen = 2;
        } else {
            self.signal_gen += 2;
        }
        let (gen_active, gen_expanded) = (self.signal_gen, self.signal_gen + 1);
        self.active_signal_cells.clear();
        let mut dead_emitters: Vec<usize> = Vec::new();

        if bonded_count * 4 < n {
            if self.nutrient_deltas.len() < bonded_count {
                self.nutrient_deltas.resize(bonded_count, (0.0, 0.0, 0.0));
            }
            let eval_direct = |cr: &[Cell], br: &[BondRow], i: usize| -> (f64, f64, f32) {
                let ci = &cr[i];
                let bcount = ci.bond_count.min(MAX_BONDS);
                if bcount == 0 {
                    return (0.0, 0.0, 0.0);
                }
                let row = &br[i];
                let prio_i = ci.effective_priority();
                let share_i = ci.sharing_mass();
                let nit_i = ci.nitrate;
                let dmg_i = ci.d_dna_damage;
                let dt_f32 = dt as f32;
                let (mut dm, mut dn, mut dd) = (0.0, 0.0, 0.0_f32);
                for b in 0..bcount {
                    let j = row[b].partner as usize;
                    if j >= n || j == i { continue; }
                    let cj = &cr[j];
                    dm -= ((cj.effective_priority() * share_i) - (cj.sharing_mass() * prio_i)).clamp(-0.1, 0.1) * dt;
                    dn -= (nit_i - cj.nitrate).clamp(-0.6, 0.6) * dt;
                    dd += (cj.d_dna_damage - dmg_i) * 3.0 * dt_f32;
                }
                (dm, dn, dd)
            };
            if bonded_count < PAR_THRESHOLD {
                for (bi, &i) in self.bonded_indices.iter().enumerate() {
                    self.nutrient_deltas[bi] = eval_direct(&self.cells, &self.bonds, i);
                }
            } else {
                let (cr, br, ir) = (&self.cells[..], &self.bonds[..], &self.bonded_indices[..]);
                self.nutrient_deltas[..bonded_count]
                    .par_iter_mut()
                    .zip(ir.par_iter())
                    .for_each(|(od, &i)| *od = eval_direct(cr, br, i));
            }
            for (bi, &i) in self.bonded_indices.iter().enumerate() {
                let (dm, dn, dd) = self.nutrient_deltas[bi];
                let cell = &mut self.cells[i];
                let nm = cell.mass + dm;
                let max_m = cell.max_mass();
                if !nm.is_finite() || nm < MIN_MASS {
                    cell.mass = if nm.is_finite() { nm.max(0.0) } else { 0.0 };
                    cell.dead = true;
                } else {
                    cell.mass = nm.min(max_m);
                }
                cell.nitrate = (cell.nitrate + dn).clamp(0.0, 1.0);
                cell.d_dna_damage = (cell.d_dna_damage + dd).max(0.0);
                if cell.nitrate < 0.1 {
                    cell.dead = true;
                }
                if cell.dead {
                    self.dead_indices.push(i);
                    if cell.cell_type != CellType::Lipocyte && cell.signals.iter().any(|&v| v.abs() >= 1e-5) {
                        dead_emitters.push(i);
                    }
                } else if cell_has_active_signals(cell) && self.signal_active_gen[i] < gen_active {
                    self.signal_active_gen[i] = gen_active;
                    self.active_signal_cells.push(i);
                }
            }
        } else {
            if self.share_cache.len() < n {
                self.share_cache.resize(n, (0.0, 0.0));
            }
            if self.nutrient_deltas.len() < n {
                self.nutrient_deltas.resize(n, (0.0, 0.0, 0.0));
            }
            self.share_cache[..n]
                .par_iter_mut()
                .zip(self.cells.par_iter())
                .with_min_len(1024)
                .for_each(|(sc, c)| {
                    if c.bond_count > 0 {
                        *sc = (c.effective_priority(), c.sharing_mass());
                    }
                });
            {
                let (cr, br, sr) = (&self.cells[..], &self.bonds[..], &self.share_cache[..n]);
                self.nutrient_deltas[..n]
                    .par_iter_mut()
                    .enumerate()
                    .with_min_len(512)
                    .for_each(|(i, nd)| {
                        if cr[i].bond_count > 0 {
                            *nd = eval_cell_nutrient_delta_cached(cr, br, sr, i, n, dt);
                        }
                    });
            }

            const PC: usize = 1024;
            let nc = (n + PC - 1) / PC;
            if self.dead_chunks.len() < nc {
                self.dead_chunks.resize_with(nc, Vec::new);
            }
            if self.signal_seed_chunks.len() < nc {
                self.signal_seed_chunks.resize_with(nc, Vec::new);
            }
            for ch in &mut self.dead_chunks[..nc] { ch.clear(); }
            for ch in &mut self.signal_seed_chunks[..nc] { ch.clear(); }

            self.cells
                .par_chunks_mut(PC)
                .zip(self.nutrient_deltas[..n].par_chunks(PC))
                .zip(self.dead_chunks[..nc].par_iter_mut())
                .zip(self.signal_seed_chunks[..nc].par_iter_mut())
                .enumerate()
                .for_each(|(ci, (((cc, nc_sl), dc), sc))| {
                    let base = ci * PC;
                    for k in 0..cc.len() {
                        let cell = &mut cc[k];
                        if cell.bond_count == 0 {
                            continue;
                        }
                        let (dm, dn, dd) = nc_sl[k];
                        let nm = cell.mass + dm;
                        let max_m = cell.max_mass();
                        if !nm.is_finite() || nm < MIN_MASS {
                            cell.mass = if nm.is_finite() { nm.max(0.0) } else { 0.0 };
                            cell.dead = true;
                        } else {
                            cell.mass = nm.min(max_m);
                        }
                        cell.nitrate = (cell.nitrate + dn).clamp(0.0, 1.0);
                        cell.d_dna_damage = (cell.d_dna_damage + dd).max(0.0);
                        if cell.nitrate < 0.1 {
                            cell.dead = true;
                        }
                        if cell.dead {
                            dc.push(base + k);
                            if cell.cell_type != CellType::Lipocyte
                                && cell.signals.iter().any(|&v| v.abs() >= 1e-5)
                            {
                                sc.push(base + k);
                            }
                        } else if cell_has_active_signals(cell) {
                            sc.push(base + k);
                        }
                    }
                });

            for ch in &self.dead_chunks[..nc] {
                if !ch.is_empty() {
                    self.dead_indices.extend_from_slice(ch);
                }
            }
            for ch in &self.signal_seed_chunks[..nc] {
                for &idx in ch {
                    if self.cells[idx].dead {
                        dead_emitters.push(idx);
                    } else if self.signal_active_gen[idx] < gen_active {
                        self.signal_active_gen[idx] = gen_active;
                        self.active_signal_cells.push(idx);
                    }
                }
            }
        }

        for i in dead_emitters {
            let row = &self.bonds[i];
            for b in 0..self.cells[i].bond_count.min(MAX_BONDS) {
                let j = row[b].partner as usize;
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

        if self.active_signal_cells.is_empty() {
            return !self.dead_indices.is_empty();
        }

        if self.active_signal_cells.len() * 2 >= n && n >= PAR_THRESHOLD {
            if self.signal_ping.len() < n {
                self.signal_ping.resize(n, [0.0; 4]);
            }
            self.signal_ping[..n]
                .par_iter_mut()
                .zip(self.cells.par_iter())
                .with_min_len(1024)
                .for_each(|(sp, c)| *sp = c.signals);
            for _ in 0..4 {
                {
                    let (cr, br, sr) = (&self.cells[..], &self.bonds[..], &self.signal_ping[..n]);
                    self.signal_next[..n]
                        .par_iter_mut()
                        .enumerate()
                        .with_min_len(1024)
                        .for_each(|(i, os)| {
                            let ci = &cr[i];
                            let s_i = sr[i];
                            if ci.dead || ci.bond_count == 0 {
                                *os = s_i;
                                return;
                            }
                            let any_here = s_i[0].abs() >= 1e-5
                                || s_i[1].abs() >= 1e-5
                                || s_i[2].abs() >= 1e-5
                                || s_i[3].abs() >= 1e-5
                                || ci.cell_type == CellType::Neurocyte
                                || ci.signal_targets.iter().any(|&v| v.abs() >= 1e-5);
                            if !any_here {
                                let row = &br[i];
                                let mut nb_active = false;
                                for b in 0..ci.bond_count.min(MAX_BONDS) {
                                    let j = row[b].partner as usize;
                                    if j < n && j != i {
                                        let sj = sr[j];
                                        if sj[0].abs() >= 1e-5
                                            || sj[1].abs() >= 1e-5
                                            || sj[2].abs() >= 1e-5
                                            || sj[3].abs() >= 1e-5
                                        {
                                            nb_active = true;
                                            break;
                                        }
                                    }
                                }
                                if !nb_active {
                                    *os = s_i;
                                    return;
                                }
                            }
                            *os = eval_cell_signal_substep_buf(cr, br, sr, i, n, h);
                        });
                }
                std::mem::swap(&mut self.signal_ping, &mut self.signal_next);
            }
            self.cells
                .par_iter_mut()
                .zip(self.signal_ping[..n].par_iter())
                .with_min_len(1024)
                .for_each(|(c, &ns)| {
                    if c.bond_count > 0 && !c.dead {
                        c.signals = ns;
                        c.signal_targets = [0.0; 4];
                    }
                });
            return !self.dead_indices.is_empty();
        }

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
                    let row = &self.bonds[i];
                    for b in 0..self.cells[i].bond_count.min(MAX_BONDS) {
                        let j = row[b].partner as usize;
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
                    self.signal_next[idx] = eval_cell_signal_substep(&self.cells, &self.bonds, i, n, h);
                }
            } else {
                let (cr, br, ar) = (&self.cells[..], &self.bonds[..], &self.active_signal_cells[..]);
                self.signal_next[..active_len]
                    .par_iter_mut()
                    .zip(ar.par_iter())
                    .for_each(|(os, &i)| {
                        *os = eval_cell_signal_substep(cr, br, i, n, h);
                    });
            }
            for (idx, &i) in self.active_signal_cells.iter().enumerate() {
                self.cells[i].signals = self.signal_next[idx];
            }
        }
        for &i in &self.active_signal_cells {
            self.cells[i].signal_targets = [0.0; 4];
        }
        !self.dead_indices.is_empty()
    }

    fn remove_dead_cells_bulk(&mut self) {
        let n = self.cells.len();
        if n == 0 { return; }
        let dr2 = self.config.dish_radius * self.config.dish_radius;
        let max_foods = self.config.max_foods;
        let mut remap = std::mem::take(&mut self.dead_remap);
        remap.clear();
        remap.resize(n, u32::MAX);
        let mut write = 0usize;
        for i in 0..n {
            if self.cells[i].dead {
                if self.record_code_die_events && self.pending_die_events.len() < 256 {
                    self.pending_die_events.push(cell_to_lua_snapshot(&self.cells[i]));
                }
                let bx = self.cells[i].x; let by = self.cells[i].y; let bmass = self.cells[i].body_mass();
                let coat = if self.cells[i].cell_type == CellType::Lipocyte { 0.5 } else { 0.0 };
                if bx.is_finite() && by.is_finite() && bmass.is_finite() && bmass > 0.0 && (bx * bx + by * by) < dr2 && self.foods.len() < max_foods {
                    self.foods.push(Food::new_coated(bx, by, 0.9 * bmass, coat));
                }
            } else {
                remap[i] = write as u32;
                if write != i { self.cells.swap(write, i); self.bonds.swap(write, i); }
                write += 1;
            }
        }
        self.cells.truncate(write);
        self.bonds.truncate(write);
        if write > 0 {
            let remap_ref: &[u32] = &remap;
            let patch_row = |(i, (c, row)): (usize, (&mut Cell, &mut BondRow))| {
                let bc = c.bond_count.min(MAX_BONDS);
                if bc == 0 { return; }
                let mut out_b = 0usize;
                for b in 0..bc {
                    let old_p = row[b].partner as usize;
                    if old_p < n {
                        let np = remap_ref[old_p];
                        if np != u32::MAX && np as usize != i {
                            row[out_b] = row[b]; row[out_b].partner = np; out_b += 1;
                        }
                    }
                }
                for b in out_b..bc { row[b] = AdhesinBond::default(); }
                c.bond_count = out_b;
                c.prev_bond_count = c.prev_bond_count.min(out_b);
            };
            if write < PAR_THRESHOLD {
                for item in self.cells.iter_mut().zip(self.bonds.iter_mut()).enumerate() { patch_row(item); }
            } else {
                self.cells.par_iter_mut().zip(self.bonds.par_iter_mut()).enumerate().with_min_len(1024).for_each(patch_row);
            }
        }
        self.dead_remap = remap;
    }

    fn remove_dead_at_collected(&mut self) {
        if self.dead_indices.is_empty() { return; }
        if self.dead_indices.len() >= (self.cells.len() / 8).max(2048) {
            self.dead_indices.clear();
            self.remove_dead_cells_bulk();
            return;
        }
        self.dead_indices.sort_unstable_by(|a, b| b.cmp(a));
        self.dead_indices.dedup();
        let dr = self.config.dish_radius;
        let dr2 = dr * dr;
        let n_dead = self.dead_indices.len();
        for di in 0..n_dead {
            let i = self.dead_indices[di];
            if i >= self.cells.len() || !self.cells[i].dead {
                continue;
            }
            if self.record_code_die_events && self.pending_die_events.len() < 256 {
                self.pending_die_events.push(cell_to_lua_snapshot(&self.cells[i]));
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
                let partner = self.bonds[i][b].partner as usize;
                if partner < self.cells.len() && partner != i {
                    let pb = self.cells[partner].bond_count.min(MAX_BONDS);
                    if let Some(slot) = (0..pb).find(|&s| self.bonds[partner][s].partner as usize == i) {
                        self.cells[partner].remove_bond_slot(&mut self.bonds[partner], slot);
                    }
                }
            }
            let last = self.cells.len() - 1;
            if i != last {
                let last_bcount = self.cells[last].bond_count.min(MAX_BONDS);
                for b in 0..last_bcount {
                    let partner = self.bonds[last][b].partner as usize;
                    if partner < self.cells.len() && partner != last && partner != i {
                        let pb = self.cells[partner].bond_count.min(MAX_BONDS);
                        for s in 0..pb {
                            if self.bonds[partner][s].partner as usize == last {
                                self.bonds[partner][s].partner = i as u32;
                                break;
                            }
                        }
                    }
                }
            }
            self.cells.swap_remove(i);
            self.bonds.swap_remove(i);
        }
        self.dead_indices.clear();
    }

    fn remove_dead_cells(&mut self) {
        if self.cells.len() >= 2_048 {
            let dead_cnt = self.cells.iter().filter(|c| c.dead).count();
            if dead_cnt == 0 { return; }
            if dead_cnt >= (self.cells.len() / 8).max(2048) {
                self.remove_dead_cells_bulk();
                return;
            }
        }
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
                let partner = self.bonds[i][b].partner as usize;
                if partner < self.cells.len() && partner != i {
                    let pb = self.cells[partner].bond_count.min(MAX_BONDS);
                    if let Some(slot) = (0..pb).find(|&s| self.bonds[partner][s].partner as usize == i) {
                        self.cells[partner].remove_bond_slot(&mut self.bonds[partner], slot);
                    }
                }
            }
            let last = self.cells.len() - 1;
            if i != last {
                let last_bcount = self.cells[last].bond_count.min(MAX_BONDS);
                for b in 0..last_bcount {
                    let partner = self.bonds[last][b].partner as usize;
                    if partner < self.cells.len() && partner != last && partner != i {
                        let pb = self.cells[partner].bond_count.min(MAX_BONDS);
                        for s in 0..pb {
                            if self.bonds[partner][s].partner as usize == last {
                                self.bonds[partner][s].partner = i as u32;
                                break;
                            }
                        }
                    }
                }
            }
            self.cells.swap_remove(i);
            self.bonds.swap_remove(i);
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
        signals: c.signals,
        injury: c.injury,
        dna_damage: c.dna_damage,
    }
}
