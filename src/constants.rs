#![allow(dead_code)]

// Exact physical bounds from Cell.java / CellWorld.java
pub const MIN_R: f64 = 0.013_416_407_864_998_739; // sqrt(1.8e-4)
pub const MAX_R: f64 = 0.03;
pub const MASS_TO_RADIUS_DIVISOR: f64 = 400.0;
pub const MIN_MASS: f64 = 0.072; // 400 * 1.8e-4
pub const MAX_MASS: f64 = 0.36; // 400 * 0.03^2
pub const DEFAULT_SPAWN_MASS: f64 = 0.288;

// Visual shader constants from cell_frag.glsl & tail_vert.glsl
pub const NUCLEUS_RADIUS: f32 = 0.005;
pub const MEMBRANE_WIDTH: f32 = 0.002;
pub const FLAGELLUM_LENGTH: f64 = 0.12;
pub const TAIL_PHASE_TO_RAD: f64 = 112.5;

// Food parameters from CellWorld.java & Environment.java
pub const FOOD_RADIUS: f64 = 0.005;
pub const FOOD_MASS: f64 = 0.25;
pub const FOOD_DROP_MASS: f64 = 1.152;
pub const FOOD_DECAY_RATE: f64 = 0.006;
pub const FOOD_EAT_RATE: f64 = 1.0;
pub const FOOD_SPAWN_RATE: f64 = 10.5;

// Petri dish & environment defaults
pub const DISH_RADIUS: f64 = 3.0;
pub const VISCOSITY: f64 = 60.0;
pub const SALINITY: f64 = 0.3;
pub const NITRATE_ENV: f64 = 1.0;
pub const GRAVITY: f64 = 0.0;
pub const GRADIENT_G: f64 = 0.0;

// Soft-body & boundary contact constants
pub const CELL_REPULSION_K: f64 = 500.0;
pub const WALL_REPULSION_K: f64 = 500.0;
pub const STATIC_FRICTION: f64 = 0.5;
pub const DYNAMIC_FRICTION: f64 = 0.3;

// Timestep constants
pub const SIM_DT: f64 = 0.02;
pub const FIXED_DT: f64 = 1.0 / 60.0;
pub const SPIRAL_CAP_DT: f64 = 0.1;

// Fixed capacities & spatial grid limits
pub const VANILLA_MODES: usize = 40;
pub const MAX_MODES: usize = 100;
pub const VANILLA_SIGNALS: usize = 4;
pub const MAX_SIGNALS: usize = 100;

use std::sync::atomic::{AtomicBool, Ordering};
static EXTENDED_LIMITS_ENABLED: AtomicBool = AtomicBool::new(false);

#[inline]
pub fn extended_limits_enabled() -> bool {
    EXTENDED_LIMITS_ENABLED.load(Ordering::Relaxed)
}

#[inline]
pub fn set_extended_limits_enabled(enabled: bool) {
    EXTENDED_LIMITS_ENABLED.store(enabled, Ordering::Relaxed);
}

#[inline]
pub fn active_modes() -> usize {
    if extended_limits_enabled() { MAX_MODES } else { VANILLA_MODES }
}

#[inline]
pub fn active_signals() -> usize {
    if extended_limits_enabled() { MAX_SIGNALS } else { VANILLA_SIGNALS }
}
pub const MAX_BONDS: usize = 20;
pub const HASH_BUCKETS: usize = 65_536;
pub const MAX_NEIGHBOR_CHECKS: usize = 24;
pub const MAX_CELLS: usize = 50_000;
pub const MAX_FOODS: usize = 60_000;