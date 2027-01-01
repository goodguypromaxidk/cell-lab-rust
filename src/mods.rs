#![allow(dead_code)]

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use mlua::{Function, HookTriggers, Lua, LuaOptions, RegistryKey, StdLib, Table, Value, VmState};

pub const PC_LIGHTING_MOD_ID: &str = "pc_dev_lighting";

const LUA_HOOK_STEP: u32 = 10_000;
const LUA_OPS_LIMIT_PER_TICK: u32 = 2_000_000;
const MAX_LUA_MEMORY_BYTES: usize = 16 * 1024 * 1024;
const MAX_DRAW_CMDS_PER_FRAME: usize = 512;
const MAX_FOOD_SPAWNS_PER_TICK: usize = 64;
const MAX_TOASTS_PER_TICK: usize = 4;
const MAX_CELL_MUTS_PER_TICK: usize = 4_096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModKind {
    Visual,
    Code,
    Audio,
}

impl ModKind {
    pub fn badge(self) -> &'static str {
        match self {
            ModKind::Visual => "[VISUAL]",
            ModKind::Code => "[CODE]",
            ModKind::Audio => "[AUDIO]",
        }
    }

    pub fn from_str_lossy(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "visual" | "shader" | "graphics" => Some(ModKind::Visual),
            "code" | "script" | "logic" | "plugin" | "lua" => Some(ModKind::Code),
            "audio" | "sound" | "sfx" | "music" | "soundpack" => Some(ModKind::Audio),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QualityPreset {
    Off,
    Low,
    Medium,
    High,
}

impl QualityPreset {
    pub const ALL: [QualityPreset; 4] = [
        QualityPreset::Off,
        QualityPreset::Low,
        QualityPreset::Medium,
        QualityPreset::High,
    ];

    pub fn label(self) -> &'static str {
        match self {
            QualityPreset::Off => "Off",
            QualityPreset::Low => "Low",
            QualityPreset::Medium => "Medium",
            QualityPreset::High => "High",
        }
    }

    pub fn as_key(self) -> &'static str {
        match self {
            QualityPreset::Off => "off",
            QualityPreset::Low => "low",
            QualityPreset::Medium => "medium",
            QualityPreset::High => "high",
        }
    }

    pub fn from_key(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "0" => QualityPreset::Off,
            "low" | "1" => QualityPreset::Low,
            "medium" | "med" | "2" => QualityPreset::Medium,
            _ => QualityPreset::High,
        }
    }

    pub fn shader_level(self) -> f32 {
        match self {
            QualityPreset::Off => 0.0,
            QualityPreset::Low => 1.0,
            QualityPreset::Medium => 2.0,
            QualityPreset::High => 3.0,
        }
    }

    pub fn rt_scale(self) -> f32 {
        match self {
            QualityPreset::Off => 0.0,
            QualityPreset::Low => 0.45,
            QualityPreset::Medium => 0.70,
            QualityPreset::High => 1.0,
        }
    }
}

pub const DEFAULT_SIGNAL_COLORS: [[f32; 3]; 4] = [
    [0.10, 0.90, 1.00], // S1: Cyan
    [1.00, 0.22, 0.85], // S2: Magenta
    [1.00, 0.78, 0.15], // S3: Gold
    [0.18, 1.00, 0.48], // S4: Emerald
];

pub fn default_signal_color(ch: usize) -> [f32; 3] {
    if ch < 4 {
        return DEFAULT_SIGNAL_COLORS[ch];
    }
    // Golden-angle HSV palette so S5-S100 glow in distinct colors automatically
    let h = ((ch as f32) * 0.618_034).fract() * 6.0;
    let s = 0.85_f32;
    let v = 1.0_f32;
    let c = v * s;
    let x = c * (1.0 - ((h % 2.0) - 1.0).abs());
    let m = v - c;
    let (r, g, b) = match h.floor() as i32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    [r + m, g + m, b + m]
}

pub fn default_signal_colors_100() -> [[f32; 3]; 100] {
    let mut out = [[0.0_f32; 3]; 100];
    for ch in 0..100 {
        out[ch] = default_signal_color(ch);
    }
    out
}

#[derive(Clone, Copy, Debug)]
pub struct LightingConfig {
    pub quality: QualityPreset,
    pub shadow_darkness: f32,
    pub shadow_shade: f32,
    pub shadow_softness: f32,
    pub light_shafts: f32,
    pub bloom: f32,
    pub bloom_radius: f32,
    pub signal_glow_enabled: bool,
    pub signal_glow_intensity: f32,
    pub signal_colors: [[f32; 3]; 100],
    pub sun_override_enabled: bool,
    pub sun_override_deg: f32,
}

impl Default for LightingConfig {
    fn default() -> Self {
        Self {
            quality: QualityPreset::High,
            shadow_darkness: 0.65,
            shadow_shade: 0.55,
            shadow_softness: 0.0,
            light_shafts: 0.35,
            bloom: 0.45,
            bloom_radius: 1.8,
            signal_glow_enabled: true,
            signal_glow_intensity: 1.0,
            signal_colors: default_signal_colors_100(),
            sun_override_enabled: false,
            sun_override_deg: 90.0,
        }
    }
}

impl LightingConfig {
    #[inline]
    pub fn is_active(&self) -> bool {
        self.quality != QualityPreset::Off
            && (self.shadow_darkness > 0.001
                || self.light_shafts > 0.001
                || self.bloom > 0.001
                || (self.signal_glow_enabled && self.signal_glow_intensity > 0.001))
    }

    #[inline]
    pub fn effective_sun_angle(&self, substrate_sun_angle: f64) -> f32 {
        if self.sun_override_enabled {
            self.sun_override_deg.to_radians()
        } else {
            substrate_sun_angle as f32
        }
    }
}

// ---------------------------------------------------------------------------
// Sandboxed Lua 5.4 [CODE] Mod Bridge Types
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub enum LuaDrawCommand {
    Rect {
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        r: f32,
        g: f32,
        b: f32,
        a: f32,
    },
    Line {
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
        thickness: f32,
        r: f32,
        g: f32,
        b: f32,
        a: f32,
    },
    DishHalf {
        surface_y: f32,
        top_r: f32,
        top_g: f32,
        top_b: f32,
        top_a: f32,
        bot_r: f32,
        bot_g: f32,
        bot_b: f32,
        bot_a: f32,
        surface_light: f32,
        water_light_falloff: f32,
        surface_wave: f32,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct CellZonePhysics {
    pub surface_y: f64,
    pub air_density: f64,
    pub air_viscosity: f64,
    pub air_gravity_mult: f64,
    pub water_density: Option<f64>,
    pub surface_light: Option<f64>,
    pub water_light_falloff: Option<f64>,
    pub food_spawn_zone: u8,
    pub food_gravity_mult: f64,
}

#[derive(Clone, Debug)]
pub struct ModParamDef {
    pub key: String,
    pub label: String,
    pub value: f32,
    pub default: f32,
    pub min: f32,
    pub max: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LuaConfigSnapshot {
    pub gravity: f64,
    pub density: f64,
    pub density_gradient: f64,
    pub viscosity: f64,
    pub light_amount: f64,
    pub light_range: f64,
    pub nutrient_rate: f64,
    pub nutrient_size: f64,
    pub nutrient_coating: f64,
    pub salinity: f64,
    pub nitrates: f64,
    pub radiation: f64,
    pub static_friction: f64,
    pub dynamic_friction: f64,
    pub kill_at_edge: bool,
    pub cell_aging: bool,
    pub mobile_food: bool,
    pub contaminate: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LuaConfigPatch {
    pub gravity: Option<f64>,
    pub density: Option<f64>,
    pub density_gradient: Option<f64>,
    pub viscosity: Option<f64>,
    pub light_amount: Option<f64>,
    pub light_range: Option<f64>,
    pub nutrient_rate: Option<f64>,
    pub nutrient_size: Option<f64>,
    pub nutrient_coating: Option<f64>,
    pub salinity: Option<f64>,
    pub nitrates: Option<f64>,
    pub radiation: Option<f64>,
    pub static_friction: Option<f64>,
    pub dynamic_friction: Option<f64>,
    pub kill_at_edge: Option<bool>,
    pub cell_aging: Option<bool>,
    pub mobile_food: Option<bool>,
    pub contaminate: Option<bool>,
}

impl LuaConfigPatch {
    pub fn is_empty(&self) -> bool {
        self.gravity.is_none()
            && self.density.is_none()
            && self.density_gradient.is_none()
            && self.viscosity.is_none()
            && self.light_amount.is_none()
            && self.light_range.is_none()
            && self.nutrient_rate.is_none()
            && self.nutrient_size.is_none()
            && self.nutrient_coating.is_none()
            && self.salinity.is_none()
            && self.nitrates.is_none()
            && self.radiation.is_none()
            && self.static_friction.is_none()
            && self.dynamic_friction.is_none()
            && self.kill_at_edge.is_none()
            && self.cell_aging.is_none()
            && self.mobile_food.is_none()
            && self.contaminate.is_none()
    }

    pub fn merge_from(&mut self, other: &LuaConfigPatch) {
        if other.gravity.is_some() { self.gravity = other.gravity; }
        if other.density.is_some() { self.density = other.density; }
        if other.density_gradient.is_some() { self.density_gradient = other.density_gradient; }
        if other.viscosity.is_some() { self.viscosity = other.viscosity; }
        if other.light_amount.is_some() { self.light_amount = other.light_amount; }
        if other.light_range.is_some() { self.light_range = other.light_range; }
        if other.nutrient_rate.is_some() { self.nutrient_rate = other.nutrient_rate; }
        if other.nutrient_size.is_some() { self.nutrient_size = other.nutrient_size; }
        if other.nutrient_coating.is_some() { self.nutrient_coating = other.nutrient_coating; }
        if other.salinity.is_some() { self.salinity = other.salinity; }
        if other.nitrates.is_some() { self.nitrates = other.nitrates; }
        if other.radiation.is_some() { self.radiation = other.radiation; }
        if other.static_friction.is_some() { self.static_friction = other.static_friction; }
        if other.dynamic_friction.is_some() { self.dynamic_friction = other.dynamic_friction; }
        if other.kill_at_edge.is_some() { self.kill_at_edge = other.kill_at_edge; }
        if other.cell_aging.is_some() { self.cell_aging = other.cell_aging; }
        if other.mobile_food.is_some() { self.mobile_food = other.mobile_food; }
        if other.contaminate.is_some() { self.contaminate = other.contaminate; }
    }

    pub fn apply_to_snapshot(&self, s: &mut LuaConfigSnapshot) {
        if let Some(v) = self.gravity { s.gravity = v; }
        if let Some(v) = self.density { s.density = v; }
        if let Some(v) = self.density_gradient { s.density_gradient = v; }
        if let Some(v) = self.viscosity { s.viscosity = v; }
        if let Some(v) = self.light_amount { s.light_amount = v; }
        if let Some(v) = self.light_range { s.light_range = v; }
        if let Some(v) = self.nutrient_rate { s.nutrient_rate = v; }
        if let Some(v) = self.nutrient_size { s.nutrient_size = v; }
        if let Some(v) = self.nutrient_coating { s.nutrient_coating = v; }
        if let Some(v) = self.salinity { s.salinity = v; }
        if let Some(v) = self.nitrates { s.nitrates = v; }
        if let Some(v) = self.radiation { s.radiation = v; }
        if let Some(v) = self.static_friction { s.static_friction = v; }
        if let Some(v) = self.dynamic_friction { s.dynamic_friction = v; }
        if let Some(v) = self.kill_at_edge { s.kill_at_edge = v; }
        if let Some(v) = self.cell_aging { s.cell_aging = v; }
        if let Some(v) = self.mobile_food { s.mobile_food = v; }
        if let Some(v) = self.contaminate { s.contaminate = v; }
    }
}

#[derive(Clone, Debug)]
pub struct LuaCellSnapshot {
    pub id: u64,
    pub x: f64,
    pub y: f64,
    pub vx: f64,
    pub vy: f64,
    pub radius: f64,
    pub mass: f64,
    pub nitrate: f64,
    pub age: f64,
    pub angle: f64,
    pub mode: usize,
    pub cell_type: &'static str,
    pub color: [f32; 3],
    pub bond_count: usize,
    pub signals: [f64; 4],
    pub injury: f32,
    pub dna_damage: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct LuaCellMutation {
    pub id: u64,
    pub vx: Option<f64>,
    pub vy: Option<f64>,
    pub mass: Option<f64>,
    pub nitrate: Option<f64>,
    pub signals: [Option<f64>; 4],
    pub injury: Option<f32>,
    pub dna_damage: Option<f32>,
    pub dead: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct LuaFoodSpawn {
    pub x: f64,
    pub y: f64,
    pub mass: f64,
}

#[derive(Clone, Debug)]
pub struct LuaToast {
    pub message: String,
    pub is_error: bool,
}

#[derive(Clone, Debug)]
pub enum ChallengeOutcome {
    Win,
    Fail(String),
}

#[derive(Clone, Debug, Default)]
pub struct ModStepEffects {
    pub config_patch: Option<LuaConfigPatch>,
    pub food_spawns: Vec<LuaFoodSpawn>,
    pub cell_mutations: Vec<LuaCellMutation>,
    pub toasts: Vec<LuaToast>,
    pub challenge_outcome: Option<ChallengeOutcome>,
    pub zone_physics: Option<CellZonePhysics>,
}

impl ModStepEffects {
    pub fn merge_from(&mut self, other: ModStepEffects) {
        if let Some(ref patch) = other.config_patch {
            if let Some(ref mut dst) = self.config_patch {
                dst.merge_from(patch);
            } else {
                self.config_patch = Some(*patch);
            }
        }
        self.food_spawns.extend(other.food_spawns);
        self.cell_mutations.extend(other.cell_mutations);
        self.toasts.extend(other.toasts);
        if other.challenge_outcome.is_some() {
            self.challenge_outcome = other.challenge_outcome;
        }
        if other.zone_physics.is_some() {
            self.zone_physics = other.zone_physics;
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ModWorldContext {
    pub time: f64,
    pub dish_radius: f64,
    pub cell_count: usize,
    pub food_count: usize,
    pub config: LuaConfigSnapshot,
    pub cells: Vec<LuaCellSnapshot>,
}

#[derive(Default)]
struct LuaSharedState {
    time: f64,
    dish_radius: f64,
    cell_count: usize,
    food_count: usize,
    config: LuaConfigSnapshot,
    params: HashMap<String, f64>,
    cells: Vec<LuaCellSnapshot>,
    effects: ModStepEffects,
    draw_commands: Vec<LuaDrawCommand>,
    toast_count_this_tick: usize,
}

impl LuaSharedState {
    fn sync_ctx(&mut self, ctx: &ModWorldContext, param_defs: &[ModParamDef], copy_cells: bool) {
        self.time = ctx.time;
        self.dish_radius = ctx.dish_radius;
        self.cell_count = ctx.cell_count;
        self.food_count = ctx.food_count;
        self.config = ctx.config;
        if self.params.len() != param_defs.len() {
            self.params.clear();
        }
        for p in param_defs {
            if let Some(slot) = self.params.get_mut(&p.key) {
                *slot = p.value as f64;
            } else {
                self.params.insert(p.key.clone(), p.value as f64);
            }
        }
        if copy_cells {
            self.cells.clear();
            self.cells.extend_from_slice(&ctx.cells);
        } else {
            self.cells.clear();
        }
    }

    fn reset_tick_outputs(&mut self) {
        self.effects = ModStepEffects::default();
        self.toast_count_this_tick = 0;
    }

    fn push_toast(&mut self, message: String, is_error: bool) {
        if self.toast_count_this_tick >= MAX_TOASTS_PER_TICK {
            return;
        }
        self.toast_count_this_tick += 1;
        let clipped = if message.len() > 200 {
            format!("{}...", &message[..197])
        } else {
            message
        };
        self.effects.toasts.push(LuaToast {
            message: clipped,
            is_error,
        });
    }
}

struct CodeModRuntime {
    name: String,
    // Drop RegistryKeys before Lua
    on_start: Option<RegistryKey>,
    on_step: Option<RegistryKey>,
    on_draw: Option<RegistryKey>,
    on_cell_divide: Option<RegistryKey>,
    on_cell_die: Option<RegistryKey>,
    lua: Lua,
    state: Arc<Mutex<LuaSharedState>>,
    ops_counter: Arc<AtomicU32>,
    needs_start: bool,
    faulted: bool,
    uses_for_each_cell: bool,
    uses_only_smart_cells: bool,
    needs_per_substep: bool,
}

impl CodeModRuntime {
    fn load(id: &str, name: &str, source: &str) -> Result<Self, String> {
        let safe_libs = StdLib::MATH | StdLib::TABLE | StdLib::STRING | StdLib::UTF8;
        let lua = Lua::new_with(safe_libs, LuaOptions::default())
            .map_err(|e| format!("Failed to initialize Lua 5.4 VM: {}", e))?;

        let _ = lua.set_memory_limit(MAX_LUA_MEMORY_BYTES);

        // Hard-strip any unsafe or dynamic-loading globals
        let globals = lua.globals();
        for forbidden in [
            "os",
            "io",
            "package",
            "debug",
            "require",
            "dofile",
            "loadfile",
            "load",
            "collectgarbage",
        ] {
            let _ = globals.set(forbidden, Value::Nil);
        }

        let ops_counter = Arc::new(AtomicU32::new(0));
        let ops_hook = Arc::clone(&ops_counter);
        let _ = lua.set_hook(
            HookTriggers::new().every_nth_instruction(LUA_HOOK_STEP),
            move |_, _| {
                let total = ops_hook
                    .fetch_add(LUA_HOOK_STEP, Ordering::Relaxed)
                    .saturating_add(LUA_HOOK_STEP);
                if total >= LUA_OPS_LIMIT_PER_TICK {
                    return Err(mlua::Error::RuntimeError(format!(
                        "Instruction limit exceeded (>{} ops per tick)",
                        LUA_OPS_LIMIT_PER_TICK
                    )));
                }
                Ok(VmState::Continue)
            },
        );

        let state = Arc::new(Mutex::new(LuaSharedState::default()));
        register_lua_api(&lua, &globals, &state)
            .map_err(|e| format!("Failed to register Lua API: {}", e))?;

        ops_counter.store(0, Ordering::Relaxed);
        let chunk_name = format!("@mods/{}", id);
        lua.load(source)
            .set_name(&chunk_name)
            .exec()
            .map_err(|e| format!("{}", e))?;

        let on_start = extract_callback(&lua, &globals, "on_start")?;
        let on_step = extract_callback(&lua, &globals, "on_step")?;
        let on_draw = extract_callback(&lua, &globals, "on_draw")?;
        let on_cell_divide = extract_callback(&lua, &globals, "on_cell_divide")?;
        let on_cell_die = extract_callback(&lua, &globals, "on_cell_die")?;
        let has_full_cells = source.contains("for_each_cell");
        let has_smart_cells = source.contains("for_each_smart_cell");
        let uses_for_each_cell = has_full_cells || has_smart_cells;
        let uses_only_smart_cells = has_smart_cells && !has_full_cells;
        let needs_per_substep = has_full_cells
            || source.contains("spawn_food")
            || source.contains("win_challenge")
            || source.contains("fail_challenge")
            || on_cell_divide.is_some()
            || on_cell_die.is_some();

        Ok(Self {
            name: name.to_string(),
            on_start,
            on_step,
            on_draw,
            on_cell_divide,
            on_cell_die,
            lua,
            state,
            ops_counter,
            needs_start: true,
            faulted: false,
            uses_for_each_cell,
            uses_only_smart_cells,
            needs_per_substep,
        })
    }

    fn record_fault(
        &mut self,
        hook: &str,
        err: mlua::Error,
        entry_error: &mut Option<String>,
        toasts: &mut Vec<LuaToast>,
    ) {
        let msg = format!("{}: {}", hook, err);
        self.faulted = true;
        *entry_error = Some(msg.clone());
        toasts.push(LuaToast {
            message: format!("Mod '{}' stopped — {}", self.name, msg),
            is_error: true,
        });
    }

    fn run_on_start_if_needed(
        &mut self,
        ctx: &ModWorldContext,
        param_defs: &[ModParamDef],
        entry_error: &mut Option<String>,
        out: &mut ModStepEffects,
    ) {
        if self.faulted || !self.needs_start {
            return;
        }
        self.needs_start = false;
        let Some(key) = self.on_start.as_ref() else {
            return;
        };
        {
            let mut guard = self.state.lock().unwrap();
            guard.sync_ctx(ctx, param_defs, self.uses_for_each_cell);
            guard.reset_tick_outputs();
        }
        self.ops_counter.store(0, Ordering::Relaxed);
        let res = self
            .lua
            .registry_value::<Function>(key)
            .and_then(|f| f.call::<()>(()));
        let effects = {
            let mut guard = self.state.lock().unwrap();
            std::mem::take(&mut guard.effects)
        };
        out.merge_from(effects);
        if let Err(err) = res {
            self.record_fault("on_start", err, entry_error, &mut out.toasts);
        }
    }

    fn run_on_step(
        &mut self,
        dt: f64,
        ctx: &ModWorldContext,
        param_defs: &[ModParamDef],
        entry_error: &mut Option<String>,
        out: &mut ModStepEffects,
    ) {
        if self.faulted {
            return;
        }
        self.run_on_start_if_needed(ctx, param_defs, entry_error, out);
        if self.faulted {
            return;
        }
        let Some(key) = self.on_step.as_ref() else {
            return;
        };
        {
            let mut guard = self.state.lock().unwrap();
            guard.sync_ctx(ctx, param_defs, self.uses_for_each_cell);
            if let Some(ref patch) = out.config_patch {
                patch.apply_to_snapshot(&mut guard.config);
            }
            guard.reset_tick_outputs();
        }
        self.ops_counter.store(0, Ordering::Relaxed);
        let res = self
            .lua
            .registry_value::<Function>(key)
            .and_then(|f| f.call::<()>(dt));
        let effects = {
            let mut guard = self.state.lock().unwrap();
            std::mem::take(&mut guard.effects)
        };
        out.merge_from(effects);
        if let Err(err) = res {
            self.record_fault("on_step", err, entry_error, &mut out.toasts);
        }
    }

    fn run_on_draw(
        &mut self,
        ctx: &ModWorldContext,
        param_defs: &[ModParamDef],
        entry_error: &mut Option<String>,
        cmds_out: &mut Vec<LuaDrawCommand>,
        toasts_out: &mut Vec<LuaToast>,
    ) {
        if self.faulted {
            return;
        }
        let Some(key) = self.on_draw.as_ref() else {
            return;
        };
        {
            let mut guard = self.state.lock().unwrap();
            guard.sync_ctx(ctx, param_defs, false);
            guard.draw_commands.clear();
            guard.toast_count_this_tick = 0;
        }
        self.ops_counter.store(0, Ordering::Relaxed);
        let res = self
            .lua
            .registry_value::<Function>(key)
            .and_then(|f| f.call::<()>(()));
        let (cmds, mut draw_toasts) = {
            let mut guard = self.state.lock().unwrap();
            (
                std::mem::take(&mut guard.draw_commands),
                std::mem::take(&mut guard.effects.toasts),
            )
        };
        toasts_out.append(&mut draw_toasts);
        match res {
            Ok(()) => {
                if cmds_out.len() < MAX_DRAW_CMDS_PER_FRAME {
                    let avail = MAX_DRAW_CMDS_PER_FRAME - cmds_out.len();
                    cmds_out.extend(cmds.into_iter().take(avail));
                }
            }
            Err(err) => {
                self.record_fault("on_draw", err, entry_error, toasts_out);
            }
        }
    }

    fn run_cell_events(
        &mut self,
        hook_name: &str,
        key: Option<&RegistryKey>,
        events: &[LuaCellSnapshot],
        ctx: &ModWorldContext,
        param_defs: &[ModParamDef],
        entry_error: &mut Option<String>,
        out: &mut ModStepEffects,
    ) {
        if self.faulted || events.is_empty() {
            return;
        }
        let Some(key) = key else {
            return;
        };
        {
            let mut guard = self.state.lock().unwrap();
            guard.sync_ctx(ctx, param_defs, false);
            guard.reset_tick_outputs();
        }
        self.ops_counter.store(0, Ordering::Relaxed);
        let res = (|| -> mlua::Result<()> {
            let func = self.lua.registry_value::<Function>(key)?;
            let tbl = self.lua.create_table()?;
            for cell in events {
                if self.ops_counter.load(Ordering::Relaxed) >= LUA_OPS_LIMIT_PER_TICK {
                    break;
                }
                populate_cell_table(&tbl, cell)?;
                func.call::<()>(tbl.clone())?;
            }
            Ok(())
        })();
        let effects = {
            let mut guard = self.state.lock().unwrap();
            std::mem::take(&mut guard.effects)
        };
        out.merge_from(effects);
        if let Err(err) = res {
            self.record_fault(hook_name, err, entry_error, &mut out.toasts);
        }
    }
}

fn extract_callback(lua: &Lua, globals: &Table, name: &str) -> Result<Option<RegistryKey>, String> {
    let val: Value = globals
        .get(name)
        .map_err(|e| format!("Failed reading callback '{}': {}", name, e))?;
    match val {
        Value::Nil => Ok(None),
        Value::Function(f) => lua
            .create_registry_value(f)
            .map(Some)
            .map_err(|e| format!("Failed storing callback '{}': {}", name, e)),
        _ => Err(format!("Callback '{}' must be a Lua function", name)),
    }
}

fn make_cell_table(lua: &Lua, c: &LuaCellSnapshot) -> mlua::Result<Table> {
    let tbl = lua.create_table()?;
    populate_cell_table(&tbl, c)?;
    Ok(tbl)
}

fn populate_cell_table(tbl: &Table, c: &LuaCellSnapshot) -> mlua::Result<()> {
    tbl.set("id", c.id)?;
    tbl.set("x", c.x)?;
    tbl.set("y", c.y)?;
    tbl.set("vx", c.vx)?;
    tbl.set("vy", c.vy)?;
    tbl.set("radius", c.radius)?;
    tbl.set("mass", c.mass)?;
    tbl.set("nitrate", c.nitrate)?;
    tbl.set("age", c.age)?;
    tbl.set("angle", c.angle)?;
    tbl.set("mode", c.mode + 1)?;
    tbl.set("cell_type", c.cell_type)?;
    tbl.set("r", c.color[0])?;
    tbl.set("g", c.color[1])?;
    tbl.set("b", c.color[2])?;
    tbl.set("bond_count", c.bond_count)?;
    tbl.set("s1", c.signals[0])?;
    tbl.set("s2", c.signals[1])?;
    tbl.set("s3", c.signals[2])?;
    tbl.set("s4", c.signals[3])?;
    tbl.set("injury", c.injury as f64)?;
    tbl.set("dna_damage", c.dna_damage as f64)?;
    Ok(())
}

fn opt_num(tbl: &Table, key: &str, lo: f64, hi: f64) -> mlua::Result<Option<f64>> {
    match tbl.get::<Value>(key)? {
        Value::Nil => Ok(None),
        Value::Number(v) if v.is_finite() => Ok(Some(v.clamp(lo, hi))),
        Value::Integer(v) => Ok(Some((v as f64).clamp(lo, hi))),
        _ => Err(mlua::Error::RuntimeError(format!(
            "config.{} must be a finite number",
            key
        ))),
    }
}

fn opt_bool(tbl: &Table, key: &str) -> mlua::Result<Option<bool>> {
    match tbl.get::<Value>(key)? {
        Value::Nil => Ok(None),
        Value::Boolean(v) => Ok(Some(v)),
        _ => Err(mlua::Error::RuntimeError(format!(
            "config.{} must be a boolean",
            key
        ))),
    }
}

fn register_lua_api(lua: &Lua, globals: &Table, state: &Arc<Mutex<LuaSharedState>>) -> mlua::Result<()> {
    let world_tbl = lua.create_table()?;
    let draw_tbl = lua.create_table()?;
    let mod_tbl = lua.create_table()?;
    let lab_tbl = lua.create_table()?;

    // world.time()
    {
        let st = Arc::clone(state);
        world_tbl.set(
            "time",
            lua.create_function(move |_, ()| Ok(st.lock().unwrap().time))?,
        )?;
    }

    // world.dish_radius()
    {
        let st = Arc::clone(state);
        world_tbl.set(
            "dish_radius",
            lua.create_function(move |_, ()| Ok(st.lock().unwrap().dish_radius))?,
        )?;
    }

    // world.cell_count()
    {
        let st = Arc::clone(state);
        world_tbl.set(
            "cell_count",
            lua.create_function(move |_, ()| Ok(st.lock().unwrap().cell_count))?,
        )?;
    }

    // world.food_count()
    {
        let st = Arc::clone(state);
        world_tbl.set(
            "food_count",
            lua.create_function(move |_, ()| Ok(st.lock().unwrap().food_count))?,
        )?;
    }

    // world.get_config()
    {
        let st = Arc::clone(state);
        world_tbl.set(
            "get_config",
            lua.create_function(move |lua, ()| {
                let c = st.lock().unwrap().config;
                let t = lua.create_table()?;
                t.set("gravity", c.gravity)?;
                t.set("density", c.density)?;
                t.set("density_gradient", c.density_gradient)?;
                t.set("viscosity", c.viscosity)?;
                t.set("light_amount", c.light_amount)?;
                t.set("light_range", c.light_range)?;
                t.set("nutrient_rate", c.nutrient_rate)?;
                t.set("nutrient_size", c.nutrient_size)?;
                t.set("nutrient_coating", c.nutrient_coating)?;
                t.set("salinity", c.salinity)?;
                t.set("nitrates", c.nitrates)?;
                t.set("radiation", c.radiation)?;
                t.set("static_friction", c.static_friction)?;
                t.set("dynamic_friction", c.dynamic_friction)?;
                t.set("kill_at_edge", c.kill_at_edge)?;
                t.set("cell_aging", c.cell_aging)?;
                t.set("mobile_food", c.mobile_food)?;
                t.set("contaminate", c.contaminate)?;
                Ok(t)
            })?,
        )?;
    }

    // world.set_config(tbl)
    {
        let st = Arc::clone(state);
        world_tbl.set(
            "set_config",
            lua.create_function(move |_, tbl: Table| {
                let patch = LuaConfigPatch {
                    gravity: opt_num(&tbl, "gravity", -1.0, 1.0)?,
                    density: opt_num(&tbl, "density", -3.3, 3.3)?,
                    density_gradient: opt_num(&tbl, "density_gradient", 0.0, 1.0)?,
                    viscosity: opt_num(&tbl, "viscosity", 0.0, 150.0)?,
                    light_amount: opt_num(&tbl, "light_amount", 0.0, 2.0)?,
                    light_range: opt_num(&tbl, "light_range", 0.1, 2.0)?,
                    nutrient_rate: opt_num(&tbl, "nutrient_rate", 0.0, 15.0)?,
                    nutrient_size: opt_num(&tbl, "nutrient_size", 0.02, 1.15)?,
                    nutrient_coating: opt_num(&tbl, "nutrient_coating", 0.0, 1.0)?,
                    salinity: opt_num(&tbl, "salinity", 0.0, 1.0)?,
                    nitrates: opt_num(&tbl, "nitrates", 0.0, 1.0)?,
                    radiation: opt_num(&tbl, "radiation", 0.0, 0.09)?,
                    static_friction: opt_num(&tbl, "static_friction", 0.0, 8.0)?,
                    dynamic_friction: opt_num(&tbl, "dynamic_friction", 0.0, 8.0)?,
                    kill_at_edge: opt_bool(&tbl, "kill_at_edge")?,
                    cell_aging: opt_bool(&tbl, "cell_aging")?,
                    mobile_food: opt_bool(&tbl, "mobile_food")?,
                    contaminate: opt_bool(&tbl, "contaminate")?,
                };
                if !patch.is_empty() {
                    let mut guard = st.lock().unwrap();
                    patch.apply_to_snapshot(&mut guard.config);
                    if let Some(ref mut existing) = guard.effects.config_patch {
                        existing.merge_from(&patch);
                    } else {
                        guard.effects.config_patch = Some(patch);
                    }
                }
                Ok(())
            })?,
        )?;
    }

    // world.for_each_cell(fn) — reuses one Lua table to minimize GC pressure.
    // Modifying vx, vy, mass, nitrate, or setting dead = true queues a Rust cell mutation.
    {
        let st = Arc::clone(state);
        world_tbl.set(
            "for_each_cell",
            lua.create_function(move |lua, func: Function| {
                let snapshot = { st.lock().unwrap().cells.clone() };
                let mut mutations = Vec::new();
                let tbl = lua.create_table()?;
                for c in &snapshot {
                    populate_cell_table(&tbl, c)?;
                    tbl.set("dead", false)?;
                    func.call::<()>(tbl.clone())?;

                    let nvx: f64 = tbl.get("vx")?;
                    let nvy: f64 = tbl.get("vy")?;
                    let nmass: f64 = tbl.get("mass")?;
                    let nnit: f64 = tbl.get("nitrate")?;
                    let ns1: f64 = tbl.get("s1")?;
                    let ns2: f64 = tbl.get("s2")?;
                    let ns3: f64 = tbl.get("s3")?;
                    let ns4: f64 = tbl.get("s4")?;
                    let ninj: f64 = tbl.get("injury")?;
                    let ndna: f64 = tbl.get("dna_damage")?;
                    let ndead: bool = tbl.get("dead")?;
                    let vx_chg = nvx.is_finite() && (nvx - c.vx).abs() > 1e-9;
                    let vy_chg = nvy.is_finite() && (nvy - c.vy).abs() > 1e-9;
                    let m_chg = nmass.is_finite() && (nmass - c.mass).abs() > 1e-9;
                    let n_chg = nnit.is_finite() && (nnit - c.nitrate).abs() > 1e-9;
                    let s1_chg = ns1.is_finite() && (ns1 - c.signals[0]).abs() > 1e-9;
                    let s2_chg = ns2.is_finite() && (ns2 - c.signals[1]).abs() > 1e-9;
                    let s3_chg = ns3.is_finite() && (ns3 - c.signals[2]).abs() > 1e-9;
                    let s4_chg = ns4.is_finite() && (ns4 - c.signals[3]).abs() > 1e-9;
                    let inj_chg = ninj.is_finite() && (ninj - c.injury as f64).abs() > 1e-6;
                    let dna_chg = ndna.is_finite() && (ndna - c.dna_damage as f64).abs() > 1e-6;
                    if vx_chg || vy_chg || m_chg || n_chg || s1_chg || s2_chg || s3_chg || s4_chg || inj_chg || dna_chg || ndead {
                        mutations.push(LuaCellMutation {
                            id: c.id,
                            vx: vx_chg.then_some(nvx.clamp(-50.0, 50.0)),
                            vy: vy_chg.then_some(nvy.clamp(-50.0, 50.0)),
                            mass: m_chg.then_some(nmass.max(0.0)),
                            nitrate: n_chg.then_some(nnit.clamp(0.0, 1.0)),
                            signals: [
                                s1_chg.then_some(ns1.clamp(-10.0, 10.0)),
                                s2_chg.then_some(ns2.clamp(-10.0, 10.0)),
                                s3_chg.then_some(ns3.clamp(-10.0, 10.0)),
                                s4_chg.then_some(ns4.clamp(-10.0, 10.0)),
                            ],
                            injury: inj_chg.then_some((ninj.clamp(0.0, 10.0)) as f32),
                            dna_damage: dna_chg.then_some((ndna.clamp(0.0, 10.0)) as f32),
                            dead: ndead,
                        });
                    }
                }
                if !mutations.is_empty() {
                    let mut guard = st.lock().unwrap();
                    if guard.effects.cell_mutations.len() < MAX_CELL_MUTS_PER_TICK {
                        let avail = MAX_CELL_MUTS_PER_TICK - guard.effects.cell_mutations.len();
                        guard
                            .effects
                            .cell_mutations
                            .extend(mutations.into_iter().take(avail));
                    }
                }
                Ok(())
            })?,
        )?;
    }

    // world.for_each_smart_cell(fn) — native Rust filter: only crosses into Lua for
    // Neurocyte / Senseocyte / Stereocyte cells or cells with injury > 0.05.
    {
        let st = Arc::clone(state);
        world_tbl.set(
            "for_each_smart_cell",
            lua.create_function(move |lua, func: Function| {
                let snapshot = { st.lock().unwrap().cells.clone() };
                let mut mutations = Vec::new();
                let mut tbl_opt: Option<Table> = None;
                for c in &snapshot {
                    let is_smart = c.cell_type == "Neurocyte"
                        || c.cell_type == "Senseocyte"
                        || c.cell_type == "Stereocyte"
                        || c.injury > 0.05;
                    if !is_smart {
                        continue;
                    }
                    let tbl = match tbl_opt {
                        Some(ref t) => t,
                        None => {
                            tbl_opt = Some(lua.create_table()?);
                            tbl_opt.as_ref().unwrap()
                        }
                    };
                    populate_cell_table(tbl, c)?;
                    tbl.set("dead", false)?;
                    func.call::<()>(tbl.clone())?;

                    let nvx: f64 = tbl.get("vx")?;
                    let nvy: f64 = tbl.get("vy")?;
                    let nmass: f64 = tbl.get("mass")?;
                    let nnit: f64 = tbl.get("nitrate")?;
                    let ns1: f64 = tbl.get("s1")?;
                    let ns2: f64 = tbl.get("s2")?;
                    let ns3: f64 = tbl.get("s3")?;
                    let ns4: f64 = tbl.get("s4")?;
                    let ninj: f64 = tbl.get("injury")?;
                    let ndna: f64 = tbl.get("dna_damage")?;
                    let ndead: bool = tbl.get("dead")?;
                    let vx_chg = nvx.is_finite() && (nvx - c.vx).abs() > 1e-9;
                    let vy_chg = nvy.is_finite() && (nvy - c.vy).abs() > 1e-9;
                    let m_chg = nmass.is_finite() && (nmass - c.mass).abs() > 1e-9;
                    let n_chg = nnit.is_finite() && (nnit - c.nitrate).abs() > 1e-9;
                    let s1_chg = ns1.is_finite() && (ns1 - c.signals[0]).abs() > 1e-9;
                    let s2_chg = ns2.is_finite() && (ns2 - c.signals[1]).abs() > 1e-9;
                    let s3_chg = ns3.is_finite() && (ns3 - c.signals[2]).abs() > 1e-9;
                    let s4_chg = ns4.is_finite() && (ns4 - c.signals[3]).abs() > 1e-9;
                    let inj_chg = ninj.is_finite() && (ninj - c.injury as f64).abs() > 1e-6;
                    let dna_chg = ndna.is_finite() && (ndna - c.dna_damage as f64).abs() > 1e-6;
                    if vx_chg || vy_chg || m_chg || n_chg || s1_chg || s2_chg || s3_chg || s4_chg || inj_chg || dna_chg || ndead {
                        mutations.push(LuaCellMutation {
                            id: c.id,
                            vx: vx_chg.then_some(nvx.clamp(-50.0, 50.0)),
                            vy: vy_chg.then_some(nvy.clamp(-50.0, 50.0)),
                            mass: m_chg.then_some(nmass.max(0.0)),
                            nitrate: n_chg.then_some(nnit.clamp(0.0, 1.0)),
                            signals: [
                                s1_chg.then_some(ns1.clamp(-10.0, 10.0)),
                                s2_chg.then_some(ns2.clamp(-10.0, 10.0)),
                                s3_chg.then_some(ns3.clamp(-10.0, 10.0)),
                                s4_chg.then_some(ns4.clamp(-10.0, 10.0)),
                            ],
                            injury: inj_chg.then_some((ninj.clamp(0.0, 10.0)) as f32),
                            dna_damage: dna_chg.then_some((ndna.clamp(0.0, 10.0)) as f32),
                            dead: ndead,
                        });
                    }
                }
                if !mutations.is_empty() {
                    let mut guard = st.lock().unwrap();
                    if guard.effects.cell_mutations.len() < MAX_CELL_MUTS_PER_TICK {
                        let avail = MAX_CELL_MUTS_PER_TICK - guard.effects.cell_mutations.len();
                        guard
                            .effects
                            .cell_mutations
                            .extend(mutations.into_iter().take(avail));
                    }
                }
                Ok(())
            })?,
        )?;
    }

    // world.apply_cell_zone_physics(surface_y, air_density, air_viscosity, air_gravity_mult [, water_density, surface_light, water_light_falloff, food_spawn_zone, food_gravity_mult])
    {
        let st = Arc::clone(state);
        world_tbl.set(
            "apply_cell_zone_physics",
            lua.create_function(
                move |_,
                      (
                    surface_y,
                    air_density,
                    air_viscosity,
                    air_gravity_mult,
                    water_density,
                    surface_light,
                    water_light_falloff,
                    food_spawn_zone,
                    food_gravity_mult,
                ): (
                    f64,
                    f64,
                    f64,
                    Option<f64>,
                    Option<f64>,
                    Option<f64>,
                    Option<f64>,
                    Option<f64>,
                    Option<f64>,
                )| {
                    if !surface_y.is_finite()
                        || !air_density.is_finite()
                        || !air_viscosity.is_finite()
                    {
                        return Err(mlua::Error::RuntimeError(
                            "apply_cell_zone_physics arguments must be finite numbers".to_string(),
                        ));
                    }
                    let gm = air_gravity_mult.unwrap_or(1.0);
                    let gm = if gm.is_finite() {
                        gm.clamp(-10.0, 10.0)
                    } else {
                        1.0
                    };
                    let wd = water_density
                        .filter(|v| v.is_finite())
                        .map(|v| v.clamp(-3.3, 3.3));
                    let sl = surface_light
                        .filter(|v| v.is_finite())
                        .map(|v| v.clamp(0.0, 2.0));
                    let wlf = water_light_falloff
                        .filter(|v| v.is_finite())
                        .map(|v| v.clamp(0.0, 12.0));
                    let fsz = food_spawn_zone
                        .filter(|v| v.is_finite())
                        .map(|v| v.round().clamp(0.0, 2.0) as u8)
                        .unwrap_or(0);
                    let fgm = food_gravity_mult
                        .filter(|v| v.is_finite())
                        .map(|v| v.clamp(-2.0, 2.0))
                        .unwrap_or(0.0);
                    let mut guard = st.lock().unwrap();
                    guard.effects.zone_physics = Some(CellZonePhysics {
                        surface_y: surface_y.clamp(-100.0, 100.0),
                        air_density: air_density.clamp(-3.3, 3.3),
                        air_viscosity: air_viscosity.clamp(0.0, 150.0),
                        air_gravity_mult: gm,
                        water_density: wd,
                        surface_light: sl,
                        water_light_falloff: wlf,
                        food_spawn_zone: fsz,
                        food_gravity_mult: fgm,
                    });
                    Ok(())
                },
            )?,
        )?;
    }

    // world.spawn_food(x, y, mass)
    {
        let st = Arc::clone(state);
        world_tbl.set(
            "spawn_food",
            lua.create_function(move |_, (x, y, mass): (f64, f64, f64)| {
                if !x.is_finite() || !y.is_finite() || !mass.is_finite() || mass <= 0.0 {
                    return Ok(());
                }
                let mut guard = st.lock().unwrap();
                if guard.effects.food_spawns.len() < MAX_FOOD_SPAWNS_PER_TICK {
                    guard.effects.food_spawns.push(LuaFoodSpawn {
                        x,
                        y,
                        mass: mass.clamp(0.005, 5.0),
                    });
                }
                Ok(())
            })?,
        )?;
    }

    // world.set_toast(msg, is_error)
    {
        let st = Arc::clone(state);
        world_tbl.set(
            "set_toast",
            lua.create_function(move |_, (msg, is_error): (String, Option<bool>)| {
                st.lock().unwrap().push_toast(msg, is_error.unwrap_or(false));
                Ok(())
            })?,
        )?;
    }

    // world.win_challenge()
    {
        let st = Arc::clone(state);
        world_tbl.set(
            "win_challenge",
            lua.create_function(move |_, ()| {
                st.lock().unwrap().effects.challenge_outcome = Some(ChallengeOutcome::Win);
                Ok(())
            })?,
        )?;
    }

    // world.fail_challenge(reason)
    {
        let st = Arc::clone(state);
        world_tbl.set(
            "fail_challenge",
            lua.create_function(move |_, reason: Option<String>| {
                st.lock().unwrap().effects.challenge_outcome = Some(ChallengeOutcome::Fail(
                    reason.unwrap_or_else(|| "Challenge failed by mod".to_string()),
                ));
                Ok(())
            })?,
        )?;
    }

    // draw.rect(x, y, w, h, r, g, b, a)
    {
        let st = Arc::clone(state);
        draw_tbl.set(
            "rect",
            lua.create_function(
                move |_, (x, y, w, h, r, g, b, a): (f32, f32, f32, f32, f32, f32, f32, Option<f32>)| {
                    if !x.is_finite() || !y.is_finite() || !w.is_finite() || !h.is_finite() {
                        return Ok(());
                    }
                    let mut guard = st.lock().unwrap();
                    if guard.draw_commands.len() < MAX_DRAW_CMDS_PER_FRAME {
                        guard.draw_commands.push(LuaDrawCommand::Rect {
                            x,
                            y,
                            w,
                            h,
                            r: r.clamp(0.0, 1.0),
                            g: g.clamp(0.0, 1.0),
                            b: b.clamp(0.0, 1.0),
                            a: a.unwrap_or(1.0).clamp(0.0, 1.0),
                        });
                    }
                    Ok(())
                },
            )?,
        )?;
    }

    // draw.line(x1, y1, x2, y2, thickness, r, g, b, a)
    {
        let st = Arc::clone(state);
        draw_tbl.set(
            "line",
            lua.create_function(
                move |_,
                      (x1, y1, x2, y2, thickness, r, g, b, a): (
                    f32,
                    f32,
                    f32,
                    f32,
                    f32,
                    f32,
                    f32,
                    f32,
                    Option<f32>,
                )| {
                    if !x1.is_finite()
                        || !y1.is_finite()
                        || !x2.is_finite()
                        || !y2.is_finite()
                        || !thickness.is_finite()
                    {
                        return Ok(());
                    }
                    let mut guard = st.lock().unwrap();
                    if guard.draw_commands.len() < MAX_DRAW_CMDS_PER_FRAME {
                        guard.draw_commands.push(LuaDrawCommand::Line {
                            x1,
                            y1,
                            x2,
                            y2,
                            thickness: thickness.max(0.0005),
                            r: r.clamp(0.0, 1.0),
                            g: g.clamp(0.0, 1.0),
                            b: b.clamp(0.0, 1.0),
                            a: a.unwrap_or(1.0).clamp(0.0, 1.0),
                        });
                    }
                    Ok(())
                },
            )?,
        )?;
    }

    // draw.dish_half(surface_y, top_r, top_g, top_b, top_a, bot_r, bot_g, bot_b, bot_a [, surface_light, water_light_falloff, surface_wave])
    {
        let st = Arc::clone(state);
        draw_tbl.set(
            "dish_half",
            lua.create_function(
                move |_,
                      (
                    surface_y,
                    top_r,
                    top_g,
                    top_b,
                    top_a,
                    bot_r,
                    bot_g,
                    bot_b,
                    bot_a,
                    surface_light,
                    water_light_falloff,
                    surface_wave,
                ): (
                    f32,
                    f32,
                    f32,
                    f32,
                    f32,
                    f32,
                    f32,
                    f32,
                    f32,
                    Option<f32>,
                    Option<f32>,
                    Option<f32>,
                )| {
                    if !surface_y.is_finite() {
                        return Ok(());
                    }
                    let sl = surface_light
                        .filter(|v| v.is_finite())
                        .map(|v| v.clamp(0.0, 2.0))
                        .unwrap_or(1.0);
                    let wlf = water_light_falloff
                        .filter(|v| v.is_finite())
                        .map(|v| v.clamp(0.0, 4.0))
                        .unwrap_or(0.0);
                    let swv = surface_wave
                        .filter(|v| v.is_finite())
                        .map(|v| v.clamp(0.0, 1.0))
                        .unwrap_or(0.0);
                    let mut guard = st.lock().unwrap();
                    if guard.draw_commands.len() < MAX_DRAW_CMDS_PER_FRAME {
                        guard.draw_commands.push(LuaDrawCommand::DishHalf {
                            surface_y,
                            top_r: top_r.clamp(0.0, 1.0),
                            top_g: top_g.clamp(0.0, 1.0),
                            top_b: top_b.clamp(0.0, 1.0),
                            top_a: top_a.clamp(0.0, 1.0),
                            bot_r: bot_r.clamp(0.0, 1.0),
                            bot_g: bot_g.clamp(0.0, 1.0),
                            bot_b: bot_b.clamp(0.0, 1.0),
                            bot_a: bot_a.clamp(0.0, 1.0),
                            surface_light: sl,
                            water_light_falloff: wlf,
                            surface_wave: swv,
                        });
                    }
                    Ok(())
                },
            )?,
        )?;
    }

    // mod.get_param(name) -> live slider value (or nil)
    {
        let st = Arc::clone(state);
        mod_tbl.set(
            "get_param",
            lua.create_function(move |_, name: String| {
                let val = st.lock().unwrap().params.get(&name).copied();
                Ok(val)
            })?,
        )?;
    }

    // mod.get_params() -> table of all mod parameters
    {
        let st = Arc::clone(state);
        mod_tbl.set(
            "get_params",
            lua.create_function(move |lua, ()| {
                let t = lua.create_table()?;
                let guard = st.lock().unwrap();
                for (k, &v) in &guard.params {
                    t.set(k.as_str(), v)?;
                }
                Ok(t)
            })?,
        )?;
    }

    lab_tbl.set("world", world_tbl.clone())?;
    lab_tbl.set("draw", draw_tbl.clone())?;
    lab_tbl.set("mod", mod_tbl.clone())?;

    globals.set("world", world_tbl)?;
    globals.set("draw", draw_tbl)?;
    globals.set("mod", mod_tbl)?;
    globals.set("lab", lab_tbl)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Manifest & Manager
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ModEntry {
    pub id: String,
    pub name: String,
    pub version: String,
    pub author: String,
    pub kind: ModKind,
    pub enabled: bool,
    pub description: String,
    pub shader_file: Option<String>,
    pub shader_source: Option<String>,
    pub entry_file: Option<String>,
    pub audio_dir: Option<String>,
    pub audio_overrides: HashMap<String, String>,
    pub params: Vec<ModParamDef>,
    pub error: Option<String>,
    pub folder: PathBuf,
    pub toml_path: PathBuf,
}

pub struct ModManager {
    pub mods_dir: PathBuf,
    pub entries: Vec<ModEntry>,
    pub lighting: LightingConfig,
    pub shader_rev: u64,
    pub audio_rev: u64,
    active_shader_cache: Option<String>,
    code_runtimes: HashMap<String, CodeModRuntime>,
    last_zone_physics: Option<CellZonePhysics>,
    pending_toasts: Vec<LuaToast>,
}

impl ModManager {
    pub fn new() -> Self {
        let mut mgr = Self {
            mods_dir: PathBuf::from("mods"),
            entries: Vec::new(),
            lighting: LightingConfig::default(),
            shader_rev: 0,
            audio_rev: 1,
            active_shader_cache: None,
            code_runtimes: HashMap::new(),
            last_zone_physics: None,
            pending_toasts: Vec::new(),
        };
        mgr.refresh();
        mgr
    }

    /// Rescans `./mods/*/mod.toml` (0 MB overhead when missing or empty),
    /// hot-reloading both [VISUAL] GLSL shaders and sandboxed Lua 5.4 [CODE] mods.
    pub fn refresh(&mut self) {
        self.entries.clear();
        self.code_runtimes.clear();
        self.last_zone_physics = None;
        self.pending_toasts.clear();

        let Ok(rd) = fs::read_dir(&self.mods_dir) else {
            self.sync_active_shader_cache();
            return;
        };

        let mut dirs: Vec<PathBuf> = rd
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.is_dir())
            .collect();
        dirs.sort();

        for dir in dirs {
            let toml_path = dir.join("mod.toml");
            if !toml_path.is_file() {
                continue;
            }
            let Ok(raw) = fs::read_to_string(&toml_path) else {
                continue;
            };
            let mut entry = parse_mod_toml(&raw, &dir, &toml_path);
            if entry.id == PC_LIGHTING_MOD_ID {
                self.lighting = parse_lighting_config(&raw);
            }
            if entry.kind == ModKind::Code && entry.enabled {
                self.load_code_runtime_for_entry(&mut entry);
            }
            self.entries.push(entry);
        }

        self.entries.sort_by(|a, b| a.id.cmp(&b.id));
        self.audio_rev = self.audio_rev.wrapping_add(1).max(1);
        self.sync_active_shader_cache();
    }

    pub fn active_audio_packs(&self) -> Vec<(&Path, Option<&str>, &HashMap<String, String>)> {
        self.entries
            .iter()
            .filter(|e| e.kind == ModKind::Audio && e.enabled)
            .map(|e| (e.folder.as_path(), e.audio_dir.as_deref(), &e.audio_overrides))
            .collect()
    }

    fn load_code_runtime_for_entry(&mut self, entry: &mut ModEntry) {
        entry.error = None;
        let Some(ref rel) = entry.entry_file else {
            let msg = "Missing 'entry' field in mod.toml (e.g. entry = \"mod.lua\")".to_string();
            entry.error = Some(msg.clone());
            self.pending_toasts.push(LuaToast {
                message: format!("Mod '{}' error: {}", entry.name, msg),
                is_error: true,
            });
            return;
        };
        let lua_path = entry.folder.join(rel);
        let src = match fs::read_to_string(&lua_path) {
            Ok(s) => s,
            Err(e) => {
                let msg = format!("Failed to read '{}': {}", rel, e);
                entry.error = Some(msg.clone());
                self.pending_toasts.push(LuaToast {
                    message: format!("Mod '{}' error: {}", entry.name, msg),
                    is_error: true,
                });
                return;
            }
        };
        match CodeModRuntime::load(&entry.id, &entry.name, &src) {
            Ok(rt) => {
                self.code_runtimes.insert(entry.id.clone(), rt);
            }
            Err(msg) => {
                entry.error = Some(msg.clone());
                self.pending_toasts.push(LuaToast {
                    message: format!("Mod '{}' load error: {}", entry.name, msg),
                    is_error: true,
                });
            }
        }
    }

    fn selected_lighting_entry(&self) -> Option<&ModEntry> {
        if let Some(e) = self
            .entries
            .iter()
            .find(|e| e.id == PC_LIGHTING_MOD_ID && e.enabled && e.shader_source.is_some())
        {
            return Some(e);
        }
        self.entries
            .iter()
            .find(|e| e.kind == ModKind::Visual && e.enabled && e.shader_source.is_some())
    }

    fn sync_active_shader_cache(&mut self) {
        let next_src = self
            .selected_lighting_entry()
            .and_then(|e| e.shader_source.as_deref())
            .map(str::to_owned);
        if next_src != self.active_shader_cache {
            self.active_shader_cache = next_src;
            self.shader_rev = self.shader_rev.wrapping_add(1);
        }
    }

    pub fn is_lighting_enabled(&self) -> bool {
        self.selected_lighting_entry().is_some()
    }

    pub fn active_lighting(&self) -> Option<&LightingConfig> {
        if self.selected_lighting_entry().is_some() && self.lighting.is_active() {
            Some(&self.lighting)
        } else {
            None
        }
    }

    pub fn active_lighting_shader(&self) -> Option<(&str, u64)> {
        self.active_shader_cache
            .as_deref()
            .map(|src| (src, self.shader_rev))
    }

    pub fn has_active_code_mods(&self) -> bool {
        self.entries
            .iter()
            .any(|e| e.kind == ModKind::Code && e.enabled && self.code_runtimes.get(&e.id).map_or(false, |rt| !rt.faulted))
    }

    pub fn needs_per_substep_step(&self) -> bool {
        self.entries.iter().any(|e| {
            e.kind == ModKind::Code
                && e.enabled
                && self
                    .code_runtimes
                    .get(&e.id)
                    .map_or(false, |rt| !rt.faulted && rt.needs_per_substep)
        })
    }

    pub fn needs_cell_snapshot(&self) -> bool {
        self.entries.iter().any(|e| {
            e.kind == ModKind::Code
                && e.enabled
                && self
                    .code_runtimes
                    .get(&e.id)
                    .map_or(false, |rt| !rt.faulted && rt.uses_for_each_cell)
        })
    }

    pub fn needs_smart_cells_only(&self) -> bool {
        let mut saw_any = false;
        for e in &self.entries {
            if e.kind == ModKind::Code && e.enabled {
                if let Some(rt) = self.code_runtimes.get(&e.id) {
                    if !rt.faulted && rt.uses_for_each_cell {
                        saw_any = true;
                        if !rt.uses_only_smart_cells {
                            return false;
                        }
                    }
                }
            }
        }
        saw_any
    }

    pub fn needs_divide_events(&self) -> bool {
        self.entries.iter().any(|e| {
            e.kind == ModKind::Code
                && e.enabled
                && self
                    .code_runtimes
                    .get(&e.id)
                    .map_or(false, |rt| !rt.faulted && rt.on_cell_divide.is_some())
        })
    }

    pub fn needs_die_events(&self) -> bool {
        self.entries.iter().any(|e| {
            e.kind == ModKind::Code
                && e.enabled
                && self
                    .code_runtimes
                    .get(&e.id)
                    .map_or(false, |rt| !rt.faulted && rt.on_cell_die.is_some())
        })
    }

    pub fn active_zone_physics(&self) -> Option<CellZonePhysics> {
        if self.has_active_code_mods() {
            self.last_zone_physics
        } else {
            None
        }
    }

    pub fn take_runtime_toasts(&mut self) -> Vec<LuaToast> {
        std::mem::take(&mut self.pending_toasts)
    }

    pub fn run_code_on_step(&mut self, dt: f64, ctx: &ModWorldContext) -> ModStepEffects {
        let mut out = ModStepEffects::default();
        if !self.has_active_code_mods() {
            self.last_zone_physics = None;
            return out;
        }
        for entry in &mut self.entries {
            if entry.kind != ModKind::Code || !entry.enabled {
                continue;
            }
            if let Some(rt) = self.code_runtimes.get_mut(&entry.id) {
                rt.run_on_step(dt, ctx, &entry.params, &mut entry.error, &mut out);
            }
        }
        self.last_zone_physics = out.zone_physics;
        out
    }

    pub fn run_code_on_draw(&mut self, ctx: &ModWorldContext) -> Vec<LuaDrawCommand> {
        let mut cmds = Vec::new();
        if !self.has_active_code_mods() {
            return cmds;
        }
        for entry in &mut self.entries {
            if entry.kind != ModKind::Code || !entry.enabled {
                continue;
            }
            if let Some(rt) = self.code_runtimes.get_mut(&entry.id) {
                rt.run_on_draw(ctx, &entry.params, &mut entry.error, &mut cmds, &mut self.pending_toasts);
            }
        }
        cmds
    }

    pub fn run_code_on_cell_divide(
        &mut self,
        events: &[LuaCellSnapshot],
        ctx: &ModWorldContext,
    ) -> ModStepEffects {
        let mut out = ModStepEffects::default();
        if events.is_empty() || !self.needs_divide_events() {
            return out;
        }
        for entry in &mut self.entries {
            if entry.kind != ModKind::Code || !entry.enabled {
                continue;
            }
            if let Some(rt) = self.code_runtimes.get_mut(&entry.id) {
                let key_ref = rt.on_cell_divide.take();
                rt.run_cell_events(
                    "on_cell_divide",
                    key_ref.as_ref(),
                    events,
                    ctx,
                    &entry.params,
                    &mut entry.error,
                    &mut out,
                );
                rt.on_cell_divide = key_ref;
            }
        }
        out
    }

    pub fn run_code_on_cell_die(
        &mut self,
        events: &[LuaCellSnapshot],
        ctx: &ModWorldContext,
    ) -> ModStepEffects {
        let mut out = ModStepEffects::default();
        if events.is_empty() || !self.needs_die_events() {
            return out;
        }
        for entry in &mut self.entries {
            if entry.kind != ModKind::Code || !entry.enabled {
                continue;
            }
            if let Some(rt) = self.code_runtimes.get_mut(&entry.id) {
                let key_ref = rt.on_cell_die.take();
                rt.run_cell_events(
                    "on_cell_die",
                    key_ref.as_ref(),
                    events,
                    ctx,
                    &entry.params,
                    &mut entry.error,
                    &mut out,
                );
                rt.on_cell_die = key_ref;
            }
        }
        out
    }

    pub fn set_enabled(&mut self, idx: usize, enabled: bool) -> Result<(), String> {
        let (path, kind, id) = {
            let Some(entry) = self.entries.get_mut(idx) else {
                return Err("Invalid mod index".to_string());
            };
            entry.enabled = enabled;
            if !enabled {
                entry.error = None;
            }
            (entry.toml_path.clone(), entry.kind, entry.id.clone())
        };

        let res = upsert_toml_key(&path, "enabled", if enabled { "true" } else { "false" });
        if kind == ModKind::Code {
            if !enabled {
                self.code_runtimes.remove(&id);
                if !self.has_active_code_mods() {
                    self.last_zone_physics = None;
                }
            } else {
                let mut cloned = self.entries[idx].clone();
                self.load_code_runtime_for_entry(&mut cloned);
                self.entries[idx].error = cloned.error;
            }
        } else if kind == ModKind::Audio {
            self.audio_rev = self.audio_rev.wrapping_add(1).max(1);
        }
        self.sync_active_shader_cache();
        res
    }

    pub fn reset_code_params(&mut self, idx: usize) {
        if let Some(entry) = self.entries.get_mut(idx) {
            for p in &mut entry.params {
                p.value = p.default.clamp(p.min, p.max);
            }
        }
    }

    pub fn save_code_params(&self, idx: usize) -> Result<(), String> {
        let Some(entry) = self.entries.get(idx) else {
            return Err("Invalid mod index".to_string());
        };
        save_params_to_toml(&entry.toml_path, &entry.params)
    }

    pub fn save_lighting_config(&self) -> Result<(), String> {
        let Some(entry) = self
            .entries
            .iter()
            .find(|e| e.id == PC_LIGHTING_MOD_ID)
            .or_else(|| {
                self.entries
                    .iter()
                    .find(|e| e.kind == ModKind::Visual && e.shader_source.is_some())
            })
        else {
            return Err("Lighting mod not found in ./mods/".to_string());
        };
        let cfg = &self.lighting;
        upsert_toml_key(&entry.toml_path, "enabled", if entry.enabled { "true" } else { "false" })?;
        upsert_toml_key(&entry.toml_path, "quality", &format!("\"{}\"", cfg.quality.as_key()))?;
        upsert_toml_key(
            &entry.toml_path,
            "shadow_darkness",
            &format!("{:.3}", cfg.shadow_darkness.clamp(0.0, 1.0)),
        )?;
        upsert_toml_key(
            &entry.toml_path,
            "shadow_shade",
            &format!("{:.3}", cfg.shadow_shade.clamp(0.0, 1.0)),
        )?;
        upsert_toml_key(
            &entry.toml_path,
            "shadow_softness",
            &format!("{:.3}", cfg.shadow_softness.clamp(0.0, 1.0)),
        )?;
        upsert_toml_key(
            &entry.toml_path,
            "light_shafts",
            &format!("{:.3}", cfg.light_shafts.clamp(0.0, 1.0)),
        )?;
        upsert_toml_key(
            &entry.toml_path,
            "bloom",
            &format!("{:.3}", cfg.bloom.clamp(0.0, 1.0)),
        )?;
        upsert_toml_key(
            &entry.toml_path,
            "bloom_radius",
            &format!("{:.3}", cfg.bloom_radius.clamp(1.0, 3.5)),
        )?;
        upsert_toml_key(
            &entry.toml_path,
            "signal_glow_enabled",
            if cfg.signal_glow_enabled { "true" } else { "false" },
        )?;
        upsert_toml_key(
            &entry.toml_path,
            "signal_glow_intensity",
            &format!("{:.3}", cfg.signal_glow_intensity.clamp(0.0, 2.0)),
        )?;
        for ch in 0..100 {
            let c = cfg.signal_colors[ch];
            if ch >= 4 {
                let d = default_signal_color(ch);
                if (c[0] - d[0]).abs() < 0.002 && (c[1] - d[1]).abs() < 0.002 && (c[2] - d[2]).abs() < 0.002 {
                    continue;
                }
            }
            upsert_toml_key(
                &entry.toml_path,
                &format!("signal_s{}_color", ch + 1),
                &format!(
                    "[{:.3}, {:.3}, {:.3}]",
                    c[0].clamp(0.0, 1.0),
                    c[1].clamp(0.0, 1.0),
                    c[2].clamp(0.0, 1.0)
                ),
            )?;
        }
        upsert_toml_key(
            &entry.toml_path,
            "sun_override",
            if cfg.sun_override_enabled { "true" } else { "false" },
        )?;
        upsert_toml_key(
            &entry.toml_path,
            "sun_angle_deg",
            &format!("{:.1}", cfg.sun_override_deg.rem_euclid(360.0)),
        )?;
        Ok(())
    }

    /// Imports a mod folder (either by selecting its `mod.toml` file or the folder itself) into `./mods/`.
    pub fn import_mod(&mut self, selected: &Path) -> Result<String, String> {
        let src_dir = if selected.is_file() {
            let fname = selected.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if !fname.eq_ignore_ascii_case("mod.toml") {
                return Err("Please select a mod.toml file or a mod folder containing mod.toml".to_string());
            }
            selected
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .ok_or_else(|| "Selected mod.toml has no parent folder".to_string())?
        } else if selected.is_dir() {
            if !selected.join("mod.toml").is_file() {
                return Err("Selected folder does not contain a mod.toml manifest".to_string());
            }
            selected
        } else {
            return Err("Selected path does not exist".to_string());
        };

        let folder_name = src_dir
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("imported_mod");
        fs::create_dir_all(&self.mods_dir)
            .map_err(|e| format!("Failed to create ./mods/: {}", e))?;
        let dst_dir = self.mods_dir.join(folder_name);

        if dst_dir.exists() {
            if let (Ok(sc), Ok(dc)) = (fs::canonicalize(src_dir), fs::canonicalize(&dst_dir)) {
                if sc == dc {
                    self.refresh();
                    return Ok(format!("Reloaded existing mod '{}'", folder_name));
                }
            }
        }

        copy_dir_recursive(src_dir, &dst_dir)?;
        self.refresh();
        Ok(format!("Imported mod '{}' into ./mods/", folder_name))
    }
}

fn unquote_toml_val(v: &str) -> String {
    let mut val = v.trim().to_string();
    if (val.starts_with('"') && val.ends_with('"') && val.len() >= 2)
        || (val.starts_with('\'') && val.ends_with('\'') && val.len() >= 2)
    {
        val = val[1..val.len() - 1].to_string();
    }
    val
}

fn parse_toml_kv(raw: &str) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    for line in raw.trim_start_matches('\u{FEFF}').lines() {
        let stripped = strip_toml_comment(line).trim();
        if stripped.is_empty() {
            continue;
        }
        if stripped.starts_with('[') {
            // Stop top-level parse once any [section] starts so [params.*] fields never collide
            break;
        }
        let Some((k, v)) = stripped.split_once('=') else {
            continue;
        };
        let key = k.trim().to_ascii_lowercase();
        pairs.push((key, unquote_toml_val(v)));
    }
    pairs
}

fn parse_mod_params(raw: &str) -> Vec<ModParamDef> {
    let mut out: Vec<ModParamDef> = Vec::new();
    let mut cur_idx: Option<usize> = None;
    let mut in_flat_params = false;

    for line in raw.trim_start_matches('\u{FEFF}').lines() {
        let stripped = strip_toml_comment(line).trim();
        if stripped.is_empty() {
            continue;
        }
        if stripped.starts_with('[') && stripped.ends_with(']') {
            let sec = stripped[1..stripped.len() - 1].trim();
            if sec.eq_ignore_ascii_case("params") {
                in_flat_params = true;
                cur_idx = None;
            } else if let Some(key_raw) = sec.strip_prefix("params.").or_else(|| sec.strip_prefix("PARAMS.")) {
                in_flat_params = false;
                let key = key_raw.trim().to_string();
                if key.is_empty() {
                    cur_idx = None;
                } else if let Some(pos) = out.iter().position(|p| p.key == key) {
                    cur_idx = Some(pos);
                } else {
                    out.push(ModParamDef {
                        key: key.clone(),
                        label: key,
                        value: 0.0,
                        default: 0.0,
                        min: 0.0,
                        max: 1.0,
                    });
                    cur_idx = Some(out.len() - 1);
                }
            } else {
                in_flat_params = false;
                cur_idx = None;
            }
            continue;
        }

        let Some((k, v)) = stripped.split_once('=') else {
            continue;
        };
        let k_trim = k.trim();
        let val_str = unquote_toml_val(v);

        if in_flat_params {
            if let Ok(num) = val_str.parse::<f32>() {
                if num.is_finite() {
                    let lo = (num - 1.0).min(0.0);
                    let hi = (num + 1.0).max(1.0);
                    out.push(ModParamDef {
                        key: k_trim.to_string(),
                        label: k_trim.to_string(),
                        value: num,
                        default: num,
                        min: lo,
                        max: hi,
                    });
                }
            }
        } else if let Some(idx) = cur_idx {
            let p = &mut out[idx];
            match k_trim.to_ascii_lowercase().as_str() {
                "label" if !val_str.is_empty() => p.label = val_str,
                "value" => {
                    if let Ok(num) = val_str.parse::<f32>() {
                        if num.is_finite() {
                            p.value = num;
                        }
                    }
                }
                "default" => {
                    if let Ok(num) = val_str.parse::<f32>() {
                        if num.is_finite() {
                            p.default = num;
                        }
                    }
                }
                "min" => {
                    if let Ok(num) = val_str.parse::<f32>() {
                        if num.is_finite() {
                            p.min = num;
                        }
                    }
                }
                "max" => {
                    if let Ok(num) = val_str.parse::<f32>() {
                        if num.is_finite() {
                            p.max = num;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    for p in &mut out {
        if p.max <= p.min {
            p.max = p.min + 1.0;
        }
        p.default = p.default.clamp(p.min, p.max);
        p.value = p.value.clamp(p.min, p.max);
    }
    out
}

fn save_params_to_toml(path: &Path, params: &[ModParamDef]) -> Result<(), String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("Failed to read {}: {}", path.display(), e))?;
    let mut cur_subkey: Option<String> = None;
    let mut in_flat_params = false;
    let mut out_lines: Vec<String> = Vec::new();

    for line in raw.trim_start_matches('\u{FEFF}').lines() {
        let stripped = strip_toml_comment(line).trim();
        if stripped.starts_with('[') && stripped.ends_with(']') {
            let sec = stripped[1..stripped.len() - 1].trim();
            if sec.eq_ignore_ascii_case("params") {
                in_flat_params = true;
                cur_subkey = None;
            } else if let Some(k) = sec.strip_prefix("params.").or_else(|| sec.strip_prefix("PARAMS.")) {
                in_flat_params = false;
                cur_subkey = Some(k.trim().to_string());
            } else {
                in_flat_params = false;
                cur_subkey = None;
            }
            out_lines.push(line.to_string());
            continue;
        }

        if let Some((k, _)) = stripped.split_once('=') {
            let k_trim = k.trim();
            let uncommented = strip_toml_comment(line);
            let comment_part = &line[uncommented.len()..];
            let lead_ws = &uncommented[..uncommented.len() - uncommented.trim_start().len()];
            let pre_comment_ws = &uncommented[uncommented.trim_end().len()..];
            let trailer = if comment_part.is_empty() {
                String::new()
            } else {
                let sep = if pre_comment_ws.is_empty() { " " } else { pre_comment_ws };
                format!("{}{}", sep, comment_part)
            };
            if in_flat_params {
                if let Some(p) = params.iter().find(|p| p.key == k_trim) {
                    out_lines.push(format!("{}{} = {}{}", lead_ws, p.key, fmt_toml_f32(p.value), trailer));
                    continue;
                }
            } else if let Some(ref subk) = cur_subkey {
                if k_trim.eq_ignore_ascii_case("value") {
                    if let Some(p) = params.iter().find(|p| &p.key == subk) {
                        out_lines.push(format!("{}{} = {}{}", lead_ws, k_trim, fmt_toml_f32(p.value), trailer));
                        continue;
                    }
                }
            }
        }
        out_lines.push(line.to_string());
    }

    let mut out = out_lines.join("\n");
    out.push('\n');
    fs::write(path, out).map_err(|e| format!("Failed to write {}: {}", path.display(), e))
}

fn fmt_toml_f32(v: f32) -> String {
    let clean = if !v.is_finite() || v.abs() < 5e-7 { 0.0 } else { v };
    let s = format!("{:.6}", clean);
    let trimmed = s.trim_end_matches('0');
    if trimmed.ends_with('.') {
        format!("{}0", trimmed)
    } else {
        trimmed.to_string()
    }
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if in_double && ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
        } else if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if ch == '#' && !in_double && !in_single {
            return &line[..idx];
        }
    }
    line
}

fn parse_bool_lossy(s: &str, default: bool) -> bool {
    match s.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => true,
        "false" | "0" | "no" | "off" => false,
        _ => default,
    }
}

fn parse_f32_clamped(s: &str, min: f32, max: f32, default: f32) -> f32 {
    s.trim()
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(min, max))
        .unwrap_or(default)
}

fn parse_mod_toml(raw: &str, dir: &Path, toml_path: &Path) -> ModEntry {
    let kv = parse_toml_kv(raw);
    let fallback_id = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unnamed_mod")
        .to_string();

    let mut id = fallback_id.clone();
    let mut name = fallback_id;
    let mut version = "1.0.0".to_string();
    let mut author = "Community".to_string();
    let mut kind_opt: Option<ModKind> = None;
    let mut enabled = true;
    let mut description = String::new();
    let mut shader_file: Option<String> = None;
    let mut entry_file: Option<String> = None;
    let mut audio_dir: Option<String> = None;

    for (k, v) in kv {
        match k.as_str() {
            "id" if !v.is_empty() => id = v,
            "name" if !v.is_empty() => name = v,
            "version" if !v.is_empty() => version = v,
            "author" if !v.is_empty() => author = v,
            "kind" | "type" => kind_opt = ModKind::from_str_lossy(&v),
            "enabled" => enabled = parse_bool_lossy(&v, true),
            "description" => description = v,
            "shader" if !v.is_empty() => shader_file = Some(v),
            "entry" | "script" if !v.is_empty() => entry_file = Some(v),
            "audio_dir" if !v.is_empty() => audio_dir = Some(v),
            _ => {}
        }
    }

    let audio_overrides = parse_audio_overrides(raw);
    let shader_source = shader_file
        .as_deref()
        .and_then(|rel| fs::read_to_string(dir.join(rel)).ok());
    let kind = kind_opt.unwrap_or_else(|| {
        if entry_file.is_some() {
            ModKind::Code
        } else if shader_file.is_some() {
            ModKind::Visual
        } else if audio_dir.is_some() || !audio_overrides.is_empty() || dir.join("audio").is_dir() {
            ModKind::Audio
        } else {
            ModKind::Code
        }
    });
    if kind == ModKind::Audio && description.is_empty() {
        description = "Audio pack override (.ogg / .wav / .flac / .mp3)".to_string();
    }

    ModEntry {
        id,
        name,
        version,
        author,
        kind,
        enabled,
        description,
        shader_file,
        shader_source,
        entry_file,
        audio_dir,
        audio_overrides,
        params: parse_mod_params(raw),
        error: None,
        folder: dir.to_path_buf(),
        toml_path: toml_path.to_path_buf(),
    }
}

fn parse_audio_overrides(raw: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let mut in_audio = false;
    for line in raw.trim_start_matches('\u{FEFF}').lines() {
        let stripped = strip_toml_comment(line).trim();
        if stripped.is_empty() {
            continue;
        }
        if stripped.starts_with('[') && stripped.ends_with(']') {
            let sec = stripped[1..stripped.len() - 1].trim();
            in_audio = sec.eq_ignore_ascii_case("audio");
            continue;
        }
        if !in_audio {
            continue;
        }
        if let Some((k, v)) = stripped.split_once('=') {
            let key = k.trim().to_ascii_lowercase();
            let val = unquote_toml_val(v);
            if !key.is_empty() && !val.is_empty() {
                map.insert(key, val);
            }
        }
    }
    map
}

fn parse_rgb_toml(s: &str, default: [f32; 3]) -> [f32; 3] {
    let trimmed = s.trim();
    if let Some(hex) = trimmed.strip_prefix('#') {
        if hex.len() == 6 {
            if let (Ok(r), Ok(g), Ok(b)) = (
                u8::from_str_radix(&hex[0..2], 16),
                u8::from_str_radix(&hex[2..4], 16),
                u8::from_str_radix(&hex[4..6], 16),
            ) {
                return [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0];
            }
        }
    }
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|x| x.strip_suffix(']'))
        .unwrap_or(trimmed);
    let mut parts = inner.split(',').map(|p| p.trim().parse::<f32>());
    if let (Some(Ok(r)), Some(Ok(g)), Some(Ok(b))) = (parts.next(), parts.next(), parts.next()) {
        if r.is_finite() && g.is_finite() && b.is_finite() {
            return [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)];
        }
    }
    default
}

fn parse_lighting_config(raw: &str) -> LightingConfig {
    let mut cfg = LightingConfig::default();
    for (k, v) in parse_toml_kv(raw) {
        match k.as_str() {
            "quality" => cfg.quality = QualityPreset::from_key(&v),
            "shadow_darkness" => cfg.shadow_darkness = parse_f32_clamped(&v, 0.0, 1.0, cfg.shadow_darkness),
            "shadow_shade" => cfg.shadow_shade = parse_f32_clamped(&v, 0.0, 1.0, cfg.shadow_shade),
            "shadow_softness" => cfg.shadow_softness = parse_f32_clamped(&v, 0.0, 1.0, cfg.shadow_softness),
            "light_shafts" => cfg.light_shafts = parse_f32_clamped(&v, 0.0, 1.0, cfg.light_shafts),
            "bloom" => cfg.bloom = parse_f32_clamped(&v, 0.0, 1.0, cfg.bloom),
            "bloom_radius" => cfg.bloom_radius = parse_f32_clamped(&v, 1.0, 3.5, cfg.bloom_radius),
            "signal_glow_enabled" => cfg.signal_glow_enabled = parse_bool_lossy(&v, cfg.signal_glow_enabled),
            "signal_glow_intensity" => cfg.signal_glow_intensity = parse_f32_clamped(&v, 0.0, 2.0, cfg.signal_glow_intensity),
            "sun_override" => cfg.sun_override_enabled = parse_bool_lossy(&v, cfg.sun_override_enabled),
            "sun_angle_deg" => cfg.sun_override_deg = parse_f32_clamped(&v, 0.0, 360.0, cfg.sun_override_deg),
            other => {
                if let Some(rest) = other.strip_prefix("signal_s").and_then(|s| s.strip_suffix("_color")) {
                    if let Ok(n) = rest.parse::<usize>() {
                        if (1..=100).contains(&n) {
                            cfg.signal_colors[n - 1] = parse_rgb_toml(&v, cfg.signal_colors[n - 1]);
                        }
                    }
                }
            }
        }
    }
    cfg
}

fn upsert_toml_key(path: &Path, key: &str, formatted_value: &str) -> Result<(), String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("Failed to read {}: {}", path.display(), e))?;
    let key_lc = key.to_ascii_lowercase();
    let mut found = false;
    let mut in_section = false;
    let mut out_lines: Vec<String> = Vec::new();
    for line in raw.trim_start_matches('\u{FEFF}').lines() {
        let trimmed = strip_toml_comment(line).trim();
        if trimmed.starts_with('[') {
            if !in_section && !found {
                out_lines.push(format!("{} = {}", key, formatted_value));
                found = true;
            }
            in_section = true;
        } else if !in_section {
            if let Some((k, _)) = trimmed.split_once('=') {
                if k.trim().to_ascii_lowercase() == key_lc {
                    out_lines.push(format!("{} = {}", key, formatted_value));
                    found = true;
                    continue;
                }
            }
        }
        out_lines.push(line.to_string());
    }
    if !found {
        out_lines.push(format!("{} = {}", key, formatted_value));
    }
    let mut out = out_lines.join("\n");
    out.push('\n');
    fs::write(path, out).map_err(|e| format!("Failed to write {}: {}", path.display(), e))
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| format!("Failed to create {}: {}", dst.display(), e))?;
    let rd = fs::read_dir(src).map_err(|e| format!("Failed to read {}: {}", src.display(), e))?;
    for entry in rd {
        let entry = entry.map_err(|e| format!("Directory entry error: {}", e))?;
        let sp = entry.path();
        let name = entry.file_name();
        if name == ".git" {
            continue;
        }
        let dp = dst.join(&name);
        if sp.is_dir() {
            copy_dir_recursive(&sp, &dp)?;
        } else if sp.is_file() {
            fs::copy(&sp, &dp)
                .map_err(|e| format!("Failed to copy {} -> {}: {}", sp.display(), dp.display(), e))?;
        }
    }
    Ok(())
}