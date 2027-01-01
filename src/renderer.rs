use std::collections::HashSet;
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};
use std::sync::Arc;

use rayon::prelude::*;

use macroquad::miniquad::{
    Bindings, BlendFactor, BlendState, BlendValue, BufferId, BufferLayout, BufferSource,
    BufferType, BufferUsage, Equation, Pipeline, PipelineParams as MqPipelineParams,
    RenderingBackend, ShaderMeta, ShaderSource as MqShaderSource, UniformBlockLayout,
    UniformDesc as MqUniformDesc, UniformType as MqUniformType, UniformsSource,
    VertexAttribute, VertexFormat, VertexStep,
};
use crate::gpu_compute::ComputeMode;
use macroquad::prelude::*;

use crate::cell::Cell;
use crate::constants::*;
use crate::genome::{CellType, Mode, SignalParam};
use crate::mods::{LightingConfig, LuaDrawCommand};
use crate::world::{World, MUTATION_VISUAL_SECS};

pub const SETTINGS_PATH: &str = "settings.toml";
pub const SETTINGS_JSON_PATH: &str = "settings.json";

pub const WINDOW_PRESETS: [(u32, u32, &str); 4] = [
    (1280, 720, "1280x720"),
    (1280, 800, "1280x800"),
    (1600, 900, "1600x900"),
    (1920, 1080, "1920x1080"),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CellDetail {
    Simple,
    Standard,
    High,
}

impl CellDetail {
    pub fn as_key(self) -> &'static str {
        match self {
            CellDetail::Simple => "simple",
            CellDetail::Standard => "standard",
            CellDetail::High => "high",
        }
    }

    pub fn from_key(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "simple" | "low" | "flat" | "0" => CellDetail::Simple,
            "standard" | "medium" | "med" | "1" => CellDetail::Standard,
            _ => CellDetail::High,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            CellDetail::Simple => "Simple",
            CellDetail::Standard => "Standard",
            CellDetail::High => "High",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FoodDetail {
    Minimal,
    Smooth,
}

impl FoodDetail {
    pub fn as_key(self) -> &'static str {
        match self {
            FoodDetail::Minimal => "minimal",
            FoodDetail::Smooth => "smooth",
        }
    }

    pub fn from_key(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "minimal" | "dots" | "dot" | "simple" | "0" => FoodDetail::Minimal,
            _ => FoodDetail::Smooth,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            FoodDetail::Minimal => "Minimal Dots",
            FoodDetail::Smooth => "Smooth Pellets",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphicsPreset {
    Low,
    Medium,
    High,
    Ultra,
    Custom,
}

impl GraphicsPreset {
    pub const ALL_SELECTABLE: [GraphicsPreset; 4] = [
        GraphicsPreset::Low,
        GraphicsPreset::Medium,
        GraphicsPreset::High,
        GraphicsPreset::Ultra,
    ];

    pub fn as_key(self) -> &'static str {
        match self {
            GraphicsPreset::Low => "low",
            GraphicsPreset::Medium => "medium",
            GraphicsPreset::High => "high",
            GraphicsPreset::Ultra => "ultra",
            GraphicsPreset::Custom => "custom",
        }
    }

    pub fn from_key(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "low" | "max_fps" | "0" => Some(GraphicsPreset::Low),
            "medium" | "med" | "1" => Some(GraphicsPreset::Medium),
            "high" | "2" => Some(GraphicsPreset::High),
            "ultra" | "3" => Some(GraphicsPreset::Ultra),
            "custom" => Some(GraphicsPreset::Custom),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            GraphicsPreset::Low => "Low (Max FPS)",
            GraphicsPreset::Medium => "Medium",
            GraphicsPreset::High => "High",
            GraphicsPreset::Ultra => "Ultra",
            GraphicsPreset::Custom => "Custom",
        }
    }
}

/// Purely visual rendering preferences (zero simulation or physics changes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisualSettings {
    pub cell_detail: CellDetail,
    pub show_tails_and_bridges: bool,
    pub show_mutation_fx: bool,
    pub food_detail: FoodDetail,
    pub max_rendered_food: usize,
    pub show_hud_stats: bool,
    pub simple_lod_enabled: bool,
    pub simple_lod_min_cells: usize,
    pub simple_lod_max_px_x10: u32,
}

impl Default for VisualSettings {
    fn default() -> Self {
        Self {
            cell_detail: CellDetail::High,
            show_tails_and_bridges: true,
            show_mutation_fx: true,
            food_detail: FoodDetail::Smooth,
            max_rendered_food: 40_000,
            show_hud_stats: true,
            simple_lod_enabled: true,
            simple_lod_min_cells: 15_000,
            simple_lod_max_px_x10: 60,
        }
    }
}

impl VisualSettings {
    /// Always-clear settings used only inside the Genome DNA editor preview box.
    pub fn preview_default() -> Self {
        Self {
            cell_detail: CellDetail::High,
            show_tails_and_bridges: true,
            show_mutation_fx: false,
            food_detail: FoodDetail::Smooth,
            max_rendered_food: MAX_FOODS,
            show_hud_stats: true,
            simple_lod_enabled: false,
            simple_lod_min_cells: 15_000,
            simple_lod_max_px_x10: 60,
        }
    }

    pub fn apply_preset(&mut self, preset: GraphicsPreset) {
        match preset {
            GraphicsPreset::Low => {
                self.cell_detail = CellDetail::Simple;
                self.show_tails_and_bridges = false;
                self.show_mutation_fx = false;
                self.food_detail = FoodDetail::Minimal;
                self.max_rendered_food = 10_000;
            }
            GraphicsPreset::Medium => {
                self.cell_detail = CellDetail::Standard;
                self.show_tails_and_bridges = true;
                self.show_mutation_fx = false;
                self.food_detail = FoodDetail::Minimal;
                self.max_rendered_food = 25_000;
            }
            GraphicsPreset::High => {
                self.cell_detail = CellDetail::High;
                self.show_tails_and_bridges = true;
                self.show_mutation_fx = true;
                self.food_detail = FoodDetail::Smooth;
                self.max_rendered_food = 40_000;
            }
            GraphicsPreset::Ultra => {
                self.cell_detail = CellDetail::High;
                self.show_tails_and_bridges = true;
                self.show_mutation_fx = true;
                self.food_detail = FoodDetail::Smooth;
                self.max_rendered_food = MAX_FOODS;
            }
            GraphicsPreset::Custom => {}
        }
    }

    pub fn detect_preset(self) -> GraphicsPreset {
        match (
            self.cell_detail,
            self.show_tails_and_bridges,
            self.show_mutation_fx,
            self.food_detail,
            self.max_rendered_food,
        ) {
            (CellDetail::Simple, false, false, FoodDetail::Minimal, 10_000) => GraphicsPreset::Low,
            (CellDetail::Standard, true, false, FoodDetail::Minimal, 25_000) => GraphicsPreset::Medium,
            (CellDetail::High, true, true, FoodDetail::Smooth, 40_000) => GraphicsPreset::High,
            (CellDetail::High, true, true, FoodDetail::Smooth, MAX_FOODS) => GraphicsPreset::Ultra,
            _ => GraphicsPreset::Custom,
        }
    }
}

/// Display + purely visual settings persisted to `./settings.toml` (plain key = value, no extra crates).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AppSettings {
    pub fullscreen: bool,
    pub window_width: u32,
    pub window_height: u32,
    pub unlock_all_challenges: bool,
    pub master_volume: f32,
    pub sfx_volume: f32,
    pub music_volume: f32,
    pub compute_mode: ComputeMode,
    pub visual: VisualSettings,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            fullscreen: false,
            window_width: 1280,
            window_height: 800,
            unlock_all_challenges: false,
            master_volume: 1.0,
            sfx_volume: 1.0,
            music_volume: 0.65,
            compute_mode: ComputeMode::Cpu,
            visual: VisualSettings::default(),
        }
    }
}

impl AppSettings {
    pub fn load_from_disk() -> Self {
        let mut s = Self::default();
        let Ok(raw) = std::fs::read_to_string(SETTINGS_PATH) else {
            return s;
        };
        let mut pairs: Vec<(String, String)> = Vec::new();
        for line in raw.trim_start_matches('\u{FEFF}').lines() {
            let clean = strip_setting_comment(line).trim();
            if clean.is_empty() || clean.starts_with('[') {
                continue;
            }
            if let Some((k, v)) = clean.split_once('=') {
                pairs.push((
                    k.trim().to_ascii_lowercase(),
                    unquote_setting(v.trim()).to_string(),
                ));
            }
        }
        // Apply preset first so explicit per-key entries below override it cleanly.
        for (k, v) in &pairs {
            if k == "graphics_preset" {
                if let Some(p) = GraphicsPreset::from_key(v) {
                    if p != GraphicsPreset::Custom {
                        s.visual.apply_preset(p);
                    }
                }
            }
        }
        for (k, v) in &pairs {
            match k.as_str() {
                "fullscreen" => s.fullscreen = parse_bool_setting(v, s.fullscreen),
                "window_width" => {
                    if let Ok(w) = v.parse::<u32>() {
                        s.window_width = w.clamp(640, 7680);
                    }
                }
                "window_height" => {
                    if let Ok(h) = v.parse::<u32>() {
                        s.window_height = h.clamp(480, 4320);
                    }
                }
                "cell_detail" => s.visual.cell_detail = CellDetail::from_key(v),
                "show_tails_and_bridges" => {
                    s.visual.show_tails_and_bridges =
                        parse_bool_setting(v, s.visual.show_tails_and_bridges);
                }
                "show_mutation_fx" => {
                    s.visual.show_mutation_fx = parse_bool_setting(v, s.visual.show_mutation_fx);
                }
                "food_detail" => s.visual.food_detail = FoodDetail::from_key(v),
                "max_rendered_food" => {
                    if let Ok(n) = v.parse::<usize>() {
                        s.visual.max_rendered_food = n.min(MAX_FOODS);
                    }
                }
                "show_hud_stats" => {
                    s.visual.show_hud_stats = parse_bool_setting(v, s.visual.show_hud_stats);
                }
                "simple_lod_enabled" => {
                    s.visual.simple_lod_enabled = parse_bool_setting(v, s.visual.simple_lod_enabled);
                }
                "simple_lod_min_cells" => {
                    if let Ok(n) = v.parse::<usize>() {
                        s.visual.simple_lod_min_cells = n.min(200_000);
                    }
                }
                "simple_lod_max_px" => {
                    if let Ok(val) = v.parse::<f32>() {
                        if val.is_finite() {
                            s.visual.simple_lod_max_px_x10 = ((val * 10.0).round() as u32).clamp(5, 200);
                        }
                    }
                }
                "unlock_all_challenges" => {
                    s.unlock_all_challenges = parse_bool_setting(v, s.unlock_all_challenges);
                }
                "master_volume" => {
                    if let Ok(val) = v.parse::<f32>() {
                        if val.is_finite() {
                            s.master_volume = val.clamp(0.0, 1.0);
                        }
                    }
                }
                "sfx_volume" => {
                    if let Ok(val) = v.parse::<f32>() {
                        if val.is_finite() {
                            s.sfx_volume = val.clamp(0.0, 1.0);
                        }
                    }
                }
                "music_volume" => {
                    if let Ok(val) = v.parse::<f32>() {
                        if val.is_finite() {
                            s.music_volume = val.clamp(0.0, 1.0);
                        }
                    }
                }
                "compute_mode" => s.compute_mode = ComputeMode::from_key(v),
                _ => {}
            }
        }
        if let Ok(js) = std::fs::read_to_string(SETTINGS_JSON_PATH) {
            if let Some(m) = parse_compute_mode_json(&js) { s.compute_mode = m; }
        }
        s
    }

    pub fn save_to_disk(&self) -> Result<(), String> {
        let content = format!(
            "# Cell Lab (Rust) Settings\n\
             fullscreen = {}\n\
             window_width = {}\n\
             window_height = {}\n\
             graphics_preset = \"{}\"\n\
             cell_detail = \"{}\"\n\
             show_tails_and_bridges = {}\n\
             show_mutation_fx = {}\n\
             food_detail = \"{}\"\n\
             max_rendered_food = {}\n\
             show_hud_stats = {}\n\
             simple_lod_enabled = {}\n\
             simple_lod_min_cells = {}\n\
             simple_lod_max_px = {:.1}\n\
             unlock_all_challenges = {}\n\
             master_volume = {:.2}\n\
             sfx_volume = {:.2}\n\
             music_volume = {:.2}\n",
            self.fullscreen,
            self.window_width.clamp(640, 7680),
            self.window_height.clamp(480, 4320),
            self.visual.detect_preset().as_key(),
            self.visual.cell_detail.as_key(),
            self.visual.show_tails_and_bridges,
            self.visual.show_mutation_fx,
            self.visual.food_detail.as_key(),
            self.visual.max_rendered_food.min(MAX_FOODS),
            self.visual.show_hud_stats,
            self.visual.simple_lod_enabled,
            self.visual.simple_lod_min_cells.min(200_000),
            (self.visual.simple_lod_max_px_x10.clamp(5, 200) as f32) * 0.1,
            self.unlock_all_challenges,
            self.master_volume.clamp(0.0, 1.0),
            self.sfx_volume.clamp(0.0, 1.0),
            self.music_volume.clamp(0.0, 1.0),
        );
        let json = format!("{{\n  \"compute_mode\": \"{}\"\n}}\n", self.compute_mode.as_key());
        let _ = std::fs::write(SETTINGS_JSON_PATH, json);
        std::fs::write(SETTINGS_PATH, content)
            .map_err(|e| format!("Failed writing {}: {}", SETTINGS_PATH, e))
    }
}
fn parse_compute_mode_json(raw: &str) -> Option<ComputeMode> {
    let idx = raw.find("\"compute_mode\"")?;
    let after = raw[idx + 14..].split_once(':')?.1.trim_start();
    let val = if let Some(rest) = after.strip_prefix('"') { rest.split_once('"')?.0 } else { after.split([',', '}', '\n', '\r']).next()?.trim() };
    Some(ComputeMode::from_key(val))
}

fn strip_setting_comment(line: &str) -> &str {
    let mut in_double = false;
    let mut in_single = false;
    for (idx, ch) in line.char_indices() {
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

fn unquote_setting(s: &str) -> &str {
    if (s.starts_with('"') && s.ends_with('"') && s.len() >= 2)
        || (s.starts_with('\'') && s.ends_with('\'') && s.len() >= 2)
    {
        &s[1..s.len() - 1]
    } else {
        s
    }
}

fn parse_bool_setting(s: &str, default: bool) -> bool {
    match s.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => true,
        "false" | "0" | "no" | "off" => false,
        _ => default,
    }
}

const DEVOR_EXTRA: f32 = 0.009;
const GLUE_EXTRA: f32 = 0.012;
const VIRO_EXTRA: f32 = 0.009;
const NITRO_EXTRA: f32 = 0.024;
const STEREO_EXTRA: f32 = 0.012;
const SENSE_EXTRA: f32 = 0.006;
const CILIO_EXTRA: f32 = 0.006;

const COMMON_VERT: &str = r#"#version 100
#ifdef GL_ES
precision highp float;
#endif

attribute vec3 position;
attribute vec2 texcoord;
attribute vec4 color0;

varying vec2 uv;
varying vec4 v_color;

uniform mat4 Model;
uniform mat4 Projection;

void main() {
    uv = texcoord;
    v_color = color0 / 255.0;
    gl_Position = Projection * Model * vec4(position, 1.0);
}
"#;

// Exact port of bg_frag.glsl wired to light_range, sun_angle, and light_amount
const DISH_FRAG: &str = r#"#version 100
#ifdef GL_ES
precision highp float;
#endif

varying vec2 uv;
varying vec4 v_color;

uniform float u_pixel_world;
uniform float u_dish_radius;
uniform float u_light_range;
uniform float u_sun_angle;
uniform float u_light_amount;

void main() {
    vec2 p = (uv - 0.5) * 2.0 * 1.03;
    float r2 = dot(p, p);
    float r = sqrt(r2);
    float px = max(u_pixel_world / max(u_dish_radius, 0.001), 0.00005);

    // Match world.rs Photocyte lighting formula pixel-for-pixel
    float z = clamp(u_light_range, 0.1, 2.0);
    float z_eff = min(z, 1.0);
    float boost = max(z - 1.0, 0.0);
    vec2 sun_dir = vec2(cos(u_sun_angle), sin(u_sun_angle));

    float clamped_r2 = min(r2, 1.0);
    float ds = 1.0 + (1.0 - z_eff) * (1.0 - clamped_r2) / z_eff;
    float py = dot(sun_dir, p);
    float base_l = max((py * (1.0 - z_eff) + z_eff) / (ds * ds), 0.0);
    float l = base_l * (1.0 + 0.5 * boost) * max(u_light_amount, 0.0);
    // Match Android CellWorld.java GL_ONE, GL_SRC_ALPHA additive dish over glClearColor
    vec3 base_col = vec3(0.73, 0.70, 0.95); // q.java playing mode glClearColor
    vec3 dish_col = clamp(base_col + vec3(l * 0.50, l * 0.35, l * 0.25), 0.0, 1.0);

    float inner_mask = 1.0 - smoothstep(1.0 - px, 1.0 + px * 0.5, r);
    float rim = smoothstep(1.0 - px * 2.6, 1.0, r) * (1.0 - smoothstep(1.0, 1.0 + px * 2.8, r));

    vec3 out_col = mix(dish_col, vec3(0.45, 0.47, 0.52), rim * 0.7);
    float out_a = max(inner_mask, rim * 0.9);
    if (out_a <= 0.003) discard;

    gl_FragColor = vec4(out_col, out_a);
}
"#;

// Single-pass GPU dish-clipped Air / Water Surface + Beer-Lambert Depth Falloff + God-Ray Sunbeams
const DISH_HALF_FRAG: &str = r#"#version 100
#ifdef GL_ES
precision highp float;
#endif

varying vec2 uv;
varying vec4 v_color;

uniform float u_pixel_world;
uniform float u_dish_radius;
uniform float u_surface_y;
uniform float u_surface_light;
uniform float u_water_light_falloff;
uniform float u_surface_wave;
uniform float u_anim_time;
uniform vec4 u_top_color;
uniform vec4 u_bot_color;

void main() {
    vec2 p = (uv - 0.5) * 2.0 * 1.03;
    float r = length(p);
    float px = max(u_pixel_world / max(u_dish_radius, 0.001), 0.00005);
    float inner_mask = 1.0 - smoothstep(1.0 - px * 2.0, 1.0 - px * 0.4, r);
    if (inner_mask <= 0.003) discard;

    // Active screen camera has -p.y at the top of the screen and +p.y at the bottom
    float wy_up = -p.y * u_dish_radius;
    float wave_offset = u_surface_wave * 0.018 * u_dish_radius * (
        0.65 * sin(p.x * 11.0 + u_anim_time * 2.2)
      + 0.35 * sin(p.x * 19.0 - u_anim_time * 3.1)
    );
    float eff_surface_y = u_surface_y + wave_offset;
    float dy = wy_up - eff_surface_y;
    float aa_y = max(u_pixel_world * 0.75, 0.00005);
    float air_mix = smoothstep(-aa_y, aa_y, dy);

    float sky_gain = 0.28 + 0.72 * min(u_surface_light, 1.0) + 0.22 * max(u_surface_light - 1.0, 0.0);
    vec3 sky_rgb = clamp(u_top_color.rgb * sky_gain, 0.0, 1.0);

    float depth = max(-dy, 0.0);
    float norm_depth = depth / max(u_dish_radius, 0.05);
    float falloff = max(u_water_light_falloff, 0.0);
    float depth_light = clamp(u_surface_light * exp(-norm_depth * falloff), 0.0, 2.0);

    // Animated diagonal god-ray sunbeams piercing down from the sunlit water surface
    float ray_coord = p.x * 7.5 + depth * 1.15 / max(u_dish_radius, 0.05);
    float ray1 = 0.5 + 0.5 * sin(ray_coord * 2.1 + u_anim_time * 0.45);
    float ray2 = 0.5 + 0.5 * sin(ray_coord * 3.7 - u_anim_time * 0.32 + 1.3);
    float god_rays = pow(max(ray1 * ray2, 0.0001), 2.2) * exp(-depth * (0.85 + 0.55 * falloff));
    float ray_strength = god_rays * clamp(u_surface_light, 0.0, 2.0) * 0.22 * (1.0 - air_mix);

    vec3 abyss_col = vec3(0.05, 0.08, 0.20);
    vec3 sunlit_water = clamp(u_bot_color.rgb * mix(0.68, 1.15, min(u_surface_light, 1.5) / 1.5), 0.0, 1.0);
    float bright_w = clamp(depth_light, 0.0, 1.0);
    vec3 water_rgb = mix(abyss_col, sunlit_water, pow(max(bright_w, 0.0001), 0.72));
    if (depth_light > 1.0) {
        water_rgb = mix(water_rgb, vec3(0.75, 0.85, 0.98), clamp((depth_light - 1.0) * 0.26, 0.0, 0.35));
    }
    water_rgb = clamp(water_rgb + vec3(0.55, 0.75, 0.98) * ray_strength, 0.0, 1.0);

    vec3 zone_rgb = mix(water_rgb, sky_rgb, air_mix);
    float zone_a = mix(u_bot_color.a, u_top_color.a, air_mix);
    float surf_line = 1.0 - smoothstep(0.0, aa_y * 1.8, abs(dy));
    float crest_alpha = clamp(0.24 + 0.14 * clamp(u_surface_light, 0.0, 1.5), 0.15, 0.45);
    vec3 out_rgb = mix(zone_rgb, vec3(0.82, 0.85, 0.98), surf_line * crest_alpha);
    float out_a = zone_a * inner_mask;
    if (out_a <= 0.003) discard;

    gl_FragColor = vec4(out_rgb, out_a);
}
"#;
// Exact port of food_frag.glsl with soft anti-aliasing
const FOOD_FRAG: &str = r#"#version 100
#ifdef GL_ES
precision highp float;
#endif

varying vec2 uv;
varying vec4 v_color;

uniform float u_food_aa;

void main() {
    vec2 p = (uv - 0.5) * 2.0;
    float d = length(p);
    float aa = clamp(u_food_aa, 0.03, 0.40);
    float mask = 1.0 - smoothstep(1.0 - aa, 1.0 + aa * 0.25, d);
    if (mask <= 0.003) discard;

    gl_FragColor = vec4(v_color.rgb, v_color.a * mask);
}
"#;

// Exact port of tail_frag.glsl sinusoidal flagellum whip
const TAIL_FRAG: &str = r#"#version 100
#ifdef GL_ES
precision highp float;
#endif

varying vec2 uv;
varying vec4 v_color;

uniform float u_tail_aa;
uniform float u_dim_alpha;

void main() {
    const float END = 0.7;
    const float R = 0.1;
    const float TAIL_R = 4.0;

    vec2 tp = vec2(uv.x * TAIL_R, (uv.y - 0.5) * 2.4);
    float d = length(tp);
    if (d < 0.955 || d > TAIL_R) discard;

    float ww = (TAIL_R - tp.x) * 0.1 * max(0.0, d - 1.0);
    if (abs(tp.y) > ww + 0.55) discard;
    float arg = -v_color.a * 6.2831853 + tp.x * 4.0;
    float my = sin(arg) * ww;
    float k = 4.0 * cos(arg) * ww;
    float w = (1.0 - tp.x / (TAIL_R * END)) * 0.3 * (1.0 + 0.5 * k * k);
    if (w < 0.0) w = 0.0;

    if (d - 1.0 < R) {
        float t_r = 1.0 - (d - 1.0) / R;
        float sq = 1.0 - t_r * t_r;
        if (sq > 0.0) {
            w += R - R * sqrt(sq);
        }
    }

    float edge_dist = abs(tp.y - my) - w;
    float aa = clamp(u_tail_aa, 0.03, 0.25);
    float alpha = 1.0 - smoothstep(-aa, aa * 0.5, edge_dist);
    alpha *= smoothstep(0.955, 0.99, d);
    if (alpha <= 0.004) discard;

    float dim_rgb = mix(0.45, 1.0, u_dim_alpha);
    gl_FragColor = vec4(v_color.rgb * 0.5 * dim_rgb, alpha * u_dim_alpha);
}
"#;

// Exact port of link_frag.glsl: black 3-strand hourglass adhesin bridges
const ADHESIN_FRAG: &str = r#"#version 100
#ifdef GL_ES
precision highp float;
#endif

varying vec2 uv;
varying vec4 v_color;

uniform float u_dim_alpha;

void main() {
    float lx = (uv.x - 0.5) * 2.0; // -1 at cell A, 0 at seam, +1 at cell B
    float ly = (uv.y - 0.5) * 2.0; // -1..+1 across bond width
    float ty = abs(lx);            // 0 at seam (darkest), 1 at cell anchors (pinched fade)
    float tx = ly;
    float denom = max(1.0 - ty, 0.08);
    float atan_v = tx / denom;
    float x = mix(atan_v, tx, 1.0 - clamp(abs(atan_v) * ty, 0.0, 1.0));
    if (abs(x) >= 0.7) discard;

    float st = fract(x * 3.0 - 0.3);
    float fiber = smoothstep(0.0, 0.05, st) * (1.0 - smoothstep(0.35, 0.42, st));
    float edge = 1.0 - smoothstep(0.62, 0.70, abs(x));
    float a = clamp((ty - 1.0) * (ty - 1.0) + tx * tx - 0.1, 0.0, 1.0);
    float alpha = a * fiber * edge * u_dim_alpha;
    if (alpha <= 0.004) discard;

    gl_FragColor = vec4(0.0, 0.0, 0.0, alpha);
}
"#;
// Exact port of devor_frag.glsl (kill_frag.glsl): 19 sawtooth spikes around dark rim
const DEVOR_FRAG: &str = r#"#version 100
#ifdef GL_ES
precision highp float;
#endif

varying vec2 uv;
varying vec4 v_color;

uniform float u_pixel_world;
uniform float u_dim_alpha;

void main() {
    const float M_PI = 3.141592653589793;
    const float MIN_R = 0.013416408;
    const float MAX_R = 0.03;
    const float EXTRA = 0.009;
    const float N = 19.0;
    const float NHAT = N / (2.0 * M_PI);
    const float R = MAX_R * 0.04;
    const float H = MAX_R * 0.30;
    const float HW = MAX_R * 0.05;
    const float X = HW + R * 0.84712708838;
    const float X1 = X - R * 0.98639392383;

    float cell_r = mix(MIN_R, MAX_R, v_color.a);
    float quad_r = cell_r + EXTRA;
    vec2 p = (uv - 0.5) * 2.0 * quad_r;
    float d = length(p) - cell_r;
    if (d < -0.0005 || d > EXTRA) discard;

    float a = 2.0 * fract(NHAT * atan(p.y, p.x));
    if (a > 1.0) a = 2.0 - a;
    float x = (1.0 - a) * cell_r * M_PI / N;

    float h;
    if (x < X1 || x > X) {
        h = H * (1.0 - x / HW);
    } else {
        float dx = x - X;
        h = R - sqrt(max(R * R - dx * dx, 0.0));
    }

    float aa = clamp(u_pixel_world * 1.05, 0.00012, 0.0022);
    float alpha = 1.0 - smoothstep(h - aa * 0.5, h + aa * 0.5, d);
    if (x > X && d > 0.0) alpha = 0.0;
    if (alpha <= 0.004) discard;

    float dim_rgb = mix(0.45, 1.0, u_dim_alpha);
    gl_FragColor = vec4(v_color.rgb * 0.5 * dim_rgb, alpha * u_dim_alpha);
}
"#;

// Exact port of glue_frag.glsl: 33 sticky cilia hairs + translucent sticky outer halo
const GLUE_FRAG: &str = r#"#version 100
#ifdef GL_ES
precision highp float;
#endif

varying vec2 uv;
varying vec4 v_color;

uniform float u_pixel_world;
uniform float u_dim_alpha;

void main() {
    const float M_PI = 3.141592653589793;
    const float MIN_R = 0.013416408;
    const float MAX_R = 0.03;
    const float EXTRA = 0.012;
    const float N = 33.0;
    const float NHAT = N / (2.0 * M_PI);
    const float R = MAX_R * 0.02;
    const float H = MAX_R * 0.40;
    const float HW = MAX_R * 0.025;
    const float X = HW + R * 0.93945122136;
    const float X1 = X - R * 0.99805257848;

    float cell_r = mix(MIN_R, MAX_R, v_color.a);
    float quad_r = cell_r + EXTRA;
    vec2 p = (uv - 0.5) * 2.0 * quad_r;
    float d = length(p) - cell_r;
    if (d < -0.0005 || d > EXTRA) discard;

    float a = 2.0 * fract(NHAT * atan(p.y, p.x));
    if (a > 1.0) a = 2.0 - a;
    float x = (1.0 - a) * cell_r * M_PI / N;

    float h;
    if (x < X1 || x > X) {
        h = H * (1.0 - x / HW);
    } else {
        float dx = x - X;
        h = R - sqrt(max(R * R - dx * dx, 0.0));
    }

    float aa = clamp(u_pixel_world * 1.05, 0.00012, 0.0022);
    float tooth_alpha = 1.0 - smoothstep(h - aa * 0.5, h + aa * 0.5, d);
    if (x > X && d > 0.0) tooth_alpha = 0.0;

    if (tooth_alpha <= 0.004) discard;

    float dim_rgb = mix(0.45, 1.0, u_dim_alpha);
    gl_FragColor = vec4(v_color.rgb * 0.5 * dim_rgb, tooth_alpha * u_dim_alpha);
}
"#;

// Exact port of viro_frag.glsl (virus_frag.glsl): 17 blunt square capsid prongs
const VIRO_FRAG: &str = r#"#version 100
#ifdef GL_ES
precision highp float;
#endif

varying vec2 uv;
varying vec4 v_color;

uniform float u_pixel_world;
uniform float u_dim_alpha;

void main() {
    const float M_PI = 3.141592653589793;
    const float MIN_R = 0.013416408;
    const float MAX_R = 0.03;
    const float EXTRA = 0.009;
    const float N = 17.0;
    const float NHAT = N / (2.0 * M_PI);
    const float R = MAX_R * 0.04;
    const float H = MAX_R * 0.30;
    const float HW = MAX_R * 0.04;
    const float X = HW + R;

    float cell_r = mix(MIN_R, MAX_R, v_color.a);
    float quad_r = cell_r + EXTRA;
    vec2 p = (uv - 0.5) * 2.0 * quad_r;
    float d = length(p) - cell_r;
    if (d < -0.0005 || d > EXTRA) discard;

    float a = 2.0 * fract(NHAT * atan(p.y, p.x));
    if (a > 1.0) a = 2.0 - a;
    float x = (1.0 - a) * cell_r * M_PI / N;

    float aa = clamp(u_pixel_world * 1.05, 0.00012, 0.0022);
    float h;
    if (x < HW) {
        h = H;
    } else if (x > X) {
        h = -aa;
    } else {
        float dx = x - X;
        h = R - sqrt(max(R * R - dx * dx, 0.0));
    }

    float alpha = 1.0 - smoothstep(h - aa * 0.5, h + aa * 0.5, d);
    if (alpha <= 0.004) discard;

    float dim_rgb = mix(0.45, 1.0, u_dim_alpha);
    gl_FragColor = vec4(v_color.rgb * 0.5 * dim_rgb, alpha * u_dim_alpha);
}
"#;

// Nitrocyte (min_frag.glsl): 5-fold conformally mapped Mandelbrot fractal fringe (36 iterations)
const NITRO_FRAG: &str = r#"#version 100
#ifdef GL_ES
precision highp float;
#endif

varying vec2 uv;
varying vec4 v_color;

uniform float u_pixel_world;
uniform float u_dim_alpha;

float GiveCx(float x, float y) {
    float x2 = x * x;
    float x4 = x2 * x2;
    float y2 = y * y;
    float y3 = y2 * y;
    float y4 = y2 * y2;
    return (y4 - 4.0 * y3 + (2.0 * x2 + 2.0) * y2 + (4.0 - 4.0 * x2) * y + x4 + 6.0 * x2 - 3.0)
         / (4.0 * y4 - 16.0 * y3 + (8.0 * x2 + 24.0) * y2 + (-16.0 * x2 - 16.0) * y + 4.0 * x4 + 8.0 * x2 + 4.0);
}

float GiveCy(float x, float y) {
    float x2 = x * x;
    float x4 = x2 * x2;
    float y2 = y * y;
    float y3 = y2 * y;
    float y4 = y2 * y2;
    return -(2.0 * x * y - 2.0 * x)
          / (y4 - 4.0 * y3 + (2.0 * x2 + 6.0) * y2 + (-4.0 * x2 - 4.0) * y + x4 + 2.0 * x2 + 1.0);
}

void main() {
    const float M_PI = 3.1415926535897932384626433832795;
    const float MIN_R = 0.013416408;
    const float MAX_R = 0.03;
    const float EXTRA = 0.024;
    const float N = 5.0;
    const float NHAT = N / (2.0 * M_PI);
    const int MAX_IT = 9;

    float cell_r = mix(MIN_R, MAX_R, v_color.a);
    float quad_r = cell_r + EXTRA;
    vec2 p = (uv - 0.5) * 2.0 * quad_r;
    float r = length(p);
    float d = r - cell_r;
    if (d < -0.05 * cell_r || d > EXTRA) discard;

    float a = 2.0 * fract(atan(p.y, p.x) * NHAT);
    if (a > 1.0) a = 2.0 - a;
    vec2 c = vec2(GiveCx(1.563 + a / 3.0, d * 20.0), GiveCy(1.563 + a / 3.0, d * 20.0));
    vec2 z = c;
    for (int i = 0; i < MAX_IT; i++) {
        z = vec2(z.x * z.x - z.y * z.y, z.x * z.y * 2.0) + c;
        if (dot(z, z) > 4.0) break;
        z = vec2(z.x * z.x - z.y * z.y, z.x * z.y * 2.0) + c;
        if (dot(z, z) > 4.0) break;
        z = vec2(z.x * z.x - z.y * z.y, z.x * z.y * 2.0) + c;
        if (dot(z, z) > 4.0) break;
        z = vec2(z.x * z.x - z.y * z.y, z.x * z.y * 2.0) + c;
        if (dot(z, z) > 4.0) break;
    }

    if (dot(z, z) > 4.0) discard;
    float dim_rgb = mix(0.45, 1.0, u_dim_alpha);
    gl_FragColor = vec4(v_color.rgb * 0.5 * dim_rgb, u_dim_alpha);
}
"#;

// Stereocyte (stereo_frag.glsl): dual left/right sweeping stereo receptor lobes
const STEREO_FRAG: &str = r#"#version 100
#ifdef GL_ES
precision highp float;
#endif

varying vec2 uv;
varying vec4 v_color;

uniform float u_pixel_world;
uniform float u_dim_alpha;

void main() {
    const float M_PI = 3.141592653589793;
    const float MIN_R = 0.013416408;
    const float MAX_R = 0.03;
    const float EXTRA = 0.012;
    const float N = 2.0;
    const float NHAT = N / (2.0 * M_PI);
    const float SPIKES = 7.0;
    const float D1_OVER_D2 = 1.075;
    const float D2 = M_PI / (SPIKES - 1.0 + 2.0 * D1_OVER_D2);
    const float D1 = D2 * D1_OVER_D2;
    const float SPIKE_LEN = MAX_R * 0.40;
    const float FACTOR = SPIKE_LEN / (1.0 / (D1 - D2) + 1.0 / (2.0 * D1 - D2 - (D1 - D2)));

    float cell_r = mix(MIN_R, MAX_R, v_color.a);
    float quad_r = cell_r + EXTRA;
    vec2 p = (uv - 0.5) * 2.0 * quad_r;
    float d = length(p) - cell_r + 0.000002;
    if (d < -0.0005 || d > EXTRA) discard;

    float phi = atan(p.y, p.x);
    float phif = floor(phi * NHAT) * (1.0 / NHAT);
    float a = 2.0 * NHAT * (phi - phif);
    float x = (1.0 - a) * cell_r * M_PI / N;
    float angle = atan(max(d, 0.00001), abs(x));
    if (angle > 0.5 * M_PI) angle = M_PI - angle;
    if (angle > D1) angle = fract((angle - D1) / D2) * D2 + D1 - D2;

    float denom1 = max(abs(angle), 0.005);
    float denom2 = max(abs(2.0 * D1 - D2 - angle), 0.005);
    float ml = min((1.0 / denom1 + 1.0 / denom2) * FACTOR, EXTRA);
    float dist_lobe = sqrt(x * x + max(d, 0.0) * max(d, 0.0));
    float aa = clamp(u_pixel_world * 1.05, 0.00012, 0.0020);
    float alpha = 1.0 - smoothstep(ml - aa, ml + aa, dist_lobe);
    if (alpha <= 0.004) discard;

    float dim_rgb = mix(0.45, 1.0, u_dim_alpha);
    gl_FragColor = vec4(v_color.rgb * 0.5 * dim_rgb, alpha * u_dim_alpha);
}
"#;

// Senseocyte (sense_frag.glsl): 9 omnidirectional radar receptor antennae
const SENSE_FRAG: &str = r#"#version 100
#ifdef GL_ES
precision highp float;
#endif

varying vec2 uv;
varying vec4 v_color;

uniform float u_pixel_world;
uniform float u_dim_alpha;

void main() {
    const float M_PI = 3.141592653589793;
    const float MIN_R = 0.013416408;
    const float MAX_R = 0.03;
    const float EXTRA = 0.006;
    const float N = 9.0;
    const float NHAT = N / (2.0 * M_PI);
    const float SPIKES = 2.0;
    const float D1_OVER_D2 = 1.075;
    const float D2 = M_PI / (SPIKES - 1.0 + 2.0 * D1_OVER_D2);
    const float D1 = D2 * D1_OVER_D2;
    const float SPIKE_LEN = MAX_R * 0.20;
    const float FACTOR = SPIKE_LEN / (1.0 / (D1 - D2) + 1.0 / (2.0 * D1 - D2 - (D1 - D2)));

    float cell_r = mix(MIN_R, MAX_R, v_color.a);
    float quad_r = cell_r + EXTRA;
    vec2 p = (uv - 0.5) * 2.0 * quad_r;
    float d = length(p) - cell_r + 0.000002;
    if (d < -0.0005 || d > EXTRA) discard;

    float phi = atan(p.y, p.x);
    float phif = floor(phi * NHAT) * (1.0 / NHAT);
    float a = 2.0 * NHAT * (phi - phif);
    float x = (1.0 - a) * cell_r * M_PI / N;
    float angle = atan(max(d, 0.00001), abs(x));
    if (angle > 0.5 * M_PI) angle = M_PI - angle;
    if (angle > D1) angle = fract((angle - D1) / D2) * D2 + D1 - D2;

    float denom1 = max(abs(angle), 0.005);
    float denom2 = max(abs(2.0 * D1 - D2 - angle), 0.005);
    float ml = min((1.0 / denom1 + 1.0 / denom2) * FACTOR, EXTRA);
    float dist_lobe = sqrt(x * x + max(d, 0.0) * max(d, 0.0));
    float aa = clamp(u_pixel_world * 1.05, 0.00012, 0.0018);
    float alpha = 1.0 - smoothstep(ml - aa, ml + aa, dist_lobe);
    if (alpha <= 0.004) discard;

    float dim_rgb = mix(0.45, 1.0, u_dim_alpha);
    gl_FragColor = vec4(v_color.rgb * 0.5 * dim_rgb, alpha * u_dim_alpha);
}
"#;

// Ciliocyte (tax_frag.glsl): animated peripheral cilia wave around cell membrane
const CILIO_FRAG: &str = r#"#version 100
#ifdef GL_ES
precision highp float;
#endif

varying vec2 uv;
varying vec4 v_color;

uniform float u_pixel_world;
uniform float u_time;
uniform float u_dim_alpha;
uniform vec2 u_cilia_phase;

void main() {
    const float MIN_R = 0.013416408;
    const float MAX_R = 0.03;
    const float EXTRA = 0.006;

    float cell_r = mix(MIN_R, MAX_R, v_color.a);
    float quad_r = cell_r + EXTRA;
    vec2 p = (uv - 0.5) * 2.0 * quad_r;
    float r = length(p);
    float d = r - cell_r;
    if (d < -0.0005 || d > EXTRA) discard;

    vec2 ntp = p / max(r, 0.0001);
    float d12 = max((ntp.x - 1.0) * (ntp.x - 1.0) + ntp.y * ntp.y, 0.005);
    float d22 = max((ntp.x + 1.0) * (ntp.x + 1.0) + ntp.y * ntp.y, 0.005);
    float phase = (ntp.y > 0.0) ? u_cilia_phase.x : u_cilia_phase.y;
    float w = abs(sin(log(d12 / d22) * 6.66 + phase)) * 0.075 * sqrt(d12 * d22) * cell_r;

    float aa = clamp(u_pixel_world * 1.05, 0.00012, 0.0018);
    float alpha = 1.0 - smoothstep(w - aa, w + aa, d);
    if (alpha <= 0.004) discard;

    float dim_rgb = mix(0.45, 1.0, u_dim_alpha);
    gl_FragColor = vec4(v_color.rgb * 0.5 * dim_rgb, alpha * u_dim_alpha);
}
"#;

// Unified cell body shader matching all Android Cell Lab body shaders 1:1
const CELL_FRAG: &str = r#"#version 100
#ifdef GL_ES
precision highp float;
#endif

varying vec2 uv;
varying vec4 v_color;

uniform float u_pixel_world;
uniform float u_cell_kind;
uniform float u_time;
uniform float u_dim_alpha;
uniform vec2 u_aux;

void main() {
    const float M_PI = 3.141592653589793;
    const float MIN_R = 0.013416408;
    const float MAX_R = 0.03;
    const float NR = 0.005;
    const float EW = 0.002;

    float cell_r = mix(MIN_R, MAX_R, v_color.a);
    float lipid_fill = 0.0;
    if (u_cell_kind > 3.5 && u_cell_kind < 4.5) {
        if (v_color.a <= 0.5) {
            cell_r = mix(MIN_R, MAX_R, v_color.a * 2.0);
            lipid_fill = 0.0;
        } else {
            cell_r = MAX_R;
            lipid_fill = (v_color.a - 0.5) * 2.0;
        }
    }

    vec2 p = (uv - 0.5) * 2.0 * cell_r;
    float r = length(p);
    float aa = clamp(u_pixel_world * 1.15, 0.00012, cell_r * 0.42);

    float outer_alpha = 1.0 - smoothstep(cell_r - aa * 0.6, cell_r + aa * 0.6, r);
    if (outer_alpha <= 0.003) discard;

    float mem_mix = smoothstep(cell_r - EW - aa, cell_r - EW + aa * 0.5, r);
    float nuc_mix = 1.0 - smoothstep(NR - aa, NR + aa, r);
    float solid_mix = clamp(max(mem_mix, nuc_mix), 0.0, 1.0);

    vec3 col_cyto = v_color.rgb;
    vec3 col_dark = v_color.rgb * 0.5;
    float cyto_alpha = 0.5;

    if (u_cell_kind > 10.5) {
        // Gamete (gamete_frag.glsl): haploid half-nucleus + scalloped 7-lobe membrane (5.0 amp), cyto 0.4
        vec2 stc = p / max(cell_r, 0.00001);
        float a = stc.x;
        float b = stc.y;
        float a2 = a * a;
        float a3 = a2 * a;
        float a5 = a3 * a2;
        float a7 = a5 * a2;
        float b2 = b * b;
        float b4 = b2 * b2;
        float b6 = b4 * b2;
        float w7 = (a7 - 21.0 * a5 * b2 + 35.0 * a3 * b4 - 7.0 * a * b6);
        float ew_g = EW * (1.1 + 5.0 * min(w7 * w7, 1.0));
        float g_mem = smoothstep(cell_r - ew_g - aa, cell_r - ew_g + aa * 0.5, r);
        float half_nuc = nuc_mix * (1.0 - smoothstep(-aa * 0.5, aa * 0.5, p.x));
        solid_mix = clamp(max(g_mem, half_nuc), 0.0, 1.0);
        cyto_alpha = 0.4;
    } else if (u_cell_kind > 9.5) {
        // Secrocyte (ves_frag.glsl): hexagonal secretory vesicle rings driven by tail_phase
        cyto_alpha = 0.5;
        if (r > NR) {
            float ves_t = (u_aux.x > -0.5) ? u_aux.x : u_time;
            float ratio = 2.0 * sin(M_PI / 3.0);
            float iN = 9.0 * ratio * 0.5 / M_PI;
            float r_safe = max(r, NR + 0.0005);
            float rho = log(max(r_safe / max(cell_r, 0.001), 0.01)) * iN - 0.2 * ves_t;
            float theta = atan(p.x, p.y) / ratio * iN;
            vec2 q1 = vec2(fract(rho), fract(theta) * ratio) - vec2(0.5, 0.5 * ratio);
            vec2 q2 = vec2(fract(rho - 0.5), fract(theta - 0.5) * ratio) - vec2(0.5, 0.5 * ratio);
            float minr = min(dot(q1, q1), dot(q2, q2));
            float l2 = 0.20;
            float comp = max(l2 - 0.056 / max(r_safe / 0.02, 0.25), 0.0);
            if (minr < l2 * l2) {
                if (minr < comp * comp) {
                    cyto_alpha = 0.0;
                } else {
                    col_cyto = col_dark;
                    cyto_alpha = 1.0;
                }
                solid_mix = nuc_mix;
            }
        }
    } else if (u_cell_kind > 8.5) {
        // Stemocyte (stem_frag.glsl): live dual red/blue core lobes from stem signals
        cyto_alpha = 0.5;
        if (r > NR && r < cell_r - EW) {
            float r_safe = max(r, NR + 0.0008);
            float rho = log(max((cell_r - NR) / (r_safe - NR), 0.01));
            float theta = atan(p.x, p.y);
            float r1 = u_aux.x;
            float r2 = u_aux.y;
            vec2 q2 = vec2(rho - r2, theta);
            float a_s = (theta > 0.0) ? (theta - M_PI) : (theta + M_PI);
            vec2 q1 = vec2(rho - r1, a_s);
            if (r1 > 0.001 && dot(q1, q1) < r1 * r1) {
                col_cyto = v_color.rgb * 0.75 + vec3(0.30, 0.0, 0.0);
                cyto_alpha = 1.0;
            } else if (r2 > 0.001 && dot(q2, q2) < r2 * r2) {
                col_cyto = v_color.rgb * 0.75 + vec3(0.0, 0.0, 0.30);
                cyto_alpha = 1.0;
            }
        }
    } else if (u_cell_kind > 7.5) {
        // Myocyte (muscle_frag.glsl): live contracted/bent striated muscle fibers
        cyto_alpha = 0.5;
        if (r > NR && r < cell_r - EW) {
            float inner_r = max(cell_r - EW, NR + 0.001);
            float bend = clamp(u_aux.y, -1.0, 1.0) * 0.7;
            float sc = (1.0 - 0.4 * clamp(u_aux.x, -0.5, 0.5)) / sqrt(max(1.0 - bend * bend, 0.05));
            float x1 = (p.x / inner_r) * sc;
            float y1 = ((p.y / inner_r) + bend) * sc;
            float x2 = (atan(2.0 * y1, 1.0 - x1 * x1 - y1 * y1) - 2.0 * bend * sc) / max(1.0 - 1.5 * bend * bend, 0.05);
            float num = max((x1 - 1.0) * (x1 - 1.0) + y1 * y1, 0.001);
            float den = max((x1 + 1.0) * (x1 + 1.0) + y1 * y1, 0.001);
            float y2 = -0.5 * log(num / den);
            float factor = 4.2 * 2.0 / M_PI;
            float v = fract(clamp(x2 * factor, -4.0, 4.0));
            float w = abs(sin(2.0 * y2 * factor)) * 0.10;
            if (v > 0.30 - w && v < 0.70 + w) {
                col_cyto = v_color.rgb * 0.75;
                cyto_alpha = 1.0;
            }
        }
    } else if (u_cell_kind > 6.5) {
        // Neurocyte / Senseocyte / Stereocyte (nerve_frag.glsl): 6-lobe live S1/S2 star
        cyto_alpha = 0.5;
        if (r > NR) {
            float rho = (r - NR) / max(cell_r - NR - EW, 0.001) - 0.5;
            float theta = atan(p.x, p.y) * (6.0 * 0.5 / M_PI);
            float part = floor(theta);
            vec2 q1 = vec2(rho, (theta - part - 0.5) * 2.0);
            float minr = dot(q1, q1);
            float l2 = 0.40;
            float comp = max(l2 - 0.056 / max(r / 0.02, 0.25), 0.0);
            if (minr < l2 * l2) {
                if (minr < comp * comp) {
                    float mpart = mod(part, 2.0);
                    if (mpart < 0.5) {
                        float f = u_aux.x;
                        col_cyto = (f > 0.0) ? vec3(0.83, 0.70, 0.0) : vec3(0.83, 0.0, 0.70);
                        cyto_alpha = abs(f);
                    } else {
                        float f = u_aux.y;
                        col_cyto = (f > 0.0) ? vec3(0.42, 0.70, 1.0) : vec3(0.70, 1.0, 0.42);
                        cyto_alpha = abs(f);
                    }
                } else {
                    col_cyto = col_dark;
                    cyto_alpha = 1.0;
                }
                solid_mix = nuc_mix;
            }
        }
    } else if (u_cell_kind > 5.5) {
        // Virocyte body uses plain cell_frag.glsl (prongs drawn by virus_frag.glsl overlay)
        cyto_alpha = 0.5;
    } else if (u_cell_kind > 4.5) {
        // Buoyocyte (buoy_frag.glsl): eccentric nucleus + exact analytical-gradient gas vacuole
        vec2 stc = p / max(cell_r, 0.00001);
        vec2 nuc_off = p - vec2(0.55 * cell_r, 0.0);
        float buoy_nuc = 1.0 - smoothstep(NR - aa, NR + aa, length(nuc_off));
        cyto_alpha = 0.4;
        solid_mix = clamp(max(mem_mix, buoy_nuc), 0.0, 1.0);
        if (length(nuc_off) > NR && r < cell_r - EW) {
            const float pos = -0.6;
            const float amount = 0.1;
            float x = stc.x;
            float y = stc.y;
            float dx_p = pos + x;
            float xy2 = max(x * x + y * y, 0.0001);
            float len_xy = sqrt(xy2);
            float pxy2 = max(dx_p * dx_p + y * y, 0.004);
            float r_vac = len_xy + amount / pxy2;
            if (r_vac < 0.9) {
                float gx = x / len_xy - (2.0 * amount * dx_p) / (pxy2 * pxy2);
                float gy = y * (1.0 / len_xy - (2.0 * amount) / (pxy2 * pxy2));
                float grad = sqrt(gx * gx + gy * gy);
                float inner = 0.9 - 0.08 * grad;
                if (r_vac < inner) {
                    vec2 dir1 = p / max(cell_r, 0.0001) + vec2(0.3, 0.0);
                    float bdot = length(fract(dir1 * 4.5) - 0.5);
                    float lace = 1.0 - smoothstep(0.22, 0.28, bdot);
                    col_cyto = v_color.rgb * 0.75;
                    cyto_alpha = 0.7 * lace;
                } else {
                    col_cyto = col_dark;
                    cyto_alpha = 1.0;
                }
            }
        }
    } else if (u_cell_kind > 3.5) {
        // Lipocyte (lip_frag.glsl): exact lipid droplet color & srr < 0.3 + 0.7 * fill
        cyto_alpha = 0.5;
        float inner_r = max(cell_r - EW, NR + 0.001);
        float lip_r = inner_r * sqrt(clamp(0.3 + 0.7 * lipid_fill, 0.0, 1.0));
        float lip_mix = 1.0 - smoothstep(lip_r - aa, lip_r + aa, r);
        vec3 lip_col = vec3(0.55, 0.40, 0.30) * 0.7 + v_color.rgb * 0.3;
        col_cyto = mix(col_cyto, lip_col, lip_mix);
        cyto_alpha = mix(0.5, 1.0, lip_mix);
    } else if (u_cell_kind > 2.5) {
        // Keratinocyte (ker_frag.glsl): exact EW=0.002 double rim
        float inner_ring = smoothstep(cell_r - 3.0 * EW - aa, cell_r - 3.0 * EW + aa * 0.5, r)
                         * (1.0 - smoothstep(cell_r - 2.0 * EW - aa * 0.5, cell_r - 2.0 * EW + aa, r));
        solid_mix = clamp(max(max(mem_mix, inner_ring), nuc_mix), 0.0, 1.0);
        cyto_alpha = 0.5;
    } else if (u_cell_kind > 1.5) {
        // Photocyte (photo_frag.glsl): dual counter-rotating green chloroplast speckles, cyto 0.4
        cyto_alpha = 0.4;
        if (r > NR && r < cell_r - EW) {
            vec2 stc = p / max(cell_r, 0.0001);
            float ca1 = cos(0.35 * u_time);
            float sa1 = sin(0.35 * u_time);
            float ca2 = cos(-0.27 * u_time);
            float sa2 = sin(-0.27 * u_time);
            vec2 q1 = mat2(ca1, -sa1, sa1, ca1) * stc * 4.2;
            vec2 q2 = mat2(ca2, -sa2, sa2, ca2) * stc * 4.2 + vec2(0.47, 0.31);
            float d_c1 = length(fract(q1) - 0.5);
            float d_c2 = length(fract(q2) - 0.5);
            float dot_mask = max(1.0 - smoothstep(0.18, 0.25, d_c1), 1.0 - smoothstep(0.18, 0.25, d_c2));
            col_cyto = mix(col_cyto, vec3(0.0, 0.6, 0.1), dot_mask);
            cyto_alpha = mix(0.4, 1.0, dot_mask);
        }
    }

    vec3 rgb = mix(col_cyto, col_dark, solid_mix);
    float alpha = mix(cyto_alpha, 1.0, solid_mix) * outer_alpha;
    float dim_rgb = mix(0.40, 1.0, u_dim_alpha);

    gl_FragColor = vec4(rgb * dim_rgb, alpha * u_dim_alpha);
}
"#;

// Fast flat/minimal cell disk shader for CellDetail::Simple (Max FPS on weak GPUs)
const SIMPLE_CELL_FRAG: &str = r#"#version 100
#ifdef GL_ES
precision mediump float;
#endif

varying vec2 uv;
varying vec4 v_color;

uniform float u_dim_alpha;

void main() {
    vec2 p = (uv - 0.5) * 2.0;
    float r2 = dot(p, p);
    if (r2 > 1.0) discard;

    float rim = step(0.74, r2);
    vec3 rgb = mix(v_color.rgb, v_color.rgb * 0.55, rim);
    float alpha = mix(0.88, 1.0, rim) * u_dim_alpha;
    float dim_rgb = mix(0.45, 1.0, u_dim_alpha);
    gl_FragColor = vec4(rgb * dim_rgb, alpha);
}
"#;

#[derive(Clone, Copy)]
enum CellAuxMode {
    Fixed([f32; 2]),
    Nerve,
    Muscle,
    Stem,
    Secro,
}
#[derive(Clone, Copy)]
enum HighlightPass<'a> {
    All,
    DimmedExcept(&'a HashSet<usize>),
    OnlyMatching(&'a HashSet<usize>),
}

impl<'a> HighlightPass<'a> {
    #[inline]
    fn matches_cell(self, cell: &Cell) -> bool {
        let ptr = Arc::as_ptr(&cell.genome) as usize;
        match self {
            HighlightPass::All => true,
            HighlightPass::DimmedExcept(targets) => !targets.contains(&ptr),
            HighlightPass::OnlyMatching(targets) => targets.contains(&ptr),
        }
    }

    #[inline]
    fn matches_bridge(self, a: &Cell, b: &Cell) -> bool {
        let pa = Arc::as_ptr(&a.genome) as usize;
        let pb = Arc::as_ptr(&b.genome) as usize;
        match self {
            HighlightPass::All => true,
            HighlightPass::DimmedExcept(targets) => !targets.contains(&pa) && !targets.contains(&pb),
            HighlightPass::OnlyMatching(targets) => targets.contains(&pa) || targets.contains(&pb),
        }
    }
}

const INST_VERT: &str = r#"#version 100
#ifdef GL_ES
precision highp float;
#endif
attribute vec2 a_pos; attribute vec2 a_uv; attribute vec4 i_xform; attribute vec4 i_color; attribute vec4 i_aux;
uniform mat4 u_mvp;
varying vec2 uv; varying vec4 v_color; varying vec2 v_aux;
void main() {
    float c = cos(i_aux.z); float s = sin(i_aux.z); vec2 loc = a_pos * i_xform.zw;
    uv = a_uv; v_color = i_color; v_aux = i_aux.xy;
    gl_Position = u_mvp * vec4(i_xform.xy + vec2(loc.x * c - loc.y * s, loc.x * s + loc.y * c), 0.0, 1.0);
}"#;const GLUE_INST_VERT: &str = r#"#version 100
#ifdef GL_ES
precision highp float;
#endif
attribute vec2 a_pos; attribute vec2 a_uv; attribute vec4 i_xform; attribute vec4 i_color; attribute vec4 i_aux;
uniform mat4 u_mvp;
varying vec2 uv; varying vec4 v_color; varying vec3 v_glue_motion;
void main() {
    float c = cos(i_aux.z); float s = sin(i_aux.z); vec2 loc = a_pos * i_xform.zw;
    uv = a_uv; v_color = i_color; v_glue_motion = vec3(i_aux.x, i_aux.y, i_aux.w);
    gl_Position = u_mvp * vec4(i_xform.xy + vec2(loc.x * c - loc.y * s, loc.x * s + loc.y * c), 0.0, 1.0);
}"#;
const FOOD_INST_VERT: &str = r#"#version 100
#ifdef GL_ES
precision highp float;
#endif
attribute vec2 a_pos; attribute vec2 a_uv; attribute vec4 i_xform; attribute vec4 i_color;
uniform mat4 u_mvp;
varying vec2 uv; varying vec4 v_color;
void main() { uv = a_uv; v_color = i_color; gl_Position = u_mvp * vec4(i_xform.xy + a_pos * i_xform.z, 0.0, 1.0); }"#;
const FOOD_MIN_FRAG: &str = r#"#version 100
#ifdef GL_ES
precision mediump float;
#endif
varying vec2 uv; varying vec4 v_color;
void main() { gl_FragColor = v_color; }"#;

#[repr(C)] #[derive(Clone, Copy, Default)] struct FoodInst { xf: [f32; 4], col: [f32; 4] }
#[repr(C)] #[derive(Clone, Copy, Default)] struct CellInst { xf: [f32; 4], col: [f32; 4], aux: [f32; 4] }
#[repr(C)] struct UMvp { mvp: Mat4 }
#[repr(C)] struct UF1 { mvp: Mat4, a: f32 }
#[repr(C)] struct UF2 { mvp: Mat4, a: f32, b: f32 }
#[repr(C)] struct UF4 { mvp: Mat4, a: f32, b: f32, c: f32, d: f32 }

fn mk_inst_pipe(ctx: &mut dyn RenderingBackend, vert: &str, frag: &str, u_list: Vec<MqUniformDesc>, food: bool) -> Pipeline {
    mk_inst_pipe_tex(ctx, vert, frag, u_list, food, vec![])
}
fn mk_inst_pipe_tex(ctx: &mut dyn RenderingBackend, vert: &str, frag: &str, u_list: Vec<MqUniformDesc>, food: bool, images: Vec<String>) -> Pipeline {
    let sh = ctx.new_shader(MqShaderSource::Glsl { vertex: vert, fragment: frag }, ShaderMeta { images, uniforms: UniformBlockLayout { uniforms: u_list } }).expect("inst shader");
    let blend = BlendState::new(Equation::Add, BlendFactor::Value(BlendValue::SourceAlpha), BlendFactor::OneMinusValue(BlendValue::SourceAlpha));
    let (stride, mut attrs) = if food {
        (32, vec![VertexAttribute::with_buffer("a_pos", VertexFormat::Float2, 0), VertexAttribute::with_buffer("a_uv", VertexFormat::Float2, 0), VertexAttribute::with_buffer("i_xform", VertexFormat::Float4, 1), VertexAttribute::with_buffer("i_color", VertexFormat::Float4, 1)])
    } else {
        (48, vec![VertexAttribute::with_buffer("a_pos", VertexFormat::Float2, 0), VertexAttribute::with_buffer("a_uv", VertexFormat::Float2, 0), VertexAttribute::with_buffer("i_xform", VertexFormat::Float4, 1), VertexAttribute::with_buffer("i_color", VertexFormat::Float4, 1), VertexAttribute::with_buffer("i_aux", VertexFormat::Float4, 1)])
    };
    ctx.new_pipeline(&[BufferLayout { stride: 16, ..Default::default() }, BufferLayout { stride, step_func: VertexStep::PerInstance, step_rate: 1 }], &attrs.drain(..).collect::<Vec<_>>(), sh, MqPipelineParams { color_blend: Some(blend), ..Default::default() })
}

struct GpuInstancer {
    quad_vb: BufferId, quad_ib: BufferId,
    food_vbs: [(BufferId, usize); 3], cell_vb_rings: [Vec<(BufferId, usize)>; 3],
    frame_ring: usize, cell_vb_cursor: usize,
    food_min: Pipeline, food_smooth: Pipeline, tail: Pipeline, adhesin: Pipeline, simple_cell: Pipeline,
    ov_devor: Pipeline, ov_glue: Pipeline, ov_viro: Pipeline, ov_nitro: Pipeline, ov_stereo: Pipeline, ov_sense: Pipeline, ov_cilio: Pipeline,
    cell_body: Pipeline,
    cpu_foods: Vec<FoodInst>, cpu_cells: Vec<CellInst>,
    food_chunks: Vec<Vec<FoodInst>>, cell_chunks: Vec<Vec<CellInst>>,
}

impl GpuInstancer {
    fn new(ctx: &mut dyn RenderingBackend) -> Self {
        let qv: [[f32; 4]; 4] = [[-0.5, -0.5, 0.0, 0.0], [0.5, -0.5, 1.0, 0.0], [0.5, 0.5, 1.0, 1.0], [-0.5, 0.5, 0.0, 1.0]];
        let qi: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let (fc, cc) = (65_536usize, 16_384usize);
        let um = || vec![MqUniformDesc::new("u_mvp", MqUniformType::Mat4)];
        let u1 = |n: &str| vec![MqUniformDesc::new("u_mvp", MqUniformType::Mat4), MqUniformDesc::new(n, MqUniformType::Float1)];
        let u2 = |a: &str, b: &str| vec![MqUniformDesc::new("u_mvp", MqUniformType::Mat4), MqUniformDesc::new(a, MqUniformType::Float1), MqUniformDesc::new(b, MqUniformType::Float1)];
        let u4 = || vec![MqUniformDesc::new("u_mvp", MqUniformType::Mat4), MqUniformDesc::new("u_pixel_world", MqUniformType::Float1), MqUniformDesc::new("u_cell_kind", MqUniformType::Float1), MqUniformDesc::new("u_time", MqUniformType::Float1), MqUniformDesc::new("u_dim_alpha", MqUniformType::Float1)];
        let cilio_f = CILIO_FRAG.replace("uniform float u_time;", "").replace("uniform vec2 u_cilia_phase;", "varying vec2 v_aux;").replace("u_cilia_phase", "v_aux");
        let glue_f = GLUE_FRAG
            .replace("uniform float u_dim_alpha;", "uniform float u_dim_alpha;\nvarying vec3 v_glue_motion;")
            .replace(
                "    float a = 2.0 * fract(NHAT * atan(p.y, p.x));",
                "    float inv_r = 1.0 / max(cell_r, 0.0001);\n    float drag = v_glue_motion.z + dot(v_glue_motion.xy, vec2(-p.y, p.x)) * inv_r;\n    float side = clamp(drag * (d * inv_r) * 30.0, -1.5, 1.5);\n    d = sqrt(d * d + side * side * cell_r * cell_r);\n    side = clamp(drag * (d * inv_r) * 30.0, -1.5, 1.5);\n    d = sqrt(d * d + side * side * cell_r * cell_r);\n    float a = 2.0 * fract(NHAT * (atan(p.y, p.x) - side));",
            );
        let cell_f = CELL_FRAG
            .replace("uniform vec2 u_aux;", "varying vec2 v_aux;\nuniform sampler2D tex1;")
            .replace("u_aux", "v_aux")
            .replace(
                "                    float bdot = length(fract(dir1 * 4.5) - 0.5);\n                    float lace = 1.0 - smoothstep(0.22, 0.28, bdot);",
                "                    float s_v = r_vac * r_vac / max(inner * inner, 0.0001);\n                    float tr = (1.0 - s_v) + s_v * r_vac / max(inner * length(dir1), 0.0001);\n                    float lace = step(0.2001, texture2D(tex1, vec2(0.5, 0.5) + 0.5 * dir1 * tr).b);",
            )
            .replace(
                "            vec2 stc = p / max(cell_r, 0.0001);\n            float ca1 = cos(0.35 * u_time);\n            float sa1 = sin(0.35 * u_time);\n            float ca2 = cos(-0.27 * u_time);\n            float sa2 = sin(-0.27 * u_time);\n            vec2 q1 = mat2(ca1, -sa1, sa1, ca1) * stc * 4.2;\n            vec2 q2 = mat2(ca2, -sa2, sa2, ca2) * stc * 4.2 + vec2(0.47, 0.31);\n            float d_c1 = length(fract(q1) - 0.5);\n            float d_c2 = length(fract(q2) - 0.5);\n            float dot_mask = max(1.0 - smoothstep(0.18, 0.25, d_c1), 1.0 - smoothstep(0.18, 0.25, d_c2));\n            col_cyto = mix(col_cyto, vec3(0.0, 0.6, 0.1), dot_mask);\n            cyto_alpha = mix(0.4, 1.0, dot_mask);",
                "            vec2 stc = 0.5 * p / max(cell_r, 0.0001);\n            float ca1 = cos(0.35 * u_time);\n            float sa1 = -sin(0.35 * u_time);\n            float ca2 = cos(-0.27 * u_time);\n            float sa2 = -sin(-0.27 * u_time);\n            float pl = texture2D(tex1, vec2(0.5, 0.5) + vec2(stc.x * ca1 - stc.y * sa1, stc.x * sa1 + stc.y * ca1)).r\n                     + texture2D(tex1, vec2(0.5, 0.5) + vec2(stc.x * ca2 - stc.y * sa2, stc.x * sa2 + stc.y * ca2)).g;\n            float dot_mask = step(0.5001, pl);\n            col_cyto = mix(col_cyto, vec3(0.0, 0.6, 0.1), dot_mask);\n            cyto_alpha = mix(0.4, 1.0, dot_mask);",
            );
        let mk_ov = |c: &mut dyn RenderingBackend, frag: &str| mk_inst_pipe(c, INST_VERT, frag, u2("u_pixel_world", "u_dim_alpha"), false);
        Self {
            quad_vb: ctx.new_buffer(BufferType::VertexBuffer, BufferUsage::Immutable, BufferSource::slice(&qv)),
            quad_ib: ctx.new_buffer(BufferType::IndexBuffer, BufferUsage::Immutable, BufferSource::slice(&qi)),
            food_vbs: [
                (ctx.new_buffer(BufferType::VertexBuffer, BufferUsage::Stream, BufferSource::empty::<FoodInst>(fc)), fc),
                (ctx.new_buffer(BufferType::VertexBuffer, BufferUsage::Stream, BufferSource::empty::<FoodInst>(fc)), fc),
                (ctx.new_buffer(BufferType::VertexBuffer, BufferUsage::Stream, BufferSource::empty::<FoodInst>(fc)), fc),
            ],
            cell_vb_rings: [
                vec![(ctx.new_buffer(BufferType::VertexBuffer, BufferUsage::Stream, BufferSource::empty::<CellInst>(cc)), cc)],
                vec![(ctx.new_buffer(BufferType::VertexBuffer, BufferUsage::Stream, BufferSource::empty::<CellInst>(cc)), cc)],
                vec![(ctx.new_buffer(BufferType::VertexBuffer, BufferUsage::Stream, BufferSource::empty::<CellInst>(cc)), cc)],
            ],
            frame_ring: 0, cell_vb_cursor: 0,
            food_min: mk_inst_pipe(ctx, FOOD_INST_VERT, FOOD_MIN_FRAG, um(), true),
            food_smooth: mk_inst_pipe(ctx, FOOD_INST_VERT, FOOD_FRAG, u1("u_food_aa"), true),
            tail: mk_inst_pipe(ctx, INST_VERT, TAIL_FRAG, u2("u_tail_aa", "u_dim_alpha"), false),
            adhesin: mk_inst_pipe(ctx, INST_VERT, ADHESIN_FRAG, u1("u_dim_alpha"), false),
            simple_cell: mk_inst_pipe(ctx, INST_VERT, SIMPLE_CELL_FRAG, u1("u_dim_alpha"), false),
            ov_devor: mk_ov(ctx, DEVOR_FRAG), ov_glue: mk_inst_pipe(ctx, GLUE_INST_VERT, &glue_f, u2("u_pixel_world", "u_dim_alpha"), false), ov_viro: mk_ov(ctx, VIRO_FRAG),
            ov_nitro: mk_ov(ctx, NITRO_FRAG), ov_stereo: mk_ov(ctx, STEREO_FRAG), ov_sense: mk_ov(ctx, SENSE_FRAG),
            ov_cilio: mk_ov(ctx, &cilio_f),
            cell_body: mk_inst_pipe_tex(ctx, INST_VERT, &cell_f, u4(), false, vec!["tex1".to_string()]),
            cpu_foods: Vec::with_capacity(fc), cpu_cells: Vec::with_capacity(cc),
            food_chunks: Vec::new(), cell_chunks: Vec::new(),
        }
    }
    fn draw_foods(&mut self, ctx: &mut dyn RenderingBackend, pipe: Pipeline, u: UniformsSource<'_>) {
        let n = self.cpu_foods.len(); if n == 0 { return; }
        let slot = &mut self.food_vbs[self.frame_ring];
        if n > slot.1 {
            let nc = n.next_power_of_two().max(65_536);
            ctx.delete_buffer(slot.0);
            *slot = (ctx.new_buffer(BufferType::VertexBuffer, BufferUsage::Stream, BufferSource::empty::<FoodInst>(nc)), nc);
        }
        ctx.buffer_update(slot.0, BufferSource::slice(&self.cpu_foods));
        ctx.apply_pipeline(&pipe);
        ctx.apply_bindings(&Bindings { vertex_buffers: vec![self.quad_vb, slot.0], index_buffer: self.quad_ib, images: vec![] });
        ctx.apply_uniforms(u); ctx.draw(0, 6, n as i32);
    }
    fn reset_cell_vbs(&mut self) {
        self.frame_ring = (self.frame_ring + 1) % 3;
        self.cell_vb_cursor = 0;
    }
    fn draw_cells(&mut self, ctx: &mut dyn RenderingBackend, pipe: Pipeline, u: UniformsSource<'_>) {
        self.draw_cells_tex(ctx, pipe, u, vec![]);
    }
    fn draw_cells_tex(&mut self, ctx: &mut dyn RenderingBackend, pipe: Pipeline, u: UniformsSource<'_>, images: Vec<macroquad::miniquad::TextureId>) {
        let n = self.cpu_cells.len(); if n == 0 { return; }
        let ring = &mut self.cell_vb_rings[self.frame_ring];
        let slot = self.cell_vb_cursor;
        self.cell_vb_cursor += 1;
        if slot >= ring.len() {
            let cap = n.next_power_of_two().max(256);
            ring.push((ctx.new_buffer(BufferType::VertexBuffer, BufferUsage::Stream, BufferSource::empty::<CellInst>(cap)), cap));
        } else if n > ring[slot].1 {
            let nc = n.next_power_of_two().max(256);
            ctx.delete_buffer(ring[slot].0);
            ring[slot] = (ctx.new_buffer(BufferType::VertexBuffer, BufferUsage::Stream, BufferSource::empty::<CellInst>(nc)), nc);
        }
        let vb = ring[slot].0;
        ctx.buffer_update(vb, BufferSource::slice(&self.cpu_cells));
        ctx.apply_pipeline(&pipe);
        ctx.apply_bindings(&Bindings { vertex_buffers: vec![self.quad_vb, vb], index_buffer: self.quad_ib, images });
        ctx.apply_uniforms(u); ctx.draw(0, 6, n as i32);
    }
}

pub struct Renderer {
    white_tex: Texture2D,
    small_dots_tex: Texture2D,
    dish_material: Material,
    dish_half_material: Material,
    food_material: Material,
    tail_material: Material,
    adhesin_material: Material,
    devor_material: Material,
    glue_material: Material,
    viro_material: Material,
    nitro_material: Material,
    stereo_material: Material,
    sense_material: Material,
    cilio_material: Material,
    cell_material: Material,
    visible_all: Vec<usize>,
    visible_phago_like: Vec<usize>,
    visible_flagello: Vec<usize>,
    visible_photo: Vec<usize>,
    visible_keratino: Vec<usize>,
    visible_lipo: Vec<usize>,
    visible_buoy: Vec<usize>,
    visible_viro: Vec<usize>,
    visible_neural: Vec<usize>,
    visible_myo: Vec<usize>,
    visible_stem: Vec<usize>,
    visible_secro: Vec<usize>,
    visible_gamete: Vec<usize>,
    visible_devor: Vec<usize>,
    visible_glue: Vec<usize>,
    visible_nitro: Vec<usize>,
    visible_stereo: Vec<usize>,
    visible_sense: Vec<usize>,
    visible_cilio: Vec<usize>,
    active_mut_anchors: Vec<(f32, f32, f32, f32, usize)>,
    active_mut_lookup: HashMap<u64, Option<(f32, f32, f32)>>,
    lighting_shadow_mat: Option<Material>,
    lighting_alpha_mat: Option<Material>,
    lighting_glow_mat: Option<Material>,
    lighting_shader_rev: u64,
    lighting_failed_rev: Option<u64>,
    shadow_rt: Option<RenderTarget>,
    shadow_rt_size: (u32, u32),
    simple_cell_material: Material,
    visual_settings: VisualSettings,
    instancer: GpuInstancer,
}

impl Renderer {
    pub fn new() -> Self {
        let white_tex = Texture2D::from_rgba8(1, 1, &[255, 255, 255, 255]);
        white_tex.set_filter(FilterMode::Linear);
        let small_dots_tex = Texture2D::from_file_with_format(
            include_bytes!("../assets/drawable/small_dots.png"),
            Some(ImageFormat::Png),
        );
        small_dots_tex.set_filter(FilterMode::Linear);

        let alpha_pipeline = PipelineParams {
            color_blend: Some(BlendState::new(
                Equation::Add,
                BlendFactor::Value(BlendValue::SourceAlpha),
                BlendFactor::OneMinusValue(BlendValue::SourceAlpha),
            )),
            ..Default::default()
        };

        let load_overlay = |frag: &str, name: &str| {
            load_material(
                ShaderSource::Glsl {
                    vertex: COMMON_VERT,
                    fragment: frag,
                },
                MaterialParams {
                    pipeline_params: alpha_pipeline,
                    uniforms: vec![
                        UniformDesc::new("u_pixel_world", UniformType::Float1),
                        UniformDesc::new("u_dim_alpha", UniformType::Float1),
                    ],
                    textures: vec![],
                },
            )
            .unwrap_or_else(|e| panic!("{} shader failed: {:?}", name, e))
        };

        let dish_material = load_material(
            ShaderSource::Glsl { vertex: COMMON_VERT, fragment: DISH_FRAG },
            MaterialParams {
                pipeline_params: alpha_pipeline,
                uniforms: vec![
                    UniformDesc::new("u_pixel_world", UniformType::Float1),
                    UniformDesc::new("u_dish_radius", UniformType::Float1),
                    UniformDesc::new("u_light_range", UniformType::Float1),
                    UniformDesc::new("u_sun_angle", UniformType::Float1),
                    UniformDesc::new("u_light_amount", UniformType::Float1),
                ],
                textures: vec![],
            },
        )
        .expect("dish shader failed");

        let dish_half_material = load_material(
            ShaderSource::Glsl { vertex: COMMON_VERT, fragment: DISH_HALF_FRAG },
            MaterialParams {
                pipeline_params: alpha_pipeline,
                uniforms: vec![
                    UniformDesc::new("u_pixel_world", UniformType::Float1),
                    UniformDesc::new("u_dish_radius", UniformType::Float1),
                    UniformDesc::new("u_surface_y", UniformType::Float1),
                    UniformDesc::new("u_surface_light", UniformType::Float1),
                    UniformDesc::new("u_water_light_falloff", UniformType::Float1),
                    UniformDesc::new("u_surface_wave", UniformType::Float1),
                    UniformDesc::new("u_anim_time", UniformType::Float1),
                    UniformDesc::new("u_top_color", UniformType::Float4),
                    UniformDesc::new("u_bot_color", UniformType::Float4),
                ],
                textures: vec![],
            },
        )
        .expect("dish_half shader failed");

        let food_material = load_material(
            ShaderSource::Glsl { vertex: COMMON_VERT, fragment: FOOD_FRAG },
            MaterialParams {
                pipeline_params: alpha_pipeline,
                uniforms: vec![UniformDesc::new("u_food_aa", UniformType::Float1)],
                textures: vec![],
            },
        )
        .expect("food shader failed");

        let tail_material = load_material(
            ShaderSource::Glsl { vertex: COMMON_VERT, fragment: TAIL_FRAG },
            MaterialParams {
                pipeline_params: alpha_pipeline,
                uniforms: vec![
                    UniformDesc::new("u_tail_aa", UniformType::Float1),
                    UniformDesc::new("u_dim_alpha", UniformType::Float1),
                ],
                textures: vec![],
            },
        )
        .expect("tail shader failed");

        let adhesin_material = load_material(
            ShaderSource::Glsl { vertex: COMMON_VERT, fragment: ADHESIN_FRAG },
            MaterialParams {
                pipeline_params: alpha_pipeline,
                uniforms: vec![UniformDesc::new("u_dim_alpha", UniformType::Float1)],
                textures: vec![],
            },
        )
        .expect("adhesin shader failed");

        let devor_material = load_overlay(DEVOR_FRAG, "devor");
        let glue_material = load_overlay(GLUE_FRAG, "glue");
        let viro_material = load_overlay(VIRO_FRAG, "viro");
        let nitro_material = load_overlay(NITRO_FRAG, "nitro");
        let stereo_material = load_overlay(STEREO_FRAG, "stereo");
        let sense_material = load_overlay(SENSE_FRAG, "sense");

        let cilio_material = load_material(
            ShaderSource::Glsl { vertex: COMMON_VERT, fragment: CILIO_FRAG },
            MaterialParams {
                pipeline_params: alpha_pipeline,
                uniforms: vec![
                    UniformDesc::new("u_pixel_world", UniformType::Float1),
                    UniformDesc::new("u_time", UniformType::Float1),
                    UniformDesc::new("u_dim_alpha", UniformType::Float1),
                    UniformDesc::new("u_cilia_phase", UniformType::Float2),
                ],
                textures: vec![],
            },
        )
        .expect("cilio shader failed");

        let cell_material = load_material(
            ShaderSource::Glsl { vertex: COMMON_VERT, fragment: CELL_FRAG },
            MaterialParams {
                pipeline_params: alpha_pipeline,
                uniforms: vec![
                    UniformDesc::new("u_pixel_world", UniformType::Float1),
                    UniformDesc::new("u_cell_kind", UniformType::Float1),
                    UniformDesc::new("u_time", UniformType::Float1),
                    UniformDesc::new("u_dim_alpha", UniformType::Float1),
                    UniformDesc::new("u_aux", UniformType::Float2),
                ],
                textures: vec![],
            },
        )
        .expect("cell shader failed");

        let simple_cell_material = load_material(
            ShaderSource::Glsl { vertex: COMMON_VERT, fragment: SIMPLE_CELL_FRAG },
            MaterialParams {
                pipeline_params: alpha_pipeline,
                uniforms: vec![UniformDesc::new("u_dim_alpha", UniformType::Float1)],
                textures: vec![],
            },
        )
        .expect("simple cell shader failed");

        Self {
            white_tex,
            small_dots_tex,
            dish_material,
            dish_half_material,
            food_material,
            tail_material,
            adhesin_material,
            devor_material,
            glue_material,
            viro_material,
            nitro_material,
            stereo_material,
            sense_material,
            cilio_material,
            cell_material,
            visible_all: Vec::with_capacity(8192),
            visible_phago_like: Vec::with_capacity(8192),
            visible_flagello: Vec::with_capacity(4096),
            visible_photo: Vec::with_capacity(4096),
            visible_keratino: Vec::with_capacity(2048),
            visible_lipo: Vec::with_capacity(2048),
            visible_buoy: Vec::with_capacity(2048),
            visible_viro: Vec::with_capacity(1024),
            visible_neural: Vec::with_capacity(1024),
            visible_myo: Vec::with_capacity(1024),
            visible_stem: Vec::with_capacity(1024),
            visible_secro: Vec::with_capacity(1024),
            visible_gamete: Vec::with_capacity(1024),
            visible_devor: Vec::with_capacity(1024),
            visible_glue: Vec::with_capacity(1024),
            visible_nitro: Vec::with_capacity(1024),
            visible_stereo: Vec::with_capacity(1024),
            visible_sense: Vec::with_capacity(1024),
            visible_cilio: Vec::with_capacity(1024),
            active_mut_anchors: Vec::with_capacity(128),
            active_mut_lookup: HashMap::with_capacity(128),
            lighting_shadow_mat: None,
            lighting_alpha_mat: None,
            lighting_glow_mat: None,
            lighting_shader_rev: 0,
            lighting_failed_rev: None,
            shadow_rt: None,
            shadow_rt_size: (0, 0),
            simple_cell_material,
            visual_settings: VisualSettings::default(),
            instancer: GpuInstancer::new(unsafe { macroquad::window::get_internal_gl().quad_context }),
        }
    }

    /// Loads or releases the active visual lighting mod shader (0 GPU memory when disabled).
    pub fn sync_lighting_mod(&mut self, shader_and_rev: Option<(&str, u64)>) {
        let Some((frag_src, rev)) = shader_and_rev else {
            if self.lighting_shadow_mat.is_some()
                || self.lighting_alpha_mat.is_some()
                || self.lighting_glow_mat.is_some()
                || self.shadow_rt.is_some()
            {
                self.lighting_shadow_mat = None;
                self.lighting_alpha_mat = None;
                self.lighting_glow_mat = None;
                self.lighting_shader_rev = 0;
                self.lighting_failed_rev = None;
                self.shadow_rt = None;
                self.shadow_rt_size = (0, 0);
            }
            return;
        };

        if (self.lighting_shadow_mat.is_some()
            && self.lighting_alpha_mat.is_some()
            && self.lighting_glow_mat.is_some()
            && self.lighting_shader_rev == rev)
            || self.lighting_failed_rev == Some(rev)
        {
            return;
        }

        let make_uniforms = || {
            vec![
                UniformDesc::new("u_pass", UniformType::Float1),
                UniformDesc::new("u_shadow_darkness", UniformType::Float1),
                UniformDesc::new("u_shadow_shade", UniformType::Float1),
                UniformDesc::new("u_shadow_softness", UniformType::Float1),
                UniformDesc::new("u_light_shafts", UniformType::Float1),
                UniformDesc::new("u_bloom", UniformType::Float1),
                UniformDesc::new("u_bloom_radius", UniformType::Float1),
                UniformDesc::new("u_signal_glow", UniformType::Float1),
                UniformDesc::new("u_quality", UniformType::Float1),
                UniformDesc::new("u_sun_dir", UniformType::Float2),
                UniformDesc::new("u_texel_size", UniformType::Float2),
                UniformDesc::new("u_time", UniformType::Float1),
                UniformDesc::new("u_dish_center_uv", UniformType::Float2),
                UniformDesc::new("u_dish_radius_uv", UniformType::Float2),
                UniformDesc::new("u_ribbon_pad", UniformType::Float1),
                UniformDesc::new("u_cell_weight", UniformType::Float1),
            ]
        };

        let load_variant = |blend: BlendState| {
            load_material(
                ShaderSource::Glsl {
                    vertex: COMMON_VERT,
                    fragment: frag_src,
                },
                MaterialParams {
                    pipeline_params: PipelineParams {
                        color_blend: Some(blend),
                        ..Default::default()
                    },
                    uniforms: make_uniforms(),
                    textures: vec![],
                },
            )
        };

        let shadow_blend = BlendState::new(Equation::Add, BlendFactor::One, BlendFactor::One);
        let alpha_blend = BlendState::new(
            Equation::Add,
            BlendFactor::Value(BlendValue::SourceAlpha),
            BlendFactor::OneMinusValue(BlendValue::SourceAlpha),
        );
        let glow_blend = BlendState::new(
            Equation::Add,
            BlendFactor::Value(BlendValue::SourceAlpha),
            BlendFactor::One,
        );

        match (
            load_variant(shadow_blend),
            load_variant(alpha_blend),
            load_variant(glow_blend),
        ) {
            (Ok(s_mat), Ok(a_mat), Ok(g_mat)) => {
                self.lighting_shadow_mat = Some(s_mat);
                self.lighting_alpha_mat = Some(a_mat);
                self.lighting_glow_mat = Some(g_mat);
                self.lighting_shader_rev = rev;
                self.lighting_failed_rev = None;
            }
            (r1, r2, r3) => {
                eprintln!(
                    "Visual mod shader compile failed (rev {}): shadow={:?} alpha={:?} glow={:?}",
                    rev,
                    r1.err(),
                    r2.err(),
                    r3.err()
                );
                self.lighting_shadow_mat = None;
                self.lighting_alpha_mat = None;
                self.lighting_glow_mat = None;
                self.lighting_failed_rev = Some(rev);
                self.shadow_rt = None;
                self.shadow_rt_size = (0, 0);
            }
        }
    }

    #[inline]
    pub fn set_visual_settings(&mut self, settings: VisualSettings) {
        self.visual_settings = settings;
    }

    #[inline]
    pub fn visual_settings(&self) -> VisualSettings {
        self.visual_settings
    }

    /// Drops resizable offscreen render targets so they rebuild cleanly after fullscreen/resize transitions.
    pub fn invalidate_render_targets(&mut self) {
        self.shadow_rt = None;
        self.shadow_rt_size = (0, 0);
    }

    pub fn draw_world(
        &mut self,
        world: &World,
        view_min: Vec2,
        view_max: Vec2,
        px_per_world: f32,
    ) -> usize {
        self.draw_world_highlighted(world, view_min, view_max, px_per_world, None)
    }

    pub fn draw_world_highlighted(
        &mut self,
        world: &World,
        view_min: Vec2,
        view_max: Vec2,
        px_per_world: f32,
        highlighted_species: Option<&HashSet<usize>>,
    ) -> usize {
        self.draw_world_highlighted_with_lighting(
            world,
            None,
            view_min,
            view_max,
            px_per_world,
            highlighted_species,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_world_highlighted_with_lighting(
        &mut self,
        world: &World,
        active_cam: Option<&Camera2D>,
        view_min: Vec2,
        view_max: Vec2,
        px_per_world: f32,
        highlighted_species: Option<&HashSet<usize>>,
        lighting: Option<&LightingConfig>,
    ) -> usize {
        self.draw_world_highlighted_with_lighting_and_mod_draw(
            world,
            active_cam,
            view_min,
            view_max,
            px_per_world,
            highlighted_species,
            lighting,
            &[],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_world_highlighted_with_lighting_and_mod_draw(
        &mut self,
        world: &World,
        active_cam: Option<&Camera2D>,
        view_min: Vec2,
        view_max: Vec2,
        px_per_world: f32,
        highlighted_species: Option<&HashSet<usize>>,
        lighting: Option<&LightingConfig>,
        mod_draw_cmds: &[LuaDrawCommand],
    ) -> usize {
        self.instancer.reset_cell_vbs();
        let px_world = 1.0 / px_per_world.max(1e-4);
        let dish_r = world.config.dish_radius.max(0.01) as f32;
        let max_cell_px = (MAX_R as f32) * px_per_world;
        let u_time = world.time as f32;
        let (display_light, display_sun) = if let Some(lcfg) = lighting {
            let dl = if lcfg.shadow_darkness > 0.001 || lcfg.light_shafts > 0.001 {
                (world.config.light_amount as f32).max(0.85)
            } else {
                world.config.light_amount as f32
            };
            (dl, lcfg.effective_sun_angle(world.config.sun_angle))
        } else {
            (world.config.light_amount as f32, world.config.sun_angle as f32)
        };

        // 1. Petri dish lit laboratory interior + rim scaled to active radius and sun lighting
        let dish_quad_r = dish_r * 1.03;
        if !world.is_preview {
            gl_use_material(&self.dish_material);
            self.dish_material.set_uniform("u_pixel_world", px_world);
            self.dish_material.set_uniform("u_dish_radius", dish_r);
            self.dish_material.set_uniform("u_light_range", world.config.light_range as f32);
            self.dish_material.set_uniform("u_sun_angle", display_sun);
            self.dish_material.set_uniform("u_light_amount", display_light);
            draw_texture_ex(
                &self.white_tex,
                -dish_quad_r,
                -dish_quad_r,
                WHITE,
                DrawTextureParams {
                    dest_size: Some(vec2(dish_quad_r * 2.0, dish_quad_r * 2.0)),
                    ..Default::default()
                },
            );
            gl_use_default_material();
        }

        // 1a. Sandboxed Lua [CODE] mod world-space draw layer (between dish agar and shadows/cells)
        if !mod_draw_cmds.is_empty() {
            for cmd in mod_draw_cmds {
                match *cmd {
                    LuaDrawCommand::DishHalf {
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
                    } => {
                        gl_use_material(&self.dish_half_material);
                        self.dish_half_material.set_uniform("u_pixel_world", px_world);
                        self.dish_half_material.set_uniform("u_dish_radius", dish_r);
                        self.dish_half_material.set_uniform("u_surface_y", surface_y);
                        self.dish_half_material.set_uniform("u_surface_light", surface_light);
                        self.dish_half_material.set_uniform("u_water_light_falloff", water_light_falloff);
                        self.dish_half_material.set_uniform("u_surface_wave", surface_wave);
                        self.dish_half_material.set_uniform("u_anim_time", get_time() as f32);
                        self.dish_half_material
                            .set_uniform("u_top_color", vec4(top_r, top_g, top_b, top_a));
                        self.dish_half_material
                            .set_uniform("u_bot_color", vec4(bot_r, bot_g, bot_b, bot_a));
                        draw_texture_ex(
                            &self.white_tex,
                            -dish_quad_r,
                            -dish_quad_r,
                            WHITE,
                            DrawTextureParams {
                                dest_size: Some(vec2(dish_quad_r * 2.0, dish_quad_r * 2.0)),
                                ..Default::default()
                            },
                        );
                        gl_use_default_material();
                    }
                    LuaDrawCommand::Rect { x, y, w, h, r, g, b, a } => {
                        draw_rectangle(x, y, w, h, Color::new(r, g, b, a));
                    }
                    LuaDrawCommand::Line { x1, y1, x2, y2, thickness, r, g, b, a } => {
                        draw_line(x1, y1, x2, y2, thickness, Color::new(r, g, b, a));
                    }
                }
            }
        }

        // 1b. Optional Mod Lighting: Pass 0 (shadow ribbons -> shadow_rt) + Pass 1 (shadows + shafts over agar)
        let use_shadow_pass = lighting
            .map_or(false, |l| l.shadow_darkness > 0.001 || l.light_shafts > 0.001)
            && active_cam.is_some()
            && self.lighting_shadow_mat.is_some()
            && self.lighting_alpha_mat.is_some();

        if use_shadow_pass {
            let lcfg = lighting.unwrap();
            let cam = active_cam.unwrap();
            let sw = screen_width().max(1.0);
            let sh = screen_height().max(1.0);
            let scale = lcfg.quality.rt_scale();
            let rt_w = ((sw * scale).round() as u32).clamp(64, 4096);
            let rt_h = ((sh * scale).round() as u32).clamp(64, 4096);
            if self.shadow_rt.is_none() || self.shadow_rt_size != (rt_w, rt_h) {
                let rt = render_target(rt_w, rt_h);
                rt.texture.set_filter(FilterMode::Linear);
                self.shadow_rt = Some(rt);
                self.shadow_rt_size = (rt_w, rt_h);
            }
            let rt = self.shadow_rt.as_ref().unwrap().clone();
            let (sun_sin, sun_cos) = display_sun.sin_cos();
            let sun_dir = vec2(sun_cos, sun_sin);
            let ray_dir = -sun_dir;
            let ray_angle = ray_dir.y.atan2(ray_dir.x);
            let ribbon_pad = if lcfg.shadow_softness <= 0.0001 {
                1.0
            } else {
                1.0 + lcfg.shadow_softness * 2.6
            };
            let ray_len = dish_r * 2.05;
            let quality_lvl = lcfg.quality.shader_level();
            const MAX_SHADOW_RIBBONS: usize = 1_200;
            let shadow_stride = ((world.cells.len() + MAX_SHADOW_RIBBONS - 1) / MAX_SHADOW_RIBBONS).max(1);
            let cell_weight = (0.065_f32 * (shadow_stride as f32)).min(0.45);

            let shadow_cam = Camera2D {
                target: cam.target,
                zoom: cam.zoom,
                offset: cam.offset,
                render_target: Some(rt.clone()),
                ..Default::default()
            };
            set_camera(&shadow_cam);
            clear_background(Color::new(0.0, 0.0, 0.0, 0.0));
            if let Some(ref shadow_mat) = self.lighting_shadow_mat {
                gl_use_material(shadow_mat);
                shadow_mat.set_uniform("u_pass", 0.0_f32);
                shadow_mat.set_uniform("u_shadow_darkness", lcfg.shadow_darkness);
                shadow_mat.set_uniform("u_shadow_shade", lcfg.shadow_shade.clamp(0.0, 1.0));
                shadow_mat.set_uniform("u_shadow_softness", lcfg.shadow_softness);
                shadow_mat.set_uniform("u_light_shafts", lcfg.light_shafts);
                shadow_mat.set_uniform("u_bloom", lcfg.bloom);
                shadow_mat.set_uniform("u_bloom_radius", lcfg.bloom_radius.clamp(1.0, 3.5));
                shadow_mat.set_uniform("u_signal_glow", 0.0_f32);
                shadow_mat.set_uniform("u_quality", quality_lvl);
                shadow_mat.set_uniform("u_sun_dir", sun_dir);
                shadow_mat.set_uniform("u_texel_size", vec2(1.0 / rt_w as f32, 1.0 / rt_h as f32));
                shadow_mat.set_uniform("u_time", u_time);
                shadow_mat.set_uniform("u_dish_center_uv", Vec2::splat(0.5));
                shadow_mat.set_uniform("u_dish_radius_uv", Vec2::splat(0.5));
                shadow_mat.set_uniform("u_ribbon_pad", ribbon_pad);
                shadow_mat.set_uniform("u_cell_weight", cell_weight);

                let rt_px_per_world = px_per_world * (rt_w as f32 / sw);
                for cell in world.cells.iter().step_by(shadow_stride) {
                    if cell.dead {
                        continue;
                    }
                    let cx = cell.x as f32;
                    let cy = cell.y as f32;
                    let raw_r = cell.radius as f32;
                    if !cx.is_finite() || !cy.is_finite() || !raw_r.is_finite() {
                        continue;
                    }
                    let r = raw_r.max(px_world * 0.5);
                    let half_w = r * ribbon_pad;
                    let total_len = ray_len + r;
                    let sx = cx - ray_dir.x * r;
                    let sy = cy - ray_dir.y * r;
                    let ex = cx + ray_dir.x * ray_len;
                    let ey = cy + ray_dir.y * ray_len;
                    if sx.max(ex) + half_w < view_min.x
                        || sx.min(ex) - half_w > view_max.x
                        || sy.max(ey) + half_w < view_min.y
                        || sy.min(ey) - half_w > view_max.y
                    {
                        continue;
                    }
                    let dim_mul = match highlighted_species {
                        Some(targets) if !targets.contains(&(Arc::as_ptr(&cell.genome) as usize)) => 0.20,
                        _ => 1.0,
                    };
                    let aa_norm = (1.0 / (r * rt_px_per_world).max(0.5)).clamp(0.004, 0.35);
                    let cap_uv_enc = (r / total_len * 8.0).clamp(0.004, 1.0);
                    let mid_x = cx + ray_dir.x * (0.5 * (ray_len - r));
                    let mid_y = cy + ray_dir.y * (0.5 * (ray_len - r));
                    draw_texture_ex(
                        &self.white_tex,
                        mid_x - total_len * 0.5,
                        mid_y - half_w,
                        Color::new(dim_mul, cap_uv_enc, 1.0, aa_norm),
                        DrawTextureParams {
                            dest_size: Some(vec2(total_len, half_w * 2.0)),
                            rotation: ray_angle,
                            ..Default::default()
                        },
                    );
                }
                gl_use_default_material();
            }

            let dish_center_uv = vec2(
                (-cam.target.x * cam.zoom.x + cam.offset.x) * 0.5 + 0.5,
                (-cam.target.y * cam.zoom.y + cam.offset.y) * 0.5 + 0.5,
            );
            let dish_radius_uv = vec2(
                dish_r * cam.zoom.x.abs() * 0.5,
                dish_r * cam.zoom.y.abs() * 0.5,
            );
            set_default_camera();
            if let Some(ref comp_mat) = self.lighting_alpha_mat {
                gl_use_material(comp_mat);
                comp_mat.set_uniform("u_pass", 1.0_f32);
                comp_mat.set_uniform("u_shadow_darkness", lcfg.shadow_darkness);
                comp_mat.set_uniform("u_shadow_shade", lcfg.shadow_shade.clamp(0.0, 1.0));
                comp_mat.set_uniform("u_shadow_softness", lcfg.shadow_softness);
                comp_mat.set_uniform("u_light_shafts", lcfg.light_shafts);
                comp_mat.set_uniform("u_bloom", lcfg.bloom);
                comp_mat.set_uniform("u_bloom_radius", lcfg.bloom_radius.clamp(1.0, 3.5));
                comp_mat.set_uniform("u_signal_glow", 0.0_f32);
                comp_mat.set_uniform("u_quality", quality_lvl);
                comp_mat.set_uniform("u_sun_dir", sun_dir);
                comp_mat.set_uniform("u_texel_size", vec2(1.0 / rt_w as f32, 1.0 / rt_h as f32));
                comp_mat.set_uniform("u_time", u_time);
                comp_mat.set_uniform("u_dish_center_uv", dish_center_uv);
                comp_mat.set_uniform("u_dish_radius_uv", dish_radius_uv);
                comp_mat.set_uniform("u_ribbon_pad", ribbon_pad);
                comp_mat.set_uniform("u_cell_weight", cell_weight);
                draw_texture_ex(
                    &rt.texture,
                    0.0,
                    0.0,
                    WHITE,
                    DrawTextureParams {
                        dest_size: Some(vec2(sw, sh)),
                        flip_y: false,
                        ..Default::default()
                    },
                );
                gl_use_default_material();
            }
            set_camera(cam);
        }


        // 2. Nutrient food particles (frustum culled + food_detail + max_rendered_food cap + zoom LOD)
        let vs = self.visual_settings;
        let food_cap = vs.max_rendered_food;
        if food_cap > 0 && !world.foods.is_empty() {
            let food_pad = (FOOD_RADIUS as f32) * 3.0;
            let food_base_r = FOOD_RADIUS as f32;
            let min_draw_r = px_world * 0.75;
            let food_px = food_base_r * px_per_world;
            let food_lod_stride = if food_px < 0.6 && world.foods.len() > 20_000 { 8 }
                else if food_px < 1.0 && world.foods.len() > 20_000 { 4 }
                else if food_px < 1.6 && world.foods.len() > 15_000 { 2 }
                else { 1 };
            let cap_stride = if world.foods.len() > food_cap { (world.foods.len() + food_cap - 1) / food_cap } else { 1 };
            let food_stride = food_lod_stride.max(cap_stride);
            let mut drawn_food = 0usize;

            if let Some(cam) = active_cam {
                let mvp = cam.matrix();
                self.instancer.cpu_foods.clear();
                let is_min = vs.food_detail == FoodDetail::Minimal || (food_px <= 1.8 && world.foods.len() >= 10_000);
                let (k_r, m_lo, m_hi, r_mul, base_a) = if is_min { (0.0055_f32, 0.35_f32, 1.8_f32, 0.9_f32, 0.55_f32) } else { (0.007_f32, 0.25_f32, 2.2_f32, 1.0_f32, 0.40_f32) };
                let inv_drop = 1.0 / (FOOD_DROP_MASS as f32);
                let min_r_eff = min_draw_r * r_mul;
                let n_foods = world.foods.len();
                if n_foods >= 8_192 {
                    let foods_slice = &world.foods;
                    const FCHUNK: usize = 4096;
                    let num_fc = (n_foods + FCHUNK - 1) / FCHUNK;
                    if self.instancer.food_chunks.len() < num_fc { self.instancer.food_chunks.resize_with(num_fc, Vec::new); }
                    self.instancer.food_chunks[..num_fc].par_iter_mut().enumerate().for_each(|(ci, out)| {
                        out.clear();
                        let base = ci * FCHUNK;
                        let end = (base + FCHUNK).min(n_foods);
                        let rem = base % food_stride;
                        let mut i = if rem == 0 { base } else { base + (food_stride - rem) };
                        let (mut prev_m, mut prev_r) = (-1.0_f32, min_r_eff);
                        while i < end {
                            let food = &foods_slice[i];
                            let (fx, fy) = (food.x, food.y);
                            if food.mass > 0.0 && fx + food_pad >= view_min.x && fx - food_pad <= view_max.x && fy + food_pad >= view_min.y && fy - food_pad <= view_max.y {
                                let r = if food.mass == prev_m { prev_r } else { let nr = (k_r * (food.mass * inv_drop).max(0.02).sqrt().clamp(m_lo, m_hi)).max(min_r_eff); prev_m = food.mass; prev_r = nr; nr };
                                let coat = (food.coating + food.toxicity).clamp(0.0, 1.0);
                                let col = if coat > 0.01 { [0.80 + 0.20 * coat, 0.40 * (1.0 - coat), 0.20 * (1.0 - coat), base_a] } else { [0.60, 0.40, 0.20, base_a] };
                                out.push(FoodInst { xf: [fx, fy, r * 2.0, 0.0], col });
                            }
                            i += food_stride;
                        }
                    });
                    for ch in &self.instancer.food_chunks[..num_fc] {
                        if ch.is_empty() { continue; }
                        let rem = food_cap.saturating_sub(self.instancer.cpu_foods.len());
                        if rem == 0 { break; }
                        let take = ch.len().min(rem);
                        self.instancer.cpu_foods.extend_from_slice(&ch[..take]);
                    }
                    let _ = drawn_food;
                } else {
                    let (mut prev_m, mut prev_r) = (-1.0_f32, min_r_eff);
                    for food in world.foods.iter().step_by(food_stride) {
                        let (fx, fy) = (food.x, food.y);
                        if food.mass <= 0.0 || fx + food_pad < view_min.x || fx - food_pad > view_max.x || fy + food_pad < view_min.y || fy - food_pad > view_max.y { continue; }
                        let r = if food.mass == prev_m { prev_r } else { let nr = (k_r * (food.mass * inv_drop).max(0.02).sqrt().clamp(m_lo, m_hi)).max(min_r_eff); prev_m = food.mass; prev_r = nr; nr };
                        let coat = (food.coating + food.toxicity).clamp(0.0, 1.0);
                        let col = if coat > 0.01 { [0.80 + 0.20 * coat, 0.40 * (1.0 - coat), 0.20 * (1.0 - coat), base_a] } else { [0.60, 0.40, 0.20, base_a] };
                        self.instancer.cpu_foods.push(FoodInst { xf: [fx, fy, r * 2.0, 0.0], col });
                        drawn_food += 1; if drawn_food >= food_cap { break; }
                    }
                }
                if !self.instancer.cpu_foods.is_empty() {
                    let mut gl = unsafe { macroquad::window::get_internal_gl() }; gl.flush();
                    if is_min { let u = UMvp { mvp }; self.instancer.draw_foods(gl.quad_context, self.instancer.food_min, UniformsSource::table(&u)); }
                    else { let u = UF1 { mvp, a: (px_world / food_base_r).clamp(0.04, 0.38) }; self.instancer.draw_foods(gl.quad_context, self.instancer.food_smooth, UniformsSource::table(&u)); }
                }
            } else {
                let food_aa = (px_world / food_base_r).clamp(0.04, 0.38);
                gl_use_material(&self.food_material); self.food_material.set_uniform("u_food_aa", food_aa);
                for food in world.foods.iter().step_by(food_stride) {
                    if food.x + food_pad < view_min.x || food.x - food_pad > view_max.x || food.y + food_pad < view_min.y || food.y - food_pad > view_max.y { continue; }
                    let r = (0.007_f32 * (food.mass / FOOD_DROP_MASS as f32).max(0.02).sqrt().clamp(0.25, 2.2)).max(min_draw_r);
                    draw_texture_ex(&self.white_tex, food.x - r, food.y - r, Color::new(0.60, 0.40, 0.20, 0.40), DrawTextureParams { dest_size: Some(vec2(r * 2.0, r * 2.0)), ..Default::default() });
                    drawn_food += 1; if drawn_food >= food_cap { break; }
                }
                gl_use_default_material();
            }
        }

        // 3. Frustum-cull and bucket visible cells across all 18 types with ultra-zoom-out striding
        self.visible_all.clear();
        self.visible_phago_like.clear();
        self.visible_flagello.clear();
        self.visible_photo.clear();
        self.visible_keratino.clear();
        self.visible_lipo.clear();
        self.visible_buoy.clear();
        self.visible_viro.clear();
        self.visible_neural.clear();
        self.visible_myo.clear();
        self.visible_stem.clear();
        self.visible_secro.clear();
        self.visible_gamete.clear();
        self.visible_devor.clear();
        self.visible_glue.clear();
        self.visible_nitro.clear();
        self.visible_stereo.clear();
        self.visible_sense.clear();
        self.visible_cilio.clear();

        let cell_stride = if max_cell_px < 1.5 && world.cells.len() > 20_000 { 8 }
            else if max_cell_px < 2.2 && world.cells.len() > 25_000 { 4 }
            else if max_cell_px < 4.5 && world.cells.len() > 60_000 { 2 }
            else if max_cell_px < 3.5 && world.cells.len() > 12_000 { 2 }
            else if max_cell_px < 5.0 && world.cells.len() > 35_000 { 2 }
            else { 1 };

        let is_simple = vs.cell_detail == CellDetail::Simple;
        let lod_px = (vs.simple_lod_max_px_x10 as f32) * 0.1;
        let lod_fast_simple = vs.simple_lod_enabled
            && max_cell_px < lod_px
            && world.cells.len() >= vs.simple_lod_min_cells;
        let fast_simple_path = lighting.is_none()
            && highlighted_species.is_none()
            && active_cam.is_some()
            && (is_simple || lod_fast_simple)
            && (!vs.show_tails_and_bridges || max_cell_px < 5.5 || lod_fast_simple);
        if fast_simple_path {
            let mvp = active_cam.unwrap().matrix();
            let cells_slice = &world.cells;
            let n_c = cells_slice.len();
            let min_sz = px_world * 0.65;
            const CCHUNK: usize = 2048;
            let num_cc = (n_c + CCHUNK - 1) / CCHUNK;
            if self.instancer.cell_chunks.len() < num_cc { self.instancer.cell_chunks.resize_with(num_cc, Vec::new); }
            let pad = MAX_R as f32;
            self.instancer.cell_chunks[..num_cc].par_iter_mut().enumerate().for_each(|(ci, out)| {
                out.clear();
                let base = ci * CCHUNK;
                let end = (base + CCHUNK).min(n_c);
                let rem = base % cell_stride;
                let mut i = if rem == 0 { base } else { base + (cell_stride - rem) };
                while i < end {
                    let c = &cells_slice[i];
                    let (cx, cy) = (c.x as f32, c.y as f32);
                    if cx + pad >= view_min.x && cx - pad <= view_max.x && cy + pad >= view_min.y && cy - pad <= view_max.y {
                        let sz = (c.radius as f32).max(min_sz) * 2.0;
                        out.push(CellInst { xf: [cx, cy, sz, sz], col: [(c.color[0] + c.d_dna_damage * 0.1).clamp(0.0, 1.0), (c.color[1] + c.injury).clamp(0.0, 1.0), c.color[2].clamp(0.0, 1.0), 1.0], aux: [0.0; 4] });
                    }
                    i += cell_stride;
                }
            });
            self.instancer.cpu_cells.clear();
            let total_vis: usize = self.instancer.cell_chunks[..num_cc].iter().map(Vec::len).sum();
            self.instancer.cpu_cells.reserve(total_vis);
            for ch in &self.instancer.cell_chunks[..num_cc] { if !ch.is_empty() { self.instancer.cpu_cells.extend_from_slice(ch); } }
            if !self.instancer.cpu_cells.is_empty() {
                let mut gl = unsafe { macroquad::window::get_internal_gl() }; gl.flush();
                let u = UF1 { mvp, a: 1.0 };
                self.instancer.draw_cells(gl.quad_context, self.instancer.simple_cell, UniformsSource::table(&u));
            }
            return total_vis;
        }
        let base_pad = MAX_R as f32;
        let tail_pad = if vs.show_tails_and_bridges { FLAGELLUM_LENGTH as f32 + MAX_R as f32 } else { base_pad };
        for (i, cell) in world.cells.iter().enumerate().step_by(cell_stride) {
            let cx = cell.x as f32;
            let cy = cell.y as f32;
            let cell_pad = if cell.cell_type == CellType::Flagellocyte { tail_pad } else { base_pad };
            if cx + cell_pad < view_min.x
                || cx - cell_pad > view_max.x
                || cy + cell_pad < view_min.y
                || cy - cell_pad > view_max.y
            {
                continue;
            }
            self.visible_all.push(i);
            if is_simple {
                if vs.show_tails_and_bridges && cell.cell_type == CellType::Flagellocyte {
                    self.visible_flagello.push(i);
                }
                continue;
            }
            match cell.cell_type {
                CellType::Phagocyte => self.visible_phago_like.push(i),
                CellType::Flagellocyte => self.visible_flagello.push(i),
                CellType::Photocyte => self.visible_photo.push(i),
                CellType::Keratinocyte => self.visible_keratino.push(i),
                CellType::Lipocyte => self.visible_lipo.push(i),
                CellType::Buoyocyte => self.visible_buoy.push(i),
                CellType::Devorocyte => {
                    self.visible_phago_like.push(i);
                    self.visible_devor.push(i);
                }
                CellType::Glueocyte => {
                    self.visible_phago_like.push(i);
                    self.visible_glue.push(i);
                }
                CellType::Virocyte => self.visible_viro.push(i),
                CellType::Nitrocyte => {
                    self.visible_phago_like.push(i);
                    self.visible_nitro.push(i);
                }
                CellType::Stereocyte => {
                    self.visible_neural.push(i);
                    self.visible_stereo.push(i);
                }
                CellType::Senseocyte => {
                    self.visible_neural.push(i);
                    self.visible_sense.push(i);
                }
                CellType::Myocyte => self.visible_myo.push(i),
                CellType::Neurocyte => self.visible_neural.push(i),
                CellType::Secrocyte => self.visible_secro.push(i),
                CellType::Stemocyte => self.visible_stem.push(i),
                CellType::Gamete => self.visible_gamete.push(i),
                CellType::Ciliocyte => {
                    self.visible_phago_like.push(i);
                    self.visible_cilio.push(i);
                }
            }
        }

        let visible_count = self.visible_all.len();
        let is_ultra = vs.detect_preset() == GraphicsPreset::Ultra;
        let (tails_px_min, tails_vis_cap) = if vs.show_tails_and_bridges {
            match vs.cell_detail {
                CellDetail::Simple => (10.0, 1_000usize),
                CellDetail::Standard => (10.0, 1_500usize),
                CellDetail::High if is_ultra => (5.5, 6_000usize),
                CellDetail::High => (8.0, 3_000usize),
            }
        } else {
            (f32::INFINITY, 0usize)
        };
        let (ov_px_min, ov_vis_cap, live_cap) = match vs.cell_detail {
            CellDetail::Simple => (f32::INFINITY, 0usize, 0usize),
            CellDetail::Standard => (9.0, 1_500usize, 0usize),
            CellDetail::High if is_ultra => (3.5, 8_000usize, 600usize),
            CellDetail::High => (5.5, 4_000usize, 300usize),
        };
        let lod_dense_zoom_out = vs.simple_lod_enabled
            && max_cell_px < lod_px
            && visible_count >= vs.simple_lod_min_cells;
        let show_tails_and_bridges =
            vs.show_tails_and_bridges && !lod_dense_zoom_out && max_cell_px >= tails_px_min && visible_count <= tails_vis_cap && cell_stride == 1;
        let show_overlays =
            !is_simple && !lod_dense_zoom_out && max_cell_px >= ov_px_min && visible_count <= ov_vis_cap && cell_stride == 1;
        let inst_simple = is_simple || lod_dense_zoom_out;

        let mvp_opt = active_cam.map(|c| c.matrix());
        match highlighted_species {
            None => {
                if let Some(mvp) = mvp_opt { self.render_cell_layers_instanced(world, mvp, show_tails_and_bridges, show_overlays, max_cell_px, px_world, u_time, inst_simple, HighlightPass::All, 1.0); }
                else { self.render_cell_layers(world, show_tails_and_bridges, show_overlays, max_cell_px, px_world, u_time, inst_simple, live_cap, HighlightPass::All, 1.0); }
            }
            Some(targets) => {
                if let Some(mvp) = mvp_opt {
                    self.render_cell_layers_instanced(world, mvp, show_tails_and_bridges, show_overlays, max_cell_px, px_world, u_time, inst_simple, HighlightPass::DimmedExcept(targets), 0.20);
                    self.render_cell_layers_instanced(world, mvp, show_tails_and_bridges, show_overlays, max_cell_px, px_world, u_time, inst_simple, HighlightPass::OnlyMatching(targets), 1.0);
                } else {
                    self.render_cell_layers(world, show_tails_and_bridges, show_overlays, max_cell_px, px_world, u_time, inst_simple, live_cap, HighlightPass::DimmedExcept(targets), 0.20);
                    self.render_cell_layers(world, show_tails_and_bridges, show_overlays, max_cell_px, px_world, u_time, inst_simple, live_cap, HighlightPass::OnlyMatching(targets), 1.0);
                }
            }
        }

        // 8. Optional Mod Lighting: Pass 2 (base bloom) & Pass 3 (S1-S4 signal bioluminescence)
        if let (Some(lcfg), Some(ref glow_mat)) = (lighting, &self.lighting_glow_mat) {
            let do_base_bloom = lcfg.bloom > 0.001;
            let do_signal_glow = lcfg.signal_glow_enabled && lcfg.signal_glow_intensity > 0.001;
            if (do_base_bloom || do_signal_glow) && max_cell_px >= 2.5 && visible_count <= 12_000 {
                let (sun_sin, sun_cos) = display_sun.sin_cos();
                let bloom_rad = lcfg.bloom_radius.clamp(1.0, 3.5);
                let sig_gain = lcfg.signal_glow_intensity.clamp(0.0, 2.0) * 0.62;
                gl_use_material(glow_mat);
                glow_mat.set_uniform("u_shadow_darkness", lcfg.shadow_darkness);
                glow_mat.set_uniform("u_shadow_shade", lcfg.shadow_shade.clamp(0.0, 1.0));
                glow_mat.set_uniform("u_shadow_softness", lcfg.shadow_softness);
                glow_mat.set_uniform("u_light_shafts", lcfg.light_shafts);
                glow_mat.set_uniform("u_bloom", lcfg.bloom);
                glow_mat.set_uniform("u_bloom_radius", bloom_rad);
                glow_mat.set_uniform("u_signal_glow", sig_gain);
                glow_mat.set_uniform("u_quality", lcfg.quality.shader_level());
                glow_mat.set_uniform("u_sun_dir", vec2(sun_cos, sun_sin));
                glow_mat.set_uniform("u_texel_size", Vec2::splat(1.0 / 512.0));
                glow_mat.set_uniform("u_time", u_time);
                glow_mat.set_uniform("u_dish_center_uv", Vec2::splat(0.5));
                glow_mat.set_uniform("u_dish_radius_uv", Vec2::splat(0.5));
                glow_mat.set_uniform("u_ribbon_pad", 1.0_f32);
                glow_mat.set_uniform("u_cell_weight", 0.065_f32);

                if do_base_bloom {
                    glow_mat.set_uniform("u_pass", 2.0_f32);
                    const MAX_BLOOM_QUADS: usize = 1_200;
                    let bloom_stride = ((self.visible_all.len() + MAX_BLOOM_QUADS - 1) / MAX_BLOOM_QUADS).max(1);
                    for &idx in self.visible_all.iter().step_by(bloom_stride) {
                        let cell = &world.cells[idx];
                        if cell.dead || !cell.x.is_finite() || !cell.y.is_finite() || !cell.radius.is_finite() {
                            continue;
                        }
                        let dim_mul = match highlighted_species {
                            Some(targets) if !targets.contains(&(Arc::as_ptr(&cell.genome) as usize)) => 0.18,
                            _ => 1.0,
                        };
                        let (gr, gg, gb, strength, rad_mul) = match cell.cell_type {
                            CellType::Photocyte => (
                                (cell.color[0] * 0.35 + 0.15).clamp(0.0, 1.0),
                                (cell.color[1] * 0.65 + 0.35).clamp(0.0, 1.0),
                                (cell.color[2] * 0.25 + 0.10).clamp(0.0, 1.0),
                                0.42_f32,
                                3.1_f32,
                            ),
                            CellType::Nitrocyte => (
                                (cell.color[0] * 0.20 + 0.12).clamp(0.0, 1.0),
                                (cell.color[1] * 0.55 + 0.35).clamp(0.0, 1.0),
                                (cell.color[2] * 0.70 + 0.30).clamp(0.0, 1.0),
                                0.46_f32,
                                3.2_f32,
                            ),
                            CellType::Neurocyte | CellType::Senseocyte | CellType::Stereocyte => {
                                let sig_e = ((cell.signals[0].abs()
                                    + cell.signals[1].abs()
                                    + cell.signals[2].abs()
                                    + cell.signals[3].abs()) as f32)
                                    .clamp(0.0, 2.0)
                                    * 0.5;
                                (
                                    (cell.color[0] * 0.6 + 0.35).clamp(0.0, 1.0),
                                    (cell.color[1] * 0.6 + 0.28).clamp(0.0, 1.0),
                                    (cell.color[2] * 0.6 + 0.22).clamp(0.0, 1.0),
                                    0.14 + 0.44 * sig_e,
                                    2.8_f32,
                                )
                            }
                            _ => {
                                let lum = 0.299 * cell.color[0]
                                    + 0.587 * cell.color[1]
                                    + 0.114 * cell.color[2];
                                if lum < 0.52 {
                                    continue;
                                }
                                (
                                    cell.color[0],
                                    cell.color[1],
                                    cell.color[2],
                                    ((lum - 0.52) / 0.48) * 0.18,
                                    2.4_f32,
                                )
                            }
                        };
                        let ga = (strength * dim_mul).clamp(0.0, 1.0);
                        if ga <= 0.005 {
                            continue;
                        }
                        let r_glow = (cell.radius as f32) * rad_mul * (bloom_rad / 1.8);
                        draw_texture_ex(
                            &self.white_tex,
                            cell.x as f32 - r_glow,
                            cell.y as f32 - r_glow,
                            Color::new(gr, gg, gb, ga),
                            DrawTextureParams {
                                dest_size: Some(vec2(r_glow * 2.0, r_glow * 2.0)),
                                ..Default::default()
                            },
                        );
                    }
                }

                if do_signal_glow {
                    glow_mat.set_uniform("u_pass", 3.0_f32);
                    let ext_on = crate::constants::extended_limits_enabled();
                    const MAX_GLOW_QUADS: usize = 8_000;
                    let glow_stride = ((self.visible_all.len() + MAX_GLOW_QUADS - 1) / MAX_GLOW_QUADS).max(1);
                    for &idx in self.visible_all.iter().step_by(glow_stride) {
                        let cell = &world.cells[idx];
                        if cell.dead || !cell.x.is_finite() || !cell.y.is_finite() || !cell.radius.is_finite() {
                            continue;
                        }
                        let mode = &cell.genome.modes[cell.mode_idx.min(MAX_MODES - 1)];
                        let used = active_signal_channels(mode);
                        let has_extra = ext_on && cell.extra_signals.is_some();
                        if !has_extra && !used[0] && !used[1] && !used[2] && !used[3] {
                            continue;
                        }
                        let mut sum_r = 0.0_f32;
                        let mut sum_g = 0.0_f32;
                        let mut sum_b = 0.0_f32;
                        let mut sum_w = 0.0_f32;
                        let mut max_w = 0.0_f32;
                        for ch in 0..4 {
                            if !used[ch] {
                                continue;
                            }
                            let w = cell.signals[ch].abs().clamp(0.0, 1.0) as f32;
                            if w <= 0.001 {
                                continue;
                            }
                            let sc = lcfg.signal_colors[ch];
                            sum_r += sc[0] * w;
                            sum_g += sc[1] * w;
                            sum_b += sc[2] * w;
                            sum_w += w;
                            if w > max_w {
                                max_w = w;
                            }
                        }
                        if has_extra {
                            if let Some(ref extra) = cell.extra_signals {
                                for ec in 0..96 {
                                    let w = extra[ec].abs().clamp(0.0, 1.0) as f32;
                                    if w <= 0.001 {
                                        continue;
                                    }
                                    let sc = lcfg.signal_colors[4 + ec];
                                    sum_r += sc[0] * w;
                                    sum_g += sc[1] * w;
                                    sum_b += sc[2] * w;
                                    sum_w += w;
                                    if w > max_w {
                                        max_w = w;
                                    }
                                }
                            }
                        }
                        if sum_w <= 0.001 {
                            continue;
                        }
                        let inv_w = 1.0 / sum_w;
                        let gr = (sum_r * inv_w).clamp(0.0, 1.0);
                        let gg = (sum_g * inv_w).clamp(0.0, 1.0);
                        let gb = (sum_b * inv_w).clamp(0.0, 1.0);
                        let amp = (max_w + 0.30 * (sum_w - max_w)).clamp(0.0, 1.0);
                        let dim_mul = match highlighted_species {
                            Some(targets) if !targets.contains(&(Arc::as_ptr(&cell.genome) as usize)) => 0.18,
                            _ => 1.0,
                        };
                        let ga = (amp * dim_mul).clamp(0.0, 1.0);
                        if ga <= 0.004 {
                            continue;
                        }
                        let r_glow = (cell.radius as f32) * 2.2 * bloom_rad;
                        draw_texture_ex(
                            &self.white_tex,
                            cell.x as f32 - r_glow,
                            cell.y as f32 - r_glow,
                            Color::new(gr, gg, gb, ga),
                            DrawTextureParams {
                                dest_size: Some(vec2(r_glow * 2.0, r_glow * 2.0)),
                                ..Default::default()
                            },
                        );
                    }
                }
                gl_use_default_material();
            }
        }

        visible_count
    }

    #[allow(clippy::too_many_arguments)]
    fn render_cell_layers_instanced(&mut self, world: &World, mvp: Mat4, show_tails: bool, show_ov: bool, max_cell_px: f32, px_world: f32, u_time: f32, simple: bool, pass: HighlightPass, dim: f32) {
        let mut gl = unsafe { macroquad::window::get_internal_gl() }; gl.flush();
        let ctx = &mut *gl.quad_context;
        let lod_zoom_out = false;
        let px_per_world = 1.0 / px_world.max(1e-5);
        let tail_ok = show_tails && !lod_zoom_out && (FLAGELLUM_LENGTH as f32) * px_per_world >= 1.5;
        let ov_ok = show_ov && !lod_zoom_out;
        let use_simple = simple || lod_zoom_out;
        let inst = &mut self.instancer;
        if tail_ok && !self.visible_flagello.is_empty() {
            const PHASE_TO_TURN: f32 = (TAIL_PHASE_TO_RAD / std::f64::consts::TAU) as f32;
            let cells_ref: &[Cell] = &world.cells;
            let mk_tail = |c: &Cell| -> CellInst {
                let (r, a) = (c.radius as f32, c.angle as f32); let (qw, qh) = (4.0 * r, 2.4 * r);
                let (sa, ca) = a.sin_cos();
                let mut pn = (c.tail_phase * PHASE_TO_TURN).fract();
                if pn < 0.0 { pn += 1.0; }
                let half_w = 0.5 * qw;
                CellInst { xf: [c.x as f32 - ca * half_w, c.y as f32 - sa * half_w, qw, qh], col: [c.color[0], c.color[1], c.color[2], pn], aux: [0.0, 0.0, a + PI, 0.0] }
            };
            if matches!(pass, HighlightPass::All) && self.visible_flagello.len() >= 2_048 {
                inst.cpu_cells.resize(self.visible_flagello.len(), CellInst::default());
                inst.cpu_cells.par_chunks_mut(1024).zip(self.visible_flagello.par_chunks(1024)).for_each(|(dst, src)| {
                    for (out_i, &idx) in dst.iter_mut().zip(src.iter()) { *out_i = mk_tail(&cells_ref[idx]); }
                });
            } else {
                inst.cpu_cells.clear();
                inst.cpu_cells.reserve(self.visible_flagello.len());
                for &idx in &self.visible_flagello {
                    let c = &cells_ref[idx]; if !pass.matches_cell(c) { continue; }
                    inst.cpu_cells.push(mk_tail(c));
                }
            }
            let u = UF2 { mvp, a: (1.25 / max_cell_px).clamp(0.03, 0.25), b: dim };
            inst.draw_cells(ctx, inst.tail, UniformsSource::table(&u));
        }
        if ov_ok {
            let ov_u = UF2 { mvp, a: px_world, b: dim };
            for (list, pipe, extra, mode) in [
                (&self.visible_devor, inst.ov_devor, DEVOR_EXTRA, 0u8), (&self.visible_glue, inst.ov_glue, GLUE_EXTRA, 2u8),
                (&self.visible_viro, inst.ov_viro, VIRO_EXTRA, 0u8), (&self.visible_nitro, inst.ov_nitro, NITRO_EXTRA, 0u8),
                (&self.visible_stereo, inst.ov_stereo, STEREO_EXTRA, 0u8), (&self.visible_sense, inst.ov_sense, SENSE_EXTRA, 0u8),
                (&self.visible_cilio, inst.ov_cilio, CILIO_EXTRA, 1u8),
            ] {
                if list.is_empty() || extra * px_per_world < 1.5 { continue; }
                inst.cpu_cells.clear();
                for &idx in list {
                    let c = &world.cells[idx]; if !pass.matches_cell(c) { continue; }
                    let sz = (c.radius as f32 + extra) * 2.0;
                    let rn = ((c.radius - MIN_R) / (MAX_R - MIN_R)).clamp(0.0, 1.0) as f32;
                    let (ax, ay, aw) = match mode {
                        1 => {
                            let pl = (c.tail_phase as f64 * TAIL_PHASE_TO_RAD).rem_euclid(std::f64::consts::TAU) as f32;
                            let pr = (c.cilia_phase_r as f64 * TAIL_PHASE_TO_RAD).rem_euclid(std::f64::consts::TAU) as f32;
                            if c.mirror { (pr, pl, 0.0) } else { (pl, pr, 0.0) }
                        }
                        2 => {
                            let ld = c.ang_vel * c.radius;
                            let rot = (-(ld.signum()) * (ld.abs() / 100.0).sqrt()) as f32;
                            let spd = (c.vx * c.vx + c.vy * c.vy).sqrt();
                            let (ux, uy) = if spd > 1e-8 {
                                let k = -1.0 / (100.0 * spd).sqrt();
                                (c.vx * k, c.vy * k)
                            } else { (0.0, 0.0) };
                            let (ca, sa) = (c.angle.cos(), c.angle.sin());
                            let mx = (ux * ca + uy * sa) as f32;
                            let my = (-ux * sa + uy * ca) as f32;
                            (mx, my, rot)
                        }
                        _ => (0.0, 0.0, 0.0),
                    };
                    inst.cpu_cells.push(CellInst { xf: [c.x as f32, c.y as f32, sz, sz], col: [c.color[0], c.color[1], c.color[2], rn], aux: [ax, ay, c.angle as f32, aw] });
                }
                inst.draw_cells(ctx, pipe, UniformsSource::table(&ov_u));
            }
        }
        let cells_ref: &[Cell] = &world.cells;
        if use_simple {
            if matches!(pass, HighlightPass::All) && self.visible_all.len() >= 4_096 {
                inst.cpu_cells.resize(self.visible_all.len(), CellInst::default());
                inst.cpu_cells.par_chunks_mut(1024).zip(self.visible_all.par_chunks(1024)).for_each(|(dst, src)| {
                    for (out_i, &idx) in dst.iter_mut().zip(src.iter()) {
                        let c = &cells_ref[idx];
                        let sz = (c.radius as f32).max(px_world * 0.65) * 2.0;
                        *out_i = CellInst { xf: [c.x as f32, c.y as f32, sz, sz], col: [(c.color[0] + c.d_dna_damage * 0.1).clamp(0.0, 1.0), (c.color[1] + c.injury).clamp(0.0, 1.0), c.color[2].clamp(0.0, 1.0), 1.0], aux: [0.0; 4] };
                    }
                });
            } else {
                inst.cpu_cells.clear();
                for &idx in &self.visible_all {
                    let c = &cells_ref[idx]; if !pass.matches_cell(c) { continue; }
                    let sz = (c.radius as f32).max(px_world * 0.65) * 2.0;
                    inst.cpu_cells.push(CellInst { xf: [c.x as f32, c.y as f32, sz, sz], col: [(c.color[0] + c.d_dna_damage * 0.1).clamp(0.0, 1.0), (c.color[1] + c.injury).clamp(0.0, 1.0), c.color[2].clamp(0.0, 1.0), 1.0], aux: [0.0; 4] });
                }
            }
            let u = UF1 { mvp, a: dim }; inst.draw_cells(ctx, inst.simple_cell, UniformsSource::table(&u));
        } else {
            for (list, kind, lip, aux_m) in [
                (&self.visible_phago_like, 0.0, false, CellAuxMode::Fixed([0.0, 0.0])), (&self.visible_flagello, 1.0, false, CellAuxMode::Fixed([0.0, 0.0])),
                (&self.visible_photo, 2.0, false, CellAuxMode::Fixed([0.0, 0.0])), (&self.visible_keratino, 3.0, false, CellAuxMode::Fixed([0.0, 0.0])),
                (&self.visible_lipo, 4.0, true, CellAuxMode::Fixed([0.0, 0.0])), (&self.visible_buoy, 5.0, false, CellAuxMode::Fixed([0.0, 0.0])),
                (&self.visible_viro, 6.0, false, CellAuxMode::Fixed([0.0, 0.0])), (&self.visible_neural, 7.0, false, CellAuxMode::Nerve),
                (&self.visible_myo, 8.0, false, CellAuxMode::Muscle), (&self.visible_stem, 9.0, false, CellAuxMode::Stem),
                (&self.visible_secro, 10.0, false, CellAuxMode::Secro), (&self.visible_gamete, 11.0, false, CellAuxMode::Fixed([0.0, 0.0])),
            ] {
                if list.is_empty() { continue; }
                let mk_body = |c: &Cell| -> CellInst {
                    let sz = (c.radius as f32).max(px_world * 0.65) * 2.0;
                    let a = if lip { if c.mass > MAX_MASS { 0.5 + 0.5 * ((c.mass - MAX_MASS) / (MAX_MASS * 5.0)).clamp(0.0, 1.0) as f32 } else { 0.5 * ((c.radius - MIN_R) / (MAX_R - MIN_R)).clamp(0.0, 1.0) as f32 } } else { ((c.radius - MIN_R) / (MAX_R - MIN_R)).clamp(0.0, 1.0) as f32 };
                    let (ax, ay) = match aux_m {
                        CellAuxMode::Nerve => (c.signals[0] as f32, c.signals[1] as f32),
                        CellAuxMode::Muscle => (-c.myo_contract, c.myo_bend),
                        CellAuxMode::Stem => { let m = &c.genome.modes[c.mode_idx.min(MAX_MODES - 1)]; let inp = c.signal_inputs(); let f1 = (m.eval_stem_signal1(&inp) + 0.5).max(0.0) as f32; let f2 = (m.eval_stem_signal2(&inp) + 0.5).max(0.0) as f32; ((f1 / (1.0 + f2 * f2)) * PI, (f2 / (f1 * f1 + 1.0)) * PI) }
                        CellAuxMode::Secro => (c.tail_phase, 0.0), CellAuxMode::Fixed(v) => (v[0], v[1]),
                    };
                    CellInst { xf: [c.x as f32, c.y as f32, sz, sz], col: [(c.color[0] + c.d_dna_damage * 0.1).clamp(0.0, 1.0), (c.color[1] + c.injury).clamp(0.0, 1.0), c.color[2].clamp(0.0, 1.0), a], aux: [ax, ay, c.angle as f32, 0.0] }
                };
                if matches!(pass, HighlightPass::All) && list.len() >= 4_096 {
                    inst.cpu_cells.resize(list.len(), CellInst::default());
                    inst.cpu_cells.par_chunks_mut(1024).zip(list.par_chunks(1024)).for_each(|(dst, src)| {
                        for (out_i, &idx) in dst.iter_mut().zip(src.iter()) { *out_i = mk_body(&cells_ref[idx]); }
                    });
                } else {
                    inst.cpu_cells.clear();
                    for &idx in list { let c = &cells_ref[idx]; if pass.matches_cell(c) { inst.cpu_cells.push(mk_body(c)); } }
                }
                let u = UF4 { mvp, a: px_world, b: kind, c: u_time, d: dim };
                inst.draw_cells_tex(ctx, inst.cell_body, UniformsSource::table(&u), vec![self.small_dots_tex.raw_miniquad_id()]);
            }
        }
        if tail_ok && !self.visible_all.is_empty() {
            inst.cpu_cells.clear(); let min_w = (MIN_R as f32) * 1.15;
            for &i in &self.visible_all {
                let a = &world.cells[i]; if a.bond_count == 0 { continue; } let (ax, ay, ra) = (a.x as f32, a.y as f32, a.radius as f32);
                for b_idx in 0..a.bond_count {
                    let j = world.bonds[i][b_idx].partner as usize; if i >= j || j >= world.cells.len() { continue; }
                    let b = &world.cells[j]; if !pass.matches_bridge(a, b) { continue; }
                    let (dx, dy, rb) = (b.x as f32 - ax, b.y as f32 - ay, b.radius as f32);
                    let dist = (dx * dx + dy * dy).sqrt(); if dist < 1e-5 { continue; }
                    let sd = (dist + ra - rb) * 0.5; let span = ((dist - (ra + rb)).max(0.0) + ra.min(rb) * 0.78).max(0.010);
                    let hb = (ra.min(rb) * 1.10).max(min_w * 0.70);
                    inst.cpu_cells.push(CellInst { xf: [ax + (dx / dist) * sd, ay + (dy / dist) * sd, span, hb], col: [0.5 * (a.color[0] + b.color[0]), 0.5 * (a.color[1] + b.color[1]), 0.5 * (a.color[2] + b.color[2]), 1.0], aux: [0.0, 0.0, dy.atan2(dx), 0.0] });
                }
            }
            let u = UF1 { mvp, a: dim }; inst.draw_cells(ctx, inst.adhesin, UniformsSource::table(&u));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_cell_layers(
        &self,
        world: &World,
        show_tails_and_bridges: bool,
        show_overlays: bool,
        max_cell_px: f32,
        px_world: f32,
        u_time: f32,
        simple_cells: bool,
        live_cap: usize,
        pass: HighlightPass,
        dim_alpha: f32,
    ) {
        // 4. Flagellocyte swimming whips
        if show_tails_and_bridges && self.visible_flagello.iter().any(|&idx| pass.matches_cell(&world.cells[idx])) {
            gl_use_material(&self.tail_material);
            self.tail_material.set_uniform("u_tail_aa", (1.25 / max_cell_px).clamp(0.03, 0.25));
            self.tail_material.set_uniform("u_dim_alpha", dim_alpha);
            for &idx in &self.visible_flagello {
                let cell = &world.cells[idx];
                if pass.matches_cell(cell) {
                    self.draw_flagellum_shader(cell);
                }
            }
            gl_use_default_material();
        }

        let live_aux_cap = if max_cell_px >= 10.0 { live_cap } else { 0 };

        // 6. Outer spikes / sticky hairs / viral prongs / Mandelbrot rosettes / sensors / cilia
        if show_overlays {
            draw_overlay_batch(&self.devor_material, &self.white_tex, &world.cells, &self.visible_devor, DEVOR_EXTRA, px_world, None, 0, pass, dim_alpha);
            draw_overlay_batch(&self.glue_material, &self.white_tex, &world.cells, &self.visible_glue, GLUE_EXTRA, px_world, None, 0, pass, dim_alpha);
            draw_overlay_batch(&self.viro_material, &self.white_tex, &world.cells, &self.visible_viro, VIRO_EXTRA, px_world, None, 0, pass, dim_alpha);
            draw_overlay_batch(&self.nitro_material, &self.white_tex, &world.cells, &self.visible_nitro, NITRO_EXTRA, px_world, None, 0, pass, dim_alpha);
            draw_overlay_batch(&self.stereo_material, &self.white_tex, &world.cells, &self.visible_stereo, STEREO_EXTRA, px_world, None, 0, pass, dim_alpha);
            draw_overlay_batch(&self.sense_material, &self.white_tex, &world.cells, &self.visible_sense, SENSE_EXTRA, px_world, None, 0, pass, dim_alpha);
            draw_overlay_batch(&self.cilio_material, &self.white_tex, &world.cells, &self.visible_cilio, CILIO_EXTRA, px_world, Some(u_time), live_aux_cap, pass, dim_alpha);
        }

        // 7. Cell bodies (single flat disk batch on Simple; 12 organelle shader batches on Standard/High/Ultra)
        if simple_cells {
            draw_simple_cell_batch(&self.simple_cell_material, &self.white_tex, &world.cells, &self.visible_all, px_world, pass, dim_alpha);
        } else {
            draw_cell_batch(&self.cell_material, &self.white_tex, &world.cells, &self.visible_phago_like, px_world, 0.0, u_time, false, CellAuxMode::Fixed([0.0, 0.0]), live_aux_cap, pass, dim_alpha);
            draw_cell_batch(&self.cell_material, &self.white_tex, &world.cells, &self.visible_flagello, px_world, 1.0, u_time, false, CellAuxMode::Fixed([0.0, 0.0]), live_aux_cap, pass, dim_alpha);
            draw_cell_batch(&self.cell_material, &self.white_tex, &world.cells, &self.visible_photo, px_world, 2.0, u_time, false, CellAuxMode::Fixed([0.0, 0.0]), live_aux_cap, pass, dim_alpha);
            draw_cell_batch(&self.cell_material, &self.white_tex, &world.cells, &self.visible_keratino, px_world, 3.0, u_time, false, CellAuxMode::Fixed([0.0, 0.0]), live_aux_cap, pass, dim_alpha);
            draw_cell_batch(&self.cell_material, &self.white_tex, &world.cells, &self.visible_lipo, px_world, 4.0, u_time, true, CellAuxMode::Fixed([0.0, 0.0]), live_aux_cap, pass, dim_alpha);
            draw_cell_batch(&self.cell_material, &self.white_tex, &world.cells, &self.visible_buoy, px_world, 5.0, u_time, false, CellAuxMode::Fixed([0.0, 0.0]), live_aux_cap, pass, dim_alpha);
            draw_cell_batch(&self.cell_material, &self.white_tex, &world.cells, &self.visible_viro, px_world, 6.0, u_time, false, CellAuxMode::Fixed([0.0, 0.0]), live_aux_cap, pass, dim_alpha);
            draw_cell_batch(&self.cell_material, &self.white_tex, &world.cells, &self.visible_neural, px_world, 7.0, u_time, false, CellAuxMode::Nerve, live_aux_cap, pass, dim_alpha);
            draw_cell_batch(&self.cell_material, &self.white_tex, &world.cells, &self.visible_myo, px_world, 8.0, u_time, false, CellAuxMode::Muscle, live_aux_cap, pass, dim_alpha);
            draw_cell_batch(&self.cell_material, &self.white_tex, &world.cells, &self.visible_stem, px_world, 9.0, u_time, false, CellAuxMode::Stem, live_aux_cap, pass, dim_alpha);
            draw_cell_batch(&self.cell_material, &self.white_tex, &world.cells, &self.visible_secro, px_world, 10.0, u_time, false, CellAuxMode::Secro, live_aux_cap, pass, dim_alpha);
            draw_cell_batch(&self.cell_material, &self.white_tex, &world.cells, &self.visible_gamete, px_world, 11.0, u_time, false, CellAuxMode::Fixed([0.0, 0.0]), live_aux_cap, pass, dim_alpha);
        }

        // 5. Elastic Adhesin bridges
        if show_tails_and_bridges && !self.visible_all.is_empty() {
            let mut bound = false;
            let min_w = (MIN_R as f32) * 1.15;
            for &i in &self.visible_all {
                let a = &world.cells[i];
                let ax = a.x as f32;
                let ay = a.y as f32;
                let ra = a.radius as f32;
                for b_idx in 0..a.bond_count {
                    let j = world.bonds[i][b_idx].partner as usize;
                    if i >= j || j >= world.cells.len() {
                        continue;
                    }
                    let b = &world.cells[j];
                    if !pass.matches_bridge(a, b) {
                        continue;
                    }
                    let bx = b.x as f32;
                    let by = b.y as f32;
                    let rb = b.radius as f32;
                    let dx = bx - ax;
                    let dy = by - ay;
                    let dist = (dx * dx + dy * dy).sqrt();
                    let max_draw_dist = ra + rb + 2.2 * ra.max(rb);
                    if dist < 1e-5 || dist > max_draw_dist {
                        continue;
                    }
                    if !bound {
                        gl_use_material(&self.adhesin_material);
                        self.adhesin_material.set_uniform("u_dim_alpha", dim_alpha);
                        bound = true;
                    }
                    let ux = dx / dist;
                    let uy = dy / dist;
                    let seam_d = (dist + ra - rb) * 0.5;
                    let gap = (dist - (ra + rb)).max(0.0);
                    let span = (gap + ra.min(rb) * 0.78).max(0.010);
                    let h_bridge = (ra.min(rb) * 1.10).max(min_w * 0.70);
                    let (cx, cy) = (ax + ux * seam_d, ay + uy * seam_d);
                    let tint = Color::new(
                        0.5 * (a.color[0] + b.color[0]),
                        0.5 * (a.color[1] + b.color[1]),
                        0.5 * (a.color[2] + b.color[2]),
                        1.0,
                    );
                    let angle = dy.atan2(dx);
                    draw_texture_ex(
                        &self.white_tex,
                        cx - span * 0.5,
                        cy - h_bridge * 0.5,
                        tint,
                        DrawTextureParams {
                            dest_size: Some(vec2(span, h_bridge)),
                            rotation: angle,
                            ..Default::default()
                        },
                    );
                }
            }
            if bound {
                gl_use_default_material();
            }
        }

    }

    /// Draws expanding pulsing world-space rings around recently mutated cells (real_age_sec < 3.5s)
    /// and caches resolved anchors for draw_mutation_popups.
    pub fn draw_mutation_rings(
        &mut self,
        world: &World,
        view_min: Vec2,
        view_max: Vec2,
        px_per_world: f32,
    ) {
        self.active_mut_anchors.clear();
        if !self.visual_settings.show_mutation_fx || !world.track_mutations || world.mutation_events.is_empty() {
            return;
        }

        self.active_mut_lookup.clear();
        let mut min_id = u64::MAX;
        let mut max_id = 0u64;
        for (ev_idx, ev) in world.mutation_events.iter().enumerate() {
            if ev.real_age_sec < MUTATION_VISUAL_SECS {
                min_id = min_id.min(ev.cell_id);
                max_id = max_id.max(ev.cell_id);
                self.active_mut_lookup.insert(ev.cell_id, None);
                self.active_mut_anchors.push((
                    ev.x as f32,
                    ev.y as f32,
                    (MIN_R * 1.15) as f32,
                    ev.real_age_sec,
                    ev_idx,
                ));
            }
        }
        if self.active_mut_anchors.is_empty() {
            return;
        }

        for c in &world.cells {
            if !c.dead && c.id >= min_id && c.id <= max_id {
                if let Some(slot) = self.active_mut_lookup.get_mut(&c.id) {
                    *slot = Some((c.x as f32, c.y as f32, c.radius as f32));
                }
            }
        }

        let min_ring_r = 6.0 / px_per_world.max(1e-4);
        let outer_w = (2.4 / px_per_world.max(1e-4)).max(0.0012);
        let inner_w = (1.5 / px_per_world.max(1e-4)).max(0.0008);

        for anchor in &mut self.active_mut_anchors {
            let ev = &world.mutation_events[anchor.4];
            if let Some((lx, ly, lr)) = self.active_mut_lookup.get(&ev.cell_id).copied().flatten() {
                anchor.0 = lx;
                anchor.1 = ly;
                anchor.2 = lr;
            }
            let (wx, wy, cell_r, age) = (anchor.0, anchor.1, anchor.2, anchor.3);
            let t = (age / MUTATION_VISUAL_SECS).clamp(0.0, 1.0);
            let pulse = 1.0 + 0.14 * (age * 11.0).sin();
            let ring_r = (cell_r * (1.25 + 2.35 * t) * pulse).max(min_ring_r);
            let pad = ring_r + outer_w * 2.0;
            if wx + pad < view_min.x
                || wx - pad > view_max.x
                || wy + pad < view_min.y
                || wy - pad > view_max.y
            {
                continue;
            }
            let alpha = (1.0 - t).powf(1.25);
            draw_circle_lines(wx, wy, ring_r, outer_w, Color::new(1.0, 0.82, 0.14, alpha));
            draw_circle_lines(
                wx,
                wy,
                (cell_r * 1.18).max(min_ring_r * 0.6),
                inner_w,
                Color::new(0.45, 1.0, 0.55, alpha * 0.72),
            );
        }
    }

    /// Draws fading floating pill text callouts in screen space above recently mutated cells.
    pub fn draw_mutation_popups(
        &self,
        world: &World,
        cam: &Camera2D,
        clip_left: f32,
        clip_top: f32,
        sw: f32,
        sh: f32,
    ) {
        if !self.visual_settings.show_mutation_fx || !world.track_mutations || !world.show_mutation_text || self.active_mut_anchors.is_empty() {
            return;
        }
        for &(wx, wy, cell_r, age, ev_idx) in self.active_mut_anchors.iter().rev().take(24) {
            let Some(ev) = world.mutation_events.get(ev_idx) else {
                continue;
            };
            let ndc_x = (wx - cam.target.x) * cam.zoom.x + cam.offset.x;
            let ndc_y = (wy + cell_r * 1.35 - cam.target.y) * cam.zoom.y + cam.offset.y;
            let sx = (ndc_x + 1.0) * 0.5 * sw;
            let sy = (1.0 - ndc_y) * 0.5 * sh;
            if sx < clip_left || sx > sw || sy < clip_top || sy > sh {
                continue;
            }

            let t = (age / MUTATION_VISUAL_SECS).clamp(0.0, 1.0);
            let alpha = (1.0 - t).powf(1.15);
            if alpha <= 0.01 {
                continue;
            }

            let text = ev.summary.as_str();
            let tw = measure_text(text, None, 13, 1.0).width;
            let pill_w = tw + 12.0;
            let pill_h = 18.0;
            let px = (sx - pill_w * 0.5).clamp(clip_left + 2.0, (sw - pill_w - 2.0).max(clip_left + 2.0));
            let py = (sy - 14.0 - t * 26.0 - pill_h * 0.5).clamp(clip_top + 2.0, (sh - pill_h - 2.0).max(clip_top + 2.0));

            draw_rectangle(px, py, pill_w, pill_h, Color::new(0.06, 0.08, 0.06, 0.84 * alpha));
            draw_rectangle_lines(px, py, pill_w, pill_h, 1.0, Color::new(1.0, 0.80, 0.16, 0.80 * alpha));
            draw_text(text, px + 6.0, py + 13.0, 13.0, Color::new(1.0, 0.96, 0.82, alpha));
        }
    }

    #[inline]
    fn draw_flagellum_shader(&self, cell: &Cell) {
        let r = cell.radius as f32;
        let angle = cell.angle as f32;
        let back_x = -angle.cos();
        let back_y = -angle.sin();

        let quad_w = 4.0 * r;
        let quad_h = 2.4 * r;
        let center_x = cell.x as f32 + back_x * (0.5 * quad_w);
        let center_y = cell.y as f32 + back_y * (0.5 * quad_w);

        let phase_rad = (cell.tail_phase as f64) * TAIL_PHASE_TO_RAD;
        let phase_norm = (phase_rad.rem_euclid(TAU as f64) / TAU as f64) as f32;
        let color = Color::new(cell.color[0], cell.color[1], cell.color[2], phase_norm);

        draw_texture_ex(
            &self.white_tex,
            center_x - quad_w * 0.5,
            center_y - quad_h * 0.5,
            color,
            DrawTextureParams {
                dest_size: Some(vec2(quad_w, quad_h)),
                rotation: angle + PI,
                ..Default::default()
            },
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn draw_overlay_batch(
    material: &Material,
    white_tex: &Texture2D,
    cells: &[Cell],
    indices: &[usize],
    extra: f32,
    px_world: f32,
    u_time: Option<f32>,
    live_cap: usize,
    pass: HighlightPass,
    dim_alpha: f32,
) {
    let matching_count = indices.iter().filter(|&&idx| pass.matches_cell(&cells[idx])).count();
    if matching_count == 0 {
        return;
    }
    let use_live = live_cap > 0 && u_time.is_some() && matching_count <= live_cap;
    if !use_live {
        gl_use_material(material);
        material.set_uniform("u_pixel_world", px_world);
        material.set_uniform("u_dim_alpha", dim_alpha);
        if let Some(t) = u_time {
            material.set_uniform("u_time", t);
            material.set_uniform("u_cilia_phase", vec2(t * 6.0, -t * 6.0));
        }
    }
    for &idx in indices {
        let cell = &cells[idx];
        if !pass.matches_cell(cell) {
            continue;
        }
        if use_live {
            let pl = (cell.tail_phase as f64 * TAIL_PHASE_TO_RAD).rem_euclid(std::f64::consts::TAU) as f32;
            let pr = (cell.cilia_phase_r as f64 * TAIL_PHASE_TO_RAD).rem_euclid(std::f64::consts::TAU) as f32;
            let (t1, t2) = if cell.mirror { (pr, pl) } else { (pl, pr) };
            gl_use_default_material();
            gl_use_material(material);
            material.set_uniform("u_pixel_world", px_world);
            material.set_uniform("u_dim_alpha", dim_alpha);
            if let Some(t) = u_time {
                material.set_uniform("u_time", t);
            }
            material.set_uniform("u_cilia_phase", vec2(t1, t2));
        }
        let r = cell.radius as f32;
        let quad_r = r + extra;
        let rad_norm = ((cell.radius - MIN_R) / (MAX_R - MIN_R)).clamp(0.0, 1.0) as f32;
        let color = Color::new(cell.color[0], cell.color[1], cell.color[2], rad_norm);
        let size = quad_r * 2.0;
        draw_texture_ex(
            white_tex,
            cell.x as f32 - quad_r,
            cell.y as f32 - quad_r,
            color,
            DrawTextureParams {
                dest_size: Some(vec2(size, size)),
                rotation: cell.angle as f32,
                ..Default::default()
            },
        );
    }
    gl_use_default_material();
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn draw_cell_batch(
    material: &Material,
    white_tex: &Texture2D,
    cells: &[Cell],
    indices: &[usize],
    px_world: f32,
    cell_kind: f32,
    u_time: f32,
    pack_lipid: bool,
    aux_mode: CellAuxMode,
    live_cap: usize,
    pass: HighlightPass,
    dim_alpha: f32,
) {
    let matching_count = indices.iter().filter(|&&idx| pass.matches_cell(&cells[idx])).count();
    if matching_count == 0 {
        return;
    }
    let use_live = !matches!(aux_mode, CellAuxMode::Fixed(_)) && live_cap > 0 && matching_count <= live_cap;
    if !use_live {
        let default_aux = match aux_mode {
            CellAuxMode::Fixed(v) => vec2(v[0], v[1]),
            CellAuxMode::Stem => vec2(0.85, 0.85),
            CellAuxMode::Secro => vec2(-1.0, 0.0),
            _ => vec2(0.0, 0.0),
        };
        gl_use_material(material);
        material.set_uniform("u_pixel_world", px_world);
        material.set_uniform("u_cell_kind", cell_kind);
        material.set_uniform("u_time", u_time);
        material.set_uniform("u_dim_alpha", dim_alpha);
        material.set_uniform("u_aux", default_aux);
    }
    for &idx in indices {
        let cell = &cells[idx];
        if !pass.matches_cell(cell) {
            continue;
        }
        if use_live {
            let aux = match aux_mode {
                CellAuxMode::Nerve => vec2(cell.signals[0] as f32, cell.signals[1] as f32),
                CellAuxMode::Muscle => vec2(-cell.myo_contract, cell.myo_bend),
                CellAuxMode::Stem => {
                    let mode = &cell.genome.modes[cell.mode_idx.min(MAX_MODES - 1)];
                    let inp = cell.signal_inputs();
                    let f1 = (mode.eval_stem_signal1(&inp) + 0.5).max(0.0) as f32;
                    let f2 = (mode.eval_stem_signal2(&inp) + 0.5).max(0.0) as f32;
                    let r1 = (f1 / (1.0 + f2 * f2)) * PI;
                    let r2 = (f2 / (f1 * f1 + 1.0)) * PI;
                    vec2(r1, r2)
                }
                CellAuxMode::Secro => vec2(cell.tail_phase, 0.0),
                CellAuxMode::Fixed(v) => vec2(v[0], v[1]),
            };
            gl_use_default_material();
            gl_use_material(material);
            material.set_uniform("u_pixel_world", px_world);
            material.set_uniform("u_cell_kind", cell_kind);
            material.set_uniform("u_time", u_time);
            material.set_uniform("u_dim_alpha", dim_alpha);
            material.set_uniform("u_aux", aux);
        }
        let r = (cell.radius as f32).max(px_world * 0.65);
        let a = if pack_lipid {
            if cell.mass > MAX_MASS {
                let lip_fill = ((cell.mass - MAX_MASS) / (MAX_MASS * 5.0)).clamp(0.0, 1.0) as f32;
                0.5 + 0.5 * lip_fill
            } else {
                let rad_norm = ((cell.radius - MIN_R) / (MAX_R - MIN_R)).clamp(0.0, 1.0) as f32;
                0.5 * rad_norm
            }
        } else {
            ((cell.radius - MIN_R) / (MAX_R - MIN_R)).clamp(0.0, 1.0) as f32
        };
        // Exact CellWorld.l() Cyanide red (+X * 0.1) & Lipase green (+Y) tint
        let cr = (cell.color[0] + cell.d_dna_damage * 0.1).clamp(0.0, 1.0);
        let cg = (cell.color[1] + cell.injury).clamp(0.0, 1.0);
        let cb = cell.color[2].clamp(0.0, 1.0);
        let color = Color::new(cr, cg, cb, a);
        let size = r * 2.0;
        draw_texture_ex(
            white_tex,
            cell.x as f32 - r,
            cell.y as f32 - r,
            color,
            DrawTextureParams {
                dest_size: Some(vec2(size, size)),
                rotation: cell.angle as f32,
                ..Default::default()
            },
        );
    }
    gl_use_default_material();
}

#[inline]
fn draw_simple_cell_batch(
    material: &Material,
    white_tex: &Texture2D,
    cells: &[Cell],
    indices: &[usize],
    px_world: f32,
    pass: HighlightPass,
    dim_alpha: f32,
) {
    if !indices.iter().any(|&idx| pass.matches_cell(&cells[idx])) {
        return;
    }
    gl_use_material(material);
    material.set_uniform("u_dim_alpha", dim_alpha);
    for &idx in indices {
        let cell = &cells[idx];
        if !pass.matches_cell(cell) {
            continue;
        }
        let r = (cell.radius as f32).max(px_world * 0.65);
        let cr = (cell.color[0] + cell.d_dna_damage * 0.1).clamp(0.0, 1.0);
        let cg = (cell.color[1] + cell.injury).clamp(0.0, 1.0);
        let cb = cell.color[2].clamp(0.0, 1.0);
        let size = r * 2.0;
        draw_texture_ex(
            white_tex,
            cell.x as f32 - r,
            cell.y as f32 - r,
            Color::new(cr, cg, cb, 1.0),
            DrawTextureParams {
                dest_size: Some(vec2(size, size)),
                ..Default::default()
            },
        );
    }
    gl_use_default_material();
}

#[inline]
fn signal_param_uses_channel(p: &SignalParam, mask: &mut [bool; 4]) {
    if (p.source as usize) < 4 {
        let active = match p.eq_type { 1 => p.a.abs() > 1e-6, 2 => (p.a - p.b).abs() > 1e-6, _ => false };
        if active { mask[p.source as usize] = true; }
    }
}

#[inline]
fn active_signal_channels(mode: &Mode) -> [bool; 4] {
    let mut mask = [false; 4];
    match mode.cell_type {
        CellType::Flagellocyte => {
            signal_param_uses_channel(&mode.swim_signal, &mut mask);
        }
        CellType::Buoyocyte => {
            signal_param_uses_channel(&mode.density_signal, &mut mask);
        }
        CellType::Myocyte => {
            signal_param_uses_channel(&mode.contract_signal, &mut mask);
            signal_param_uses_channel(&mode.bend_signal, &mut mask);
            signal_param_uses_channel(&mode.lift_signal, &mut mask);
        }
        CellType::Ciliocyte => {
            signal_param_uses_channel(&mode.bend_signal, &mut mask);
            signal_param_uses_channel(&mode.lift_signal, &mut mask);
        }
        CellType::Stemocyte => {
            signal_param_uses_channel(&mode.stem_signal1, &mut mask);
            signal_param_uses_channel(&mode.stem_signal2, &mut mask);
        }
        CellType::Senseocyte | CellType::Stereocyte => {
            if mode.sense_amount.abs() >= 1e-4 && mode.sense_channel < 4 {
                mask[mode.sense_channel] = true;
            }
        }
        CellType::Secrocyte => {
            if (7..=10).contains(&mode.secretion_type) {
                mask[(mode.secretion_type - 7) as usize] = true;
            } else if (11..=14).contains(&mode.secretion_type) {
                mask[(mode.secretion_type - 11) as usize] = true;
            }
        }
        CellType::Neurocyte => {
            for o in &mode.neuro_outputs {
                if o.source < 4 {
                    let reads = match o.eq_type {
                        1 => o.a.abs() > 1e-6,
                        2 => (o.a - o.b).abs() > 1e-6,
                        _ => false,
                    };
                    if reads { mask[o.source as usize] = true; }
                }
                if (o.channel as usize) < 4 {
                    let writes = match o.eq_type { 0 => o.b.abs() > 1e-6, 1 => o.a.abs() > 1e-6 || o.b.abs() > 1e-6, 2 => o.a.abs() > 1e-6 || o.b.abs() > 1e-6, _ => false };
                    if writes { mask[o.channel as usize] = true; }
                }
            }
        }
        _ => {}
    }
    mask
}
