
use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::OnceLock;

use crate::audio::AudioSlot;

thread_local! {
    static UI_AUDIO_QUEUE: RefCell<Vec<AudioSlot>> = const { RefCell::new(Vec::new()) };
}

fn push_audio_cue(slot: AudioSlot) {
    UI_AUDIO_QUEUE.with(|q| q.borrow_mut().push(slot));
}

struct CellLabIcons {
    tool_cell: Texture2D, tool_add: Texture2D, tool_remove: Texture2D, tool_move: Texture2D, tool_info: Texture2D,
    temp_low: Texture2D, temp_slow: Texture2D, temp_medium: Texture2D, temp_high: Texture2D,
    plate: Texture2D, plate_clear: Texture2D, plate_load: Texture2D, plate_save: Texture2D,
    check_off: Texture2D, check_on: Texture2D, radio_off: Texture2D, radio_on: Texture2D, ic_back: Texture2D,
}

fn load_icon_tex(bytes: &[u8]) -> Texture2D {
    let mut img = Image::from_file_with_format(bytes, Some(ImageFormat::Png)).unwrap(); if img.bytes.iter().step_by(4).zip(img.bytes.iter().skip(3).step_by(4)).all(|(&r, &a)| r < 30 || a == 0) { for px in img.bytes.chunks_exact_mut(4) { px[0] = 255; px[1] = 255; px[2] = 255; } } let tex = Texture2D::from_image(&img);
    tex.set_filter(FilterMode::Linear);
    tex
}

fn cell_lab_icons() -> &'static CellLabIcons {
    static ICONS: OnceLock<CellLabIcons> = OnceLock::new();
    ICONS.get_or_init(|| CellLabIcons {
        tool_cell: load_icon_tex(include_bytes!("../assets/drawable/tool_cell.png")),
        tool_add: load_icon_tex(include_bytes!("../assets/drawable/tool_add.png")),
        tool_remove: load_icon_tex(include_bytes!("../assets/drawable/tool_remove.png")),
        tool_move: load_icon_tex(include_bytes!("../assets/drawable/tool_move.png")),
        tool_info: load_icon_tex(include_bytes!("../assets/drawable/tool_info.png")),
        temp_low: load_icon_tex(include_bytes!("../assets/drawable/temp_low.png")),
        temp_slow: load_icon_tex(include_bytes!("../assets/drawable/temp_slow.png")),
        temp_medium: load_icon_tex(include_bytes!("../assets/drawable/temp_medium.png")),
        temp_high: load_icon_tex(include_bytes!("../assets/drawable/temp_high.png")),
        plate: load_icon_tex(include_bytes!("../assets/drawable/plate.png")),
        plate_clear: load_icon_tex(include_bytes!("../assets/drawable/plate_clear.png")),
        plate_load: load_icon_tex(include_bytes!("../assets/drawable/plate_load.png")),
        plate_save: load_icon_tex(include_bytes!("../assets/drawable/plate_save.png")),
        check_off: load_icon_tex(include_bytes!("../assets/drawable/abc_btn_check_to_on_mtrl_000.png")),
        check_on: load_icon_tex(include_bytes!("../assets/drawable/abc_btn_check_to_on_mtrl_015.png")),
        radio_off: load_icon_tex(include_bytes!("../assets/drawable/abc_btn_radio_to_on_mtrl_000.png")),
        radio_on: load_icon_tex(include_bytes!("../assets/drawable/abc_btn_radio_to_on_mtrl_015.png")),
        ic_back: load_icon_tex(include_bytes!("../assets/drawable/abc_ic_ab_back_mtrl_am_alpha.png")),
    })
}

fn draw_icon_tex(tex: &Texture2D, x: f32, y: f32, size: f32, tint: Color) {
    draw_texture_ex(tex, x, y, tint, DrawTextureParams { dest_size: Some(vec2(size, size)), ..Default::default() });
}

fn ui_font() -> Option<&'static Font> {
    static FONT: OnceLock<Option<Font>> = OnceLock::new();
    FONT.get_or_init(|| {
        let bytes = std::fs::read("assets/fonts/Roboto-Regular.ttf").ok()?;
        macroquad::text::load_ttf_font_from_bytes(&bytes).ok()
    })
    .as_ref()
}

fn draw_text(text: &str, x: f32, y: f32, font_size: f32, color: Color) -> TextDimensions {
    draw_text_ex(
        text,
        x,
        y,
        TextParams {
            font: ui_font(),
            font_size: font_size.round().max(1.0) as u16,
            font_scale: 1.0,
            color,
            ..Default::default()
        },
    )
}

fn measure_text(text: &str, font: Option<&Font>, font_size: u16, font_scale: f32) -> TextDimensions {
    let f: Option<&Font> = match font {
        Some(custom) => Some(custom),
        None => ui_font(),
    };
    macroquad::text::measure_text(text, f, font_size, font_scale)
}
use std::f64::consts::PI;
use std::path::Path;
use std::sync::Arc;

use macroquad::prelude::*;

use crate::cell::Cell;
use crate::challenges_data::{
    evaluate_challenge_goal, find_challenge_substrate_path, load_campaign_challenges,
    load_completed_ids, save_completed_ids, ChallengeCounts, ChallengeSpec,
};
use crate::cell_lab_io;
use crate::constants::*;
use crate::gpu_compute::ComputeMode;
use crate::genome::{
    CellType, Genome, Mode, SignalOutput, SignalParam, NUM_CELL_TYPES, TELOMERE_VALUES,
};
use crate::mods::{ChallengeOutcome, LightingConfig, ModKind, ModManager, ModStepEffects, QualityPreset};
use crate::renderer::{AppSettings, CellDetail, FoodDetail, GraphicsPreset, Renderer, VisualSettings, WINDOW_PRESETS};
use crate::world::{FastRng, SubstrateConfig, World, MUTATION_VISUAL_SECS};

// Exact Cell Lab Palette (res/values/colors.xml)
pub const COL_BG: Color = Color::new(0x20 as f32 / 255.0, 0x20 as f32 / 255.0, 0x20 as f32 / 255.0, 1.0);
pub const COL_PANEL: Color = Color::new(0x30 as f32 / 255.0, 0x30 as f32 / 255.0, 0x30 as f32 / 255.0, 1.0);
pub const COL_PANEL_GLASS: Color = Color::new(0x30 as f32 / 255.0, 0x30 as f32 / 255.0, 0x30 as f32 / 255.0, 0.94);
pub const COL_BORDER: Color = Color::new(0x38 as f32 / 255.0, 0x81 as f32 / 255.0, 0x0B as f32 / 255.0, 1.0);
pub const COL_DISABLED_BORDER: Color = Color::new(0x19 as f32 / 255.0, 0x50 as f32 / 255.0, 0x05 as f32 / 255.0, 1.0);
pub const COL_HIGHLIGHT: Color = Color::new(0xFF as f32 / 255.0, 0xAA as f32 / 255.0, 0x00 as f32 / 255.0, 1.0);
pub const COL_DISABLED_HL: Color = Color::new(0x8F as f32 / 255.0, 0x46 as f32 / 255.0, 0x00 as f32 / 255.0, 1.0);
pub const COL_BUTTON: Color = Color::new(0x5A as f32 / 255.0, 0x59 as f32 / 255.0, 0x5B as f32 / 255.0, 1.0);
pub const COL_BUTTON_HOVER: Color = Color::new(0x6D as f32 / 255.0, 0x6C as f32 / 255.0, 0x6E as f32 / 255.0, 1.0);
pub const COL_BUTTON_DOWN: Color = Color::new(0x44 as f32 / 255.0, 0x43 as f32 / 255.0, 0x46 as f32 / 255.0, 1.0);
pub const COL_TEXT: Color = Color::new(1.0, 1.0, 1.0, 1.0);
pub const COL_TEXT_DIM: Color = Color::new(0.75, 0.75, 0.75, 1.0);
pub const COL_GREEN_TEXT: Color = Color::new(0xBF as f32 / 255.0, 0xF7 as f32 / 255.0, 0x9D as f32 / 255.0, 1.0);
pub const COL_TRACK: Color = Color::new(0.14, 0.14, 0.14, 1.0);

pub const TOP_BAR_H: f32 = 44.0;
pub const SUBSTRATE_PANEL_W: f32 = 430.0;
pub const GENOME_PANEL_W: f32 = 500.0;
pub const SPECIES_PANEL_W: f32 = 460.0;
pub const MODS_PANEL_W: f32 = 440.0;

const SPECIES_HISTORY_CAP: usize = 160;
const SPECIES_SNAPSHOT_INTERVAL_H: f64 = 0.25;
const SPECIES_SNAPSHOT_REAL_SECS: f32 = 0.35;
const MAX_TRACKED_SPECIES: usize = 48;
const MAX_MEMBER_PTRS_PER_SPECIES: usize = 256;
#[inline]
fn wheel_delta(wy: f32) -> f32 {
    (if wy.abs() >= 10.0 { wy / 120.0 } else { wy }) * 42.0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AppState { Menu, Playing }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MenuTab { Experiments, Challenges, GeneBank, Mods }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlayTab { Substrate, Microscope, Genome, Species, Mods }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TempSpeed { Freeze, SlowObserve, Observe, Incubate, Warp, Hyper100, Ultra500 }

impl TempSpeed {
    pub fn multiplier(self) -> f64 {
        match self {
            TempSpeed::Freeze => 0.0,
            TempSpeed::SlowObserve => 0.5,
            TempSpeed::Observe => 1.0,
            TempSpeed::Incubate => 5.0,
            TempSpeed::Warp => 20.0,
            TempSpeed::Hyper100 => 100.0,
            TempSpeed::Ultra500 => 500.0,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            TempSpeed::Freeze => "Freeze",
            TempSpeed::SlowObserve => "Slow observe",
            TempSpeed::Observe => "Observe",
            TempSpeed::Incubate => "Incubate",
            TempSpeed::Warp => "Warp",
            TempSpeed::Hyper100 => "Hyper 100x",
            TempSpeed::Ultra500 => "Ultra 500x",
        }
    }
    pub fn short_label(self) -> &'static str {
        match self {
            TempSpeed::Freeze => "Freeze (0x)",
            TempSpeed::SlowObserve => "Slow (0.5x)",
            TempSpeed::Observe => "Observe (1x)",
            TempSpeed::Incubate => "Incubate (5x)",
            TempSpeed::Warp => "Warp (20x)",
            TempSpeed::Hyper100 => "Hyper (100x)",
            TempSpeed::Ultra500 => "Ultra (500x)",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MicTool { CellSynthesizer, OpticalTweezers, CellBoost, CellDiagnostics, CellRemoval }

impl MicTool {
    pub fn all() -> [MicTool; 5] {
        [MicTool::CellSynthesizer, MicTool::OpticalTweezers, MicTool::CellBoost, MicTool::CellDiagnostics, MicTool::CellRemoval]
    }
    pub fn label(self) -> &'static str {
        match self {
            MicTool::CellSynthesizer => "Cell synthesizer",
            MicTool::OpticalTweezers => "Optical tweezers",
            MicTool::CellBoost => "Cell boost",
            MicTool::CellDiagnostics => "Cell diagnostics",
            MicTool::CellRemoval => "Cell removal",
        }
    }
    pub fn hint(self) -> &'static str {
        match self {
            MicTool::CellSynthesizer => "Left-click: spawn cell | Right-click: drop food",
            MicTool::OpticalTweezers => "Drag cells gently with cursor",
            MicTool::CellBoost => "Click/hold on cells to feed mass & nitrate",
            MicTool::CellDiagnostics => "Click any cell to inspect mass, signals S1-S4 & DNA",
            MicTool::CellRemoval => "Click/drag over cells to remove them",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActiveDropdown {
    None, TopTool, TopTemp, GenomeEditMode, GenomeCellType, GenomeChild1Mode,
    GenomeChild2Mode, GenomeViroCopyMode, GenomeGameteCompMode, GenomeStemPath1Mode,
    GenomeStemPath2Mode, GenomeSenseType, GenomeSecretionType, GenomeLoadBank,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActiveModal { None, NewPlate, SaveGenome, Settings, About }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlateField { MaxCells, MaxFood, DiameterMult }

#[derive(Clone, Debug)]
pub struct ChallengeDef {
    pub spec: ChallengeSpec,
    pub completed: bool,
}

#[derive(Clone)]
pub struct GeneBankEntry {
    pub name: String,
    pub summary: &'static str,
    pub genome: Genome,
}

#[derive(Clone)]
pub struct SpeciesEntry {
    pub species_id: usize,
    pub name: String,
    pub color: [f32; 3],
    pub current_count: usize,
    pub peak_count: usize,
    pub first_seen_time: f64,
    pub genome: Arc<Genome>,
    pub member_ptrs: HashSet<usize>,
    pub history: VecDeque<(f64, usize)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowAction {
    SetFullscreen(bool),
    SetWindowedSize { width: u32, height: u32 },
}

pub struct UiOutput {
    pub should_quit: bool,
    pub ui_consumed_mouse: bool,
    pub ui_consumed_wheel: bool,
    pub sterilize_requested: bool,
    pub fit_camera_requested: bool,
    pub reset_world_to_plate: Option<(SubstrateConfig, usize, usize, bool)>,
    pub load_cell_to_genome: bool,
    pub window_action: Option<WindowAction>,
}

impl Default for UiOutput {
    fn default() -> Self {
        Self {
            should_quit: false,
            ui_consumed_mouse: false,
            ui_consumed_wheel: false,
            sterilize_requested: false,
            fit_camera_requested: false,
            reset_world_to_plate: None,
            load_cell_to_genome: false,
            window_action: None,
        }
    }
}

pub struct UiEngine {
    pub app_state: AppState,
    pub menu_tab: MenuTab,
    pub play_tab: PlayTab,
    pub temp_speed: TempSpeed,
    pub mic_tool: MicTool,

    pub active_challenge: Option<usize>,
    pub challenge_failed: Option<String>,
    pub challenge_placed_cells: usize,
    pub challenge_removed_cells: i32,
    pub challenge_satisfied_since: f64,
    pub challenge_counts: ChallengeCounts,
    pub challenge_hint_open: bool,
    pub challenge_hint_idx: usize,
    pub challenge_obj_open: bool,
    pub levels_xml_loaded: bool,
    pub challenge_start_time: f64,
    pub challenge_just_completed: bool,
    completed_challenge_ids: HashSet<String>,
    pub selected_cell: Option<(u64, usize)>,
    pub track_selected_cell: bool,
    pub micro_radiation: bool,

    pub highlighted_species_genome: Option<usize>,
    pub species_entries: Vec<SpeciesEntry>,
    species_index_map: HashMap<usize, usize>,
    species_tally: HashMap<usize, (usize, usize)>,
    next_species_id: usize,
    species_last_sim_time: f64,
    species_real_accum: f32,
    species_scroll: f32,
    species_max_scroll: f32,
    mutation_log_scroll: f32,
    mutation_log_max_scroll: f32,

    pub mod_manager: ModManager,
    pub settings: AppSettings,
    settings_save_pending: bool,
    mods_scroll: f32,
    mods_max_scroll: f32,
    lighting_color_channel: usize,

    pub edit_mode: usize,
    pub snap_values: bool,
    pub preview_time: f64,
    pub preview_auto: bool,
    osc_ch1: usize,
    osc_ch2: usize,
    osc_period: f64,
    osc_links: usize,
    mode_clipboard: Option<Mode>,
    clipboard_from_mode: Option<usize>,
    preview_dirty: bool,
    preview_world: World,
    preview_rt: RenderTarget,
    preview_zoom: f32,
    preview_pan: Vec2,

    dropdown: ActiveDropdown,
    dropdown_anchor: Rect,
    modal: ActiveModal,
    active_slider: Option<usize>,
    substrate_scroll: f32,
    substrate_max_scroll: f32,
    genome_scroll: f32,
    genome_max_scroll: f32,
    challenges_scroll: f32,
    gene_bank_scroll: f32,
    load_bank_scroll: f32,

    plate_cells_str: String,
    plate_food_str: String,
    plate_mult_str: String,
    plate_focus: PlateField,

    save_name_str: String,
    status_toast: Option<(String, bool, f32)>,

    menu_world: World,
    menu_accum: f64,
    pub challenges: Vec<ChallengeDef>,
    pub gene_bank: Vec<GeneBankEntry>,
}

impl UiEngine {
    pub fn take_audio_cues(&mut self) -> Vec<AudioSlot> {
        let mut cues = UI_AUDIO_QUEUE.with(|q| std::mem::take(&mut *q.borrow_mut()));
        if cues.iter().any(|c| c.is_semantic_sfx()) {
            cues.retain(|c| c.is_semantic_sfx());
        }
        cues
    }
    pub fn new() -> Self {
        let preview_rt = render_target(440, 220);
        preview_rt.texture.set_filter(FilterMode::Linear);
        let preview_cfg = SubstrateConfig {
            max_cells: 64, max_foods: 120, dish_radius: 0.55, viscosity: 75.0,
            gravity: 0.0, density: 0.0, density_gradient: 0.0, nutrient_rate: 12.0,
            nutrient_size: FOOD_MASS, nutrient_lumpiness: 0.0, nutrient_lump_size: 0.03,
            nutrient_coating: 0.0, light_amount: 1.0, light_range: 0.72, light_dir_change: 0.0,
            sun_angle: std::f64::consts::FRAC_PI_2, salinity: 0.5, nitrates: 1.0, radiation: 0.0,
            static_friction: 0.0, dynamic_friction: 0.0, kill_at_edge: false, cell_aging: true,
            mobile_food: false, contaminate: false, climate_era_hours: 0, safe_env_drift: true,
            allowed_cell_types: [true; NUM_CELL_TYPES],
        };
        let menu_cfg = SubstrateConfig {
            max_cells: 240, max_foods: 900, dish_radius: DISH_RADIUS,
            nutrient_rate: FOOD_SPAWN_RATE * 1.15, mobile_food: true,
            ..SubstrateConfig::default()
        };
        let mut menu_world = World::new_empty(menu_cfg);
        Self::seed_menu_dish(&mut menu_world);

        let engine = Self {
            app_state: AppState::Menu,
            menu_tab: MenuTab::Experiments,
            play_tab: PlayTab::Microscope,
            temp_speed: TempSpeed::Observe,
            mic_tool: MicTool::CellSynthesizer,
            active_challenge: None,
            challenge_failed: None,
            challenge_placed_cells: 0,
            challenge_removed_cells: 0,
            challenge_satisfied_since: 0.0,
            challenge_counts: ChallengeCounts::default(),
            challenge_hint_open: false,
            challenge_hint_idx: 0,
            challenge_obj_open: false,
            levels_xml_loaded: false,
            challenge_start_time: 0.0,
            challenge_just_completed: false,
            completed_challenge_ids: HashSet::new(),
            selected_cell: None,
            track_selected_cell: false,
            micro_radiation: false,

            highlighted_species_genome: None,
            species_entries: Vec::new(),
            species_index_map: HashMap::new(),
            species_tally: HashMap::new(),
            next_species_id: 1,
            species_last_sim_time: -1.0,
            species_real_accum: 0.0,
            species_scroll: 0.0,
            species_max_scroll: 0.0,
            mutation_log_scroll: 0.0,
            mutation_log_max_scroll: 0.0,

            mod_manager: ModManager::new(),
            settings: AppSettings::load_from_disk(),
            settings_save_pending: false,
            mods_scroll: 0.0,
            mods_max_scroll: 0.0,
            lighting_color_channel: 0,

            edit_mode: 0,
            snap_values: false,
            preview_time: 1.65,
            preview_auto: false,
            osc_ch1: 0, osc_ch2: 1, osc_period: 2.0, osc_links: 1,
            mode_clipboard: None,
            clipboard_from_mode: None,
            preview_dirty: true,
            preview_world: World::new_empty(preview_cfg),
            preview_rt,
            preview_zoom: 9.0,
            preview_pan: Vec2::ZERO,

            dropdown: ActiveDropdown::None,
            dropdown_anchor: Rect::new(0.0, 0.0, 0.0, 0.0),
            modal: ActiveModal::None,
            active_slider: None,
            substrate_scroll: 0.0, substrate_max_scroll: 0.0,
            genome_scroll: 0.0, genome_max_scroll: 0.0,
            challenges_scroll: 0.0, gene_bank_scroll: 0.0, load_bank_scroll: 0.0,

            plate_cells_str: format!("{}", MAX_CELLS),
            plate_food_str: format!("{}", MAX_FOODS),
            plate_mult_str: "1.0".to_string(),
            plate_focus: PlateField::MaxCells,

            save_name_str: "Custom Genome".to_string(),
            status_toast: None,

            menu_world,
            menu_accum: 0.0,
            challenges: Vec::new(),
            gene_bank: build_default_gene_bank(),
        };
        Self::finish_init_challenges(engine)
    }

    fn finish_init_challenges(mut engine: Self) -> Self {
        let completed = load_completed_ids();
        let (specs, has_xml) = load_campaign_challenges();
        engine.levels_xml_loaded = has_xml;
        engine.challenges = specs
            .into_iter()
            .map(|spec| {
                let done = completed.contains(&spec.id);
                ChallengeDef { spec, completed: done }
            })
            .collect();
        engine.completed_challenge_ids = completed;
        engine
    }

    pub fn reset_species_tracker(&mut self) {
        self.highlighted_species_genome = None;
        self.species_entries.clear();
        self.species_index_map.clear();
        self.species_tally.clear();
        self.next_species_id = 1;
        self.species_last_sim_time = -1.0;
        self.species_real_accum = 0.0;
        self.species_scroll = 0.0;
        self.species_max_scroll = 0.0;
        self.mutation_log_scroll = 0.0;
        self.mutation_log_max_scroll = 0.0;
    }

    pub fn update_species_tracker(&mut self, world: &World, frame_dt: f32) {
        if self.species_last_sim_time >= 0.0 && world.time + 1e-6 < self.species_last_sim_time {
            self.reset_species_tracker();
        }
        self.species_real_accum += frame_dt.max(0.0);
        let interval = if self.play_tab == PlayTab::Species || self.highlighted_species_genome.is_some() {
            SPECIES_SNAPSHOT_REAL_SECS
        } else {
            1.25
        };
        if self.species_real_accum < interval && !self.species_entries.is_empty() {
            return;
        }
        self.species_real_accum = 0.0;
        if self.species_entries.is_empty() && world.cells.is_empty() {
            return;
        }
        let time_advanced = self.species_last_sim_time < 0.0
            || (world.time - self.species_last_sim_time) >= SPECIES_SNAPSHOT_INTERVAL_H;

        let mut tally = std::mem::take(&mut self.species_tally);
        tally.clear();
        let (mut last_ptr, mut last_run, mut last_idx) = (0usize, 0usize, 0usize);
        for (idx, c) in world.cells.iter().enumerate() {
            if c.dead { continue; }
            let ptr = Arc::as_ptr(&c.genome) as usize;
            if ptr == last_ptr && last_run > 0 { last_run += 1; }
            else {
                if last_run > 0 { tally.entry(last_ptr).and_modify(|(cnt, _)| *cnt += last_run).or_insert((last_run, last_idx)); }
                last_ptr = ptr; last_run = 1; last_idx = idx;
            }
        }
        if last_run > 0 { tally.entry(last_ptr).and_modify(|(cnt, _)| *cnt += last_run).or_insert((last_run, last_idx)); }

        for entry in &mut self.species_entries {
            entry.current_count = 0;
        }

        let hl_ptr = self.highlighted_species_genome;
        let high_diversity = tally.len() > MAX_TRACKED_SPECIES;
        let mut unmatched: Vec<(usize, usize, usize)> = Vec::new();
        let mut other_mutants_count = 0usize;
        let mut other_mutants_sample: Option<usize> = None;

        for (&ptr, &(count, sample_idx)) in &tally {
            if let Some(&ei) = self.species_index_map.get(&ptr) {
                if let Some(entry) = self.species_entries.get_mut(ei) {
                    if entry.species_id != 0 {
                        entry.genome = Arc::clone(&world.cells[sample_idx].genome);
                        entry.current_count += count;
                        if entry.current_count > entry.peak_count {
                            entry.peak_count = entry.current_count;
                        }
                        continue;
                    }
                }
            }
            if high_diversity && count <= 1 {
                other_mutants_count += count;
                if other_mutants_sample.is_none() {
                    other_mutants_sample = Some(sample_idx);
                }
            } else {
                unmatched.push((ptr, count, sample_idx));
            }
        }

        if unmatched.len() > MAX_TRACKED_SPECIES {
            unmatched.select_nth_unstable_by(MAX_TRACKED_SPECIES, |a, b| b.1.cmp(&a.1));
            for &(_ptr, count, sample_idx) in &unmatched[MAX_TRACKED_SPECIES..] {
                other_mutants_count += count;
                if other_mutants_sample.is_none() {
                    other_mutants_sample = Some(sample_idx);
                }
            }
            unmatched.truncate(MAX_TRACKED_SPECIES);
        }

        for (ptr, count, sample_idx) in unmatched {
            let cand_g = &world.cells[sample_idx].genome;
            if let Some((ei, _)) = self
                .species_entries
                .iter()
                .enumerate()
                .find(|(_, e)| e.species_id != 0 && is_same_species_cluster(&e.genome, cand_g))
            {
                self.species_index_map.insert(ptr, ei);
                let entry = &mut self.species_entries[ei];
                if entry.member_ptrs.len() < MAX_MEMBER_PTRS_PER_SPECIES {
                    entry.member_ptrs.insert(ptr);
                }
                entry.genome = Arc::clone(cand_g);
                entry.current_count += count;
                if entry.current_count > entry.peak_count {
                    entry.peak_count = entry.current_count;
                }
                continue;
            }

            let regular_count = self.species_entries.iter().filter(|e| e.species_id != 0).count();
            let evict_slot = if regular_count < MAX_TRACKED_SPECIES {
                None
            } else {
                self.species_entries
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| {
                        e.species_id != 0
                            && e.current_count == 0
                            && hl_ptr.map_or(true, |hp| !e.member_ptrs.contains(&hp))
                    })
                    .min_by(|(_, a), (_, b)| {
                        a.peak_count.cmp(&b.peak_count).then_with(|| {
                            a.first_seen_time
                                .partial_cmp(&b.first_seen_time)
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                    })
                    .map(|(i, _)| i)
                    .or_else(|| {
                        self.species_entries
                            .iter()
                            .enumerate()
                            .filter(|(_, e)| {
                                e.species_id != 0
                                    && e.current_count < count
                                    && hl_ptr.map_or(true, |hp| !e.member_ptrs.contains(&hp))
                            })
                            .min_by_key(|(_, e)| e.current_count)
                            .map(|(i, _)| i)
                    })
            };

            let g = Arc::clone(cand_g);
            let id = self.next_species_id;
            let color = g.modes[g.initial_mode.min(MAX_MODES - 1)].color;
            if let Some(ei) = evict_slot {
                self.next_species_id += 1;
                let old_ptrs = std::mem::take(&mut self.species_entries[ei].member_ptrs);
                for op in old_ptrs {
                    self.species_index_map.remove(&op);
                }
                let mut member_ptrs = HashSet::new();
                member_ptrs.insert(ptr);
                self.species_entries[ei] = SpeciesEntry {
                    species_id: id,
                    name: auto_species_name(id, &g),
                    color,
                    current_count: count,
                    peak_count: count,
                    first_seen_time: world.time,
                    genome: g,
                    member_ptrs,
                    history: VecDeque::with_capacity(SPECIES_HISTORY_CAP),
                };
                self.species_index_map.insert(ptr, ei);
            } else if regular_count < MAX_TRACKED_SPECIES {
                self.next_species_id += 1;
                let new_idx = self.species_entries.len();
                let mut member_ptrs = HashSet::new();
                member_ptrs.insert(ptr);
                self.species_entries.push(SpeciesEntry {
                    species_id: id,
                    name: auto_species_name(id, &g),
                    color,
                    current_count: count,
                    peak_count: count,
                    first_seen_time: world.time,
                    genome: g,
                    member_ptrs,
                    history: VecDeque::with_capacity(SPECIES_HISTORY_CAP),
                });
                self.species_index_map.insert(ptr, new_idx);
            } else {
                other_mutants_count += count;
                if other_mutants_sample.is_none() {
                    other_mutants_sample = Some(sample_idx);
                }
            }
        }

        if let Some(other_idx) = self.species_entries.iter().position(|e| e.species_id == 0) {
            let entry = &mut self.species_entries[other_idx];
            entry.current_count = other_mutants_count;
            if other_mutants_count > entry.peak_count {
                entry.peak_count = other_mutants_count;
            }
            if let Some(sidx) = other_mutants_sample {
                entry.genome = Arc::clone(&world.cells[sidx].genome);
            }
        } else if other_mutants_count > 0 {
            if let Some(sidx) = other_mutants_sample {
                self.species_entries.push(SpeciesEntry {
                    species_id: 0,
                    name: "Other Mutants (1-cell)".to_string(),
                    color: [0.62, 0.62, 0.62],
                    current_count: other_mutants_count,
                    peak_count: other_mutants_count,
                    first_seen_time: world.time,
                    genome: Arc::clone(&world.cells[sidx].genome),
                    member_ptrs: HashSet::new(),
                    history: VecDeque::with_capacity(SPECIES_HISTORY_CAP),
                });
            }
        }

        if self.species_index_map.len() > 2048 {
            self.species_index_map.clear();
            for (i, e) in self.species_entries.iter().enumerate() {
                if e.species_id == 0 { continue; }
                for &mp in &e.member_ptrs {
                    self.species_index_map.insert(mp, i);
                }
            }
        }
        self.species_tally = tally;

        if time_advanced {
            for entry in &mut self.species_entries {
                if entry.history.len() >= SPECIES_HISTORY_CAP { entry.history.pop_front(); }
                entry.history.push_back((world.time, entry.current_count));
            }
            self.species_last_sim_time = world.time;
        } else {
            for entry in &mut self.species_entries {
                if let Some(last) = entry.history.back_mut() {
                    if (last.0 - world.time).abs() < 1e-6 {
                        last.1 = entry.current_count;
                        continue;
                    }
                }
                if entry.history.len() >= SPECIES_HISTORY_CAP { entry.history.pop_front(); }
                entry.history.push_back((world.time, entry.current_count));
            }
        }
    }
    pub fn highlighted_species_ptrs(&self) -> Option<&HashSet<usize>> {
        let hl = self.highlighted_species_genome?;
        self.species_entries.iter().find(|e| e.member_ptrs.contains(&hl) || (Arc::as_ptr(&e.genome) as usize) == hl).map(|e| &e.member_ptrs)
    }

    pub fn active_challenge_def(&self) -> Option<&ChallengeDef> {
        self.active_challenge.and_then(|idx| self.challenges.get(idx))
    }

    pub fn is_challenge_active(&self) -> bool { self.active_challenge_def().is_some() }

    pub fn can_use_tool(&self, tool: MicTool) -> bool {
        let Some(ch) = self.active_challenge_def() else {
            return true;
        };
        let idx = match tool {
            MicTool::CellSynthesizer => 0,
            MicTool::OpticalTweezers => 1,
            MicTool::CellBoost => 2,
            MicTool::CellRemoval => 3,
            MicTool::CellDiagnostics => 4,
        };
        ch.spec.tools[idx]
    }

    pub fn active_challenge_max_removed(&self) -> Option<i32> {
        let ch = self.active_challenge_def()?;
        (ch.spec.remove_max >= 0).then_some(ch.spec.remove_max)
    }

    pub fn first_locked_gate_idx(&self) -> Option<usize> {
        self.challenges.iter().position(|c| {
            !c.completed
                && c.spec.has_xml_metadata
                && (!c.spec.unlocks.is_empty()
                    || c.spec.feature_unlock.is_some()
                    || matches!(c.spec.tut_idx, Some(0) | Some(1)))
        })
    }

    fn compute_challenge_allowed_types(&self, idx: usize) -> [bool; NUM_CELL_TYPES] {
        let Some(ch) = self.challenges.get(idx) else {
            return [true; NUM_CELL_TYPES];
        };
        if !ch.spec.has_xml_metadata {
            return [true; NUM_CELL_TYPES];
        }
        let mut allowed = [false; NUM_CELL_TYPES];
        for prev in &self.challenges[..idx] {
            for &ct in &prev.spec.unlocks {
                allowed[ct.idx()] = true;
            }
        }
        if allowed.iter().all(|&b| !b) {
            allowed[CellType::Photocyte.idx()] = true;
            allowed[CellType::Phagocyte.idx()] = true;
        }
        for (ci, &max_m) in ch.spec.max_type_modes.iter().enumerate() {
            if max_m == 0 {
                allowed[ci] = false;
            }
        }
        allowed
    }

    pub fn validate_genome_for_active_challenge(&self, genome: &Genome, world: &World) -> Result<(), String> {
        let Some(ch) = self.active_challenge_def() else { return Ok(()); };
        let mut visited = [false; MAX_MODES];
        let mut stack = vec![genome.initial_mode.min(MAX_MODES - 1)];
        let mut type_counts = [0i32; NUM_CELL_TYPES];
        while let Some(mi) = stack.pop() {
            if visited[mi] { continue; }
            visited[mi] = true;
            let m = &genome.modes[mi];
            let ct_idx = m.cell_type.idx();
            if ct_idx < NUM_CELL_TYPES {
                if !world.config.allowed_cell_types[ct_idx] {
                    return Err(format!("Blocked by {}: {} ({}) is disallowed", ch.spec.title, m.cell_type.name(), m.cell_type.abbr()));
                }
                type_counts[ct_idx] += 1;
                let max_m = ch.spec.max_type_modes[ct_idx];
                if max_m >= 0 && type_counts[ct_idx] > max_m {
                    return Err(format!(
                        "Blocked by {}: max {} {} mode(s) allowed",
                        ch.spec.title,
                        max_m,
                        m.cell_type.name()
                    ));
                }
            }
            if m.cell_type == CellType::Gamete {
                let cp = m.copy_from_mode.min(MAX_MODES - 1);
                if !visited[cp] { stack.push(cp); }
                continue;
            }
            if m.split_mass <= MAX_MASS {
                let c1 = m.child1_mode.min(MAX_MODES - 1);
                let c2 = m.child2_mode.min(MAX_MODES - 1);
                if !visited[c1] { stack.push(c1); }
                if !visited[c2] { stack.push(c2); }
            }
            if m.cell_type == CellType::Virocyte {
                let cp = m.copy_from_mode.min(MAX_MODES - 1);
                if !visited[cp] { stack.push(cp); }
            } else if m.cell_type == CellType::Stemocyte {
                let s1 = m.stem_path1_mode.min(MAX_MODES - 1);
                let s2 = m.stem_path2_mode.min(MAX_MODES - 1);
                if !visited[s1] { stack.push(s1); }
                if !visited[s2] { stack.push(s2); }
            }
        }
        Ok(())
    }

    pub fn try_place_challenge_cell(&mut self, world: &mut World, mx: f64, my: f64) -> bool {
        if let Some(ch) = self.active_challenge_def().cloned() {
            if self.challenge_failed.is_some() {
                self.set_toast("Challenge failed - click Restart to try again", true);
                return false;
            }
            if !self.can_use_tool(MicTool::CellSynthesizer) || ch.spec.place_cells == 0 {
                self.set_toast("Cell placement is disabled in this challenge", true);
                return false;
            }
            if ch.spec.place_cells > 0 && self.challenge_placed_cells >= ch.spec.place_cells as usize {
                self.set_toast(format!("Placement limit reached ({}/{} cells)", self.challenge_placed_cells, ch.spec.place_cells), true);
                return false;
            }
            if let Err(msg) = self.validate_genome_for_active_challenge(&world.working_genome, world) {
                self.set_toast(msg, true);
                return false;
            }
            let before = world.cells.len();
            world.spawn_active_preset(mx, my);
            world.split_occurred_since_poll = false;
            if world.cells.len() > before {
                for c in &mut world.cells[before..] {
                    c.tag = 1;
                }
                self.challenge_placed_cells += 1;
                return true;
            }
            push_audio_cue(AudioSlot::Invalid);
            return false;
        }
        let before = world.cells.len();
        world.spawn_active_preset(mx, my);
        world.split_occurred_since_poll = false;
        if world.cells.len() > before {
            true
        } else {
            push_audio_cue(AudioSlot::Invalid);
            false
        }
    }
    pub fn sanitize_working_genome_for_allowed(&mut self, world: &mut World) {
        let Some(first_allowed) = CellType::ALL.iter().enumerate().find(|(idx, _)| world.config.allowed_cell_types[*idx]).map(|(_, &ct)| ct) else { return; };
        let mut changed = false;
        let g = Arc::make_mut(&mut world.working_genome);
        for m in g.modes.iter_mut() {
            if !world.config.allowed_cell_types[m.cell_type.idx()] {
                m.cell_type = first_allowed;
                changed = true;
            }
        }
        if changed { self.preview_dirty = true; }
    }

    pub fn start_challenge_by_idx(&mut self, idx: usize, world: &mut World, out: &mut UiOutput) {
        let Some(ch) = self.challenges.get(idx).cloned() else { return; };
        self.active_challenge = Some(idx);
        self.challenge_just_completed = false;
        self.challenge_failed = None;
        self.challenge_placed_cells = 0;
        self.challenge_removed_cells = 0;
        self.challenge_satisfied_since = 0.0;
        self.challenge_counts = ChallengeCounts::default();
        self.challenge_hint_open = ch.spec.tut_idx.is_some();
        self.challenge_hint_idx = 0;
        self.challenge_obj_open = false;
        self.challenge_start_time = 0.0;
        self.selected_cell = None;
        self.reset_species_tracker();
        self.close_dropdown();
        self.app_state = AppState::Playing;
        self.play_tab = PlayTab::Microscope;
        self.temp_speed = TempSpeed::Freeze;
        self.mic_tool = if ch.spec.tools[0] {
            MicTool::CellSynthesizer
        } else if ch.spec.tools[1] {
            MicTool::OpticalTweezers
        } else if ch.spec.tools[2] {
            MicTool::CellBoost
        } else if ch.spec.tools[3] {
            MicTool::CellRemoval
        } else {
            MicTool::CellDiagnostics
        };
        self.micro_radiation = false;
        world.smart_evolution = false;
        world.set_preset(0);

        let allowed = self.compute_challenge_allowed_types(idx);
        let loaded_from_disk = find_challenge_substrate_path(&ch.spec.substrate_file)
            .map(|p| cell_lab_io::load_android_substrate(&p, world).is_ok())
            .unwrap_or(false);

        if loaded_from_disk {
            world.config.allowed_cell_types = allowed;
            self.challenge_start_time = world.time;
            self.challenge_satisfied_since = world.time;
            self.sanitize_working_genome_for_allowed(world);
            out.fit_camera_requested = true;
            self.preview_dirty = true;
            let place_msg = if ch.spec.place_cells < 0 {
                "Unlimited placements".to_string()
            } else {
                format!("Place up to {} cell(s)", ch.spec.place_cells)
            };
            let first_line = ch.spec.description.lines().next().unwrap_or("").trim();
            self.set_toast(format!("{}: {} | {}", ch.spec.title, place_msg, first_line), false);
        } else {
            let mut cfg = SubstrateConfig::default();
            cfg.allowed_cell_types = allowed;
            world.config.allowed_cell_types = allowed;
            self.sanitize_working_genome_for_allowed(world);
            out.reset_world_to_plate = Some((cfg, 800, 0, true));
            out.fit_camera_requested = true;
            self.preview_dirty = true;
            if ch.spec.tut_idx.is_none() && !ch.spec.substrate_file.is_empty() {
                self.set_toast(
                    format!("Substrate '{}' not found in ./assets/challenges/ - using default plate", ch.spec.substrate_file),
                    true,
                );
            }
        }
    }

    pub fn set_toast(&mut self, msg: impl Into<String>, is_error: bool) {
        if is_error {
            push_audio_cue(AudioSlot::Invalid);
        }
        self.status_toast = Some((msg.into(), is_error, 4.0));
    }

    pub fn drain_mod_toasts(&mut self) {
        for t in self.mod_manager.take_runtime_toasts() {
            self.set_toast(t.message, t.is_error);
        }
    }

    pub fn apply_mod_effects(&mut self, world: &mut World, fx: ModStepEffects) {
        world.apply_mod_effects(&fx);
        for t in fx.toasts {
            self.set_toast(t.message, t.is_error);
        }
        if let Some(outcome) = fx.challenge_outcome {
            if let Some(cidx) = self.active_challenge {
                match outcome {
                    ChallengeOutcome::Win => {
                        let won_info = self.challenges.get_mut(cidx).and_then(|ch_mut| {
                            if !ch_mut.completed {
                                ch_mut.completed = true;
                                Some((ch_mut.spec.id.clone(), ch_mut.spec.title.clone()))
                            } else {
                                None
                            }
                        });
                        if let Some((id, title)) = won_info {
                            self.completed_challenge_ids.insert(id);
                            save_completed_ids(&self.completed_challenge_ids);
                            self.challenge_just_completed = true;
                            self.challenge_failed = None;
                            push_audio_cue(AudioSlot::Win);
                            self.set_toast(format!("Challenge Completed: {}!", title), false);
                        }
                    }
                    ChallengeOutcome::Fail(reason) => {
                        if self.challenge_failed.is_none() {
                            self.challenge_failed = Some(reason.clone());
                            self.set_toast(format!("Challenge Failed: {}", reason), true);
                        }
                    }
                }
            }
        }
    }

    fn tick_and_draw_toast(&mut self, sw: f32, sh: f32) {
        let Some((msg, is_error, mut secs)) = self.status_toast.take() else { return; };
        secs -= get_frame_time();
        if secs <= 0.0 { return; }
        let alpha = (secs.min(0.8) / 0.8).clamp(0.0, 1.0);
        let tw = (measure_text(&msg, None, 15, 1.0).width + 28.0).min((sw - 40.0).max(160.0));
        let panel_off = self.active_side_panel_width();
        let tx = panel_off + ((sw - panel_off - tw) * 0.5).max(12.0);
        let ty = sh - 46.0;
        let bg = if is_error { Color::new(0.42, 0.12, 0.12, 0.94 * alpha) } else { Color::new(0.14, 0.28, 0.08, 0.94 * alpha) };
        let border = if is_error { Color::new(0.95, 0.35, 0.35, alpha) } else { Color::new(COL_HIGHLIGHT.r, COL_HIGHLIGHT.g, COL_HIGHLIGHT.b, alpha) };
        draw_rectangle(tx, ty, tw, 30.0, bg);
        draw_rectangle_lines(tx, ty, tw, 30.0, 1.5, border);
        draw_text(&msg, tx + 14.0, ty + 20.0, 15.0, Color::new(1.0, 1.0, 1.0, alpha));
        self.status_toast = Some((msg, is_error, secs));
    }

    fn seed_menu_dish(w: &mut World) {
        w.clear();
        w.seed_food(550);
        for k in 0..8 {
            let a = (k as f64) * std::f64::consts::TAU / 8.0;
            let r = DISH_RADIUS * 0.42;
            let genome = Arc::clone(&w.preset_genomes[k % 3]);
            w.spawn_genome_cell(a.cos() * r, a.sin() * r, a + 1.2, genome, DEFAULT_SPAWN_MASS);
        }
    }

    pub fn active_side_panel_width(&self) -> f32 {
        match self.app_state {
            AppState::Menu => 0.0,
            AppState::Playing => match self.play_tab {
                PlayTab::Substrate => SUBSTRATE_PANEL_W,
                PlayTab::Genome => GENOME_PANEL_W,
                PlayTab::Species => SPECIES_PANEL_W,
                PlayTab::Mods => MODS_PANEL_W,
                PlayTab::Microscope => 0.0,
            },
        }
    }

    pub fn save_settings(&mut self) {
        self.settings_save_pending = false;
        if let Err(e) = self.settings.save_to_disk() {
            self.set_toast(format!("Failed to save settings.toml: {}", e), true);
        }
    }

    pub fn toggle_fullscreen(&mut self) -> WindowAction {
        let next = !self.settings.fullscreen;
        self.settings.fullscreen = next;
        self.save_settings();
        if next {
            self.set_toast("Fullscreen: ON (F11)", false);
        } else {
            self.set_toast(
                format!("Windowed {}x{} (F11)", self.settings.window_width, self.settings.window_height),
                false,
            );
        }
        WindowAction::SetFullscreen(next)
    }

    pub fn mark_preview_dirty(&mut self) { self.preview_dirty = true; }

    pub fn close_dropdown(&mut self) {
        self.dropdown = ActiveDropdown::None;
        self.dropdown_anchor = Rect::new(0.0, 0.0, 0.0, 0.0);
    }

    fn open_dropdown(&mut self, dd: ActiveDropdown, anchor: Rect) {
        self.dropdown = dd;
        self.dropdown_anchor = anchor;
        self.active_slider = None;
    }

    pub fn is_modal_open(&self) -> bool { self.modal != ActiveModal::None }

    fn diagnostics_card_rect(&self, sw: f32, sh: f32) -> Rect {
        let card_x = self.active_side_panel_width() + 14.0;
        let card_w = 376.0_f32.min((sw - card_x - 14.0).max(240.0));
        let card_h = if self.selected_cell.is_some() { 244.0 } else { 64.0 };
        Rect::new(card_x, sh - card_h - 14.0, card_w, card_h)
    }

    pub fn blocks_world_pointer(&self, mouse_px: Vec2) -> bool {
        if self.dropdown != ActiveDropdown::None || self.modal != ActiveModal::None { return true; }
        if mouse_px.y <= TOP_BAR_H { return true; }
        let panel_w = self.active_side_panel_width();
        if panel_w > 0.0 && mouse_px.x <= panel_w { return true; }
        if self.mic_tool == MicTool::CellDiagnostics {
            let r = self.diagnostics_card_rect(screen_width(), screen_height());
            if point_in_rect(mouse_px, r.x, r.y, r.w, r.h) { return true; }
        }
        false
    }

    pub fn update_menu_simulation(&mut self, frame_dt: f32) {
        self.menu_accum += (frame_dt as f64).min(SPIRAL_CAP_DT);
        let mut steps = 0;
        while self.menu_accum >= FIXED_DT && steps < 4 {
            self.menu_world.step(FIXED_DT);
            self.menu_accum -= FIXED_DT;
            steps += 1;
        }
        if self.menu_world.cells.len() < 4 || self.menu_world.cells.len() > 210 {
            Self::seed_menu_dish(&mut self.menu_world);
        }
    }

    pub fn draw_menu(&mut self, renderer: &mut Renderer, world: &mut World) -> UiOutput {
        let mut out = UiOutput::default();
        let sw = screen_width();
        let sh = screen_height();
        let aspect = sw / sh.max(1.0);
        if !is_mouse_button_down(MouseButton::Left) {
            self.active_slider = None;
            if self.settings_save_pending {
                self.save_settings();
            }
        }
        let bg_enabled = self.modal == ActiveModal::None;
        if !bg_enabled { out.ui_consumed_mouse = true; out.ui_consumed_wheel = true; }

        clear_background(COL_BG);
        let cam_zoom = 1.15f32 / (DISH_RADIUS as f32).max(0.05);
        let menu_cam = Camera2D { target: Vec2::ZERO, zoom: vec2(cam_zoom / aspect, cam_zoom), ..Default::default() };
        set_camera(&menu_cam);
        let half_h = 1.0 / cam_zoom;
        let half_w = aspect / cam_zoom;
        renderer.set_visual_settings(self.settings.visual);
        renderer.sync_lighting_mod(self.mod_manager.active_lighting_shader());
        renderer.draw_world_highlighted_with_lighting(
            &self.menu_world,
            Some(&menu_cam),
            vec2(-half_w, -half_h),
            vec2(half_w, half_h),
            sw / (2.0 * half_w).max(1e-5),
            None,
            self.mod_manager.active_lighting(),
        );

        reset_ui_click_latch();
        set_default_camera();
        draw_rectangle(0.0, 0.0, sw, sh, Color::new(0.06, 0.06, 0.06, 0.62));

        let bar_h = 52.0;
        draw_rectangle(0.0, 0.0, sw, bar_h, COL_PANEL);
        draw_line(0.0, bar_h, sw, bar_h, 2.0, COL_BORDER);
        draw_text("CELL LAB", 20.0, 34.0, 26.0, COL_HIGHLIGHT);
        draw_text("LABORATORY", 136.0, 33.0, 15.0, COL_TEXT_DIM);

        let mut tx = (sw * 0.5 - 280.0).max(246.0);
        for (tab, label) in [
            (MenuTab::Experiments, "Experiments"),
            (MenuTab::Challenges, "Challenges"),
            (MenuTab::GeneBank, "Gene Bank"),
            (MenuTab::Mods, "Mods"),
        ] {
            let active = self.menu_tab == tab && self.modal == ActiveModal::None;
            if draw_tab_button(tx, 6.0, 128.0, bar_h - 8.0, label, active, bg_enabled) {
                self.menu_tab = tab;
                self.modal = ActiveModal::None;
            }
            tx += 136.0;
        }
        let settings_btn_en = bg_enabled || self.modal == ActiveModal::Settings;
        if draw_flat_button(sw - 212.0, 8.0, 94.0, 36.0, "Settings", self.modal == ActiveModal::Settings, false, settings_btn_en) {
            if self.modal == ActiveModal::Settings {
                if self.settings_save_pending { self.save_settings(); }
                self.modal = ActiveModal::None;
            } else {
                self.modal = ActiveModal::Settings;
            }
        }
        if draw_flat_button(sw - 110.0, 8.0, 92.0, 36.0, "Quit", false, true, bg_enabled) { out.should_quit = true; }

        let content_x = (sw * 0.5 - 440.0).max(24.0);
        let content_w = (sw - content_x * 2.0).clamp(520.0, 880.0);
        let content_y = bar_h + 26.0;
        let content_h = (sh - content_y - 26.0).max(320.0);
        draw_rectangle(content_x, content_y, content_w, content_h, COL_PANEL_GLASS);
        draw_rectangle_lines(content_x, content_y, content_w, content_h, 1.5, COL_BORDER);

        match self.menu_tab {
            MenuTab::Experiments => self.draw_experiments_tab(content_x, content_y, content_w, content_h, world, bg_enabled, &mut out),
            MenuTab::Challenges => self.draw_challenges_tab(content_x, content_y, content_w, content_h, world, bg_enabled, &mut out),
            MenuTab::GeneBank => self.draw_gene_bank_tab(content_x, content_y, content_w, content_h, world, bg_enabled, &mut out),
            MenuTab::Mods => self.draw_mods_menu_tab(content_x, content_y, content_w, content_h, world, bg_enabled, &mut out),
        }

        if self.modal == ActiveModal::NewPlate { self.draw_new_plate_modal(sw, sh, world, &mut out); }
        if self.modal == ActiveModal::Settings { self.draw_settings_panel(sw, sh, false, world, &mut out); }
        if self.modal == ActiveModal::About { self.draw_about_modal(sw, sh, world); }
        self.tick_and_draw_toast(sw, sh);
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_experiments_tab(&mut self, x: f32, y: f32, w: f32, h: f32, world: &mut World, enabled: bool, out: &mut UiOutput) {
        draw_text("Experimental Lab Plates", x + 20.0, y + 32.0, 22.0, COL_HIGHLIGHT);
        draw_line(x + 16.0, y + 44.0, x + w - 16.0, y + 44.0, 1.5, COL_BORDER);
        if draw_flat_button(x + w - 186.0, y + 10.0, 166.0, 28.0, "+ New Plate...", true, false, enabled) {
            self.modal = ActiveModal::NewPlate;
            self.plate_focus = PlateField::MaxCells;
        }
        let card_x = x + 20.0;
        let card_w = w - 40.0;
        let mut cy = y + 60.0;
        let experiments = [
            ("Resume Current Microscope Plate", "Return directly to your active Petri dish without resetting cells or settings.", None::<(usize, usize, f64, usize)>),
        ];
        for (idx, (title, desc, cfg_opt)) in experiments.iter().enumerate() {
            if cy + 68.0 > y + h - 46.0 { break; }
            let hovered = enabled && point_in_rect(mouse_position().into(), card_x, cy, card_w, 64.0);
            draw_rectangle(card_x, cy, card_w, 64.0, if hovered { Color::new(0.24, 0.25, 0.24, 1.0) } else { Color::new(0.16, 0.16, 0.16, 1.0) });
            draw_rectangle_lines(card_x, cy, card_w, 64.0, 1.0, if hovered { COL_HIGHLIGHT } else { COL_BORDER });
            draw_text(title, card_x + 14.0, cy + 25.0, 19.0, if idx == 0 { COL_HIGHLIGHT } else { COL_TEXT });
            draw_text(desc, card_x + 14.0, cy + 47.0, 15.0, COL_TEXT_DIM);
            let btn_lbl = if idx == 0 { "Open" } else { "Launch" };
            let card_clicked = draw_flat_button(card_x + card_w - 114.0, cy + 16.0, 98.0, 32.0, btn_lbl, idx == 0, false, enabled)
                || (if hovered && take_ui_left_click() { push_audio_cue(AudioSlot::Button); true } else { false });
            if card_clicked
            {
                self.active_challenge = None;
                self.challenge_just_completed = false;
                self.challenge_failed = None;
                self.challenge_hint_open = false;
                self.challenge_obj_open = false;
                self.selected_cell = None;
                self.close_dropdown();
                self.app_state = AppState::Playing;
                self.play_tab = PlayTab::Microscope;
                if let Some((preset, food_cnt, mult, max_cells)) = cfg_opt {
                    let mut cfg = SubstrateConfig::default();
                    cfg.max_cells = *max_cells;
                    cfg.dish_radius = DISH_RADIUS * *mult;
                    world.set_preset(*preset);
                    self.reset_species_tracker();
                    out.reset_world_to_plate = Some((cfg, *food_cnt, 1, true));
                    out.fit_camera_requested = true;
                }
                self.preview_dirty = true;
            }
            cy += 74.0;
        }
        draw_text("Tip: Use '+ New Plate...' to configure Max Cells, Max Food, and Dish Diameter Multiplier up to 10x.", x + 20.0, y + h - 16.0, 15.0, COL_GREEN_TEXT);
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_challenges_tab(&mut self, x: f32, y: f32, w: f32, h: f32, world: &mut World, enabled: bool, out: &mut UiOutput) {
        let done_cnt = self.challenges.iter().filter(|c| c.completed).count();
        draw_text(
            &format!("Cell Lab Campaign  ({} / {} completed)", done_cnt, self.challenges.len()),
            x + 20.0,
            y + 30.0,
            20.0,
            COL_HIGHLIGHT,
        );
        if let Some(v) = draw_checkbox_clipped(
            x + w - 214.0,
            y + 10.0,
            200.0,
            "Unlock All Challenges",
            self.settings.unlock_all_challenges,
            y,
            y + 44.0,
            enabled,
        ) {
            self.settings.unlock_all_challenges = v;
            self.settings_save_pending = true;
        }
        draw_line(x + 16.0, y + 44.0, x + w - 16.0, y + 44.0, 1.5, COL_BORDER);

        let body_top = if !self.levels_xml_loaded {
            draw_rectangle(x + 20.0, y + 50.0, w - 40.0, 26.0, Color::new(0.36, 0.22, 0.06, 0.95));
            draw_rectangle_lines(x + 20.0, y + 50.0, w - 40.0, 26.0, 1.0, COL_HIGHLIGHT);
            draw_text(
                "Note: copy levels.xml into ./assets/challenges/levels.xml for exact win limits & unlocks.",
                x + 28.0,
                y + 68.0,
                13.5,
                COL_HIGHLIGHT,
            );
            y + 82.0
        } else {
            y + 54.0
        };
        let body_bot = y + h - 16.0;
        let card_x = x + 20.0;
        let card_w = w - 42.0;
        let card_h = 84.0;
        let step_h = card_h + 8.0;
        let max_scroll = ((self.challenges.len() as f32) * step_h - (body_bot - body_top)).max(0.0);
        if enabled && point_in_rect(mouse_position().into(), x, body_top, w, body_bot - body_top) {
            let (_, wy) = mouse_wheel();
            self.challenges_scroll = (self.challenges_scroll - wheel_delta(wy)).clamp(0.0, max_scroll);
        }
        self.challenges_scroll = self.challenges_scroll.clamp(0.0, max_scroll);

        let gate_idx = self.first_locked_gate_idx();
        let gate_num = gate_idx
            .and_then(|gi| self.challenges.get(gi))
            .and_then(|c| c.spec.display_number);

        let mut start_req: Option<usize> = None;
        let mut locked_toast: Option<String> = None;

        push_scissor_rect(x + 12.0, body_top, w - 20.0, (body_bot - body_top).max(0.0));
        for idx in 0..self.challenges.len() {
            let cy = body_top + (idx as f32) * step_h - self.challenges_scroll;
            if cy + card_h < body_top - 4.0 || cy > body_bot + 4.0 { continue; }
            let ch = &self.challenges[idx];
            let unlocked = self.settings.unlock_all_challenges || gate_idx.map_or(true, |g| idx <= g);
            let hovered = enabled && point_in_rect(mouse_position().into(), card_x, cy, card_w, card_h);
            let bg = if !unlocked {
                Color::new(0.13, 0.13, 0.13, 1.0)
            } else if hovered {
                Color::new(0.24, 0.25, 0.24, 1.0)
            } else {
                Color::new(0.16, 0.16, 0.16, 1.0)
            };
            let border = if ch.completed {
                COL_HIGHLIGHT
            } else if !unlocked {
                COL_DISABLED_BORDER
            } else {
                COL_BORDER
            };
            draw_rectangle(card_x, cy, card_w, card_h, bg);
            draw_rectangle_lines(card_x, cy, card_w, card_h, 1.0, border);

            let num_prefix = match ch.spec.display_number {
                Some(n) => format!("{}: ", n),
                None => String::new(),
            };
            let status = if ch.completed {
                "[DONE] "
            } else if !unlocked {
                "[LOCKED] "
            } else {
                ""
            };
            let title_col = if ch.completed {
                COL_HIGHLIGHT
            } else if !unlocked {
                Color::new(0.55, 0.55, 0.55, 1.0)
            } else {
                COL_TEXT
            };
            let title_line = truncate_text_to_width(
                &format!("{}{}{}  ({})", status, num_prefix, ch.spec.title, ch.spec.difficulty_label()),
                16,
                card_w - 134.0,
            );
            draw_text(&title_line, card_x + 12.0, cy + 22.0, 16.0, title_col);

            let first_line = ch.spec.description.replace('\n', " ");
            let desc_short = truncate_text_to_width(&first_line, 13, card_w - 134.0);
            draw_text(&desc_short, card_x + 12.0, cy + 44.0, 13.5, if unlocked { COL_TEXT_DIM } else { Color::new(0.45, 0.45, 0.45, 1.0) });

            let mut meta_parts = Vec::new();
            if !unlocked {
                if let Some(gn) = gate_num {
                    meta_parts.push(format!("Finish Challenge {} first", gn));
                } else {
                    meta_parts.push("Complete earlier prerequisite".to_string());
                }
            } else {
                if !ch.spec.unlocks.is_empty() {
                    let names: Vec<&str> = ch.spec.unlocks.iter().map(|ct| ct.name()).collect();
                    meta_parts.push(format!("Unlocks: {}", names.join(", ")));
                }
                if let Some(feat) = ch.spec.feature_unlock {
                    let fname = match feat {
                        0 => "more substrate params",
                        1 => "more genome params",
                        _ => "programmable genome params",
                    };
                    meta_parts.push(format!("Feature: {}", fname));
                }
                if meta_parts.is_empty() {
                    if !ch.spec.substrate_file.is_empty() {
                        meta_parts.push(ch.spec.substrate_file.clone());
                    }
                    let hcnt = ch.spec.hint_cards().len();
                    if hcnt > 0 {
                        meta_parts.push(format!("{} hint(s)", hcnt));
                    }
                }
            }
            let meta_line = truncate_text_to_width(&meta_parts.join("  |  "), 13, card_w - 134.0);
            draw_text(&meta_line, card_x + 12.0, cy + 68.0, 13.0, if unlocked { COL_GREEN_TEXT } else { Color::new(0.75, 0.36, 0.36, 1.0) });

            let btn_lbl = if unlocked { "Start" } else { "Locked" };
            let btn_en = enabled && cy >= body_top && cy + card_h <= body_bot;
            if draw_flat_button_muted(card_x + card_w - 110.0, cy + 26.0, 96.0, 32.0, btn_lbl, false, false, btn_en, !unlocked) {
                start_req = Some(idx);
            } else if !unlocked && hovered && take_ui_left_click() {
                locked_toast = Some(match gate_num {
                    Some(gn) => format!("Finish Challenge {} first (or check Unlock All Challenges)", gn),
                    None => "Challenge locked - enable Unlock All Challenges to test".to_string(),
                });
            }
        }
        clear_scissor_rect();
        draw_scrollbar(x + w - 10.0, body_top, body_bot - body_top, self.challenges_scroll, max_scroll);

        if let Some(msg) = locked_toast {
            self.set_toast(msg, true);
        }
        if let Some(idx) = start_req {
            self.start_challenge_by_idx(idx, world, out);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_gene_bank_tab(&mut self, x: f32, y: f32, w: f32, h: f32, world: &mut World, enabled: bool, out: &mut UiOutput) {
        draw_text("Gene Bank", x + 20.0, y + 32.0, 22.0, COL_HIGHLIGHT);
        draw_text("Saved .genome files (./saves/genomes/)", x + 140.0, y + 30.0, 14.0, COL_TEXT_DIM);
        if draw_flat_button(x + w - 170.0, y + 10.0, 150.0, 28.0, "Import .genome", true, false, enabled) {
            if let Some(path) = pick_file_guarded("Cell Lab Genome", &["genome"]) {
                match cell_lab_io::load_android_genome(&path) {
                    Ok(genome) => {
                        if let Err(msg) = self.validate_genome_for_active_challenge(&genome, world) {
                            self.set_toast(msg, true);
                        } else {
                            let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("Imported Genome").to_string();
                            let init_m = genome.initial_mode.min(MAX_MODES - 1);
                            self.gene_bank.push(GeneBankEntry { name: name.clone(), summary: "Imported Android .genome file", genome: genome.clone() });
                            world.load_working_genome(Arc::new(genome));
                            self.edit_mode = init_m;
                            self.preview_dirty = true;
                            self.set_toast(format!("Imported genome: {}", name), false);
                        }
                    }
                    Err(e) => self.set_toast(format!("Import failed: {}", e), true),
                }
            }
        }
        draw_line(x + 16.0, y + 44.0, x + w - 16.0, y + 44.0, 1.5, COL_BORDER);
        let body_top = y + 54.0;
        let body_bot = y + h - 16.0;
        let card_x = x + 20.0;
        let card_w = w - 42.0;
        let card_h = 60.0;
        let step_h = 68.0;
        let max_scroll = ((self.gene_bank.len() as f32) * step_h - (body_bot - body_top)).max(0.0);
        if enabled && point_in_rect(mouse_position().into(), x, body_top, w, body_bot - body_top) {
            let (_, wy) = mouse_wheel();
            self.gene_bank_scroll = (self.gene_bank_scroll - wheel_delta(wy)).clamp(0.0, max_scroll);
        }
        self.gene_bank_scroll = self.gene_bank_scroll.clamp(0.0, max_scroll);
        if self.gene_bank.is_empty() {
            draw_text("No saved genomes yet.", card_x + 8.0, body_top + 28.0, 18.0, COL_TEXT_DIM);
            draw_text("Save genomes from the Genome Editor, Species Tracker, or click 'Import .genome' above.", card_x + 8.0, body_top + 54.0, 14.0, COL_TEXT_DIM);
        }
        for idx in 0..self.gene_bank.len() {
            let cy = body_top + (idx as f32) * step_h - self.gene_bank_scroll;
            if cy < body_top - 4.0 || cy + card_h > body_bot + 4.0 { continue; }
            let entry = self.gene_bank[idx].clone();
            let m0 = entry.genome.modes[entry.genome.initial_mode.min(MAX_MODES - 1)];
            draw_rectangle(card_x, cy, card_w, card_h, Color::new(0.16, 0.16, 0.16, 1.0));
            draw_rectangle_lines(card_x, cy, card_w, card_h, 1.0, COL_BORDER);
            draw_circle(card_x + 26.0, cy + 30.0, 14.0, Color::new(m0.color[0], m0.color[1], m0.color[2], 0.9));
            draw_circle_lines(card_x + 26.0, cy + 30.0, 14.0, 2.0, Color::new(m0.color[0] * 0.5, m0.color[1] * 0.5, m0.color[2] * 0.5, 1.0));
            draw_text(&entry.name, card_x + 54.0, cy + 24.0, 18.0, COL_TEXT);
            draw_text(entry.summary, card_x + 54.0, cy + 46.0, 14.0, COL_TEXT_DIM);
            if draw_flat_button(card_x + card_w - 318.0, cy + 14.0, 80.0, 32.0, "Export", false, false, enabled) {
                let default_name = format!("{}.genome", cell_lab_io::sanitize_filename(&entry.name));
                if let Some(path) = save_file_guarded("Cell Lab Genome", &["genome"], &default_name) {
                    match cell_lab_io::save_android_genome(&path, &entry.genome) {
                        Ok(()) => {
                            push_audio_cue(AudioSlot::Save);
                            self.set_toast(format!("Exported {}", default_name), false);
                        }
                        Err(e) => self.set_toast(format!("Export failed: {}", e), true),
                    }
                }
            }
            if draw_flat_button(card_x + card_w - 230.0, cy + 14.0, 102.0, 32.0, "Edit DNA", false, false, enabled) {
                if let Err(msg) = self.validate_genome_for_active_challenge(&entry.genome, world) {
                    self.set_toast(msg, true);
                } else {
                    let new_genome = Arc::new(entry.genome.clone());
                    let init_m = new_genome.initial_mode.min(MAX_MODES - 1);
                    world.load_working_genome(new_genome);
                    if self.is_challenge_active() {
                        self.sanitize_working_genome_for_allowed(world);
                    }
                    self.edit_mode = init_m;
                    self.close_dropdown();
                    self.preview_dirty = true;
                    self.app_state = AppState::Playing;
                    self.play_tab = PlayTab::Genome;
                }
            }
            if draw_flat_button(card_x + card_w - 118.0, cy + 14.0, 102.0, 32.0, "Launch", true, false, enabled) {
                let new_genome = Arc::new(entry.genome.clone());
                let init_m = new_genome.initial_mode.min(MAX_MODES - 1);
                world.load_working_genome(new_genome);
                self.edit_mode = init_m;
                self.close_dropdown();
                self.preview_dirty = true;
                self.active_challenge = None;
                self.reset_species_tracker();
                self.app_state = AppState::Playing;
                self.play_tab = PlayTab::Microscope;
                out.reset_world_to_plate = Some((SubstrateConfig::default(), 800, 1, true));
                out.fit_camera_requested = true;
            }
        }
        draw_scrollbar(x + w - 10.0, body_top, body_bot - body_top, self.gene_bank_scroll, max_scroll);
    }

    fn draw_new_plate_modal(&mut self, sw: f32, sh: f32, _world: &mut World, out: &mut UiOutput) {
        draw_rectangle(0.0, 0.0, sw, sh, Color::new(0.0, 0.0, 0.0, 0.65));
        let (mw, mh) = (460.0, 390.0);
        let (mx, my) = ((sw - mw) * 0.5, (sh - mh) * 0.5);
        draw_rectangle(mx, my, mw, mh, COL_PANEL);
        draw_rectangle_lines(mx, my, mw, mh, 2.0, COL_BORDER);
        draw_text("New Plate", mx + 18.0, my + 30.0, 22.0, COL_HIGHLIGHT);
        draw_line(mx + 12.0, my + 42.0, mx + mw - 12.0, my + 42.0, 1.5, COL_BORDER);
        draw_text("Configure cell limits and dish scale (up to 10.0x radius / 100x area):", mx + 18.0, my + 66.0, 15.0, COL_TEXT_DIM);

        if is_key_pressed(KeyCode::Escape) { self.modal = ActiveModal::None; return; }
        if is_key_pressed(KeyCode::Tab) {
            self.plate_focus = match self.plate_focus {
                PlateField::MaxCells => PlateField::MaxFood,
                PlateField::MaxFood => PlateField::DiameterMult,
                PlateField::DiameterMult => PlateField::MaxCells,
            };
        }
        while let Some(ch) = get_char_pressed() {
            let target = match self.plate_focus {
                PlateField::MaxCells => &mut self.plate_cells_str,
                PlateField::MaxFood => &mut self.plate_food_str,
                PlateField::DiameterMult => &mut self.plate_mult_str,
            };
            if (ch.is_ascii_digit() || (ch == '.' && self.plate_focus == PlateField::DiameterMult && !target.contains('.'))) && target.len() < 8 {
                target.push(ch);
            }
        }
        if is_key_pressed(KeyCode::Backspace) {
            match self.plate_focus {
                PlateField::MaxCells => { self.plate_cells_str.pop(); }
                PlateField::MaxFood => { self.plate_food_str.pop(); }
                PlateField::DiameterMult => { self.plate_mult_str.pop(); }
            }
        }
        let mut fy = my + 86.0;
        draw_text("Maximum cell count:", mx + 18.0, fy + 20.0, 16.0, COL_TEXT);
        if draw_text_field(mx + 220.0, fy, 132.0, 28.0, &self.plate_cells_str, self.plate_focus == PlateField::MaxCells, true) { self.plate_focus = PlateField::MaxCells; }
        if draw_flat_button(mx + 358.0, fy, 38.0, 28.0, "-", false, false, true) { self.plate_cells_str = self.plate_cells_str.parse::<usize>().unwrap_or(MAX_CELLS).saturating_sub(500).max(100).to_string(); }
        if draw_flat_button(mx + 400.0, fy, 38.0, 28.0, "+", false, false, true) { self.plate_cells_str = (self.plate_cells_str.parse::<usize>().unwrap_or(MAX_CELLS) + 500).min(100_000).to_string(); }
        fy += 46.0;
        draw_text("Maximum food count:", mx + 18.0, fy + 20.0, 16.0, COL_TEXT);
        if draw_text_field(mx + 220.0, fy, 132.0, 28.0, &self.plate_food_str, self.plate_focus == PlateField::MaxFood, true) { self.plate_focus = PlateField::MaxFood; }
        if draw_flat_button(mx + 358.0, fy, 38.0, 28.0, "-", false, false, true) { self.plate_food_str = self.plate_food_str.parse::<usize>().unwrap_or(MAX_FOODS).saturating_sub(500).max(50).to_string(); }
        if draw_flat_button(mx + 400.0, fy, 38.0, 28.0, "+", false, false, true) { self.plate_food_str = (self.plate_food_str.parse::<usize>().unwrap_or(MAX_FOODS) + 500).min(100_000).to_string(); }
        fy += 46.0;
        draw_text("Dish diameter multiplier:", mx + 18.0, fy + 20.0, 16.0, COL_TEXT);
        if draw_text_field(mx + 220.0, fy, 132.0, 28.0, &self.plate_mult_str, self.plate_focus == PlateField::DiameterMult, true) { self.plate_focus = PlateField::DiameterMult; }
        if draw_flat_button(mx + 358.0, fy, 38.0, 28.0, "-", false, false, true) { self.plate_mult_str = format!("{:.1}", (self.plate_mult_str.parse::<f64>().unwrap_or(1.0) - 0.5).clamp(0.5, 10.0)); }
        if draw_flat_button(mx + 400.0, fy, 38.0, 28.0, "+", false, false, true) { self.plate_mult_str = format!("{:.1}", (self.plate_mult_str.parse::<f64>().unwrap_or(1.0) + 0.5).clamp(0.5, 10.0)); }
        let mult = self.plate_mult_str.parse::<f64>().unwrap_or(1.0).clamp(0.5, 10.0);
        draw_text(&format!("Scale: {:.1}x radius  ({:.1}x area, {:.2} mm)", mult, mult * mult, DISH_RADIUS * 2.0 * mult * 10.0), mx + 18.0, fy + 52.0, 15.0, COL_GREEN_TEXT);
        fy += 70.0;
        for (i, (lbl, m_val)) in [("1.0x", 1.0), ("2.0x", 2.0), ("5.0x", 5.0), ("10.0x", 10.0)].iter().enumerate() {
            if draw_flat_button(mx + 18.0 + (i as f32) * 106.0, fy, 98.0, 26.0, lbl, (mult - m_val).abs() < 0.05, false, true) {
                self.plate_mult_str = format!("{:.1}", m_val);
            }
        }
        if draw_flat_button(mx + mw - 220.0, my + mh - 48.0, 96.0, 32.0, "Cancel", false, false, true) { self.modal = ActiveModal::None; }
        if draw_flat_button(mx + mw - 114.0, my + mh - 48.0, 96.0, 32.0, "Start", true, false, true) {
            let max_cells = self.plate_cells_str.parse::<usize>().unwrap_or(MAX_CELLS).clamp(10, 100_000);
            let max_foods = self.plate_food_str.parse::<usize>().unwrap_or(MAX_FOODS).clamp(0, 100_000);
            let dish_mult = self.plate_mult_str.parse::<f64>().unwrap_or(1.0).clamp(0.5, 10.0);
            let mut cfg = SubstrateConfig::default();
            cfg.max_cells = max_cells;
            cfg.max_foods = max_foods;
            cfg.dish_radius = DISH_RADIUS * dish_mult;
            self.active_challenge = None;
            self.challenge_just_completed = false;
            self.selected_cell = None;
            self.reset_species_tracker();
            self.modal = ActiveModal::None;
            self.close_dropdown();
            self.app_state = AppState::Playing;
            self.play_tab = PlayTab::Microscope;
            out.reset_world_to_plate = Some((cfg, ((800.0 * dish_mult * dish_mult) as usize).min(max_foods), 1, false));
            out.fit_camera_requested = true;
            self.preview_dirty = true;
        }
    }

    pub fn draw_playing_ui(&mut self, renderer: &mut Renderer, world: &mut World, visible_cells: usize) -> UiOutput {
        let mut out = UiOutput::default();
        let (sw, sh) = (screen_width(), screen_height());
        let mouse: Vec2 = mouse_position().into();
        if !is_mouse_button_down(MouseButton::Left) {
            self.active_slider = None;
            if self.settings_save_pending {
                self.save_settings();
            }
        }
        if self.is_challenge_active() && world.smart_evolution { world.smart_evolution = false; }

        if let Some(cidx) = self.active_challenge {
            if let Some(ch) = self.challenges.get(cidx).cloned() {
                let (limits_ok, counts) = evaluate_challenge_goal(&ch.spec, &world.cells, world.time);
                self.challenge_counts = counts;
                if !limits_ok {
                    self.challenge_satisfied_since = world.time;
                }
                let held_secs = (world.time - self.challenge_satisfied_since).max(0.0);
                let goal_met = limits_ok && (ch.spec.win_time <= 0.0 || held_secs >= ch.spec.win_time);
                if goal_met && self.challenge_failed.is_none() {
                    if let Some(ch_mut) = self.challenges.get_mut(cidx) {
                        if !ch_mut.completed {
                            ch_mut.completed = true;
                            self.completed_challenge_ids.insert(ch.spec.id.clone());
                            save_completed_ids(&self.completed_challenge_ids);
                            self.challenge_just_completed = true;
                            push_audio_cue(AudioSlot::Win);
                            self.set_toast(format!("Challenge Completed: {}!", ch.spec.title), false);
                        }
                    }
                } else if !ch.completed && self.challenge_failed.is_none() && ch.spec.tut_idx.is_none() {
                    if ch.spec.max_time >= 0.0 && world.time > ch.spec.max_time {
                        self.challenge_failed = Some(format!("Time limit exceeded ({:.0} h)", ch.spec.max_time));
                        self.set_toast(format!("Challenge Failed: Time limit ({:.0} h) exceeded!", ch.spec.max_time), true);
                    } else if !limits_ok
                        && ch.spec.place_cells >= 0
                        && self.challenge_placed_cells >= ch.spec.place_cells as usize
                        && world.cells.is_empty()
                    {
                        self.challenge_failed = Some("All cells died".to_string());
                        self.set_toast("Challenge Failed: All cells died! Click Restart.", true);
                    }
                }
            }
        }
        if self.selected_cell.is_some() && world.cell_index_by_id_cached(&mut self.selected_cell).is_none() {
            self.selected_cell = None;
            push_audio_cue(AudioSlot::DeselectCell);
        }

        reset_ui_click_latch();
        let modal_open = self.modal != ActiveModal::None;
        let mut dd_was_open = self.dropdown != ActiveDropdown::None;
        let (_, wheel_y) = mouse_wheel();
        if dd_was_open && !modal_open {
            if is_key_pressed(KeyCode::Escape) || (wheel_y != 0.0 && self.dropdown != ActiveDropdown::GenomeLoadBank) {
                self.close_dropdown();
                dd_was_open = false;
                out.ui_consumed_mouse = true;
                out.ui_consumed_wheel = true;
            }
        }

        let dd_rect_before = if dd_was_open { self.active_dropdown_rect(world, sw, sh) } else { None };
        let panel_w = self.active_side_panel_width();
        if mouse.y <= TOP_BAR_H || (panel_w > 0.0 && mouse.x <= panel_w) || dd_was_open || modal_open {
            out.ui_consumed_mouse = true;
            out.ui_consumed_wheel = true;
        }

        let widgets_enabled = !dd_was_open && !modal_open;
        let mut dd_opened_this_frame = false;
        match self.play_tab {
            PlayTab::Substrate => self.draw_substrate_panel(world, sh, widgets_enabled, &mut out),
            PlayTab::Genome => if self.draw_genome_panel(renderer, world, sh, widgets_enabled, &mut out) { dd_opened_this_frame = true; },
            PlayTab::Species => self.draw_species_panel(world, sh, widgets_enabled),
            PlayTab::Mods => self.draw_mods_side_panel(sh, world, widgets_enabled, &mut out),
            PlayTab::Microscope => {}
        }

        let (mut bottom_overlay_right, mut bottom_overlay_h) = (0.0f32, 0.0f32);
        if self.mic_tool == MicTool::CellDiagnostics {
            let r = self.diagnostics_card_rect(sw, sh);
            bottom_overlay_right = r.x + r.w;
            bottom_overlay_h = r.h;
            if point_in_rect(mouse, r.x, r.y, r.w, r.h) { out.ui_consumed_mouse = true; }
            self.draw_diagnostics_card(r.x, r.y, r.w, r.h, world, widgets_enabled, &mut out);
        } else if self.play_tab == PlayTab::Microscope {
            let hint_text = format!("{}: {}", self.mic_tool.label(), self.mic_tool.hint());
            let hint_w = (measure_text(&hint_text, None, 14, 1.0).width + 20.0).min((sw - 28.0).max(160.0));
            let hint_x = self.active_side_panel_width() + 14.0;
            bottom_overlay_right = hint_x + hint_w;
            bottom_overlay_h = 24.0;
            draw_rectangle(hint_x, sh - 34.0, hint_w, 24.0, Color::new(0.12, 0.12, 0.12, 0.76));
            draw_rectangle_lines(hint_x, sh - 34.0, hint_w, 24.0, 1.0, COL_DISABLED_BORDER);
            draw_text(&hint_text, hint_x + 10.0, sh - 17.0, 14.0, COL_TEXT_DIM);
        }

        if let Some(cidx) = self.active_challenge {
            if let Some(ch) = self.challenges.get(cidx).cloned() {
                let hints = ch.spec.hint_cards();
                let (bw, bh) = (416.0_f32.min((sw - 28.0).max(260.0)), 88.0);
                let bx = sw - bw - 14.0;
                let by = if bottom_overlay_right + 12.0 > bx { sh - bh - bottom_overlay_h - 24.0 } else { sh - bh - 14.0 };
                if point_in_rect(mouse, bx, by, bw, bh) { out.ui_consumed_mouse = true; }
                draw_rectangle(bx, by, bw, bh, Color::new(0.13, 0.14, 0.15, 0.92));
                let border_col = if self.challenge_failed.is_some() { Color::new(0.90, 0.30, 0.30, 1.0) } else if ch.completed { COL_HIGHLIGHT } else { COL_BORDER };
                draw_rectangle_lines(bx, by, bw, bh, 1.5, border_col);

                let (prefix, title_col) = if self.challenge_failed.is_some() {
                    ("FAILED: ", Color::new(0.95, 0.38, 0.38, 1.0))
                } else if ch.completed {
                    ("COMPLETED: ", COL_HIGHLIGHT)
                } else if ch.spec.tut_idx.is_some() {
                    ("Tutorial: ", COL_GREEN_TEXT)
                } else {
                    ("Challenge: ", COL_GREEN_TEXT)
                };
                let full_t = match ch.spec.display_number {
                    Some(n) => format!("{}{}: {}", prefix, n, ch.spec.title),
                    None => format!("{}{}", prefix, ch.spec.title),
                };
                draw_text(&truncate_text_to_width(&full_t, 15, bw - 20.0), bx + 10.0, by + 20.0, 15.0, title_col);

                let cnt = self.challenge_counts;
                let summary_line = if ch.spec.total_cells_min >= 0 {
                    format!("Total: {}/{} | You: {} | Placed: {}", cnt.total, ch.spec.total_cells_min, cnt.user, self.challenge_placed_cells)
                } else if ch.spec.user_cells_min >= 0 {
                    format!("Your cells: {}/{} | Total: {}", cnt.user, ch.spec.user_cells_min, cnt.total)
                } else if ch.spec.level_cells_max >= 0 {
                    format!("Initial left: {}/{} | You: {}", cnt.initial + cnt.infected_initial, ch.spec.level_cells_max, cnt.user)
                } else if ch.spec.red_level_cells_min >= 0 || ch.spec.yellow_level_cells_min >= 0 {
                    format!("Red: {} | Yellow: {} | Total: {}", cnt.red_initial, cnt.yellow_initial, cnt.total)
                } else if ch.spec.red_level_cells_max >= 0 {
                    format!("Red left: {}/{} | Total: {}", cnt.red_initial, ch.spec.red_level_cells_max, cnt.total)
                } else if ch.spec.infected_level_cells_min >= 0 {
                    format!("Infected: {}/{} | Total: {}", cnt.infected_initial, ch.spec.infected_level_cells_min, cnt.total)
                } else if ch.spec.hybrid_cells_min >= 0 {
                    format!("Hybrids: {}/{} | Total: {}", cnt.hybrid, ch.spec.hybrid_cells_min, cnt.total)
                } else {
                    format!("Cells: {} (You: {}, Init: {})", cnt.total, cnt.user, cnt.initial)
                };
                draw_text(&truncate_text_to_width(&summary_line, 14, bw - 20.0), bx + 10.0, by + 40.0, 14.0, COL_TEXT);

                let time_txt = if ch.spec.max_time >= 0.0 {
                    format!("Time: {:.1}/{:.0} h", world.time, ch.spec.max_time)
                } else if ch.spec.win_time > 0.0 {
                    let hold = (world.time - self.challenge_satisfied_since).max(0.0);
                    format!("Hold: {:.1}/{:.0} h", hold, ch.spec.win_time)
                } else {
                    format!("Time: {:.1} h", world.time)
                };
                draw_text(&time_txt, bx + 10.0, by + 72.0, 13.0, COL_TEXT_DIM);

                // Buttons: Objective | Hint | Restart
                if draw_flat_button(bx + bw - 266.0, by + 56.0, 82.0, 24.0, "Objective", self.challenge_obj_open, false, widgets_enabled) {
                    self.challenge_obj_open = !self.challenge_obj_open;
                    if self.challenge_obj_open { self.challenge_hint_open = false; }
                }
                let has_hints = !hints.is_empty();
                let hint_lbl = if has_hints {
                    format!("Hint ({}/{})", self.challenge_hint_idx.min(hints.len() - 1) + 1, hints.len())
                } else {
                    "No Hints".to_string()
                };
                if draw_flat_button_muted(bx + bw - 178.0, by + 56.0, 96.0, 24.0, &hint_lbl, self.challenge_hint_open, false, widgets_enabled && has_hints, !has_hints) {
                    if !self.challenge_hint_open {
                        self.challenge_hint_open = true;
                        self.challenge_obj_open = false;
                        self.challenge_hint_idx = self.challenge_hint_idx.min(hints.len() - 1);
                        push_audio_cue(AudioSlot::TutGood);
                    } else if hints.len() > 1 {
                        self.challenge_hint_idx = (self.challenge_hint_idx + 1) % hints.len();
                        push_audio_cue(AudioSlot::TutGood);
                    } else {
                        self.challenge_hint_open = false;
                    }
                }
                if draw_flat_button(bx + bw - 76.0, by + 56.0, 68.0, 24.0, "Restart", false, false, widgets_enabled) {
                    self.start_challenge_by_idx(cidx, world, &mut out);
                }

                // Step-by-step Hint / Spoiler / Tutorial floating card
                if self.challenge_hint_open && has_hints {
                    let hidx = self.challenge_hint_idx.min(hints.len() - 1);
                    let (ref htitle, ref hbody) = hints[hidx];
                    let card_w = bw.max(416.0).min((sw - 28.0).max(280.0));
                    let lines = wrap_text_lines(hbody, 14, card_w - 24.0);
                    let max_lines = 16usize;
                    let shown_lines = lines.len().min(max_lines);
                    let card_h = (74.0 + shown_lines as f32 * 18.0).min((by - TOP_BAR_H - 16.0).max(110.0));
                    let cx = sw - card_w - 14.0;
                    let cy = (by - card_h - 8.0).max(TOP_BAR_H + 8.0);
                    if point_in_rect(mouse, cx, cy, card_w, card_h) { out.ui_consumed_mouse = true; out.ui_consumed_wheel = true; }
                    draw_rectangle(cx, cy, card_w, card_h, Color::new(0.11, 0.13, 0.12, 0.96));
                    draw_rectangle_lines(cx, cy, card_w, card_h, 1.5, COL_HIGHLIGHT);
                    draw_text(&format!("{}  ({}/{})", htitle, hidx + 1, hints.len()), cx + 12.0, cy + 22.0, 15.5, COL_HIGHLIGHT);
                    draw_line(cx + 10.0, cy + 30.0, cx + card_w - 10.0, cy + 30.0, 1.0, COL_BORDER);
                    for (li, line) in lines.iter().take(shown_lines).enumerate() {
                        draw_text(line, cx + 12.0, cy + 49.0 + li as f32 * 18.0, 14.0, COL_TEXT);
                    }
                    let btn_y = cy + card_h - 32.0;
                    if hints.len() > 1 {
                        if draw_flat_button(cx + 12.0, btn_y, 70.0, 24.0, "Prev", false, false, widgets_enabled && hidx > 0) {
                            self.challenge_hint_idx = hidx.saturating_sub(1);
                            
                        }
                        let next_lbl = if ch.spec.tut_idx.is_some() { "Next" } else { "Next Hint" };
                        if draw_flat_button(cx + 88.0, btn_y, 92.0, 24.0, next_lbl, true, false, widgets_enabled) {
                            self.challenge_hint_idx = (hidx + 1) % hints.len();
                            push_audio_cue(AudioSlot::TutGood);
                        }
                    }
                    if ch.spec.tut_idx.is_some() && !ch.completed && hidx + 1 == hints.len() {
                        if draw_flat_button(cx + card_w - 190.0, btn_y, 108.0, 24.0, "Finish Tutorial", true, false, widgets_enabled) {
                            if let Some(ch_mut) = self.challenges.get_mut(cidx) {
                                ch_mut.completed = true;
                            }
                            self.completed_challenge_ids.insert(ch.spec.id.clone());
                            save_completed_ids(&self.completed_challenge_ids);
                            self.challenge_just_completed = true;
                            self.challenge_hint_open = false;
                            push_audio_cue(AudioSlot::Win);
                            self.set_toast(format!("Tutorial Completed: {}!", ch.spec.title), false);
                        }
                    }
                    if draw_flat_button(cx + card_w - 76.0, btn_y, 64.0, 24.0, "Close", false, false, widgets_enabled) {
                        self.challenge_hint_open = false;
                    }
                }

                // Expandable Objective & Live Limits card (matching m.java)
                if self.challenge_obj_open {
                    let card_w = bw.max(416.0).min((sw - 28.0).max(280.0));
                    let mut obj_lines = wrap_text_lines(&ch.spec.description, 13, card_w - 24.0);
                    obj_lines.push(String::new());
                    if ch.spec.max_time >= 0.0 {
                        obj_lines.push(format!("Time: {:.1} h (0 - {:.0} h)", world.time, ch.spec.max_time));
                    }
                    if ch.spec.place_cells >= 0 {
                        obj_lines.push(format!("Inserted cells: {} (0 - {})", self.challenge_placed_cells, ch.spec.place_cells));
                    }
                    if ch.spec.remove_max >= 0 {
                        obj_lines.push(format!("Removed cells: {} (0 - {})", self.challenge_removed_cells, ch.spec.remove_max));
                    }
                    if ch.spec.total_cells_min > 0 {
                        obj_lines.push(format!("Total cells: {} ({}+)", cnt.total, ch.spec.total_cells_min));
                    }
                    if ch.spec.user_cells_min >= 0 || ch.spec.user_cells_max >= 0 {
                        obj_lines.push(format!("Your cells: {} (min {}, max {})", cnt.user, ch.spec.user_cells_min, ch.spec.user_cells_max));
                    }
                    if ch.spec.level_cells_min >= 0 || ch.spec.level_cells_max >= 0 {
                        obj_lines.push(format!("Initial cells: {} (min {}, max {})", cnt.initial + cnt.infected_initial, ch.spec.level_cells_min, ch.spec.level_cells_max));
                    }
                    if ch.spec.infected_level_cells_min >= 0 || ch.spec.infected_level_cells_max >= 0 {
                        obj_lines.push(format!("Infected initial: {} (min {}, max {})", cnt.infected_initial, ch.spec.infected_level_cells_min, ch.spec.infected_level_cells_max));
                    }
                    if ch.spec.hybrid_cells_min >= 0 {
                        obj_lines.push(format!("Hybrid cells: {} ({}+)", cnt.hybrid, ch.spec.hybrid_cells_min));
                    }
                    if ch.spec.red_level_cells_min >= 0 || ch.spec.red_level_cells_max >= 0 {
                        obj_lines.push(format!("Red initial: {} (min {}, max {})", cnt.red_initial, ch.spec.red_level_cells_min, ch.spec.red_level_cells_max));
                    }
                    if ch.spec.yellow_level_cells_min >= 0 || ch.spec.yellow_level_cells_max >= 0 {
                        obj_lines.push(format!("Yellow initial: {} (min {}, max {})", cnt.yellow_initial, ch.spec.yellow_level_cells_min, ch.spec.yellow_level_cells_max));
                    }
                    if ch.spec.black_level_cells_max >= 0 {
                        obj_lines.push(format!("Black initial: {} (0 - {})", cnt.black_initial, ch.spec.black_level_cells_max));
                    }
                    if ch.spec.win_time > 0.0 {
                        obj_lines.push(format!("Limits satisfied: {:.1} / {:.0} h", (world.time - self.challenge_satisfied_since).max(0.0), ch.spec.win_time));
                    }
                    let shown = obj_lines.len().min(20);
                    let card_h = (70.0 + shown as f32 * 16.5).min((by - TOP_BAR_H - 16.0).max(120.0));
                    let cx = sw - card_w - 14.0;
                    let cy = (by - card_h - 8.0).max(TOP_BAR_H + 8.0);
                    if point_in_rect(mouse, cx, cy, card_w, card_h) { out.ui_consumed_mouse = true; out.ui_consumed_wheel = true; }
                    draw_rectangle(cx, cy, card_w, card_h, Color::new(0.11, 0.13, 0.12, 0.96));
                    draw_rectangle_lines(cx, cy, card_w, card_h, 1.5, COL_BORDER);
                    draw_text("Challenge Objective", cx + 12.0, cy + 21.0, 15.5, COL_GREEN_TEXT);
                    draw_line(cx + 10.0, cy + 29.0, cx + card_w - 10.0, cy + 29.0, 1.0, COL_BORDER);
                    for (li, line) in obj_lines.iter().take(shown).enumerate() {
                        let col = if li < wrap_text_lines(&ch.spec.description, 13, card_w - 24.0).len() { COL_TEXT } else { COL_GREEN_TEXT };
                        draw_text(line, cx + 12.0, cy + 46.0 + li as f32 * 16.5, 13.0, col);
                    }
                    if draw_flat_button(cx + card_w - 76.0, cy + card_h - 30.0, 64.0, 22.0, "Close", false, false, widgets_enabled) {
                        self.challenge_obj_open = false;
                    }
                }
            }
        }
        if self.draw_top_action_bar(world, sw, visible_cells, widgets_enabled, &mut out) { dd_opened_this_frame = true; }
        let dd_handled = self.draw_active_dropdowns(world, sw, sh, dd_was_open && !modal_open);
        if self.modal == ActiveModal::SaveGenome { self.draw_save_genome_modal(sw, sh, world); }
        if self.modal == ActiveModal::Settings { self.draw_settings_panel(sw, sh, true, world, &mut out); }
        if self.modal == ActiveModal::About { self.draw_about_modal(sw, sh, world); }
        if dd_was_open && !dd_opened_this_frame && !dd_handled && is_mouse_button_pressed(MouseButton::Left) {
            if dd_rect_before.map_or(true, |r| !point_in_rect(mouse, r.x, r.y, r.w, r.h)) { self.close_dropdown(); }
        }
        if dd_opened_this_frame { out.ui_consumed_mouse = true; }
        self.tick_and_draw_toast(sw, sh);
        out
    }

    fn draw_top_action_bar(&mut self, world: &World, sw: f32, _visible_cells: usize, enabled: bool, out: &mut UiOutput) -> bool {
        let mut opened_dd = false;
        draw_rectangle(0.0, 0.0, sw, TOP_BAR_H, COL_PANEL);
        draw_line(0.0, TOP_BAR_H, sw, TOP_BAR_H, 2.0, COL_BORDER);

        let mut x = 8.0;
        for (tab, lbl, w) in [
            (PlayTab::Substrate, "Substrate", 88.0),
            (PlayTab::Microscope, "Microscope", 98.0),
            (PlayTab::Genome, "Genome", 78.0),
            (PlayTab::Species, "Species", 76.0),
            (PlayTab::Mods, "Mods", 62.0),
        ] {
            if draw_tab_button(x, 4.0, w, TOP_BAR_H - 6.0, lbl, self.play_tab == tab, enabled) {
                self.play_tab = tab;
                self.close_dropdown();
                if tab == PlayTab::Genome { self.preview_dirty = true; }
            }
            x += w + 4.0;
        }
        draw_line(x + 2.0, 6.0, x + 2.0, TOP_BAR_H - 6.0, 1.0, COL_DISABLED_BORDER);
        x += 8.0;

        let icons = cell_lab_icons();
        let temp_icon = |spd: TempSpeed| -> &'static Texture2D {
            match spd {
                TempSpeed::Freeze => &icons.temp_low,
                TempSpeed::SlowObserve => &icons.temp_slow,
                TempSpeed::Observe => &icons.temp_medium,
                TempSpeed::Incubate | TempSpeed::Warp | TempSpeed::Hyper100 | TempSpeed::Ultra500 => &icons.temp_high,
            }
        };
        let tool_icon = |tool: MicTool| -> &'static Texture2D {
            match tool {
                MicTool::CellSynthesizer => &icons.tool_cell,
                MicTool::CellBoost => &icons.tool_add,
                MicTool::CellRemoval => &icons.tool_remove,
                MicTool::OpticalTweezers => &icons.tool_move,
                MicTool::CellDiagnostics => &icons.tool_info,
            }
        };
        let speeds = [
            TempSpeed::Freeze,
            TempSpeed::SlowObserve,
            TempSpeed::Observe,
            TempSpeed::Incubate,
            TempSpeed::Warp,
            TempSpeed::Hyper100,
            TempSpeed::Ultra500,
        ];
        let cur_idx = speeds.iter().position(|&s| s == self.temp_speed).unwrap_or(2);
        let box_w = 248.0;
        draw_rectangle(x, 7.0, box_w, 30.0, COL_PANEL);
        draw_rectangle_lines(x, 7.0, box_w, 30.0, 1.0, COL_BORDER);
        let ico = temp_icon(self.temp_speed);
        draw_texture_ex(ico, x + 5.0, 11.0, WHITE, DrawTextureParams { dest_size: Some(vec2(22.0, 22.0)), ..Default::default() });
        let track_x = x + 32.0;
        let track_w = 132.0;
        let track_y = 22.0;
        let t_norm = cur_idx as f32 / (speeds.len() - 1) as f32;
        draw_line(track_x, track_y, track_x + track_w, track_y, 3.0, COL_DISABLED_BORDER);
        draw_line(track_x, track_y, track_x + track_w * t_norm, track_y, 3.0, COL_HIGHLIGHT);
        for i in 0..speeds.len() {
            let tx = track_x + track_w * (i as f32 / (speeds.len() - 1) as f32);
            draw_circle(tx, track_y, if i == cur_idx { 6.0 } else { 2.5 }, if i <= cur_idx { COL_HIGHLIGHT } else { COL_TEXT_DIM });
        }
        let m: Vec2 = mouse_position().into();
        let in_track = m.x >= track_x - 8.0 && m.x <= track_x + track_w + 8.0 && m.y >= 7.0 && m.y <= 37.0;
        if enabled && in_track && (is_mouse_button_pressed(MouseButton::Left) || is_mouse_button_down(MouseButton::Left)) {
            let frac = ((m.x - track_x) / track_w).clamp(0.0, 1.0);
            let new_idx = (frac * (speeds.len() - 1) as f32).round() as usize;
            if self.temp_speed != speeds[new_idx] {
                self.temp_speed = speeds[new_idx];
                push_audio_cue(AudioSlot::Button2);
            }
        }
        let spd_lbl = match self.temp_speed {
            TempSpeed::Freeze => "Freeze",
            TempSpeed::SlowObserve => "0.5x",
            TempSpeed::Observe => "1x",
            TempSpeed::Incubate => "5x",
            TempSpeed::Warp => "20x",
            TempSpeed::Hyper100 => "100x",
            TempSpeed::Ultra500 => "500x",
        };
        draw_text(spd_lbl, track_x + track_w + 10.0, 27.0, 16.0, if self.temp_speed == TempSpeed::Freeze { COL_HIGHLIGHT } else { COL_TEXT });
        x += box_w + 6.0;
        draw_line(x + 2.0, 6.0, x + 2.0, TOP_BAR_H - 6.0, 1.0, COL_DISABLED_BORDER);
        x += 8.0;
        let tool_rect = Rect::new(x, 7.0, 178.0, 30.0);
        if draw_icon_flat_button(tool_rect.x, tool_rect.y, tool_rect.w, tool_rect.h, Some(tool_icon(self.mic_tool)), &format!("{} v", self.mic_tool.label()), self.dropdown == ActiveDropdown::TopTool, false, enabled) {
            self.open_dropdown(ActiveDropdown::TopTool, tool_rect);
            opened_dd = true;
        }
        x += tool_rect.w + 6.0;
        if draw_icon_flat_button(x, 7.0, 92.0, 30.0, Some(&icons.plate_clear), "Sterilize", false, false, enabled) {
            out.sterilize_requested = true;
            self.selected_cell = None;
            push_audio_cue(AudioSlot::Sterilize);
        }
        x += 95.0;
        if draw_icon_flat_button(x, 7.0, 74.0, 30.0, Some(&icons.ic_back), "Menu", false, false, enabled) {
            if self.modal == ActiveModal::Settings {
                if self.settings_save_pending { self.save_settings(); }
                self.modal = ActiveModal::None;
            }
            self.app_state = AppState::Menu;
            self.close_dropdown();
        }
        let _ = (&icons.plate, &icons.plate_load, &icons.plate_save);
        x += 78.0;
        let settings_en = enabled || self.modal == ActiveModal::Settings;
        if draw_flat_button(x, 7.0, 78.0, 30.0, "Settings", self.modal == ActiveModal::Settings, false, settings_en) {
            if self.modal == ActiveModal::Settings {
                if self.settings_save_pending { self.save_settings(); }
                self.modal = ActiveModal::None;
            } else {
                self.close_dropdown();
                self.modal = ActiveModal::Settings;
            }
        }
        x += 84.0;

        if self.settings.visual.show_hud_stats {
            let stats_text = format!("FPS: {:>3}  |  Cells: {:>5}  |  Food: {:>5}  |  Age: {:.1} h", get_fps(), world.cells.len(), world.foods.len(), world.time);
            let tw = measure_text(&stats_text, None, 15, 1.0).width + 18.0;
            if x + tw + 8.0 <= sw {
                let sx = sw - tw - 8.0;
                draw_rectangle(sx, 7.0, tw, 30.0, COL_BG);
                draw_rectangle_lines(sx, 7.0, tw, 30.0, 1.0, COL_BORDER);
                draw_text(&stats_text, sx + 9.0, 27.0, 15.0, COL_TEXT);
            } else {
                let (sx, sy) = (sw - tw - 10.0, TOP_BAR_H + 8.0);
                draw_rectangle(sx, sy, tw, 28.0, Color::new(0.12, 0.12, 0.12, 0.88));
                draw_rectangle_lines(sx, sy, tw, 28.0, 1.0, COL_BORDER);
                draw_text(&stats_text, sx + 9.0, sy + 19.0, 15.0, COL_TEXT);
            }
        }
        opened_dd
    }

    fn draw_substrate_panel(&mut self, world: &mut World, sh: f32, widgets_enabled: bool, out: &mut UiOutput) {
        let (px, py, pw, ph) = (0.0, TOP_BAR_H, SUBSTRATE_PANEL_W, sh - TOP_BAR_H);
        draw_rectangle(px, py, pw, ph, COL_PANEL);
        let body_top = py + 62.0;
        let body_bot = py + ph - 88.0;
        let mouse: Vec2 = mouse_position().into();
        let in_scroll_area = widgets_enabled && point_in_rect(mouse, px, body_top, pw, body_bot - body_top);
        if in_scroll_area {
            let (_, wy) = mouse_wheel();
            self.substrate_scroll = (self.substrate_scroll - wheel_delta(wy)).clamp(0.0, self.substrate_max_scroll);
        }
        let in_ch = self.active_challenge.is_some();
        let sub_enabled = widgets_enabled && self.active_challenge.is_none();
        let sub_scroll_enabled = in_scroll_area && self.active_challenge.is_none();
        let start_y = body_top + 10.0 - self.substrate_scroll;
        let mut y = start_y;
        let (lx, cw) = (px + 14.0, pw - 32.0);
        let mut slider_edited = false;

        push_scissor_rect(px, body_top, pw, (body_bot - body_top).max(0.0));

        if let Some(v) = draw_checkbox_clipped_muted(lx, y, cw, "Kill cells at edge", world.config.kill_at_edge, body_top, body_bot, sub_scroll_enabled, in_ch) { world.config.kill_at_edge = v; }
        y += 28.0;
        if let Some(v) = draw_checkbox_clipped_muted(lx, y, cw, "Cell aging", world.config.cell_aging, body_top, body_bot, sub_scroll_enabled, in_ch) { world.config.cell_aging = v; }
        y += 28.0;
        if let Some(v) = draw_checkbox_clipped_muted(lx, y, cw, "Mobile food", world.config.mobile_food, body_top, body_bot, sub_scroll_enabled, in_ch) { world.config.mobile_food = v; }
        y += 28.0;
        if let Some(v) = draw_checkbox_clipped_muted(lx, y, cw, "Contaminate with random cells", world.config.contaminate, body_top, body_bot, sub_scroll_enabled, in_ch) { world.config.contaminate = v; }
        y += 28.0;
        if let Some(v) = draw_checkbox_clipped_muted(lx, y, cw, "Only point mutations", world.only_point_mutations, body_top, body_bot, sub_scroll_enabled, in_ch) { world.only_point_mutations = v; }
        y += 28.0;
        let smart_lbl = if in_ch { "Smart evolution (challenge locked)" } else { "Smart evolution (viability-guided)" };
        if let Some(v) = draw_checkbox_clipped_muted(lx, y, cw, smart_lbl, world.smart_evolution && !in_ch, body_top, body_bot, sub_scroll_enabled, in_ch) {
            world.smart_evolution = v;
        }
        y += 28.0;
        if let Some(v) = draw_checkbox_clipped_muted(lx, y, cw - 68.0, "Track mutations (rings & log)", world.track_mutations, body_top, body_bot, sub_scroll_enabled, in_ch) {
            world.track_mutations = v;
        }
        if y + 24.0 >= body_top && y <= body_bot {
            let has_ev = !world.mutation_events.is_empty();
            let can_clear = sub_scroll_enabled && has_ev && y >= body_top && y + 22.0 <= body_bot;
            if draw_flat_button_muted(lx + cw - 62.0, y + 1.0, 62.0, 22.0, "Clear", false, false, can_clear, in_ch || !has_ev) {
                world.clear_mutation_events();
            }
        }
        y += 26.0;
        if let Some(v) = draw_checkbox_clipped_muted(lx + 18.0, y, cw - 18.0, "Show mutation text popups", world.show_mutation_text, body_top, body_bot, sub_scroll_enabled, in_ch || !world.track_mutations) {
            world.show_mutation_text = v;
        }
        y += 30.0;

        if y + 26.0 >= body_top && y <= body_bot {
            draw_text("Random environment changes:", lx, y + 17.0, 15.0, if in_ch { COL_TEXT_DIM } else { COL_TEXT });
            let is_1000 = world.config.climate_era_hours == 1000;
            let is_200 = world.config.climate_era_hours == 200;
            if draw_flat_button_muted(lx + cw - 146.0, y, 70.0, 24.0, "1,000 h", is_1000, false, sub_scroll_enabled, in_ch) {
                world.set_climate_era_hours(if is_1000 { 0 } else { 1000 });
            }
            if draw_flat_button_muted(lx + cw - 70.0, y, 70.0, 24.0, "200 h", is_200, false, sub_scroll_enabled, in_ch) {
                world.set_climate_era_hours(if is_200 { 0 } else { 200 });
            }
        }
        y += 26.0;
        if y + 18.0 >= body_top && y <= body_bot {
            let status = world.climate_status_text();
            draw_text(&status, lx + 10.0, y + 13.0, 13.0, if world.config.climate_era_hours > 0 { COL_GREEN_TEXT } else { COL_TEXT_DIM });
        }
        y += 22.0;
        if let Some(v) = draw_checkbox_clipped_muted(lx, y, cw, "Safe environment drift", world.config.safe_env_drift, body_top, body_bot, sub_scroll_enabled, in_ch) {
            world.set_safe_env_drift(v);
        }
        y += 30.0;

        let mut sid = 100usize;
        let visc = world.config.viscosity as f32;
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Viscosity", visc, 0.0, 150.0, &format!("{:.1}", visc), body_top, body_bot, sub_scroll_enabled, sub_enabled, out) { world.config.viscosity = nv as f64; slider_edited = true; }
        y += 42.0;
        let grav = world.config.gravity as f32;
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Gravity", grav, -1.0, 1.0, &format!("{:.2}", grav), body_top, body_bot, sub_scroll_enabled, sub_enabled, out) { world.config.gravity = nv as f64; slider_edited = true; }
        y += 42.0;
        let dens = world.config.density as f32;
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Density", dens, -3.3, 3.3, &format!("{:+.2}", dens), body_top, body_bot, sub_scroll_enabled, sub_enabled, out) { world.config.density = nv as f64; slider_edited = true; }
        y += 42.0;
        let dgrad = world.config.density_gradient as f32;
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Density gradient", dgrad, 0.0, 1.0, &format!("{:.2}", dgrad), body_top, body_bot, sub_scroll_enabled, sub_enabled, out) { world.config.density_gradient = nv as f64; slider_edited = true; }
        y += 42.0;
        let sfric = world.config.static_friction as f32;
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Static friction", sfric, 0.0, 8.0, &format!("{:.2}", sfric), body_top, body_bot, sub_scroll_enabled, sub_enabled, out) { world.config.static_friction = nv as f64; slider_edited = true; }
        y += 42.0;
        let dfric = world.config.dynamic_friction as f32;
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Dynamic friction", dfric, 0.0, 8.0, &format!("{:.2}", dfric), body_top, body_bot, sub_scroll_enabled, sub_enabled, out) { world.config.dynamic_friction = nv as f64; slider_edited = true; }
        y += 42.0;
        let n_rate = world.config.nutrient_rate as f32;
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Nutrient rate", n_rate, 0.0, 15.0, &format!("{:.2}", n_rate), body_top, body_bot, sub_scroll_enabled, sub_enabled, out) { world.config.nutrient_rate = nv as f64; slider_edited = true; }
        y += 42.0;
        let n_size = world.config.nutrient_size as f32;
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Nutrient size", n_size, 0.02, 1.15, &format!("{:.2} ng", n_size * 10.0), body_top, body_bot, sub_scroll_enabled, sub_enabled, out) { world.config.nutrient_size = nv as f64; slider_edited = true; }
        y += 42.0;
        let n_lump = world.config.nutrient_lumpiness as f32;
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Nutrient lumpiness", n_lump, 0.0, 100.0, &format!("{:.1}", n_lump), body_top, body_bot, sub_scroll_enabled, sub_enabled, out) { world.config.nutrient_lumpiness = nv as f64; slider_edited = true; }
        y += 42.0;
        let n_lump_sz = world.config.nutrient_lump_size as f32;
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Nutrient lump size", n_lump_sz, 0.01, 0.20, &format!("{:.3}", n_lump_sz), body_top, body_bot, sub_scroll_enabled, sub_enabled, out) { world.config.nutrient_lump_size = nv as f64; slider_edited = true; }
        y += 42.0;
        let n_coat = world.config.nutrient_coating as f32;
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Nutrient coating", n_coat, 0.0, 1.0, &format!("{:.2}", n_coat), body_top, body_bot, sub_scroll_enabled, sub_enabled, out) { world.config.nutrient_coating = nv as f64; slider_edited = true; }
        y += 42.0;
        let sal = world.config.salinity as f32;
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Salinity", sal, 0.0, 1.0, &format!("{:.2}", sal), body_top, body_bot, sub_scroll_enabled, sub_enabled, out) { world.config.salinity = (nv as f64).clamp(0.0, 1.0); slider_edited = true; }
        y += 42.0;
        let light = world.config.light_amount as f32;
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Light amount", light, 0.0, 2.0, &format!("{:.2}", light), body_top, body_bot, sub_scroll_enabled, sub_enabled, out) { world.config.light_amount = nv as f64; slider_edited = true; }
        y += 42.0;
        let lrange = world.config.light_range as f32;
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Light range", lrange, 0.1, 2.0, &format!("{:.2}", lrange), body_top, body_bot, sub_scroll_enabled, sub_enabled, out) { world.config.light_range = nv as f64; slider_edited = true; }
        y += 42.0;
        let ldir = world.config.light_dir_change as f32;
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Light direction change", ldir, 0.0, 1.0, &format!("{:.2}", ldir), body_top, body_bot, sub_scroll_enabled, sub_enabled, out) { world.config.light_dir_change = nv as f64; slider_edited = true; }
        y += 42.0;
        let sun_deg = (world.config.sun_angle * 180.0 / PI) as f32;
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Sun angle", sun_deg, -180.0, 180.0, &format!("{:.0} deg", sun_deg), body_top, body_bot, sub_scroll_enabled, sub_enabled, out) { world.config.sun_angle = (nv as f64) * PI / 180.0; slider_edited = true; }
        y += 42.0;
        let nit = world.config.nitrates as f32;
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Nitrates", nit, 0.0, 1.0, &format!("{:.2}", nit), body_top, body_bot, sub_scroll_enabled, sub_enabled, out) { world.config.nitrates = nv as f64; slider_edited = true; }
        y += 42.0;
        if let Some(new_v) = draw_checkbox_clipped_muted(lx, y, cw, "Micro-radiation (0.0000 - 0.0045)", self.micro_radiation, body_top, body_bot, sub_scroll_enabled, in_ch) {
            self.micro_radiation = new_v;
            if self.micro_radiation { world.config.radiation = world.config.radiation.clamp(0.0, 0.0045); }
        }
        y += 28.0;
        let (rad_max, rad_lbl) = if self.micro_radiation { (0.0045_f32, format!("{:.4}", world.config.radiation)) } else { (0.09_f32, format!("{:.3}", world.config.radiation)) };
        let rad = (world.config.radiation as f32).clamp(0.0, rad_max);
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Radiation", rad, 0.0, rad_max, &rad_lbl, body_top, body_bot, sub_scroll_enabled, sub_enabled, out) { world.config.radiation = (nv as f64).clamp(0.0, rad_max as f64); slider_edited = true; }
        y += 42.0;
        let max_food = world.config.max_foods as f32;
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Max food", max_food, 0.0, 50_000.0, &format!("{}", max_food.round() as usize), body_top, body_bot, sub_scroll_enabled, sub_enabled, out) { world.config.max_foods = nv.round() as usize; slider_edited = true; }
        y += 42.0;
        let dish_mult = (world.config.dish_radius / DISH_RADIUS) as f32;
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Dish diameter", dish_mult, 0.25, 10.0, &format!("{:.2}x ({:.2} mm)", dish_mult, DISH_RADIUS as f32 * 20.0 * dish_mult), body_top, body_bot, sub_scroll_enabled, sub_enabled, out) { world.config.dish_radius = DISH_RADIUS * (nv as f64); slider_edited = true; }
        y += 48.0;
        if slider_edited && world.config.climate_era_hours > 0 { world.capture_drift_anchor(); }

        if y >= body_top && y <= body_bot { draw_line(lx, y, lx + cw, y, 1.0, COL_BORDER); }
        y += 10.0;
        if y + 22.0 >= body_top && y <= body_bot {
            draw_text("Allowed Cell Types (Gene Pool):", lx, y + 16.0, 15.0, COL_HIGHLIGHT);
            if draw_flat_button_muted(lx + cw - 110.0, y, 50.0, 22.0, "All", false, false, sub_scroll_enabled, in_ch) { world.config.allowed_cell_types = [true; NUM_CELL_TYPES]; }
            if draw_flat_button_muted(lx + cw - 54.0, y, 54.0, 22.0, "None", false, false, sub_scroll_enabled, in_ch) { world.config.allowed_cell_types = [false; NUM_CELL_TYPES]; }
        }
        y += 28.0;
        for (idx, &ct) in CellType::ALL.iter().enumerate() {
            if let Some(nv) = draw_checkbox_clipped_muted(lx, y, cw, &format!("{} ({})", ct.name(), ct.abbr()), world.config.allowed_cell_types[idx], body_top, body_bot, sub_scroll_enabled, in_ch) {
                world.config.allowed_cell_types[idx] = nv;
            }
            y += 25.0;
        }
        y += 18.0;

        clear_scissor_rect();

        self.substrate_max_scroll = ((y - start_y) - (body_bot - body_top)).max(0.0);
        self.substrate_scroll = self.substrate_scroll.clamp(0.0, self.substrate_max_scroll);
        draw_scrollbar(px + pw - 9.0, body_top + 2.0, body_bot - body_top - 4.0, self.substrate_scroll, self.substrate_max_scroll);

        draw_rectangle(px, py, pw, 62.0, COL_BG);
        draw_text("Substrate Environment", px + 14.0, py + 24.0, 18.0, COL_HIGHLIGHT);
        if in_ch {
            let lock_lbl = "Locked during Challenge";
            let lw = measure_text(lock_lbl, None, 13, 1.0).width;
            draw_rectangle(px + pw - lw - 22.0, py + 6.0, lw + 12.0, 22.0, Color::new(0.38, 0.14, 0.10, 0.95));
            draw_rectangle_lines(px + pw - lw - 22.0, py + 6.0, lw + 12.0, 22.0, 1.0, COL_HIGHLIGHT);
            draw_text(lock_lbl, px + pw - lw - 16.0, py + 21.0, 13.0, COL_HIGHLIGHT);
        }
        draw_text(&format!("Age: {:.1} h  |  Cells: {}  |  Food: {}", world.time, world.cells.len(), world.foods.len()), px + 14.0, py + 48.0, 15.0, COL_TEXT_DIM);
        draw_line(px, py + 62.0, px + pw, py + 62.0, 1.5, COL_BORDER);

        draw_rectangle(px, body_bot, pw, 88.0, COL_BG);
        draw_line(px, body_bot, px + pw, body_bot, 1.5, COL_BORDER);
        if draw_flat_button_muted(px + 14.0, body_bot + 8.0, 194.0, 30.0, "Import .substrate", true, false, sub_enabled, in_ch) {
            if let Some(path) = pick_file_guarded("Cell Lab Substrate", &["substrate"]) {
                match cell_lab_io::load_android_substrate(&path, world) {
                    Ok(()) => {
                        self.selected_cell = None;
                        self.reset_species_tracker();
                        self.preview_dirty = true;
                        out.fit_camera_requested = true;
                        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("substrate");
                        self.set_toast(format!("Imported {} ({} cells)", name, world.cells.len()), false);
                    }
                    Err(e) => self.set_toast(format!("Substrate import failed: {}", e), true),
                }
            }
        }
        if draw_flat_button(px + 216.0, body_bot + 8.0, 198.0, 30.0, "Export .substrate", false, false, widgets_enabled) {
            if let Some(path) = save_file_guarded("Cell Lab Substrate", &["substrate"], "plate.substrate") {
                world.sync_from_gpu();
                match cell_lab_io::save_android_substrate(&path, world) {
                    Ok(()) => {
                        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("plate.substrate");
                        push_audio_cue(AudioSlot::Save);
                        self.set_toast(format!("Exported {} ({} cells)", name, world.cells.len()), false);
                    }
                    Err(e) => self.set_toast(format!("Substrate export failed: {}", e), true),
                }
            }
        }
        if draw_flat_button_muted(px + 14.0, body_bot + 46.0, 194.0, 30.0, "Reset Defaults", false, false, sub_enabled, in_ch) {
            world.config = SubstrateConfig::default();
            world.only_point_mutations = false;
            world.smart_evolution = false;
            world.climate_drift = Default::default();
            world.drift_anchor = Some(world.config);
            self.micro_radiation = false;
        }
        if draw_flat_button_muted(px + 216.0, body_bot + 46.0, 198.0, 30.0, "Sterilize Plate", false, true, sub_enabled, in_ch) {
            out.sterilize_requested = true;
            self.selected_cell = None;
            push_audio_cue(AudioSlot::Sterilize);
        }
        draw_line(px + pw, py, px + pw, py + ph, 2.0, COL_BORDER);
    }

    fn draw_species_panel(&mut self, world: &mut World, sh: f32, widgets_enabled: bool) {
        let (px, py, pw, ph) = (0.0, TOP_BAR_H, SPECIES_PANEL_W, sh - TOP_BAR_H);
        draw_rectangle(px, py, pw, ph, COL_PANEL);
        let mouse: Vec2 = mouse_position().into();

        // Header
        let header_h = 54.0;
        draw_rectangle(px, py, pw, header_h, COL_BG);
        draw_text("Species & Lineage Tracker", px + 12.0, py + 22.0, 18.0, COL_HIGHLIGHT);
        let active_cnt = self.species_entries.iter().filter(|e| e.current_count > 0).count();
        let extinct_cnt = self.species_entries.len().saturating_sub(active_cnt);
        draw_text(&format!("{} active  |  {} extinct  |  {} cells", active_cnt, extinct_cnt, world.cells.len()), px + 12.0, py + 43.0, 14.0, COL_TEXT_DIM);
        if self.highlighted_species_genome.is_some()
            && draw_flat_button(px + pw - 126.0, py + 14.0, 114.0, 26.0, "Clear Highlight", true, false, widgets_enabled)
        {
            self.highlighted_species_genome = None;
        }
        draw_line(px, py + header_h, px + pw, py + header_h, 1.5, COL_BORDER);

        // Live Population History Graph
        let (graph_x, graph_y, graph_w, graph_h) = (px + 12.0, py + header_h + 10.0, pw - 24.0, 166.0);
        draw_rectangle(graph_x, graph_y, graph_w, graph_h, Color::new(0.09, 0.10, 0.09, 1.0));
        draw_rectangle_lines(graph_x, graph_y, graph_w, graph_h, 1.0, COL_BORDER);
        draw_text("Population History (Top Lineages)", graph_x + 8.0, graph_y + 16.0, 13.5, COL_GREEN_TEXT);

        let (plot_x, plot_y, plot_w, plot_h) = (graph_x + 42.0, graph_y + 24.0, graph_w - 52.0, graph_h - 46.0);
        let hl_ptr = self.highlighted_species_genome;
        let mut graph_order: Vec<usize> = self.species_entries.iter().enumerate()
            .filter(|(_, e)| !e.history.is_empty())
            .map(|(i, _)| i)
            .collect();
        graph_order.sort_by(|&a, &b| {
            let ea = &self.species_entries[a];
            let eb = &self.species_entries[b];
            let ha = Some(Arc::as_ptr(&ea.genome) as usize) == hl_ptr;
            let hb = Some(Arc::as_ptr(&eb.genome) as usize) == hl_ptr;
            hb.cmp(&ha)
                .then_with(|| (eb.current_count > 0).cmp(&(ea.current_count > 0)))
                .then_with(|| eb.current_count.cmp(&ea.current_count))
                .then_with(|| eb.peak_count.cmp(&ea.peak_count))
        });
        graph_order.truncate(6);

        let mut min_t = f64::INFINITY;
        let mut max_t = f64::NEG_INFINITY;
        let mut raw_max_pop = 0usize;
        for &idx in &graph_order {
            for &(t, pop) in &self.species_entries[idx].history {
                if t < min_t { min_t = t; }
                if t > max_t { max_t = t; }
                if pop > raw_max_pop { raw_max_pop = pop; }
            }
        }
        if !min_t.is_finite() || !max_t.is_finite() {
            min_t = 0.0;
            max_t = world.time.max(1.0);
        } else if max_t - min_t < 0.05 {
            min_t = (max_t - 0.5).max(0.0);
            max_t = min_t + 0.5;
        }
        let t_span = (max_t - min_t).max(1e-4);
        let y_max = ((raw_max_pop as f32) * 1.15).ceil().max(10.0);
        let time_lbl = format!("{:.1}h - {:.1}h", min_t, max_t);
        let tlw = measure_text(&time_lbl, None, 12, 1.0).width;
        draw_text(&time_lbl, graph_x + graph_w - tlw - 8.0, graph_y + 16.0, 12.0, COL_TEXT_DIM);

        for g in 0..=4 {
            let frac = g as f32 / 4.0;
            let gy = plot_y + plot_h * (1.0 - frac);
            draw_line(plot_x, gy, plot_x + plot_w, gy, 1.0, Color::new(0.20, 0.24, 0.20, 0.65));
            if g == 0 || g == 2 || g == 4 {
                let lbl = format!("{}", (y_max * frac).round() as usize);
                let lw = measure_text(&lbl, None, 11, 1.0).width;
                draw_text(&lbl, plot_x - lw - 5.0, gy + 4.0, 11.0, COL_TEXT_DIM);
            }
        }
        draw_line(plot_x, plot_y, plot_x, plot_y + plot_h, 1.0, COL_DISABLED_BORDER);

        if graph_order.is_empty() {
            draw_text("No population samples yet...", plot_x + 14.0, plot_y + plot_h * 0.5, 13.0, COL_TEXT_DIM);
        } else {
            for pass in 0..2 {
                for &idx in &graph_order {
                    let entry = &self.species_entries[idx];
                    let is_hl = Some(Arc::as_ptr(&entry.genome) as usize) == hl_ptr;
                    if (pass == 0 && is_hl) || (pass == 1 && !is_hl) { continue; }
                    let mut col = chart_line_color(entry.color);
                    let thick = if is_hl { 2.8 } else if hl_ptr.is_some() { col.a = 0.35; 1.4 } else { 1.9 };
                    if entry.history.len() == 1 {
                        let (t0, p0) = entry.history[0];
                        let sx = plot_x + (((t0 - min_t) / t_span) as f32).clamp(0.0, 1.0) * plot_w;
                        let sy = plot_y + (1.0 - (p0 as f32 / y_max).clamp(0.0, 1.0)) * plot_h;
                        draw_circle(sx, sy, thick + 1.2, col);
                    } else {
                        for pair in 1..entry.history.len() {
                            let (t0, p0) = entry.history[pair - 1];
                            let (t1, p1) = entry.history[pair];
                            let x0 = plot_x + (((t0 - min_t) / t_span) as f32).clamp(0.0, 1.0) * plot_w;
                            let y0 = plot_y + (1.0 - (p0 as f32 / y_max).clamp(0.0, 1.0)) * plot_h;
                            let x1 = plot_x + (((t1 - min_t) / t_span) as f32).clamp(0.0, 1.0) * plot_w;
                            let y1 = plot_y + (1.0 - (p1 as f32 / y_max).clamp(0.0, 1.0)) * plot_h;
                            draw_line(x0, y0, x1, y1, thick, col);
                        }
                    }
                }
            }
            let mut leg_x = graph_x + 10.0;
            let leg_y = graph_y + graph_h - 10.0;
            for &idx in graph_order.iter().take(4) {
                let entry = &self.species_entries[idx];
                let col = chart_line_color(entry.color);
                draw_circle(leg_x + 4.0, leg_y - 3.5, 4.0, col);
                let ltxt = format!("#{}:{}", entry.species_id, entry.current_count);
                draw_text(&ltxt, leg_x + 12.0, leg_y, 12.0, COL_TEXT);
                leg_x += measure_text(&ltxt, None, 12, 1.0).width + 24.0;
                if leg_x > graph_x + graph_w - 50.0 { break; }
            }
        }

        // Scrollable Species List
        let show_mut_log = world.track_mutations;
        let mut_log_h = if show_mut_log { 166.0 } else { 0.0 };
        let list_header_y = graph_y + graph_h + 10.0;
        draw_text("Tracked Lineages", px + 12.0, list_header_y + 14.0, 15.0, COL_HIGHLIGHT);
        draw_line(px + 12.0, list_header_y + 20.0, px + pw - 12.0, list_header_y + 20.0, 1.0, COL_DISABLED_BORDER);

        let list_top = list_header_y + 26.0;
        let list_bot = (py + ph - mut_log_h - 8.0).max(list_top);
        let list_h = (list_bot - list_top).max(0.0);
        let in_list_area = widgets_enabled && point_in_rect(mouse, px, list_top, pw, list_h);
        if in_list_area {
            let (_, wy) = mouse_wheel();
            self.species_scroll = (self.species_scroll - wheel_delta(wy)).clamp(0.0, self.species_max_scroll);
        }

        let mut order: Vec<usize> = (0..self.species_entries.len()).collect();
        order.sort_by(|&a, &b| {
            let ea = &self.species_entries[a];
            let eb = &self.species_entries[b];
            (eb.current_count > 0)
                .cmp(&(ea.current_count > 0))
                .then_with(|| eb.current_count.cmp(&ea.current_count))
                .then_with(|| eb.peak_count.cmp(&ea.peak_count))
                .then_with(|| ea.species_id.cmp(&eb.species_id))
        });

        let (card_x, card_w, card_h, step_h) = (px + 12.0, pw - 28.0, 64.0, 70.0);
        self.species_max_scroll = ((order.len() as f32) * step_h - list_h).max(0.0);
        self.species_scroll = self.species_scroll.clamp(0.0, self.species_max_scroll);

        let mut toggle_hl: Option<usize> = None;
        let mut edit_idx: Option<usize> = None;
        let mut save_idx: Option<usize> = None;

        push_scissor_rect(px, list_top, pw, list_h);
        if order.is_empty() {
            draw_text("No species observed yet. Spawn or run cells to track lineages.", card_x + 4.0, list_top + 26.0, 14.0, COL_TEXT_DIM);
        }
        for (pos, &ei) in order.iter().enumerate() {
            let cy = list_top + (pos as f32) * step_h - self.species_scroll;
            if cy + card_h < list_top - 4.0 || cy > list_bot + 4.0 { continue; }
            let entry = &self.species_entries[ei];
            let ptr = Arc::as_ptr(&entry.genome) as usize;
            let is_hl = hl_ptr == Some(ptr);
            let is_extinct = entry.current_count == 0;

            let bg = if is_hl { Color::new(0.24, 0.27, 0.16, 1.0) } else if is_extinct { Color::new(0.14, 0.14, 0.14, 1.0) } else { Color::new(0.17, 0.17, 0.17, 1.0) };
            let border = if is_hl { COL_HIGHLIGHT } else if is_extinct { COL_DISABLED_BORDER } else { COL_BORDER };
            draw_rectangle(card_x, cy, card_w, card_h, bg);
            draw_rectangle_lines(card_x, cy, card_w, card_h, if is_hl { 2.0 } else { 1.0 }, border);

            let sw_col = Color::new(entry.color[0], entry.color[1], entry.color[2], if is_extinct { 0.45 } else { 0.95 });
            draw_circle(card_x + 17.0, cy + 18.0, 9.0, sw_col);
            draw_circle_lines(card_x + 17.0, cy + 18.0, 9.0, 1.5, if is_hl { COL_HIGHLIGHT } else { Color::new(entry.color[0] * 0.45, entry.color[1] * 0.45, entry.color[2] * 0.45, 1.0) });

            let disp_name = truncate_text_to_width(&entry.name, 15, card_w - 40.0);
            draw_text(&disp_name, card_x + 33.0, cy + 22.0, 15.0, if is_hl { COL_HIGHLIGHT } else if is_extinct { COL_TEXT_DIM } else { COL_TEXT });

            let sub = if is_extinct {
                format!("[EXTINCT] Peak: {} | {:.1} h", entry.peak_count, entry.first_seen_time)
            } else {
                format!("Live: {} | Peak: {} | {:.1} h", entry.current_count, entry.peak_count, entry.first_seen_time)
            };
            draw_text(&sub, card_x + 12.0, cy + 48.0, 13.5, if is_extinct { Color::new(0.62, 0.56, 0.56, 1.0) } else { COL_GREEN_TEXT });

            let (btn_y, btn_h) = (cy + 32.0, 24.0);
            let btn_enabled = in_list_area && btn_y >= list_top && btn_y + btn_h <= list_bot;
            let can_hl = btn_enabled && entry.species_id != 0;
            if draw_flat_button_muted(card_x + card_w - 190.0, btn_y, 76.0, btn_h, "Highlight", is_hl, false, can_hl, entry.species_id == 0) {
                toggle_hl = Some(ptr);
            }
            if draw_flat_button(card_x + card_w - 108.0, btn_y, 50.0, btn_h, "Edit", false, false, btn_enabled) {
                edit_idx = Some(ei);
            }
            if draw_flat_button(card_x + card_w - 52.0, btn_y, 50.0, btn_h, "Save", false, false, btn_enabled) {
                save_idx = Some(ei);
            }
        }
        clear_scissor_rect();
        draw_scrollbar(px + pw - 9.0, list_top + 2.0, (list_h - 4.0).max(0.0), self.species_scroll, self.species_max_scroll);

        if let Some(ptr) = toggle_hl {
            self.highlighted_species_genome = if self.highlighted_species_genome == Some(ptr) { None } else { Some(ptr) };
        }
        if let Some(ei) = edit_idx {
            let new_genome = Arc::clone(&self.species_entries[ei].genome);
            let init_m = new_genome.initial_mode.min(MAX_MODES - 1);
            world.load_working_genome(new_genome);
            self.edit_mode = init_m;
            self.close_dropdown();
            self.preview_dirty = true;
            self.play_tab = PlayTab::Genome;
        }
        if let Some(ei) = save_idx {
            let base_name = self.species_entries[ei].name.clone();
            let mut final_name = base_name.clone();
            let mut suffix = 2usize;
            while self.gene_bank.iter().any(|e| e.name == final_name) {
                final_name = format!("{} #{}", base_name, suffix);
                suffix += 1;
            }
            let genome = (*self.species_entries[ei].genome).clone();
            self.gene_bank.push(GeneBankEntry {
                name: final_name.clone(),
                summary: "Evolved species saved from live tracker",
                genome,
            });
            push_audio_cue(AudioSlot::Save);
            self.set_toast(format!("Saved '{}' to Gene Bank", final_name), false);
        }

        // Recent Mutations Log (shown when world.track_mutations is enabled)
        if show_mut_log {
            let log_y = py + ph - mut_log_h;
            draw_rectangle(px, log_y, pw, mut_log_h, COL_BG);
            draw_line(px, log_y, px + pw, log_y, 1.5, COL_BORDER);
            draw_text(&format!("Recent Mutations ({})", world.mutation_events.len()), px + 12.0, log_y + 19.0, 15.0, COL_HIGHLIGHT);
            let has_ev = !world.mutation_events.is_empty();
            if draw_flat_button_muted(px + pw - 72.0, log_y + 5.0, 58.0, 20.0, "Clear", false, false, widgets_enabled && has_ev, !has_ev) {
                world.clear_mutation_events();
            }
            let lb_top = log_y + 28.0;
            let lb_bot = py + ph - 6.0;
            let lb_h = (lb_bot - lb_top).max(0.0);
            let in_log_area = widgets_enabled && point_in_rect(mouse, px, lb_top, pw, lb_h);
            if in_log_area {
                let (_, wy) = mouse_wheel();
                self.mutation_log_scroll = (self.mutation_log_scroll - wheel_delta(wy)).clamp(0.0, self.mutation_log_max_scroll);
            }
            let row_h = 18.0;
            self.mutation_log_max_scroll = ((world.mutation_events.len() as f32) * row_h - lb_h).max(0.0);
            self.mutation_log_scroll = self.mutation_log_scroll.clamp(0.0, self.mutation_log_max_scroll);

            push_scissor_rect(px, lb_top, pw, lb_h);
            if world.mutation_events.is_empty() {
                draw_text("No mutations logged yet (enable Radiation > 0).", px + 12.0, lb_top + 18.0, 13.0, COL_TEXT_DIM);
            } else {
                for (i, ev) in world.mutation_events.iter().rev().enumerate() {
                    let ry = lb_top + (i as f32) * row_h - self.mutation_log_scroll;
                    if ry + row_h < lb_top - 2.0 || ry > lb_bot + 2.0 { continue; }
                    let col = if ev.real_age_sec < MUTATION_VISUAL_SECS { COL_HIGHLIGHT } else { COL_TEXT_DIM };
                    let line = truncate_text_to_width(&format!("[{:>5.1}h] {}", ev.sim_time, ev.summary), 13, pw - 30.0);
                    draw_text(&line, px + 12.0, ry + 13.0, 13.0, col);
                }
            }
            clear_scissor_rect();
            draw_scrollbar(px + pw - 9.0, lb_top + 2.0, (lb_h - 4.0).max(0.0), self.mutation_log_scroll, self.mutation_log_max_scroll);
        }

        draw_line(px + pw, py, px + pw, py + ph, 2.0, COL_BORDER);
    }

    fn draw_mods_menu_tab(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        world: &World,
        enabled: bool,
        out: &mut UiOutput,
    ) {
        self.draw_mods_panel_contents(x, y, w, h, world, enabled, false, out);
    }

    fn draw_mods_side_panel(&mut self, sh: f32, world: &World, widgets_enabled: bool, out: &mut UiOutput) {
        let (px, py, pw, ph) = (0.0, TOP_BAR_H, MODS_PANEL_W, sh - TOP_BAR_H);
        draw_rectangle(px, py, pw, ph, COL_PANEL);
        self.draw_mods_panel_contents(px, py, pw, ph, world, widgets_enabled, true, out);
        draw_line(px + pw, py, px + pw, py + ph, 2.0, COL_BORDER);
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_mods_panel_contents(
        &mut self,
        px: f32,
        py: f32,
        pw: f32,
        ph: f32,
        world: &World,
        enabled: bool,
        is_side_panel: bool,
        out: &mut UiOutput,
    ) {
        let header_h = if is_side_panel { 84.0 } else { 54.0 };
        draw_rectangle(px, py, pw, header_h, COL_BG);
        draw_text("Mods", px + 16.0, py + 25.0, 20.0, COL_HIGHLIGHT);
        let enabled_cnt = self.mod_manager.entries.iter().filter(|e| e.enabled).count();
        draw_text(
            &format!("{} loaded | {} active (./mods/)", self.mod_manager.entries.len(), enabled_cnt),
            px + 16.0,
            py + 45.0,
            13.5,
            COL_TEXT_DIM,
        );

        let (btn_y, btn_r) = if is_side_panel {
            (py + 52.0, px + pw - 14.0)
        } else {
            (py + 12.0, px + pw - 16.0)
        };
        let mut do_refresh = false;
        let mut do_import_file = false;
        let mut do_import_dir = false;
        if draw_flat_button(btn_r - 92.0, btn_y, 92.0, 26.0, "Refresh", false, false, enabled) {
            do_refresh = true;
        }
        if draw_flat_button(btn_r - 206.0, btn_y, 108.0, 26.0, "Import Folder", false, false, enabled) {
            do_import_dir = true;
        }
        if draw_flat_button(btn_r - 318.0, btn_y, 106.0, 26.0, "Import Mod", true, false, enabled) {
            do_import_file = true;
        }
        let ext_on = crate::constants::extended_limits_enabled();
        let ext_lbl = if ext_on { "M100+S100: ON" } else { "M100+S100: OFF" };
        let ext_x = if is_side_panel { btn_r - 92.0 } else { btn_r - 420.0 };
        let ext_y = if is_side_panel { py + 12.0 } else { btn_y };
        if draw_flat_button(ext_x, ext_y, 92.0, 26.0, ext_lbl, ext_on, false, enabled) {
            crate::constants::set_extended_limits_enabled(!ext_on);
            if self.edit_mode >= crate::constants::active_modes() {
                self.edit_mode = 0;
            }
        }
        draw_line(px, py + header_h, px + pw, py + header_h, 1.5, COL_BORDER);

        let footer_h = 34.0;
        let body_top = py + header_h + 4.0;
        let body_bot = py + ph - footer_h;
        let body_h = (body_bot - body_top).max(0.0);
        let mouse: Vec2 = mouse_position().into();
        let in_scroll_area = enabled && point_in_rect(mouse, px, body_top, pw, body_h);
        if in_scroll_area {
            let (_, wy) = mouse_wheel();
            self.mods_scroll = (self.mods_scroll - wheel_delta(wy)).clamp(0.0, self.mods_max_scroll);
            if wy != 0.0 {
                out.ui_consumed_wheel = true;
            }
        }

        let start_y = body_top + 10.0 - self.mods_scroll;
        let mut y = start_y;
        let (lx, cw) = (px + 14.0, pw - 32.0);
        let mut toggle_req: Option<(usize, bool)> = None;
        let mut save_lighting_req = false;
        let mut reset_lighting_req = false;
        let mut save_code_req: Option<usize> = None;
        let mut reset_code_req: Option<usize> = None;
        let mut param_updates: Vec<(usize, usize, f32)> = Vec::new();

        let entry_snapshots: Vec<_> = self
            .mod_manager
            .entries
            .iter()
            .map(|e| {
                (
                    e.id.clone(),
                    e.name.clone(),
                    e.version.clone(),
                    e.author.clone(),
                    e.kind,
                    e.enabled,
                    e.description.clone(),
                    e.shader_source.is_some(),
                    e.error.clone(),
                    e.params.clone(),
                )
            })
            .collect();
        let lighting_active_on_mgr = self.mod_manager.is_lighting_enabled();

        push_scissor_rect(px, body_top, pw, body_h);
        if entry_snapshots.is_empty() {
            draw_text(
                "No mods found in ./mods/*/mod.toml (0 MB overhead).",
                lx + 4.0,
                y + 22.0,
                15.0,
                COL_TEXT_DIM,
            );
            draw_text(
                "Click 'Import Mod' (mod.toml) or 'Import Folder' to install a mod.",
                lx + 4.0,
                y + 46.0,
                14.0,
                COL_TEXT_DIM,
            );
            y += 66.0;
        } else {
            let mut sid = 500usize;
            for (idx, (id, name, version, author, kind, is_en, desc, has_shader, err_opt, params)) in
                entry_snapshots.iter().enumerate()
            {
                let show_lighting_ui = lighting_active_on_mgr
                    && *is_en
                    && *has_shader
                    && (id == "pc_dev_lighting" || *kind == ModKind::Visual);
                let card_h = if err_opt.is_some() { 94.0 } else { 74.0 };
                if y + card_h >= body_top && y <= body_bot {
                    let border_col = if err_opt.is_some() {
                        Color::new(0.92, 0.28, 0.28, 1.0)
                    } else if *is_en {
                        COL_BORDER
                    } else {
                        COL_DISABLED_BORDER
                    };
                    draw_rectangle(lx, y, cw, card_h, Color::new(0.16, 0.16, 0.16, 1.0));
                    draw_rectangle_lines(lx, y, cw, card_h, 1.2, border_col);

                    if let Some(nv) = draw_checkbox_clipped(
                        lx + 8.0,
                        y + 7.0,
                        cw - 96.0,
                        &truncate_text_to_width(name, 15, cw - 126.0),
                        *is_en,
                        body_top,
                        body_bot,
                        in_scroll_area,
                    ) {
                        toggle_req = Some((idx, nv));
                    }

                    let badge = kind.badge();
                    let badge_col = match kind {
                        ModKind::Visual => Color::new(0.24, 0.44, 0.10, 1.0),
                        ModKind::Code => Color::new(0.18, 0.30, 0.46, 1.0),
                        ModKind::Audio => Color::new(0.42, 0.24, 0.46, 1.0),
                    };
                    let badge_txt_col = match kind {
                        ModKind::Visual => COL_HIGHLIGHT,
                        ModKind::Code => Color::new(0.68, 0.85, 1.0, 1.0),
                        ModKind::Audio => Color::new(0.92, 0.72, 1.0, 1.0),
                    };
                    let bw = 68.0;
                    draw_rectangle(lx + cw - bw - 8.0, y + 8.0, bw, 20.0, badge_col);
                    draw_rectangle_lines(lx + cw - bw - 8.0, y + 8.0, bw, 20.0, 1.0, badge_txt_col);
                    let btw = measure_text(badge, None, 12, 1.0).width;
                    draw_text(
                        badge,
                        lx + cw - bw - 8.0 + (bw - btw) * 0.5,
                        y + 22.0,
                        12.0,
                        badge_txt_col,
                    );

                    draw_text(
                        &format!("v{}  |  {}  |  id: {}", version, author, id),
                        lx + 12.0,
                        y + 44.0,
                        12.5,
                        COL_GREEN_TEXT,
                    );
                    if !desc.is_empty() {
                        draw_text(
                            &truncate_text_to_width(desc, 13, cw - 24.0),
                            lx + 12.0,
                            y + 63.0,
                            13.0,
                            COL_TEXT_DIM,
                        );
                    }
                    if let Some(err_txt) = err_opt {
                        draw_text(
                            &truncate_text_to_width(&format!("ERR: {}", err_txt), 12, cw - 24.0),
                            lx + 12.0,
                            y + 84.0,
                            12.0,
                            Color::new(1.0, 0.45, 0.45, 1.0),
                        );
                    }
                }
                y += card_h + 6.0;

                if show_lighting_ui {
                    let sub_x = lx + 8.0;
                    let sub_w = cw - 16.0;
                    let panel_start = y;
                    let mut ly = y + 8.0;

                    if ly + 24.0 >= body_top && ly <= body_bot {
                        draw_text("Quality Preset:", sub_x, ly + 17.0, 14.5, COL_HIGHLIGHT);
                        let q_bw = 62.0;
                        let q_start = sub_x + sub_w - (4.0 * q_bw + 12.0);
                        for (qi, &qp) in QualityPreset::ALL.iter().enumerate() {
                            if draw_flat_button(
                                q_start + (qi as f32) * (q_bw + 4.0),
                                ly,
                                q_bw,
                                24.0,
                                qp.label(),
                                self.mod_manager.lighting.quality == qp,
                                false,
                                in_scroll_area,
                            ) {
                                self.mod_manager.lighting.quality = qp;
                            }
                        }
                    }
                    ly += 34.0;

                    let sd = self.mod_manager.lighting.shadow_darkness;
                    if let Some(nv) = self.draw_slider_clipped(
                        &mut sid,
                        sub_x,
                        ly,
                        sub_w,
                        "Shadow Darkness",
                        sd,
                        0.0,
                        1.0,
                        &format!("{:.2}", sd),
                        body_top,
                        body_bot,
                        in_scroll_area,
                        enabled,
                        out,
                    ) {
                        self.mod_manager.lighting.shadow_darkness = nv;
                    }
                    ly += 42.0;

                    let sh = self.mod_manager.lighting.shadow_shade;
                    let sh_lbl = if sh < 0.05 {
                        format!("{:.2} (Black)", sh)
                    } else if sh > 0.90 {
                        format!("{:.2} (Light Dark)", sh)
                    } else {
                        format!("{:.2}", sh)
                    };
                    if let Some(nv) = self.draw_slider_clipped(
                        &mut sid,
                        sub_x,
                        ly,
                        sub_w,
                        "Shadow Tone",
                        sh,
                        0.0,
                        1.0,
                        &sh_lbl,
                        body_top,
                        body_bot,
                        in_scroll_area,
                        enabled,
                        out,
                    ) {
                        self.mod_manager.lighting.shadow_shade = nv;
                    }
                    ly += 42.0;

                    let ss = self.mod_manager.lighting.shadow_softness;
                    let ss_lbl = if ss < 0.01 {
                        "0.00 (Crisp PC)".to_string()
                    } else {
                        format!("{:.2} (Soft Ray)", ss)
                    };
                    if let Some(nv) = self.draw_slider_clipped(
                        &mut sid,
                        sub_x,
                        ly,
                        sub_w,
                        "Shadow Softness",
                        ss,
                        0.0,
                        1.0,
                        &ss_lbl,
                        body_top,
                        body_bot,
                        in_scroll_area,
                        enabled,
                        out,
                    ) {
                        self.mod_manager.lighting.shadow_softness = nv;
                    }
                    ly += 42.0;

                    let ls = self.mod_manager.lighting.light_shafts;
                    if let Some(nv) = self.draw_slider_clipped(
                        &mut sid,
                        sub_x,
                        ly,
                        sub_w,
                        "Light Shafts",
                        ls,
                        0.0,
                        1.0,
                        &format!("{:.2}", ls),
                        body_top,
                        body_bot,
                        in_scroll_area,
                        enabled,
                        out,
                    ) {
                        self.mod_manager.lighting.light_shafts = nv;
                    }
                    ly += 42.0;

                    let bl = self.mod_manager.lighting.bloom;
                    if let Some(nv) = self.draw_slider_clipped(
                        &mut sid,
                        sub_x,
                        ly,
                        sub_w,
                        "Cell Bloom / Glow",
                        bl,
                        0.0,
                        1.0,
                        &format!("{:.2}", bl),
                        body_top,
                        body_bot,
                        in_scroll_area,
                        enabled,
                        out,
                    ) {
                        self.mod_manager.lighting.bloom = nv;
                    }
                    ly += 42.0;

                    let br = self.mod_manager.lighting.bloom_radius;
                    if let Some(nv) = self.draw_slider_clipped(
                        &mut sid,
                        sub_x,
                        ly,
                        sub_w,
                        "Bloom Radius / Scatter",
                        br,
                        1.0,
                        3.5,
                        &format!("{:.2}x", br),
                        body_top,
                        body_bot,
                        in_scroll_area,
                        enabled,
                        out,
                    ) {
                        self.mod_manager.lighting.bloom_radius = nv;
                    }
                    ly += 42.0;

                    let sig_en = self.mod_manager.lighting.signal_glow_enabled;
                    if let Some(nv) = draw_checkbox_clipped(
                        sub_x,
                        ly,
                        sub_w,
                        "Signal Bioluminescence (S1-S4)",
                        sig_en,
                        body_top,
                        body_bot,
                        in_scroll_area,
                    ) {
                        self.mod_manager.lighting.signal_glow_enabled = nv;
                    }
                    ly += 28.0;

                    if self.mod_manager.lighting.signal_glow_enabled {
                        let sgi = self.mod_manager.lighting.signal_glow_intensity;
                        if let Some(nv) = self.draw_slider_clipped(
                            &mut sid,
                            sub_x,
                            ly,
                            sub_w,
                            "Signal Glow Intensity",
                            sgi,
                            0.0,
                            2.0,
                            &format!("{:.2}", sgi),
                            body_top,
                            body_bot,
                            in_scroll_area,
                            enabled,
                            out,
                        ) {
                            self.mod_manager.lighting.signal_glow_intensity = nv;
                        }
                        ly += 42.0;

                        let sig_lim = crate::constants::active_signals();
                        let sel_ch = self.lighting_color_channel.min(sig_lim - 1);
                        let ch_btn_enabled = in_scroll_area && ly >= body_top && ly + 24.0 <= body_bot;
                        if ly + 26.0 >= body_top && ly <= body_bot {
                            draw_text("Signal Color:", sub_x, ly + 17.0, 14.0, COL_TEXT);
                            let sel_c = self.mod_manager.lighting.signal_colors[sel_ch];
                            draw_rectangle(sub_x + sub_w - 36.0, ly + 4.0, 36.0, 16.0, Color::new(sel_c[0], sel_c[1], sel_c[2], 1.0));
                            draw_rectangle_lines(sub_x + sub_w - 36.0, ly + 4.0, 36.0, 16.0, 1.0, COL_TEXT);
                            let bx0 = sub_x + 98.0;
                            if sig_lim <= 4 {
                                let bw = 54.0;
                                for ch in 0..4usize {
                                    let bx = bx0 + (ch as f32) * (bw + 4.0);
                                    let is_sel = sel_ch == ch;
                                    if draw_flat_button(bx, ly, bw, 24.0, &format!("   S{}", ch + 1), is_sel, false, ch_btn_enabled) {
                                        self.lighting_color_channel = ch;
                                    }
                                    let sc = self.mod_manager.lighting.signal_colors[ch];
                                    draw_rectangle(bx + 5.0, ly + 6.0, 12.0, 12.0, Color::new(sc[0], sc[1], sc[2], 1.0));
                                    draw_rectangle_lines(bx + 5.0, ly + 6.0, 12.0, 12.0, 1.0, Color::new(0.1, 0.1, 0.1, 0.9));
                                }
                            } else {
                                if draw_flat_button(bx0, ly, 36.0, 24.0, "-10", false, false, ch_btn_enabled) {
                                    self.lighting_color_channel = (sel_ch + sig_lim - 10) % sig_lim;
                                }
                                if draw_flat_button(bx0 + 40.0, ly, 26.0, 24.0, "<", false, false, ch_btn_enabled) {
                                    self.lighting_color_channel = (sel_ch + sig_lim - 1) % sig_lim;
                                }
                                let mid_x = bx0 + 70.0;
                                let mid_w = 88.0;
                                draw_flat_button(mid_x, ly, mid_w, 24.0, &format!("   S{}", sel_ch + 1), true, false, ch_btn_enabled);
                                draw_rectangle(mid_x + 6.0, ly + 6.0, 12.0, 12.0, Color::new(sel_c[0], sel_c[1], sel_c[2], 1.0));
                                draw_rectangle_lines(mid_x + 6.0, ly + 6.0, 12.0, 12.0, 1.0, Color::new(0.1, 0.1, 0.1, 0.9));
                                if draw_flat_button(mid_x + mid_w + 4.0, ly, 26.0, 24.0, ">", false, false, ch_btn_enabled) {
                                    self.lighting_color_channel = (sel_ch + 1) % sig_lim;
                                }
                                if draw_flat_button(mid_x + mid_w + 34.0, ly, 36.0, 24.0, "+10", false, false, ch_btn_enabled) {
                                    self.lighting_color_channel = (sel_ch + 10) % sig_lim;
                                }
                            }
                        }
                        ly += 30.0;

                        let active_ch = self.lighting_color_channel.min(sig_lim - 1);
                        let ch_lbl = active_ch + 1;
                        let mut col = self.mod_manager.lighting.signal_colors[active_ch];
                        if let Some(nv) = self.draw_slider_clipped(
                            &mut sid,
                            sub_x + 8.0,
                            ly,
                            sub_w - 8.0,
                            &format!("S{} Red", ch_lbl),
                            col[0],
                            0.0,
                            1.0,
                            &format!("{:.2}", col[0]),
                            body_top,
                            body_bot,
                            in_scroll_area,
                            enabled,
                            out,
                        ) {
                            col[0] = nv;
                            self.mod_manager.lighting.signal_colors[active_ch] = col;
                        }
                        ly += 40.0;
                        if let Some(nv) = self.draw_slider_clipped(
                            &mut sid,
                            sub_x + 8.0,
                            ly,
                            sub_w - 8.0,
                            &format!("S{} Green", ch_lbl),
                            col[1],
                            0.0,
                            1.0,
                            &format!("{:.2}", col[1]),
                            body_top,
                            body_bot,
                            in_scroll_area,
                            enabled,
                            out,
                        ) {
                            col[1] = nv;
                            self.mod_manager.lighting.signal_colors[active_ch] = col;
                        }
                        ly += 40.0;
                        if let Some(nv) = self.draw_slider_clipped(
                            &mut sid,
                            sub_x + 8.0,
                            ly,
                            sub_w - 8.0,
                            &format!("S{} Blue", ch_lbl),
                            col[2],
                            0.0,
                            1.0,
                            &format!("{:.2}", col[2]),
                            body_top,
                            body_bot,
                            in_scroll_area,
                            enabled,
                            out,
                        ) {
                            col[2] = nv;
                            self.mod_manager.lighting.signal_colors[active_ch] = col;
                        }
                        ly += 42.0;
                    }

                    let sun_ov = self.mod_manager.lighting.sun_override_enabled;
                    if let Some(nv) = draw_checkbox_clipped(
                        sub_x,
                        ly,
                        sub_w,
                        "Sun Angle Override (off = Auto from Substrate)",
                        sun_ov,
                        body_top,
                        body_bot,
                        in_scroll_area,
                    ) {
                        self.mod_manager.lighting.sun_override_enabled = nv;
                    }
                    ly += 28.0;

                    if self.mod_manager.lighting.sun_override_enabled {
                        let sdeg = self.mod_manager.lighting.sun_override_deg;
                        if let Some(nv) = self.draw_slider_clipped(
                            &mut sid,
                            sub_x,
                            ly,
                            sub_w,
                            "Sun Angle",
                            sdeg,
                            0.0,
                            360.0,
                            &format!("{:.0} deg", sdeg),
                            body_top,
                            body_bot,
                            in_scroll_area,
                            enabled,
                            out,
                        ) {
                            self.mod_manager.lighting.sun_override_deg = nv;
                        }
                        ly += 42.0;
                    }

                    if ly + 26.0 >= body_top && ly <= body_bot {
                        if draw_flat_button(sub_x, ly, 126.0, 24.0, "Save to mod.toml", true, false, in_scroll_area) {
                            save_lighting_req = true;
                        }
                        if draw_flat_button(sub_x + 134.0, ly, 118.0, 24.0, "Reset Defaults", false, false, in_scroll_area) {
                            reset_lighting_req = true;
                        }
                    }
                    ly += 34.0;
                    draw_rectangle_lines(lx, panel_start - 2.0, cw, ly - panel_start, 1.0, COL_DISABLED_BORDER);
                    y = ly + 8.0;
                }

                if *kind == ModKind::Code && *is_en && !params.is_empty() {
                    let sub_x = lx + 8.0;
                    let sub_w = cw - 16.0;
                    let panel_start = y;
                    let mut ly = y + 8.0;

                    for (pi, p) in params.iter().enumerate() {
                        let val_str = if p.min < 0.0 {
                            format!("{:+.2}", p.value)
                        } else {
                            format!("{:.2}", p.value)
                        };
                        if let Some(nv) = self.draw_slider_clipped(
                            &mut sid,
                            sub_x,
                            ly,
                            sub_w,
                            &p.label,
                            p.value,
                            p.min,
                            p.max,
                            &val_str,
                            body_top,
                            body_bot,
                            in_scroll_area,
                            enabled,
                            out,
                        ) {
                            param_updates.push((idx, pi, nv));
                        }
                        ly += 42.0;
                    }

                    if ly + 26.0 >= body_top && ly <= body_bot {
                        if draw_flat_button(sub_x, ly, 126.0, 24.0, "Save to mod.toml", true, false, in_scroll_area) {
                            save_code_req = Some(idx);
                        }
                        if draw_flat_button(sub_x + 134.0, ly, 118.0, 24.0, "Reset Defaults", false, false, in_scroll_area) {
                            reset_code_req = Some(idx);
                        }
                    }
                    ly += 34.0;
                    draw_rectangle_lines(lx, panel_start - 2.0, cw, ly - panel_start, 1.0, COL_DISABLED_BORDER);
                    y = ly + 8.0;
                }
            }
        }
        clear_scissor_rect();

        for (e_idx, p_idx, nv) in param_updates {
            if let Some(entry) = self.mod_manager.entries.get_mut(e_idx) {
                if let Some(p) = entry.params.get_mut(p_idx) {
                    p.value = nv.clamp(p.min, p.max);
                }
            }
        }

        self.mods_max_scroll = ((y - start_y) - body_h).max(0.0);
        self.mods_scroll = self.mods_scroll.clamp(0.0, self.mods_max_scroll);
        draw_scrollbar(px + pw - 9.0, body_top + 2.0, (body_h - 4.0).max(0.0), self.mods_scroll, self.mods_max_scroll);

        draw_rectangle(px, body_bot, pw, footer_h, COL_BG);
        draw_line(px, body_bot, px + pw, body_bot, 1.5, COL_BORDER);
        draw_text("Drop mods into ./mods/  |  v0.1.0", px + 14.0, body_bot + 21.0, 12.5, COL_TEXT_DIM);
        if draw_flat_button(px + pw - 70.0, body_bot + 5.0, 56.0, 24.0, "Bug?", false, false, enabled) {
            self.report_bug(world);
        }

        if do_refresh {
            self.mod_manager.refresh();
            self.set_toast(format!("Refreshed ./mods/ ({} mod(s) found)", self.mod_manager.entries.len()), false);
            self.drain_mod_toasts();
        }
        if do_import_file {
            if let Some(path) = pick_file_guarded("Mod Manifest", &["toml"]) {
                match self.mod_manager.import_mod(&path) {
                    Ok(msg) => self.set_toast(msg, false),
                    Err(e) => self.set_toast(e, true),
                }
                self.drain_mod_toasts();
            }
        }
        if do_import_dir {
            if let Some(path) = pick_folder_guarded() {
                match self.mod_manager.import_mod(&path) {
                    Ok(msg) => self.set_toast(msg, false),
                    Err(e) => self.set_toast(e, true),
                }
                self.drain_mod_toasts();
            }
        }
        if let Some((idx, nv)) = toggle_req {
            if let Err(e) = self.mod_manager.set_enabled(idx, nv) {
                self.set_toast(e, true);
            }
            self.drain_mod_toasts();
        }
        if reset_lighting_req {
            self.mod_manager.lighting = LightingConfig::default();
            self.set_toast("Reset lighting mod settings to defaults", false);
        }
        if save_lighting_req {
            match self.mod_manager.save_lighting_config() {
                Ok(()) => {
                    push_audio_cue(AudioSlot::Save);
                    self.set_toast("Saved lighting settings to mod.toml", false);
                }
                Err(e) => self.set_toast(e, true),
            }
        }
        if let Some(idx) = reset_code_req {
            self.mod_manager.reset_code_params(idx);
            self.set_toast("Reset mod parameters to defaults", false);
        }
        if let Some(idx) = save_code_req {
            match self.mod_manager.save_code_params(idx) {
                Ok(()) => {
                    push_audio_cue(AudioSlot::Save);
                    self.set_toast("Saved mod parameters to mod.toml", false);
                }
                Err(e) => self.set_toast(e, true),
            }
        }
    }

    fn draw_genome_panel(&mut self, renderer: &mut Renderer, world: &mut World, sh: f32, widgets_enabled: bool, out: &mut UiOutput) -> bool {
        let mut opened_dd = false;
        let (px, py, pw, ph) = (0.0, TOP_BAR_H, GENOME_PANEL_W, sh - TOP_BAR_H);
        draw_rectangle(px, py, pw, ph, COL_PANEL);
        if self.edit_mode >= MAX_MODES { self.edit_mode = 0; }
        if self.preview_auto {
            self.preview_time += (get_frame_time() as f64) * 5.0;
            if self.preview_time > 48.0 { self.preview_time = 0.0; }
            self.preview_dirty = true;
        }
        if self.preview_dirty { self.rebuild_genome_preview(&world.working_genome); }

        let (prev_x, prev_y, prev_w, prev_h) = (px + 10.0, py + 8.0, pw - 20.0, 175.0);
        let mode_bar_y = prev_y + prev_h + 46.0;
        let clip_bar_y = mode_bar_y + 38.0;
        let io_bar_y = clip_bar_y + 32.0;
        let body_top = io_bar_y + 32.0;
        let body_bot = py + ph - 8.0;

        let mouse: Vec2 = mouse_position().into();
        let in_scroll_area = widgets_enabled && point_in_rect(mouse, px, body_top, pw, body_bot - body_top);
        if in_scroll_area {
            let (_, wy) = mouse_wheel();
            self.genome_scroll = (self.genome_scroll - wheel_delta(wy)).clamp(0.0, self.genome_max_scroll);
        }

        let (lx, cw) = (px + 14.0, pw - 32.0);
        let start_y = body_top + 10.0 - self.genome_scroll;
        let mut y = start_y;

        let initial_mode = world.working_genome.initial_mode;
        let mut mode = world.working_genome.modes[self.edit_mode];
        let c1_type = world.working_genome.modes[mode.child1_mode.min(MAX_MODES - 1)].cell_type;
        let c2_type = world.working_genome.modes[mode.child2_mode.min(MAX_MODES - 1)].cell_type;
        let copy_type = world.working_genome.modes[mode.copy_from_mode.min(MAX_MODES - 1)].cell_type;
        let comp_type = world.working_genome.modes[mode.gamete_comp_mode.min(MAX_MODES - 1)].cell_type;
        let stem1_type = world.working_genome.modes[mode.stem_path1_mode.min(MAX_MODES - 1)].cell_type;
        let stem2_type = world.working_genome.modes[mode.stem_path2_mode.min(MAX_MODES - 1)].cell_type;
        let mut changed = false;
        let mut new_initial_mode = None;
        let mut apply_osc_request: Option<(usize, usize, f64, usize)> = None;

        push_scissor_rect(px, body_top, pw, (body_bot - body_top).max(0.0));

        if y + 26.0 >= body_top && y <= body_bot {
            if draw_radio(lx, y, 160.0, "Initial:", initial_mode == self.edit_mode, in_scroll_area) { new_initial_mode = Some(self.edit_mode); }
            draw_text("Cell type:", lx + 178.0, y + 18.0, 15.0, COL_TEXT_DIM);
            let ct_rect = Rect::new(lx + 260.0, y - 2.0, cw - 260.0, 26.0);
            if draw_flat_button(ct_rect.x, ct_rect.y, ct_rect.w, ct_rect.h, &format!("{} ({}) v", mode.cell_type.name(), mode.cell_type.abbr()), self.dropdown == ActiveDropdown::GenomeCellType, false, in_scroll_area) {
                self.open_dropdown(ActiveDropdown::GenomeCellType, ct_rect);
                opened_dd = true;
            }
        }
        y += 32.0;

        if y + 26.0 >= body_top && y <= body_bot {
            if let Some(v) = draw_checkbox_clipped(lx, y, 150.0, "Make adhesin", mode.make_adhesin, body_top, body_bot, in_scroll_area) { mode.make_adhesin = v; changed = true; }
            if let Some(v) = draw_checkbox_clipped(lx + 158.0, y, 130.0, "Prioritize", mode.prioritize, body_top, body_bot, in_scroll_area) { mode.prioritize = v; changed = true; }
            if let Some(v) = draw_checkbox_clipped(lx + 296.0, y, 150.0, "Snap values", self.snap_values, body_top, body_bot, in_scroll_area) { self.snap_values = v; }
        }
        y += 32.0;
        if y >= body_top && y <= body_bot { draw_line(lx, y, lx + cw, y, 1.0, COL_BORDER); }
        y += 8.0;

        if y + 28.0 >= body_top && y <= body_bot {
            draw_text("Child 1:", lx, y + 18.0, 15.0, COL_HIGHLIGHT);
            let c1_rect = Rect::new(lx + 68.0, y - 2.0, 108.0, 26.0);
            if draw_flat_button(c1_rect.x, c1_rect.y, c1_rect.w, c1_rect.h, &format!("M{} ({}) v", mode.child1_mode + 1, cell_abbr(c1_type)), self.dropdown == ActiveDropdown::GenomeChild1Mode, false, in_scroll_area) {
                self.open_dropdown(ActiveDropdown::GenomeChild1Mode, c1_rect);
                opened_dd = true;
            }
            if let Some(v) = draw_checkbox_clipped(lx + 186.0, y, 148.0, "Keep adhesin", mode.keep_adhesin1, body_top, body_bot, in_scroll_area) { mode.keep_adhesin1 = v; changed = true; }
            if let Some(v) = draw_checkbox_clipped(lx + 344.0, y, 106.0, "Mirror", mode.child1_mirror, body_top, body_bot, in_scroll_area) { mode.child1_mirror = v; changed = true; }
        }
        y += 32.0;

        if y + 28.0 >= body_top && y <= body_bot {
            draw_text("Child 2:", lx, y + 18.0, 15.0, COL_HIGHLIGHT);
            let c2_rect = Rect::new(lx + 68.0, y - 2.0, 108.0, 26.0);
            if draw_flat_button(c2_rect.x, c2_rect.y, c2_rect.w, c2_rect.h, &format!("M{} ({}) v", mode.child2_mode + 1, cell_abbr(c2_type)), self.dropdown == ActiveDropdown::GenomeChild2Mode, false, in_scroll_area) {
                self.open_dropdown(ActiveDropdown::GenomeChild2Mode, c2_rect);
                opened_dd = true;
            }
            if let Some(v) = draw_checkbox_clipped(lx + 186.0, y, 148.0, "Keep adhesin", mode.keep_adhesin2, body_top, body_bot, in_scroll_area) { mode.keep_adhesin2 = v; changed = true; }
            if let Some(v) = draw_checkbox_clipped(lx + 344.0, y, 106.0, "Mirror", mode.child2_mirror, body_top, body_bot, in_scroll_area) { mode.child2_mirror = v; changed = true; }
        }
        y += 32.0;
        if y >= body_top && y <= body_bot { draw_line(lx, y, lx + cw, y, 1.0, COL_BORDER); }
        y += 10.0;

        let mut sid = 200usize;
        let sm = mode.split_mass as f32;
        let sm_txt = if sm > MAX_MASS as f32 {
            "Never split".to_string()
        } else if sm <= 0.0775 {
            "Cell will split at age 0.50 h".to_string()
        } else {
            format!("{:.2} ng", sm * 10.0)
        };
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Split mass", sm, 0.077, 0.365, &sm_txt, body_top, body_bot, in_scroll_area, widgets_enabled, out) {
            mode.split_mass = self.maybe_snap(nv, 0.077, 0.365) as f64;
            changed = true;
        }
        y += 42.0;
        let sr = mode.split_ratio as f32;
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Split ratio", sr, 0.10, 0.90, &format!("{:.0}% / {:.0}%", (1.0 - sr) * 100.0, sr * 100.0), body_top, body_bot, in_scroll_area, widgets_enabled, out) { mode.split_ratio = self.maybe_snap(nv, 0.10, 0.90) as f64; changed = true; }
        y += 42.0;
        let sa_deg = (mode.split_angle * 180.0 / PI) as f32;
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Split angle", sa_deg, -180.0, 180.0, &format!("{:.0} deg", sa_deg), body_top, body_bot, in_scroll_area, widgets_enabled, out) { mode.split_angle = (self.maybe_snap_angle(nv) as f64) * PI / 180.0; changed = true; }
        y += 42.0;
        let c1_deg = (mode.child1_angle * 180.0 / PI) as f32;
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Child 1 angle", c1_deg, -180.0, 180.0, &format!("{:.0} deg", c1_deg), body_top, body_bot, in_scroll_area, widgets_enabled, out) { mode.child1_angle = (self.maybe_snap_angle(nv) as f64) * PI / 180.0; changed = true; }
        y += 42.0;
        let c2_deg = (mode.child2_angle * 180.0 / PI) as f32;
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Child 2 angle", c2_deg, -180.0, 180.0, &format!("{:.0} deg", c2_deg), body_top, body_bot, in_scroll_area, widgets_enabled, out) { mode.child2_angle = (self.maybe_snap_angle(nv) as f64) * PI / 180.0; changed = true; }
        y += 42.0;
        let np = mode.nutrient_priority as f32;
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Nutrient priority", np, 0.1, 10.0, &format!("{:.2}", np), body_top, body_bot, in_scroll_area, widgets_enabled, out) { mode.nutrient_priority = self.maybe_snap(nv, 0.1, 10.0) as f64; changed = true; }
        y += 42.0;
        let c_stiff = mode.stiffness as f32;
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Cell stiffness", c_stiff, 0.5, 2.0, &format!("{:.2}", c_stiff), body_top, body_bot, in_scroll_area, widgets_enabled, out) { mode.stiffness = self.maybe_snap(nv, 0.5, 2.0) as f64; changed = true; }
        y += 42.0;
        let astiff = mode.adhesin_stiffness as f32;
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Adhesin stiffness", astiff, 0.5, 35.0, &format!("{:.1}", astiff), body_top, body_bot, in_scroll_area, widgets_enabled, out) { mode.adhesin_stiffness = self.maybe_snap(nv, 0.5, 35.0) as f64; changed = true; }
        y += 42.0;
        if y + 20.0 >= body_top && y <= body_bot {
            draw_rectangle(lx + cw - 98.0, y + 1.0, 40.0, 14.0, Color::new(mode.color[0], mode.color[1], mode.color[2], 1.0));
            draw_rectangle_lines(lx + cw - 98.0, y + 1.0, 40.0, 14.0, 1.0, COL_TEXT);
        }
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Red color", mode.color[0], 0.0, 1.0, &format!("{:.2}", mode.color[0]), body_top, body_bot, in_scroll_area, widgets_enabled, out) { mode.color[0] = self.maybe_snap(nv, 0.0, 1.0); changed = true; }
        y += 42.0;
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Green color", mode.color[1], 0.0, 1.0, &format!("{:.2}", mode.color[1]), body_top, body_bot, in_scroll_area, widgets_enabled, out) { mode.color[1] = self.maybe_snap(nv, 0.0, 1.0); changed = true; }
        y += 42.0;
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Blue color", mode.color[2], 0.0, 1.0, &format!("{:.2}", mode.color[2]), body_top, body_bot, in_scroll_area, widgets_enabled, out) { mode.color[2] = self.maybe_snap(nv, 0.0, 1.0); changed = true; }
        y += 42.0;
        let alen = mode.adhesin_length as f32;
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Adhesin length", alen, 0.0, 0.01, &format!("{:.4}", alen), body_top, body_bot, in_scroll_area, widgets_enabled, out) { mode.adhesin_length = nv as f64; changed = true; }
        y += 42.0;
        let mc = mode.max_connections as f32;
        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Max connections", mc, 1.0, 20.0, &format!("{}", mc.round() as usize), body_top, body_bot, in_scroll_area, widgets_enabled, out) { mode.max_connections = nv.round() as usize; changed = true; }
        y += 46.0;

        match mode.cell_type {
            CellType::Flagellocyte => {
                if mode.swim_signal.eq_type == 0 {
                    let sf = mode.swim_force as f32;
                    if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Swim force", sf, 0.0, 1.0, &format!("{:.2}", sf), body_top, body_bot, in_scroll_area, widgets_enabled, out) { mode.swim_force = self.maybe_snap(nv, 0.0, 1.0) as f64; changed = true; }
                    y += 42.0;
                }
                if self.draw_signal_param_editor(&mut sid, &mut y, lx, cw, "Swim force signal", &mut mode.swim_signal, body_top, body_bot, in_scroll_area, widgets_enabled, out) { changed = true; }
            }
            CellType::Buoyocyte => {
                if mode.density_signal.eq_type == 0 {
                    let dens = mode.density as f32;
                    if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Cell density", dens, -3.3, 3.3, &format!("{:+.2}", dens), body_top, body_bot, in_scroll_area, widgets_enabled, out) { mode.density = self.maybe_snap(nv, -3.3, 3.3) as f64; changed = true; }
                    y += 42.0;
                }
                if self.draw_signal_param_editor(&mut sid, &mut y, lx, cw, "Density signal", &mut mode.density_signal, body_top, body_bot, in_scroll_area, widgets_enabled, out) { changed = true; }
            }
            CellType::Virocyte => {
                if y + 28.0 >= body_top && y <= body_bot {
                    draw_text("Copy from mode:", lx, y + 18.0, 15.0, COL_HIGHLIGHT);
                    let vc_rect = Rect::new(lx + 144.0, y - 2.0, cw - 144.0, 26.0);
                    if draw_flat_button(vc_rect.x, vc_rect.y, vc_rect.w, vc_rect.h, &format!("M{} ({}) v", mode.copy_from_mode + 1, cell_abbr(copy_type)), self.dropdown == ActiveDropdown::GenomeViroCopyMode, false, in_scroll_area) {
                        self.open_dropdown(ActiveDropdown::GenomeViroCopyMode, vc_rect);
                        opened_dd = true;
                    }
                }
                y += 38.0;
            }
            CellType::Myocyte => {
                if mode.contract_signal.eq_type == 0 {
                    let mc_v = mode.myocyte_contract as f32;
                    if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Muscle contract", mc_v, -0.5, 0.5, &format!("{:+.2}", mc_v), body_top, body_bot, in_scroll_area, widgets_enabled, out) { mode.myocyte_contract = nv as f64; changed = true; }
                    y += 42.0;
                }
                if self.draw_signal_param_editor(&mut sid, &mut y, lx, cw, "Contract signal", &mut mode.contract_signal, body_top, body_bot, in_scroll_area, widgets_enabled, out) { changed = true; }
                if mode.bend_signal.eq_type == 0 {
                    let mb_v = mode.myocyte_bend as f32;
                    if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Muscle bend", mb_v, -1.0, 1.0, &format!("{:+.2}", mb_v), body_top, body_bot, in_scroll_area, widgets_enabled, out) { mode.myocyte_bend = nv as f64; changed = true; }
                    y += 42.0;
                }
                if self.draw_signal_param_editor(&mut sid, &mut y, lx, cw, "Bend signal", &mut mode.bend_signal, body_top, body_bot, in_scroll_area, widgets_enabled, out) { changed = true; }
                if mode.lift_signal.eq_type == 0 {
                    let ml_v = mode.myocyte_lift as f32;
                    if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Muscle lift", ml_v, -1.0, 1.0, &format!("{:+.2}", ml_v), body_top, body_bot, in_scroll_area, widgets_enabled, out) { mode.myocyte_lift = nv as f64; changed = true; }
                    y += 42.0;
                }
                if self.draw_signal_param_editor(&mut sid, &mut y, lx, cw, "Lift signal", &mut mode.lift_signal, body_top, body_bot, in_scroll_area, widgets_enabled, out) { changed = true; }
            }
            CellType::Ciliocyte => {
                if mode.bend_signal.eq_type == 0 {
                    let cl_v = mode.cilia_left as f32;
                    if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Left cilia speed", cl_v, -1.0, 1.0, &format!("{:+.2}", cl_v), body_top, body_bot, in_scroll_area, widgets_enabled, out) { mode.cilia_left = nv as f64; changed = true; }
                    y += 42.0;
                }
                if self.draw_signal_param_editor(&mut sid, &mut y, lx, cw, "Left cilia signal", &mut mode.bend_signal, body_top, body_bot, in_scroll_area, widgets_enabled, out) { changed = true; }
                if mode.lift_signal.eq_type == 0 {
                    let cr_v = mode.cilia_right as f32;
                    if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Right cilia speed", cr_v, -1.0, 1.0, &format!("{:+.2}", cr_v), body_top, body_bot, in_scroll_area, widgets_enabled, out) { mode.cilia_right = nv as f64; changed = true; }
                    y += 42.0;
                }
                if self.draw_signal_param_editor(&mut sid, &mut y, lx, cw, "Right cilia signal", &mut mode.lift_signal, body_top, body_bot, in_scroll_area, widgets_enabled, out) { changed = true; }
            }
            CellType::Stemocyte => {
                if y + 28.0 >= body_top && y <= body_bot {
                    draw_text("Path 1 mode:", lx, y + 18.0, 15.0, COL_HIGHLIGHT);
                    let sp1_rect = Rect::new(lx + 118.0, y - 2.0, cw - 118.0, 26.0);
                    if draw_flat_button(sp1_rect.x, sp1_rect.y, sp1_rect.w, sp1_rect.h, &format!("M{} ({}) v", mode.stem_path1_mode + 1, cell_abbr(stem1_type)), self.dropdown == ActiveDropdown::GenomeStemPath1Mode, false, in_scroll_area) {
                        self.open_dropdown(ActiveDropdown::GenomeStemPath1Mode, sp1_rect);
                        opened_dd = true;
                    }
                }
                y += 34.0;
                if y + 28.0 >= body_top && y <= body_bot {
                    draw_text("Path 2 mode:", lx, y + 18.0, 15.0, COL_HIGHLIGHT);
                    let sp2_rect = Rect::new(lx + 118.0, y - 2.0, cw - 118.0, 26.0);
                    if draw_flat_button(sp2_rect.x, sp2_rect.y, sp2_rect.w, sp2_rect.h, &format!("M{} ({}) v", mode.stem_path2_mode + 1, cell_abbr(stem2_type)), self.dropdown == ActiveDropdown::GenomeStemPath2Mode, false, in_scroll_area) {
                        self.open_dropdown(ActiveDropdown::GenomeStemPath2Mode, sp2_rect);
                        opened_dd = true;
                    }
                }
                y += 34.0;
                if y + 20.0 >= body_top && y <= body_bot { draw_text("Differentiates to Path 1 / Path 2 when Signal > 0.5:", lx, y + 14.0, 14.0, COL_GREEN_TEXT); }
                y += 24.0;
                if self.draw_signal_param_editor(&mut sid, &mut y, lx, cw, "Stem Signal 1 (Path 1)", &mut mode.stem_signal1, body_top, body_bot, in_scroll_area, widgets_enabled, out) { changed = true; }
                if self.draw_signal_param_editor(&mut sid, &mut y, lx, cw, "Stem Signal 2 (Path 2)", &mut mode.stem_signal2, body_top, body_bot, in_scroll_area, widgets_enabled, out) { changed = true; }
            }
            CellType::Senseocyte | CellType::Stereocyte => {
                if y + 28.0 >= body_top && y <= body_bot {
                    draw_text("Smell type:", lx, y + 18.0, 15.0, COL_HIGHLIGHT);
                    let st_rect = Rect::new(lx + 110.0, y - 2.0, cw - 110.0, 26.0);
                    if draw_flat_button(st_rect.x, st_rect.y, st_rect.w, st_rect.h, &format!("{} v", sense_type_label(mode.sense_type)), self.dropdown == ActiveDropdown::GenomeSenseType, false, in_scroll_area) {
                        self.open_dropdown(ActiveDropdown::GenomeSenseType, st_rect);
                        opened_dd = true;
                    }
                }
                y += 34.0;
                if y + 28.0 >= body_top && y <= body_bot {
                    draw_text("Output channel:", lx, y + 18.0, 15.0, COL_TEXT);
                    let sig_lim = crate::constants::active_signals();
                    if sig_lim <= crate::constants::VANILLA_SIGNALS {
                        for ch in 0..4 {
                            if draw_flat_button(lx + 148.0 + (ch as f32) * 58.0, y - 2.0, 52.0, 24.0, &format!("S{}", ch + 1), mode.sense_channel == ch, false, in_scroll_area) { mode.sense_channel = ch; changed = true; }
                        }
                    } else {
                        let cur = mode.sense_channel.min(sig_lim - 1);
                        if draw_flat_button(lx + 148.0, y - 2.0, 38.0, 24.0, "-10", false, false, in_scroll_area) { mode.sense_channel = (cur + sig_lim - 10) % sig_lim; changed = true; }
                        if draw_flat_button(lx + 190.0, y - 2.0, 28.0, 24.0, "<", false, false, in_scroll_area) { mode.sense_channel = (cur + sig_lim - 1) % sig_lim; changed = true; }
                        let _ = draw_flat_button(lx + 222.0, y - 2.0, 74.0, 24.0, &format!("S{}", cur + 1), true, false, in_scroll_area);
                        if draw_flat_button(lx + 300.0, y - 2.0, 28.0, 24.0, ">", false, false, in_scroll_area) { mode.sense_channel = (cur + 1) % sig_lim; changed = true; }
                        if draw_flat_button(lx + 332.0, y - 2.0, 42.0, 24.0, "+10", false, false, in_scroll_area) { mode.sense_channel = (cur + 10) % sig_lim; changed = true; }
                    }
                }
                y += 34.0;
                let sam = mode.sense_amount as f32;
                if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Output amount", sam, -60.0, 60.0, &format!("{:+.1}", sam), body_top, body_bot, in_scroll_area, widgets_enabled, out) { mode.sense_amount = self.maybe_snap(nv, -60.0, 60.0) as f64; changed = true; }
                y += 42.0;
                if mode.sense_type == 0 {
                    if y + 20.0 >= body_top && y <= body_bot {
                        draw_text("Target cell color filter:", lx, y + 14.0, 14.0, COL_TEXT_DIM);
                        draw_rectangle(lx + cw - 52.0, y + 1.0, 52.0, 14.0, Color::new(mode.sense_color[0], mode.sense_color[1], mode.sense_color[2], 1.0));
                        draw_rectangle_lines(lx + cw - 52.0, y + 1.0, 52.0, 14.0, 1.0, COL_TEXT);
                    }
                    y += 22.0;
                    for (ci, clbl) in ["Filter red", "Filter green", "Filter blue"].iter().enumerate() {
                        if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, clbl, mode.sense_color[ci], 0.0, 1.0, &format!("{:.2}", mode.sense_color[ci]), body_top, body_bot, in_scroll_area, widgets_enabled, out) { mode.sense_color[ci] = self.maybe_snap(nv, 0.0, 1.0); changed = true; }
                        y += 42.0;
                    }
                    let thr = mode.sense_threshold as f32;
                    let thr_max = 3.0_f32.sqrt();
                    if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Color threshold", thr, 0.0, thr_max, &format!("{:.2}", thr), body_top, body_bot, in_scroll_area, widgets_enabled, out) { mode.sense_threshold = self.maybe_snap(nv, 0.0, thr_max) as f64; changed = true; }
                    y += 42.0;
                }
            }
            CellType::Secrocyte => {
                if y + 28.0 >= body_top && y <= body_bot {
                    draw_text("Secretion:", lx, y + 18.0, 15.0, COL_HIGHLIGHT);
                    let sec_rect = Rect::new(lx + 110.0, y - 2.0, cw - 110.0, 26.0);
                    if draw_flat_button(sec_rect.x, sec_rect.y, sec_rect.w, sec_rect.h, &format!("{} v", secretion_type_label(mode.secretion_type)), self.dropdown == ActiveDropdown::GenomeSecretionType, false, in_scroll_area) {
                        self.open_dropdown(ActiveDropdown::GenomeSecretionType, sec_rect);
                        opened_dd = true;
                    }
                }
                y += 38.0;
            }
            CellType::Nitrocyte => {
                if y + 24.0 >= body_top && y <= body_bot { draw_text("Fixes atmospheric nitrogen to keep nitrate at 100%.", lx, y + 16.0, 14.0, COL_GREEN_TEXT); }
                y += 28.0;
            }
            CellType::Gamete => {
                if y + 28.0 >= body_top && y <= body_bot {
                    draw_text("Mode after fusion:", lx, y + 18.0, 15.0, COL_HIGHLIGHT);
                    let z_rect = Rect::new(lx + 150.0, y - 2.0, cw - 150.0, 26.0);
                    if draw_flat_button(z_rect.x, z_rect.y, z_rect.w, z_rect.h, &format!("M{} ({}) v", mode.copy_from_mode + 1, cell_abbr(copy_type)), self.dropdown == ActiveDropdown::GenomeViroCopyMode, false, in_scroll_area) {
                        self.open_dropdown(ActiveDropdown::GenomeViroCopyMode, z_rect);
                        opened_dd = true;
                    }
                }
                y += 34.0;
                if y + 28.0 >= body_top && y <= body_bot {
                    draw_text("Compatible mode:", lx, y + 18.0, 15.0, COL_HIGHLIGHT);
                    let gc_rect = Rect::new(lx + 150.0, y - 2.0, cw - 150.0, 26.0);
                    if draw_flat_button(gc_rect.x, gc_rect.y, gc_rect.w, gc_rect.h, &format!("M{} ({}) v", mode.gamete_comp_mode + 1, cell_abbr(comp_type)), self.dropdown == ActiveDropdown::GenomeGameteCompMode, false, in_scroll_area) {
                        self.open_dropdown(ActiveDropdown::GenomeGameteCompMode, gc_rect);
                        opened_dd = true;
                    }
                }
                y += 34.0;
                if y + 28.0 >= body_top && y <= body_bot {
                    draw_text("Telomeres:", lx, y + 18.0, 15.0, COL_TEXT);
                    let btn_w = (cw - 114.0) / (TELOMERE_VALUES.len() as f32) - 4.0;
                    for (tidx, &tval) in TELOMERE_VALUES.iter().enumerate() {
                        let lbl = if tval < 0 { "Inf".to_string() } else { format!("{}", tval) };
                        if draw_flat_button(lx + 114.0 + (tidx as f32) * (btn_w + 4.0), y - 2.0, btn_w, 24.0, &lbl, mode.telomeres_idx == tidx, false, in_scroll_area) { mode.telomeres_idx = tidx; changed = true; }
                    }
                }
                y += 32.0;
                if y + 20.0 >= body_top && y <= body_bot { draw_text("50/50 diploid genome crossover; mass capped at 3.6 ng.", lx, y + 14.0, 13.0, COL_TEXT_DIM); }
                y += 24.0;
            }
            CellType::Neurocyte => {
                if y + 22.0 >= body_top && y <= body_bot { draw_text("Coupled Oscillator Preset:", lx, y + 16.0, 15.0, COL_HIGHLIGHT); }
                y += 26.0;
                if y + 26.0 >= body_top && y <= body_bot {
                    draw_text("Channels:", lx, y + 17.0, 14.0, COL_TEXT_DIM);
                    for ch in 0..4 {
                        if draw_flat_button(lx + 78.0 + (ch as f32) * 34.0, y, 30.0, 22.0, &format!("S{}", ch + 1), self.osc_ch1 == ch, false, in_scroll_area) {
                            self.osc_ch1 = ch;
                            if self.osc_ch2 == ch { self.osc_ch2 = (ch + 1) % 4; }
                        }
                    }
                    draw_text("<>", lx + 218.0, y + 16.0, 14.0, COL_TEXT_DIM);
                    for ch in 0..4 {
                        if draw_flat_button(lx + 240.0 + (ch as f32) * 34.0, y, 30.0, 22.0, &format!("S{}", ch + 1), self.osc_ch2 == ch, false, in_scroll_area) {
                            self.osc_ch2 = ch;
                            if self.osc_ch1 == ch { self.osc_ch1 = (ch + 1) % 4; }
                        }
                    }
                }
                y += 30.0;
                let op = self.osc_period as f32;
                if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Oscillator period", op, 0.25, 9.25, &format!("{:.2} h", op), body_top, body_bot, in_scroll_area, widgets_enabled, out) { self.osc_period = nv as f64; }
                y += 42.0;
                let ol = self.osc_links as f32;
                if let Some(nv) = self.draw_slider_clipped(&mut sid, lx, y, cw, "Adhesin connections", ol, 0.0, 5.0, &format!("{}", ol.round() as usize), body_top, body_bot, in_scroll_area, widgets_enabled, out) { self.osc_links = nv.round() as usize; }
                y += 42.0;
                if y + 28.0 >= body_top && y <= body_bot && draw_flat_button(lx, y, cw, 26.0, "Apply Coupled Oscillator Preset", true, false, in_scroll_area) {
                    apply_osc_request = Some((self.osc_ch1, self.osc_ch2, self.osc_period, self.osc_links));
                }
                y += 36.0;
                if y >= body_top && y <= body_bot { draw_line(lx, y, lx + cw, y, 1.0, COL_DISABLED_BORDER); }
                y += 10.0;
                for slot in 0..4 {
                    if self.draw_signal_output_editor(&mut sid, &mut y, lx, cw, slot, &mut mode.neuro_outputs[slot], body_top, body_bot, in_scroll_area, widgets_enabled, out) { changed = true; }
                }
            }
            _ => {}
        }
        y += 20.0;
        clear_scissor_rect();

        self.genome_max_scroll = ((y - start_y) - (body_bot - body_top)).max(0.0);
        self.genome_scroll = self.genome_scroll.clamp(0.0, self.genome_max_scroll);

        if new_initial_mode.is_some() || changed || apply_osc_request.is_some() {
            let g = Arc::make_mut(&mut world.working_genome);
            if let Some(init_m) = new_initial_mode { g.initial_mode = init_m; }
            if changed { mode.active = true; g.modes[self.edit_mode] = mode; }
            if let Some((ch1, ch2, period, links)) = apply_osc_request { g.apply_oscillator_preset(self.edit_mode, ch1, ch2, period, links); }
            self.preview_dirty = true;
        }

        draw_scrollbar(px + pw - 9.0, body_top + 2.0, body_bot - body_top - 4.0, self.genome_scroll, self.genome_max_scroll);
        draw_rectangle(px, py, pw, body_top - py, COL_PANEL);
        self.draw_preview_box(renderer, prev_x, prev_y, prev_w, prev_h, widgets_enabled, out);

        let seek_y = prev_y + prev_h + 8.0;
        if draw_flat_button(prev_x, seek_y, 64.0, 24.0, if self.preview_auto { "Pause" } else { "Play" }, self.preview_auto, false, widgets_enabled) {
            self.preview_auto = !self.preview_auto;
        }
        let mut t_sid = 299usize;
        if let Some(nt) = self.draw_slider_clipped(&mut t_sid, prev_x + 74.0, seek_y - 4.0, prev_w - 74.0, "Preview time", self.preview_time as f32, 0.0, 48.0, &format!("{:.2} h", self.preview_time), py, sh, widgets_enabled, widgets_enabled, out) {
            self.preview_time = nt as f64;
            self.preview_auto = false;
            self.preview_dirty = true;
        }

        draw_line(px, mode_bar_y - 4.0, px + pw, mode_bar_y - 4.0, 1.5, COL_BORDER);
        if draw_flat_button(px + 10.0, mode_bar_y + 4.0, 74.0, 28.0, "Save", false, false, widgets_enabled) {
            self.save_name_str = format!("Custom {}", self.gene_bank.len() + 1);
            self.modal = ActiveModal::SaveGenome;
            self.close_dropdown();
        }
        let load_rect = Rect::new(px + 90.0, mode_bar_y + 4.0, 78.0, 28.0);
        if draw_flat_button(load_rect.x, load_rect.y, load_rect.w, load_rect.h, "Load v", self.dropdown == ActiveDropdown::GenomeLoadBank, false, widgets_enabled) {
            self.load_bank_scroll = 0.0;
            self.open_dropdown(ActiveDropdown::GenomeLoadBank, load_rect);
            opened_dd = true;
        }
        draw_text("Edit mode:", px + 182.0, mode_bar_y + 23.0, 15.0, COL_TEXT_DIM);
        let mode_lim = crate::constants::active_modes();
        if draw_flat_button(px + 266.0, mode_bar_y + 4.0, 28.0, 28.0, "<", false, false, widgets_enabled) { self.edit_mode = (self.edit_mode + mode_lim - 1) % mode_lim; }
        let edit_mode_rect = Rect::new(px + 298.0, mode_bar_y + 4.0, 158.0, 28.0);
        if draw_flat_button(edit_mode_rect.x, edit_mode_rect.y, edit_mode_rect.w, edit_mode_rect.h, &format!("M{} ({}) v", self.edit_mode + 1, cell_abbr(world.working_genome.modes[self.edit_mode].cell_type)), self.dropdown == ActiveDropdown::GenomeEditMode, false, widgets_enabled) {
            self.open_dropdown(ActiveDropdown::GenomeEditMode, edit_mode_rect);
            opened_dd = true;
        }
        if draw_flat_button(px + 460.0, mode_bar_y + 4.0, 28.0, 28.0, ">", false, false, widgets_enabled) { self.edit_mode = (self.edit_mode + 1) % mode_lim; }

        if draw_flat_button(px + 10.0, clip_bar_y + 2.0, 152.0, 26.0, "Copy Mode", false, false, widgets_enabled) {
            self.mode_clipboard = Some(world.working_genome.modes[self.edit_mode]);
            self.clipboard_from_mode = Some(self.edit_mode);
        }
        let has_clip = self.mode_clipboard.is_some();
        let paste_lbl = match self.clipboard_from_mode { Some(src_idx) => format!("Paste Mode (M{})", src_idx + 1), None => "Paste Mode".to_string() };
        if draw_flat_button_muted(px + 170.0, clip_bar_y + 2.0, 160.0, 26.0, &paste_lbl, has_clip, false, widgets_enabled && has_clip, !has_clip) {
            if let Some(copied) = self.mode_clipboard {
                let mut pasted = copied;
                pasted.active = true;
                let mut candidate = (*world.working_genome).clone();
                candidate.modes[self.edit_mode] = pasted;
                if self.is_challenge_active() && !world.config.allowed_cell_types[pasted.cell_type.idx()] {
                    self.set_toast(format!("{} is disallowed in this challenge", pasted.cell_type.name()), true);
                } else if let Err(msg) = self.validate_genome_for_active_challenge(&candidate, world) {
                    self.set_toast(msg, true);
                } else {
                    let g = Arc::make_mut(&mut world.working_genome);
                    g.modes[self.edit_mode] = pasted;
                    self.preview_dirty = true;
                }
            }
        }
        if draw_flat_button(px + 338.0, clip_bar_y + 2.0, 150.0, 26.0, "Swap Children", false, false, widgets_enabled) {
            let g = Arc::make_mut(&mut world.working_genome);
            let m = &mut g.modes[self.edit_mode];
            std::mem::swap(&mut m.child1_mode, &mut m.child2_mode);
            std::mem::swap(&mut m.child1_angle, &mut m.child2_angle);
            std::mem::swap(&mut m.keep_adhesin1, &mut m.keep_adhesin2);
            std::mem::swap(&mut m.child1_mirror, &mut m.child2_mirror);
            m.split_ratio = (1.0 - m.split_ratio).clamp(0.1, 0.9);
            m.active = true;
            self.preview_dirty = true;
        }

        if draw_flat_button(px + 10.0, io_bar_y + 2.0, 154.0, 24.0, "Import .genome", true, false, widgets_enabled) {
            if let Some(path) = pick_file_guarded("Cell Lab Genome", &["genome"]) {
                match cell_lab_io::load_android_genome(&path) {
                    Ok(genome) => {
                        let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("Imported Genome").to_string();
                        let init_m = genome.initial_mode.min(MAX_MODES - 1);
                        self.gene_bank.push(GeneBankEntry { name: name.clone(), summary: "Imported Android .genome file", genome: genome.clone() });
                        world.load_working_genome(Arc::new(genome));
                        self.edit_mode = init_m;
                        self.preview_dirty = true;
                        self.set_toast(format!("Imported genome: {}", name), false);
                    }
                    Err(e) => self.set_toast(format!("Genome import failed: {}", e), true),
                }
            }
        }
        if draw_flat_button(px + 172.0, io_bar_y + 2.0, 154.0, 24.0, "Export .genome", false, false, widgets_enabled) {
            let default_name = format!("{}.genome", cell_lab_io::sanitize_filename(world.working_genome.name));
            if let Some(path) = save_file_guarded("Cell Lab Genome", &["genome"], &default_name) {
                match cell_lab_io::save_android_genome(&path, &world.working_genome) {
                    Ok(()) => {
                        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or(&default_name);
                        push_audio_cue(AudioSlot::Save);
                        self.set_toast(format!("Exported {}", name), false);
                    }
                    Err(e) => self.set_toast(format!("Genome export failed: {}", e), true),
                }
            }
        }
        if draw_flat_button(px + 334.0, io_bar_y + 2.0, 154.0, 24.0, "Reset Genome", false, false, widgets_enabled) {
            world.load_working_genome(Arc::new(Genome::default_phagocyte()));
            self.edit_mode = 0;
            self.preview_dirty = true;
            self.set_toast("Reset genome to default Phagocyte", false);
        }

        draw_line(px, body_top, px + pw, body_top, 1.5, COL_BORDER);
        draw_line(px + pw, py, px + pw, py + ph, 2.0, COL_BORDER);
        opened_dd
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_signal_param_editor(&mut self, sid: &mut usize, y: &mut f32, lx: f32, cw: f32, label: &str, param: &mut SignalParam, clip_top: f32, clip_bot: f32, in_scroll_area: bool, widgets_enabled: bool, out: &mut UiOutput) -> bool {
        let mut changed = false;
        if *y + 26.0 >= clip_top && *y <= clip_bot {
            draw_text(label, lx, *y + 17.0, 14.0, COL_TEXT_DIM);
            for (i, &(eq_v, eq_lbl)) in [(0u8, "Fixed"), (1u8, "Linear"), (2u8, "Step")].iter().enumerate() {
                if draw_flat_button(lx + cw - (3.0 - i as f32) * 60.0 + 4.0, *y, 56.0, 22.0, eq_lbl, param.eq_type == eq_v, false, in_scroll_area) { param.eq_type = eq_v; changed = true; }
            }
        }
        *y += 28.0;
        if param.eq_type != 0 {
            if *y + 26.0 >= clip_top && *y <= clip_bot {
                if draw_input_source_selector(lx, *y, cw, &mut param.source, in_scroll_area) { changed = true; }
            }
            *y += 28.0;
            let a_val = param.a;
            if let Some(nv) = self.draw_slider_clipped(sid, lx + 8.0, *y, cw - 8.0, if param.eq_type == 1 { "Slope a" } else { "Val a (x < c)" }, a_val, -8.0, 8.0, &format!("{:+.2}", a_val), clip_top, clip_bot, in_scroll_area, widgets_enabled, out) { param.a = nv; changed = true; }
            *y += 40.0;
            let b_val = param.b;
            if let Some(nv) = self.draw_slider_clipped(sid, lx + 8.0, *y, cw - 8.0, if param.eq_type == 1 { "Offset b" } else { "Val b (x >= c)" }, b_val, -8.0, 8.0, &format!("{:+.2}", b_val), clip_top, clip_bot, in_scroll_area, widgets_enabled, out) { param.b = nv; changed = true; }
            *y += 40.0;
            if param.eq_type == 2 {
                let c_val = param.c;
                if let Some(nv) = self.draw_slider_clipped(sid, lx + 8.0, *y, cw - 8.0, "Threshold c", c_val, -8.0, 8.0, &format!("{:+.2}", c_val), clip_top, clip_bot, in_scroll_area, widgets_enabled, out) { param.c = nv; changed = true; }
                *y += 40.0;
            }
        } else { *sid += 3; }
        changed
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_signal_output_editor(&mut self, sid: &mut usize, y: &mut f32, lx: f32, cw: f32, slot: usize, node: &mut SignalOutput, clip_top: f32, clip_bot: f32, in_scroll_area: bool, widgets_enabled: bool, out: &mut UiOutput) -> bool {
        let mut changed = false;
        if *y + 26.0 >= clip_top && *y <= clip_bot {
            draw_text(&format!("Out {} ->", slot + 1), lx, *y + 17.0, 14.0, COL_HIGHLIGHT);
            for ch in 0..4 {
                if draw_flat_button(lx + 68.0 + (ch as f32) * 38.0, *y, 34.0, 22.0, &format!("S{}", ch + 1), node.channel == ch as u8, false, in_scroll_area) { node.channel = ch as u8; changed = true; }
            }
            for (i, &(eq_v, eq_lbl)) in [(0u8, "Fixed"), (1u8, "Linear"), (2u8, "Step")].iter().enumerate() {
                if draw_flat_button(lx + cw - (3.0 - i as f32) * 56.0 + 4.0, *y, 52.0, 22.0, eq_lbl, node.eq_type == eq_v, false, in_scroll_area) { node.eq_type = eq_v; changed = true; }
            }
        }
        *y += 28.0;
        if node.eq_type == 0 {
            let b_val = node.b;
            if let Some(nv) = self.draw_slider_clipped(sid, lx + 8.0, *y, cw - 8.0, "Fixed production", b_val, -1.0, 1.0, &format!("{:+.2}", b_val * 20.0), clip_top, clip_bot, in_scroll_area, widgets_enabled, out) { node.b = nv; changed = true; }
            *sid += 2;
            *y += 42.0;
        } else {
            if *y + 26.0 >= clip_top && *y <= clip_bot {
                if draw_input_source_selector(lx, *y, cw, &mut node.source, in_scroll_area) { changed = true; }
            }
            *y += 28.0;
            let a_val = node.a;
            if let Some(nv) = self.draw_slider_clipped(sid, lx + 8.0, *y, cw - 8.0, if node.eq_type == 1 { "Slope a" } else { "Val a (x < c)" }, a_val, -8.0, 8.0, &format!("{:+.2}", a_val), clip_top, clip_bot, in_scroll_area, widgets_enabled, out) { node.a = nv; changed = true; }
            *y += 40.0;
            let b_val = node.b;
            if let Some(nv) = self.draw_slider_clipped(sid, lx + 8.0, *y, cw - 8.0, if node.eq_type == 1 { "Offset b" } else { "Val b (x >= c)" }, b_val, -8.0, 8.0, &format!("{:+.2}", b_val), clip_top, clip_bot, in_scroll_area, widgets_enabled, out) { node.b = nv; changed = true; }
            *y += 40.0;
            if node.eq_type == 2 {
                let c_val = node.c;
                if let Some(nv) = self.draw_slider_clipped(sid, lx + 8.0, *y, cw - 8.0, "Threshold c", c_val, -8.0, 8.0, &format!("{:+.2}", c_val), clip_top, clip_bot, in_scroll_area, widgets_enabled, out) { node.c = nv; changed = true; }
                *y += 40.0;
            } else { *sid += 1; }
        }
        changed
    }

    fn rebuild_genome_preview(&mut self, genome: &Arc<Genome>) {
        let target_time = self.preview_time.max(0.0);
        let need_reset = !Arc::ptr_eq(&self.preview_world.working_genome, genome)
            || self.preview_world.cells.is_empty()
            || target_time + (SIM_DT * 0.5) < self.preview_world.time;

        if need_reset {
            self.preview_world.clear();
            self.preview_world.rng = FastRng::new(1337);
            self.preview_world.is_preview = true;
            self.preview_world.config.max_foods = 0;
            self.preview_world.config.nutrient_rate = 0.0;
            self.preview_world.config.light_amount = 1.0;
            self.preview_world.config.dish_radius = 1.0;
            self.preview_world.config.kill_at_edge = false;
            self.preview_world.load_working_genome(Arc::clone(genome));
            let init_m = genome.initial_mode.min(MAX_MODES - 1);
            let init_mass = if genome.modes[init_m].cell_type == CellType::Lipocyte { 0.288 + 1.8 } else { 0.288 };
            self.preview_world.spawn_genome_cell(0.0, 0.0, 0.0, Arc::clone(genome), init_mass);
            if let Some(c0) = self.preview_world.cells.get_mut(0) {
                c0.mode_idx = init_m;
                c0.age = 0.0;
                c0.telomeres = -1;
                c0.nitrate = 1.0;
                c0.signals = [0.01; 4];
                c0.mirror = false;
            }
        }

        let remaining = ((target_time - self.preview_world.time) / SIM_DT).round().max(0.0) as usize;
        let max_steps_per_frame = 120usize;
        let run_now = remaining.min(max_steps_per_frame);
        let mut hit_cap = false;
        let mut extra_at_cap = 0usize;
        for _ in 0..run_now {
            self.preview_world.step(SIM_DT);
            if self.preview_world.cells.len() >= 64 {
                extra_at_cap += 1;
                if extra_at_cap > 20 {
                    hit_cap = true;
                    break;
                }
            }
        }
        self.preview_dirty = !hit_cap && remaining > run_now;
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_preview_box(&mut self, renderer: &mut Renderer, rx: f32, ry: f32, rw: f32, rh: f32, enabled: bool, out: &mut UiOutput) {
        let rt_w = self.preview_rt.texture.width();
        let rt_h = self.preview_rt.texture.height();
        let aspect = rt_w / rt_h.max(1.0);
        let half_h = 1.0 / self.preview_zoom;
        let half_w = aspect / self.preview_zoom;
        let vmin = vec2(self.preview_pan.x - half_w, self.preview_pan.y - half_h);
        let vmax = vec2(self.preview_pan.x + half_w, self.preview_pan.y + half_h);
        let px_per_world = rt_w / (2.0 * half_w).max(1e-5);
        let cam = Camera2D { target: self.preview_pan, zoom: vec2(self.preview_zoom / aspect, self.preview_zoom), render_target: Some(self.preview_rt.clone()), ..Default::default() };
        set_camera(&cam);
        clear_background(COL_BG);
        let prev_vs = renderer.visual_settings();
        renderer.set_visual_settings(VisualSettings::preview_default());
        renderer.draw_world(&self.preview_world, vmin, vmax, px_per_world);
        renderer.set_visual_settings(prev_vs);
        let pw = 1.0 / px_per_world;
        for cell in &self.preview_world.cells {
            let (cx, cy, r) = (cell.x as f32, cell.y as f32, cell.radius as f32);
            if cell.mode_idx == self.edit_mode {
                draw_circle_lines(cx, cy, r * 1.24, (2.0 * pw).max(0.0015), COL_HIGHLIGHT);
                let m = &self.preview_world.working_genome.modes[cell.mode_idx.min(MAX_MODES - 1)];
                let mirror_sign = if cell.mirror { -1.0 } else { 1.0 };
                let sa = cell.angle + mirror_sign * (m.split_angle + PI * 0.5);
                let (dx, dy) = (sa.cos() as f32 * r * 1.25, sa.sin() as f32 * r * 1.25);
                draw_line(cx - dx, cy - dy, cx + dx, cy + dy, (1.4 * pw).max(0.001), Color::new(1.0, 1.0, 1.0, 0.55));
            }
            draw_line(cx, cy, cx + (cell.angle.cos() as f32) * r * 0.72, cy + (cell.angle.sin() as f32) * r * 0.72, (1.4 * pw).max(0.001), Color::new(1.0, 1.0, 1.0, 0.65));
        }
        set_default_camera();
        draw_texture_ex(&self.preview_rt.texture, rx, ry, WHITE, DrawTextureParams { dest_size: Some(vec2(rw, rh)), flip_y: true, ..Default::default() });
        draw_rectangle_lines(rx, ry, rw, rh, 1.5, COL_BORDER);
        draw_rectangle(rx + 6.0, ry + rh - 24.0, 224.0, 18.0, Color::new(0.08, 0.08, 0.08, 0.72));
        draw_text(&format!("Development after {:.2} h  [{}]", self.preview_time, self.preview_world.cells.len()), rx + 10.0, ry + rh - 10.0, 12.5, COL_TEXT);
        let mouse: Vec2 = mouse_position().into();
        if enabled && point_in_rect(mouse, rx, ry, rw, rh) {
            let (_, wy) = mouse_wheel();
            if wy != 0.0 {
                self.preview_zoom = (self.preview_zoom * if wy > 0.0 { 1.15 } else { 0.87 }).clamp(2.5, 28.0);
                out.ui_consumed_wheel = true;
            }
            if is_mouse_button_pressed(MouseButton::Left) {
                let nx = (mouse.x - rx) / rw;
                let ny = 1.0 - (mouse.y - ry) / rh;
                let wx = vmin.x + nx * (vmax.x - vmin.x);
                let wy = vmin.y + ny * (vmax.y - vmin.y);
                let mut best: Option<(usize, f64)> = None;
                for c in &self.preview_world.cells {
                    let d = ((c.x - wx as f64).powi(2) + (c.y - wy as f64).powi(2)).sqrt();
                    if d <= c.radius * 1.4 && best.map_or(true, |(_, bd)| d < bd) { best = Some((c.mode_idx, d)); }
                }
                if let Some((midx, _)) = best { self.edit_mode = midx.min(MAX_MODES - 1); }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_diagnostics_card(&mut self, x: f32, y: f32, w: f32, h: f32, world: &World, enabled: bool, out: &mut UiOutput) {
        draw_rectangle(x, y, w, h, COL_PANEL_GLASS);
        draw_rectangle_lines(x, y, w, h, 1.5, COL_BORDER);
        draw_text("Cell Diagnostics", x + 12.0, y + 22.0, 17.0, COL_HIGHLIGHT);
        draw_line(x + 8.0, y + 30.0, x + w - 8.0, y + 30.0, 1.0, COL_BORDER);
        if self.selected_cell.is_some() {
            if let Some(idx) = world.cell_index_by_id_cached(&mut self.selected_cell) {
                if let Some(cell) = world.cells.get(idx) {
                    let speed_um_h = 500.0 * (cell.vx * cell.vx + cell.vy * cell.vy).sqrt();
                    let mode = &cell.genome.modes[cell.mode_idx.min(MAX_MODES - 1)];
                    let keratinized = Cell::is_keratinized(&world.cells, &world.bonds, idx);
                    let inputs = cell.signal_inputs();
                    let mut cy = y + 46.0;
                    draw_text(&format!("Age: {:.2} h", cell.age), x + 12.0, cy, 15.0, COL_TEXT);
                    draw_text(&format!("Mass: {:.2} ng", cell.mass * 10.0), x + 172.0, cy, 15.0, COL_TEXT);
                    cy += 20.0;
                    draw_text(&format!("Diameter: {:.1} um", cell.radius * 1000.0), x + 12.0, cy, 15.0, COL_TEXT);
                    draw_text(&format!("Nitrate: {:.0}%", cell.nitrate * 100.0), x + 172.0, cy, 15.0, COL_TEXT);
                    cy += 20.0;
                    draw_text(&format!("Mode: M{} ({})", cell.mode_idx + 1, cell_name(cell.cell_type)), x + 12.0, cy, 15.0, COL_HIGHLIGHT);
                    cy += 20.0;
                    draw_text(&format!("Bonds: {} | Mirror: {}", cell.bond_count, if cell.mirror { "Yes" } else { "No" }), x + 12.0, cy, 15.0, COL_TEXT_DIM);
                    draw_text(&format!("Mutations: {}", cell.genome.mutation_count), x + 216.0, cy, 15.0, COL_HIGHLIGHT);
                    cy += 20.0;
                    draw_text(&format!("Speed: {:.0} um/h", speed_um_h), x + 12.0, cy, 15.0, COL_TEXT_DIM);
                    draw_text(if keratinized { "Armor: Keratinized" } else { "Armor: None" }, x + 172.0, cy, 15.0, if keratinized { COL_GREEN_TEXT } else { COL_TEXT_DIM });
                    cy += 20.0;
                    draw_text(&format!("S1:{:+.2}  S2:{:+.2}  S3:{:+.2}  S4:{:+.2}", cell.signals[0], cell.signals[1], cell.signals[2], cell.signals[3]), x + 12.0, cy, 14.0, COL_HIGHLIGHT);
                    if let Some(ref extra) = cell.extra_signals {
                        let mut parts = Vec::new();
                        for k in 0..96usize {
                            if extra[k].abs() >= 0.005 {
                                parts.push(format!("S{}:{:+.2}", k + 5, extra[k]));
                                if parts.len() >= 4 { break; }
                            }
                        }
                        if !parts.is_empty() {
                            cy += 18.0;
                            draw_text(&parts.join("  "), x + 12.0, cy, 13.0, COL_HIGHLIGHT);
                        }
                    }
                    cy += 20.0;
                    let extra_info = match cell.cell_type {
                        CellType::Lipocyte => {
                            let pct = ((cell.mass - MAX_MASS).max(0.0) / (MAX_MASS * 5.0) * 100.0).clamp(0.0, 100.0);
                            format!("Lipid store: {:.0}% (cap 21.6 ng)", pct)
                        }
                        CellType::Buoyocyte => format!("Cell density: {:+.2}", mode.eval_density(&inputs)),
                        CellType::Virocyte => format!("Copies mode: M{}", mode.copy_from_mode + 1),
                        CellType::Devorocyte => "Drains 7.2 ng/h from prey".to_string(),
                        CellType::Glueocyte => "Forms adhesin bonds on contact".to_string(),
                        CellType::Flagellocyte => format!("Swim force: {:.2}", cell.swim_force_cache),
                        CellType::Myocyte => format!("Myo C:{:+.2} B:{:+.2} L:{:+.2}", cell.myo_contract, cell.myo_bend, cell.myo_lift),
                        CellType::Senseocyte | CellType::Stereocyte => format!("Senses {} -> S{}", sense_type_label(mode.sense_type), mode.sense_channel + 1),
                        CellType::Secrocyte => format!("Secretes: {}", secretion_type_label(mode.secretion_type)),
                        CellType::Stemocyte => format!("S1:{:.2} -> M{} | S2:{:.2} -> M{}", mode.eval_stem_signal1(&inputs), mode.stem_path1_mode + 1, mode.eval_stem_signal2(&inputs), mode.stem_path2_mode + 1),
                        CellType::Gamete => format!("Zygote: M{} | Comp: M{} | Telo: {}", mode.copy_from_mode + 1, mode.gamete_comp_mode + 1, if cell.telomeres < 0 { "Inf".to_string() } else { cell.telomeres.to_string() }),
                        CellType::Ciliocyte => format!("Cilia L:{:+.2} R:{:+.2}", mode.eval_cilia_left(&inputs), mode.eval_cilia_right(&inputs)),
                        CellType::Nitrocyte => "Nitrogen fixation: Nitrate 100%".to_string(),
                        CellType::Neurocyte => format!("Neuro: 4 channels | Stiff {:.2}", mode.stiffness),
                        _ => format!("Stiffness: {:.2}", mode.stiffness),
                    };
                    draw_text(&extra_info, x + 12.0, cy, 14.0, COL_GREEN_TEXT);
                    draw_line(x + 8.0, y + h - 50.0, x + w - 8.0, y + h - 50.0, 1.0, COL_DISABLED_BORDER);
                    if let Some(v) = draw_checkbox_clipped(x + 12.0, y + h - 36.0, 130.0, "Track cell", self.track_selected_cell, y, y + h, enabled) { self.track_selected_cell = v; }
                    if draw_flat_button(x + w - 170.0, y + h - 38.0, 158.0, 28.0, "Load DNA to Genome", true, false, enabled) { out.load_cell_to_genome = true; }
                    return;
                }
            }
        }
        self.selected_cell = None;
        draw_text("Click any cell in the dish to inspect...", x + 12.0, y + 50.0, 15.0, COL_TEXT_DIM);
    }

    fn active_dropdown_rect(&self, _world: &World, sw: f32, sh: f32) -> Option<Rect> {
        let (pw, ph) = match self.dropdown {
            ActiveDropdown::None => return None,
            ActiveDropdown::TopTool => (210.0, MicTool::all().len() as f32 * 30.0 + 8.0),
            ActiveDropdown::TopTemp => (166.0, 7.0 * 30.0 + 8.0),
            ActiveDropdown::GenomeCellType => (426.0, 9.0 * 28.0 + 14.0),
            ActiveDropdown::GenomeEditMode | ActiveDropdown::GenomeChild1Mode | ActiveDropdown::GenomeChild2Mode | ActiveDropdown::GenomeViroCopyMode | ActiveDropdown::GenomeGameteCompMode | ActiveDropdown::GenomeStemPath1Mode | ActiveDropdown::GenomeStemPath2Mode => if crate::constants::extended_limits_enabled() { (640.0, 320.0) } else { (440.0, 260.0) },
            ActiveDropdown::GenomeSenseType => (210.0, 6.0 * 30.0 + 8.0),
            ActiveDropdown::GenomeSecretionType => (420.0, 5.0 * 28.0 + 36.0),
            ActiveDropdown::GenomeLoadBank => (
                300.0,
                if self.gene_bank.is_empty() {
                    72.0
                } else {
                    (self.gene_bank.len() as f32 * 30.0 + 38.0).min((sh - 16.0).clamp(120.0, 420.0))
                },
            ),
        };
        let (x, y) = anchored_popup_pos(self.dropdown_anchor, pw, ph, sw, sh);
        Some(Rect::new(x, y, pw, ph))
    }

    fn draw_active_dropdowns(&mut self, world: &mut World, sw: f32, sh: f32, dd_interactive: bool) -> bool {
        let Some(rect) = self.active_dropdown_rect(world, sw, sh) else { return false; };
        let (x, y, w, h) = (rect.x, rect.y, rect.w, rect.h);
        let mut handled = false;
        match self.dropdown {
            ActiveDropdown::None => {}
            ActiveDropdown::TopTool => {
                let tools = MicTool::all();
                draw_rectangle(x, y, w, h, COL_PANEL);
                draw_rectangle_lines(x, y, w, h, 1.5, COL_BORDER);
                for (i, tool) in tools.iter().enumerate() {
                    if draw_flat_button(x + 4.0, y + 4.0 + i as f32 * 30.0, w - 8.0, 26.0, tool.label(), self.mic_tool == *tool, false, dd_interactive) {
                        self.mic_tool = *tool;
                        self.close_dropdown();
                        handled = true;
                        break;
                    }
                }
            }
            ActiveDropdown::TopTemp => {
                let temps = [TempSpeed::Freeze, TempSpeed::SlowObserve, TempSpeed::Observe, TempSpeed::Incubate, TempSpeed::Warp, TempSpeed::Hyper100, TempSpeed::Ultra500];
                draw_rectangle(x, y, w, h, COL_PANEL);
                draw_rectangle_lines(x, y, w, h, 1.5, COL_BORDER);
                for (i, t) in temps.iter().enumerate() {
                    if draw_flat_button(x + 4.0, y + 4.0 + i as f32 * 30.0, w - 8.0, 26.0, t.short_label(), self.temp_speed == *t, false, dd_interactive) {
                        self.temp_speed = *t;
                        self.close_dropdown();
                        handled = true;
                        break;
                    }
                }
            }
            ActiveDropdown::GenomeCellType => {
                draw_rectangle(x, y, w, h, COL_PANEL);
                draw_rectangle_lines(x, y, w, h, 2.0, COL_BORDER);
                let current_ct = world.working_genome.modes[self.edit_mode].cell_type;
                for (i, &ct) in CellType::ALL.iter().enumerate() {
                    let (col, row) = (i % 2, i / 2);
                    let (bx, by) = (x + 6.0 + (col as f32) * 208.0, y + 6.0 + (row as f32) * 28.0);
                    let ct_allowed = !self.is_challenge_active() || world.config.allowed_cell_types[i];
                    let lbl = if ct_allowed { format!("{} ({})", ct.name(), ct.abbr()) } else { format!("{} ({}) [LOCKED]", ct.name(), ct.abbr()) };
                    if draw_flat_button(bx, by, 204.0, 24.0, &lbl, current_ct == ct, false, dd_interactive && ct_allowed) {
                        let g = Arc::make_mut(&mut world.working_genome);
                        g.modes[self.edit_mode].cell_type = ct;
                        g.modes[self.edit_mode].active = true;
                        if ct == CellType::Flagellocyte && g.modes[self.edit_mode].swim_force < 0.05 { g.modes[self.edit_mode].swim_force = 0.85; }
                        self.preview_dirty = true;
                        self.close_dropdown();
                        handled = true;
                        break;
                    }
                }
            }
            ActiveDropdown::GenomeEditMode | ActiveDropdown::GenomeChild1Mode | ActiveDropdown::GenomeChild2Mode | ActiveDropdown::GenomeViroCopyMode | ActiveDropdown::GenomeGameteCompMode | ActiveDropdown::GenomeStemPath1Mode | ActiveDropdown::GenomeStemPath2Mode => {
                let dd_kind = self.dropdown;
                draw_rectangle(x, y, w, h, COL_PANEL);
                draw_rectangle_lines(x, y, w, h, 2.0, COL_BORDER);
                let title = match dd_kind {
                    ActiveDropdown::GenomeEditMode => "Select Edit Mode (M1 - M40)",
                    ActiveDropdown::GenomeChild1Mode => "Select Child 1 Mode (M1 - M40)",
                    ActiveDropdown::GenomeChild2Mode => "Select Child 2 Mode (M1 - M40)",
                    ActiveDropdown::GenomeViroCopyMode => if world.working_genome.modes[self.edit_mode].cell_type == CellType::Gamete { "Select Mode After Fusion (M1 - M40)" } else { "Select Copy From Mode (M1 - M40)" },
                    ActiveDropdown::GenomeStemPath1Mode => "Select Stem Path 1 Mode (M1 - M40)",
                    ActiveDropdown::GenomeStemPath2Mode => "Select Stem Path 2 Mode (M1 - M40)",
                    _ => "Select Compatible Gamete Mode (M1 - M40)",
                };
                draw_text(title, x + 10.0, y + 20.0, 15.0, COL_HIGHLIGHT);
                let current_sel = match dd_kind {
                    ActiveDropdown::GenomeEditMode => self.edit_mode,
                    ActiveDropdown::GenomeChild1Mode => world.working_genome.modes[self.edit_mode].child1_mode,
                    ActiveDropdown::GenomeChild2Mode => world.working_genome.modes[self.edit_mode].child2_mode,
                    ActiveDropdown::GenomeViroCopyMode => world.working_genome.modes[self.edit_mode].copy_from_mode,
                    ActiveDropdown::GenomeStemPath1Mode => world.working_genome.modes[self.edit_mode].stem_path1_mode,
                    ActiveDropdown::GenomeStemPath2Mode => world.working_genome.modes[self.edit_mode].stem_path2_mode,
                    _ => world.working_genome.modes[self.edit_mode].gamete_comp_mode,
                };
                let mode_lim = crate::constants::active_modes();
                let cols = if mode_lim > crate::constants::VANILLA_MODES { 10 } else { 5 };
                let bw = if cols == 10 { 58.0 } else { 80.0 };
                let step_x = if cols == 10 { 62.0 } else { 85.0 };
                for m in 0..mode_lim {
                    let (col, row) = (m % cols, m / cols);
                    let (bx, by) = (x + 10.0 + (col as f32) * step_x, y + 30.0 + (row as f32) * 28.0);
                    let lbl = if cols == 10 { format!("M{}", m + 1) } else { format!("M{} {}", m + 1, cell_abbr(world.working_genome.modes[m].cell_type)) };
                    if draw_flat_button(bx, by, bw, 24.0, &lbl, m == current_sel, false, dd_interactive) {
                        match dd_kind {
                            ActiveDropdown::GenomeEditMode => self.edit_mode = m,
                            ActiveDropdown::GenomeChild1Mode => { let g = Arc::make_mut(&mut world.working_genome); g.modes[self.edit_mode].child1_mode = m; g.modes[m].active = true; self.preview_dirty = true; }
                            ActiveDropdown::GenomeChild2Mode => { let g = Arc::make_mut(&mut world.working_genome); g.modes[self.edit_mode].child2_mode = m; g.modes[m].active = true; self.preview_dirty = true; }
                            ActiveDropdown::GenomeViroCopyMode => { let g = Arc::make_mut(&mut world.working_genome); g.modes[self.edit_mode].copy_from_mode = m; g.modes[m].active = true; self.preview_dirty = true; }
                            ActiveDropdown::GenomeGameteCompMode => { let g = Arc::make_mut(&mut world.working_genome); g.modes[self.edit_mode].gamete_comp_mode = m; g.modes[m].active = true; self.preview_dirty = true; }
                            ActiveDropdown::GenomeStemPath1Mode => { let g = Arc::make_mut(&mut world.working_genome); g.modes[self.edit_mode].stem_path1_mode = m; g.modes[m].active = true; self.preview_dirty = true; }
                            ActiveDropdown::GenomeStemPath2Mode => { let g = Arc::make_mut(&mut world.working_genome); g.modes[self.edit_mode].stem_path2_mode = m; g.modes[m].active = true; self.preview_dirty = true; }
                            _ => {}
                        }
                        self.close_dropdown();
                        handled = true;
                        break;
                    }
                }
            }
            ActiveDropdown::GenomeSenseType => {
                draw_rectangle(x, y, w, h, COL_PANEL);
                draw_rectangle_lines(x, y, w, h, 1.5, COL_BORDER);
                let cur = world.working_genome.modes[self.edit_mode].sense_type;
                for i in 0..6u8 {
                    if draw_flat_button(x + 4.0, y + 4.0 + (i as f32) * 30.0, w - 8.0, 26.0, sense_type_label(i), cur == i, false, dd_interactive) {
                        let g = Arc::make_mut(&mut world.working_genome);
                        g.modes[self.edit_mode].sense_type = i;
                        g.modes[self.edit_mode].active = true;
                        self.preview_dirty = true;
                        self.close_dropdown();
                        handled = true;
                        break;
                    }
                }
            }
            ActiveDropdown::GenomeSecretionType => {
                draw_rectangle(x, y, w, h, COL_PANEL);
                draw_rectangle_lines(x, y, w, h, 2.0, COL_BORDER);
                draw_text("Select Secretion Type", x + 10.0, y + 20.0, 15.0, COL_HIGHLIGHT);
                let cur = world.working_genome.modes[self.edit_mode].secretion_type;
                for i in 0..15u8 {
                    let (col, row) = ((i as usize) % 3, (i as usize) / 3);
                    if draw_flat_button(x + 8.0 + (col as f32) * 136.0, y + 30.0 + (row as f32) * 28.0, 130.0, 24.0, secretion_type_label(i), cur == i, false, dd_interactive) {
                        let g = Arc::make_mut(&mut world.working_genome);
                        g.modes[self.edit_mode].secretion_type = i;
                        g.modes[self.edit_mode].active = true;
                        self.preview_dirty = true;
                        self.close_dropdown();
                        handled = true;
                        break;
                    }
                }
            }
            ActiveDropdown::GenomeLoadBank => {
                draw_rectangle(x, y, w, h, COL_PANEL);
                draw_rectangle_lines(x, y, w, h, 1.5, COL_BORDER);
                draw_text("Load Genome from Gene Bank:", x + 8.0, y + 20.0, 14.0, COL_HIGHLIGHT);
                if self.gene_bank.is_empty() {
                    draw_text("No saved genomes yet", x + 12.0, y + 50.0, 14.0, COL_TEXT_DIM);
                } else {
                    let (list_top, list_bot) = (y + 28.0, y + h - 6.0);
                    let max_scroll = ((self.gene_bank.len() as f32) * 30.0 - (list_bot - list_top)).max(0.0);
                    let mouse: Vec2 = mouse_position().into();
                    if dd_interactive && point_in_rect(mouse, x, y, w, h) {
                        let (_, wy) = mouse_wheel();
                        self.load_bank_scroll = (self.load_bank_scroll - wheel_delta(wy)).clamp(0.0, max_scroll);
                    }
                    self.load_bank_scroll = self.load_bank_scroll.clamp(0.0, max_scroll);
                    let mut selected_genome: Option<Genome> = None;
                    for (i, item) in self.gene_bank.iter().enumerate() {
                        let by = list_top + (i as f32) * 30.0 - self.load_bank_scroll;
                        if by < list_top - 2.0 || by + 26.0 > list_bot + 2.0 { continue; }
                        if draw_flat_button(x + 6.0, by, w - 18.0, 26.0, &item.name, false, false, dd_interactive) {
                            selected_genome = Some(item.genome.clone());
                            handled = true;
                            break;
                        }
                    }
                    if let Some(genome) = selected_genome {
                        if let Err(msg) = self.validate_genome_for_active_challenge(&genome, world) {
                            self.set_toast(msg, true);
                        } else {
                            let new_genome = Arc::new(genome);
                            let init_m = new_genome.initial_mode.min(MAX_MODES - 1);
                            world.load_working_genome(new_genome);
                            if self.is_challenge_active() {
                                self.sanitize_working_genome_for_allowed(world);
                            }
                            self.edit_mode = init_m;
                            self.preview_dirty = true;
                        }
                        self.close_dropdown();
                    }
                    draw_scrollbar(x + w - 9.0, list_top, list_bot - list_top, self.load_bank_scroll, max_scroll);
                }
            }
        }
        handled
    }

    fn draw_save_genome_modal(&mut self, sw: f32, sh: f32, world: &World) {
        draw_rectangle(0.0, 0.0, sw, sh, Color::new(0.0, 0.0, 0.0, 0.65));
        let (mw, mh) = (380.0, 180.0);
        let (mx, my) = ((sw - mw) * 0.5, (sh - mh) * 0.5);
        draw_rectangle(mx, my, mw, mh, COL_PANEL);
        draw_rectangle_lines(mx, my, mw, mh, 2.0, COL_BORDER);
        draw_text("Name your genome", mx + 16.0, my + 28.0, 20.0, COL_HIGHLIGHT);
        draw_line(mx + 12.0, my + 40.0, mx + mw - 12.0, my + 40.0, 1.5, COL_BORDER);
        if is_key_pressed(KeyCode::Escape) { self.modal = ActiveModal::None; return; }
        while let Some(ch) = get_char_pressed() {
            if (ch.is_ascii_alphanumeric() || ch == ' ' || ch == '-' || ch == '_') && self.save_name_str.len() < 28 { self.save_name_str.push(ch); }
        }
        if is_key_pressed(KeyCode::Backspace) { self.save_name_str.pop(); }
        draw_text_field(mx + 16.0, my + 58.0, mw - 32.0, 32.0, &self.save_name_str, true, true);
        if draw_flat_button(mx + mw - 208.0, my + mh - 46.0, 90.0, 30.0, "Cancel", false, false, true) { self.modal = ActiveModal::None; }
        if draw_flat_button(mx + mw - 108.0, my + mh - 46.0, 90.0, 30.0, "Save", true, false, true) || is_key_pressed(KeyCode::Enter) {
            let name = if self.save_name_str.trim().is_empty() { format!("Custom {}", self.gene_bank.len() + 1) } else { self.save_name_str.trim().to_string() };
            let genome = (*world.working_genome).clone();
            let save_path = Path::new("saves/genomes").join(format!("{}.genome", cell_lab_io::sanitize_filename(&name)));
            match cell_lab_io::save_android_genome(&save_path, &genome) {
                Ok(()) => {
                    push_audio_cue(AudioSlot::Save);
                    self.set_toast(format!("Saved {}", save_path.display()), false);
                }
                Err(e) => self.set_toast(format!("Saved in memory (disk error: {})", e), true),
            }
            self.gene_bank.push(GeneBankEntry { name, summary: "Saved custom genome", genome });
            self.modal = ActiveModal::None;
        }
    }

    fn draw_settings_panel(&mut self, sw: f32, sh: f32, is_in_game: bool, world: &mut World, out: &mut UiOutput) {
        if is_key_pressed(KeyCode::Escape) {
            if self.settings_save_pending { self.save_settings(); }
            self.modal = ActiveModal::None;
            return;
        }
        let pw = 492.0_f32.min((sw - 16.0).max(320.0));
        let ph = 708.0_f32.min((sh - TOP_BAR_H - 12.0).max(520.0));
        let (px, py) = if is_in_game {
            let right_x = (sw - pw - 12.0).max(8.0);
            let top_y = (TOP_BAR_H + 16.0).min((sh - ph - 8.0).max(TOP_BAR_H + 4.0));
            (right_x, top_y)
        } else {
            draw_rectangle(0.0, 0.0, sw, sh, Color::new(0.0, 0.0, 0.0, 0.35));
            (((sw - pw) * 0.5).max(8.0), ((sh - ph) * 0.5).max(8.0))
        };

        draw_rectangle(px, py, pw, ph, COL_PANEL);
        draw_rectangle_lines(px, py, pw, ph, 2.0, COL_BORDER);

        let lx = px + 14.0;
        let cw = pw - 28.0;

        // Header
        draw_text("Settings", lx, py + 24.0, 21.0, COL_HIGHLIGHT);
        draw_text("F11: Toggle Fullscreen | Auto-saved to ./settings.toml", lx, py + 46.0, 11.5, COL_TEXT_DIM);
        if draw_flat_button(px + pw - 252.0, py + 8.0, 60.0, 26.0, "About", false, false, true) {
            if self.settings_save_pending { self.save_settings(); }
            self.modal = ActiveModal::About;
            return;
        }
        if draw_flat_button(px + pw - 186.0, py + 12.0, 106.0, 28.0, "Report a Bug", true, false, true) {
            self.report_bug(world);
        }
        if draw_flat_button(px + pw - 74.0, py + 12.0, 60.0, 28.0, "Close", false, false, true) {
            if self.settings_save_pending { self.save_settings(); }
            self.modal = ActiveModal::None;
            return;
        }
        draw_line(px + 10.0, py + 52.0, px + pw - 10.0, py + 52.0, 1.5, COL_BORDER);

        let mut y = py + 62.0;

        // Display & Window
        draw_text("Display & Window", lx, y + 14.0, 16.0, COL_GREEN_TEXT);
        y += 24.0;

        draw_text("Window Mode:", lx, y + 18.0, 15.0, COL_TEXT);
        if draw_flat_button(lx + cw - 210.0, y, 102.0, 26.0, "Windowed", !self.settings.fullscreen, false, true) {
            if self.settings.fullscreen {
                self.settings.fullscreen = false;
                self.save_settings();
                out.window_action = Some(WindowAction::SetFullscreen(false));
            }
        }
        if draw_flat_button(lx + cw - 102.0, y, 102.0, 26.0, "Fullscreen", self.settings.fullscreen, false, true) {
            if !self.settings.fullscreen {
                self.settings.fullscreen = true;
                self.save_settings();
                out.window_action = Some(WindowAction::SetFullscreen(true));
            }
        }
        y += 34.0;

        let res_lbl = if self.settings.fullscreen { "Win. Size:" } else { "Resolution:" };
        draw_text(res_lbl, lx, y + 18.0, 15.0, COL_TEXT);
        let r_bw = 86.0_f32;
        let mut rx = lx + cw - (4.0 * r_bw + 12.0);
        for &(rw, rh, rlabel) in &WINDOW_PRESETS {
            let active = self.settings.window_width == rw && self.settings.window_height == rh;
            if draw_flat_button(rx, y, r_bw, 26.0, rlabel, active, false, true) {
                self.settings.window_width = rw;
                self.settings.window_height = rh;
                self.settings_save_pending = true;
                if self.settings.fullscreen {
                    self.set_toast(format!("Windowed size saved: {} (press F11 to exit fullscreen)", rlabel), false);
                } else {
                    out.window_action = Some(WindowAction::SetWindowedSize { width: rw, height: rh });
                }
            }
            rx += r_bw + 4.0;
        }
        y += 36.0;
        draw_line(lx, y, lx + cw, y, 1.0, COL_DISABLED_BORDER);
        y += 10.0;

        // Compute Backend (CPU | GPU Accelerated — persisted in settings.json)
        let gpu_ok = world.has_gpu_compute();
        let mode_tag = match world.compute_mode {
            ComputeMode::Cpu => "Vanilla 1:1 CPU",
            ComputeMode::GpuAccelerated => "GPU Spatial Offload",
        };
        let tag_w = measure_text(mode_tag, None, 13, 1.0).width;
        draw_text("Compute Backend", lx, y + 14.0, 16.0, COL_GREEN_TEXT);
        draw_text(mode_tag, lx + cw - tag_w, y + 13.0, 13.0, COL_HIGHLIGHT);
        y += 22.0;
        let cb_bw = ((cw - 8.0) / 2.0).floor();
        for (ci, &(cm, clbl)) in [(ComputeMode::Cpu, "CPU"), (ComputeMode::GpuAccelerated, "GPU Accelerated")].iter().enumerate() {
            let muted = cm != ComputeMode::Cpu && !gpu_ok;
            if draw_flat_button_muted(lx + (ci as f32) * (cb_bw + 8.0), y, cb_bw, 26.0, clbl, world.compute_mode == cm, false, true, muted) {
                if world.set_compute_mode(cm) {
                    self.settings.compute_mode = cm; self.save_settings();
                    self.set_toast(format!("Compute backend: {}", clbl), false);
                } else {
                    self.settings.compute_mode = ComputeMode::Cpu; self.save_settings();
                    self.set_toast("GPU compute unavailable - using CPU Fallback", true);
                }
            }
        }
        y += 30.0;
        let ad_col = if gpu_ok { COL_TEXT_DIM } else { Color::new(0.95, 0.55, 0.35, 1.0) };
        draw_text(&truncate_text_to_width(&format!("Adapter: {}", world.gpu_adapter_label()), 13, cw), lx, y + 12.0, 13.0, ad_col);
        y += 19.0;
        draw_line(lx, y, lx + cw, y, 1.0, COL_DISABLED_BORDER);
        y += 10.0;

        // Graphics Presets
        let preset = self.settings.visual.detect_preset();
        let preset_title = if preset == GraphicsPreset::Custom { "Graphics Preset  (Custom)" } else { "Graphics Preset  (100% Visual Only)" };
        draw_text(preset_title, lx, y + 14.0, 16.0, COL_GREEN_TEXT);
        y += 22.0;
        let p_widths = [136.0_f32, 104.0, 104.0, 102.0];
        let mut bx = lx;
        for (pi, &gp) in GraphicsPreset::ALL_SELECTABLE.iter().enumerate() {
            let bw = p_widths[pi];
            if draw_flat_button(bx, y, bw, 26.0, gp.label(), preset == gp, false, true) { self.settings.visual.apply_preset(gp); self.settings_save_pending = true; }
            bx += bw + 6.0;
        }
        y += 33.0;
        draw_line(lx, y, lx + cw, y, 1.0, COL_DISABLED_BORDER);
        y += 10.0;

        // Individual Visual Settings
        draw_text("Visual Detail & Performance", lx, y + 14.0, 16.0, COL_GREEN_TEXT);
        y += 22.0;
        draw_text("Cell Detail:", lx, y + 18.0, 15.0, COL_TEXT);
        let cd_bw = 92.0_f32;
        let mut cx = lx + cw - (3.0 * cd_bw + 12.0);
        for &cd in &[CellDetail::Simple, CellDetail::Standard, CellDetail::High] {
            if draw_flat_button(cx, y, cd_bw, 26.0, cd.label(), self.settings.visual.cell_detail == cd, false, true) { self.settings.visual.cell_detail = cd; self.settings_save_pending = true; }
            cx += cd_bw + 6.0;
        }
        y += 31.0;
        if let Some(v) = draw_checkbox_clipped(lx, y, cw, "Show Flagella & Adhesin Bridges", self.settings.visual.show_tails_and_bridges, py, py + ph, true) { self.settings.visual.show_tails_and_bridges = v; self.settings_save_pending = true; }
        y += 25.0;
        if let Some(v) = draw_checkbox_clipped(lx, y, cw, "Show Mutation Halos & Popups", self.settings.visual.show_mutation_fx, py, py + ph, true) { self.settings.visual.show_mutation_fx = v; self.settings_save_pending = true; }
        y += 27.0;
        draw_text("Food Detail:", lx, y + 18.0, 15.0, COL_TEXT);
        if draw_flat_button(lx + cw - 272.0, y, 130.0, 26.0, "Minimal Dots", self.settings.visual.food_detail == FoodDetail::Minimal, false, true) { self.settings.visual.food_detail = FoodDetail::Minimal; self.settings_save_pending = true; }
        if draw_flat_button(lx + cw - 136.0, y, 136.0, 26.0, "Smooth Pellets", self.settings.visual.food_detail == FoodDetail::Smooth, false, true) { self.settings.visual.food_detail = FoodDetail::Smooth; self.settings_save_pending = true; }
        y += 32.0;

        let mut sid = 700usize;
        let cur_food_cap = self.settings.visual.max_rendered_food;
        let cap_label = format_with_commas(cur_food_cap);
        if let Some(nv) = self.draw_slider_clipped(
            &mut sid,
            lx,
            y,
            cw,
            "Max Rendered Food",
            cur_food_cap as f32,
            0.0,
            MAX_FOODS as f32,
            &cap_label,
            py,
            py + ph,
            true,
            true,
            out,
        ) {
            let snapped = ((nv / 500.0).round() as usize * 500).min(MAX_FOODS);
            if snapped != self.settings.visual.max_rendered_food {
                self.settings.visual.max_rendered_food = snapped;
                self.settings_save_pending = true;
            }
        }
        y += 40.0;

        if let Some(v) = draw_checkbox_clipped(lx, y, cw, "Auto Simple Circles (LOD when zoomed out)", self.settings.visual.simple_lod_enabled, py, py + ph, true) {
            self.settings.visual.simple_lod_enabled = v;
            self.settings_save_pending = true;
        }
        y += 26.0;

        let lod_on = self.settings.visual.simple_lod_enabled;
        let cur_lod_cells = self.settings.visual.simple_lod_min_cells;
        let lod_cells_label = if lod_on { format_with_commas(cur_lod_cells) } else { "Disabled".to_string() };
        if let Some(nv) = self.draw_slider_clipped(
            &mut sid,
            lx,
            y,
            cw,
            "Simple Circle Min Cells",
            cur_lod_cells as f32,
            0.0,
            100_000.0,
            &lod_cells_label,
            py,
            py + ph,
            lod_on,
            true,
            out,
        ) {
            let snapped = ((nv / 500.0).round() as usize * 500).min(100_000);
            if snapped != self.settings.visual.simple_lod_min_cells {
                self.settings.visual.simple_lod_min_cells = snapped;
                self.settings_save_pending = true;
            }
        }
        y += 40.0;

        let cur_lod_px = (self.settings.visual.simple_lod_max_px_x10 as f32) * 0.1;
        let lod_px_label = if lod_on { format!("{:.1} px", cur_lod_px) } else { "Disabled".to_string() };
        if let Some(nv) = self.draw_slider_clipped(
            &mut sid,
            lx,
            y,
            cw,
            "Simple Circle Zoom Cutoff",
            cur_lod_px,
            0.5,
            20.0,
            &lod_px_label,
            py,
            py + ph,
            lod_on,
            true,
            out,
        ) {
            let snapped = ((nv * 2.0).round() as u32 * 5).clamp(5, 200);
            if snapped != self.settings.visual.simple_lod_max_px_x10 {
                self.settings.visual.simple_lod_max_px_x10 = snapped;
                self.settings_save_pending = true;
            }
        }
        y += 44.0;

        if let Some(v) = draw_checkbox_clipped(lx, y, cw * 0.52, "Show FPS / Stats HUD", self.settings.visual.show_hud_stats, py, py + ph, true) {
            self.settings.visual.show_hud_stats = v;
            self.settings_save_pending = true;
        }
        if let Some(v) = draw_checkbox_clipped(lx + cw * 0.52, y, cw * 0.48, "Unlock All Challenges", self.settings.unlock_all_challenges, py, py + ph, true) {
            self.settings.unlock_all_challenges = v;
            self.settings_save_pending = true;
        }

        // Footer
        let footer_y = py + ph - 52.0;
        draw_line(px + 10.0, footer_y, px + pw - 10.0, footer_y, 1.0, COL_BORDER);
        draw_text("Purely visual - physics unchanged.", lx, footer_y + 30.0, 12.0, COL_TEXT_DIM);
        if draw_flat_button(px + pw - 220.0, footer_y + 12.0, 118.0, 28.0, "Reset Visuals", false, false, true) {
            self.settings.visual = VisualSettings::default();
            self.settings_save_pending = true;
            self.set_toast("Graphics settings reset to High", false);
        }
        if draw_flat_button(px + pw - 94.0, footer_y + 12.0, 80.0, 28.0, "Done", true, false, true) {
            if self.settings_save_pending { self.save_settings(); }
            self.modal = ActiveModal::None;
            return;
        }

        // Close on fresh click outside panel (never while dragging a slider)
        let mouse: Vec2 = mouse_position().into();
        if self.active_slider.is_none() && !point_in_rect(mouse, px, py, pw, ph) && take_ui_left_click() {
            if self.settings_save_pending { self.save_settings(); }
            self.modal = ActiveModal::None;
        }
    }

    fn draw_about_modal(&mut self, sw: f32, sh: f32, world: &World) {
        if is_key_pressed(KeyCode::Escape) {
            self.modal = ActiveModal::None;
            return;
        }
        draw_rectangle(0.0, 0.0, sw, sh, Color::new(0.0, 0.0, 0.0, 0.55));
        let (mw, mh) = (460.0_f32.min((sw - 20.0).max(300.0)), 316.0);
        let (mx, my) = ((sw - mw) * 0.5, (sh - mh) * 0.5);
        draw_rectangle(mx, my, mw, mh, COL_PANEL);
        draw_rectangle_lines(mx, my, mw, mh, 2.0, COL_BORDER);
        draw_text("About / Help", mx + 18.0, my + 28.0, 21.0, COL_HIGHLIGHT);
        draw_text(concat!("v", env!("CARGO_PKG_VERSION")), mx + mw - 68.0, my + 27.0, 15.0, COL_GREEN_TEXT);
        draw_line(mx + 12.0, my + 40.0, mx + mw - 12.0, my + 40.0, 1.5, COL_BORDER);

        let mut cy = my + 62.0;
        for line in [
            "Cell Lab (Rust) - Desktop Laboratory Edition",
            "Space: Freeze / Observe   |   R: Fit dish   |   F11: Fullscreen",
            "WASD / Arrows / Middle-Drag: Pan   |   Scroll: Zoom",
            "F1-F4: Substrate / Microscope / Genome / Species",
            "Left-Click: Active tool   |   Right-Click: Drop food",
            "Saved genomes auto-load from ./saves/genomes/",
        ] {
            let col = if cy == my + 62.0 { COL_TEXT } else { COL_TEXT_DIM };
            draw_text(line, mx + 18.0, cy, 13.5, col);
            cy += 22.0;
        }

        cy += 6.0;
        draw_line(mx + 12.0, cy, mx + mw - 12.0, cy, 1.0, COL_DISABLED_BORDER);
        cy += 20.0;
        let mode_lbl = match self.active_challenge_def() {
            Some(ch) => format!("Mode: Challenge ({})", ch.spec.title),
            None => "Mode: Sandbox".to_string(),
        };
        draw_text(&truncate_text_to_width(&mode_lbl, 13, mw - 36.0), mx + 18.0, cy, 13.0, COL_GREEN_TEXT);
        cy += 18.0;
        let enabled_mods = self.mod_manager.entries.iter().filter(|e| e.enabled).count();
        draw_text(
            &format!("Cells: {}  |  Food: {}  |  Speed: {}  |  Active Mods: {}", world.cells.len(), world.foods.len(), self.temp_speed.short_label(), enabled_mods),
            mx + 18.0,
            cy,
            13.0,
            COL_TEXT_DIM,
        );

        let btn_y = my + mh - 46.0;
        if draw_flat_button(mx + 18.0, btn_y, 136.0, 30.0, "Report a Bug", true, false, true) {
            self.report_bug(world);
        }
        if draw_flat_button(mx + mw - 108.0, btn_y, 90.0, 30.0, "Close", false, false, true) {
            self.modal = ActiveModal::None;
            return;
        }
        let mouse: Vec2 = mouse_position().into();
        if !point_in_rect(mouse, mx, my, mw, mh) && take_ui_left_click() {
            self.modal = ActiveModal::None;
        }
    }

    fn build_bug_report_summary(&self, world: &World) -> String {
        let mode_str = match self.active_challenge_def() {
            Some(ch) => format!("Challenge ({}: {})", ch.spec.id, ch.spec.title),
            None => "Sandbox".to_string(),
        };
        let enabled_mods: Vec<&str> = self
            .mod_manager
            .entries
            .iter()
            .filter(|e| e.enabled)
            .map(|e| e.id.as_str())
            .collect();
        let mods_str = if enabled_mods.is_empty() {
            "None".to_string()
        } else {
            enabled_mods.join(", ")
        };
        format!(
            "Version: v{}\nMode: {}\nCells: {} | Food: {} | Speed: {}\nEnabled Mods: {}",
            env!("CARGO_PKG_VERSION"),
            mode_str,
            world.cells.len(),
            world.foods.len(),
            self.temp_speed.short_label(),
            mods_str
        )
    }

    fn report_bug(&mut self, world: &World) {
        let summary = self.build_bug_report_summary(world);
        let _ = copy_text_to_clipboard(&summary);
        open_url_in_browser(BUG_REPORT_URL);
        self.set_toast("Copied debug info! Opening GitHub Issues...", false);
    }

    fn maybe_snap(&self, val: f32, min: f32, max: f32) -> f32 {
        if !self.snap_values { return val; }
        let step = (max - min) / 25.0;
        (min + ((val - min) / step).round() * step).clamp(min, max)
    }

    fn maybe_snap_angle(&self, deg: f32) -> f32 {
        if !self.snap_values { return deg; }
        ((deg / 15.0).round() * 15.0).clamp(-180.0, 180.0)
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_slider_clipped(&mut self, sid_counter: &mut usize, x: f32, y: f32, w: f32, label: &str, value: f32, min: f32, max: f32, val_str: &str, clip_top: f32, clip_bot: f32, hover_enabled: bool, drag_enabled: bool, out: &mut UiOutput) -> Option<f32> {
        let id = *sid_counter;
        *sid_counter += 1;
        if y + 34.0 < clip_top || y > clip_bot { return None; }
        draw_text(label, x, y + 14.0, 15.0, COL_TEXT);
        let vw = measure_text(val_str, None, 15, 1.0).width;
        draw_text(val_str, x + w - vw, y + 14.0, 15.0, COL_HIGHLIGHT);
        let (track_y, track_h, hit_y, hit_h) = (y + 24.0, 6.0, y + 14.0, 24.0);
        let span = (max - min).max(1e-6);
        let t = ((value - min) / span).clamp(0.0, 1.0);
        draw_rectangle(x, track_y, w, track_h, COL_TRACK);
        draw_rectangle(x, track_y, w * t, track_h, COL_BORDER);
        let knob_x = x + w * t;
        let mouse: Vec2 = mouse_position().into();
        let hovering = hover_enabled && point_in_rect(mouse, x - 4.0, hit_y, w + 8.0, hit_h);
        if hovering && is_mouse_button_pressed(MouseButton::Left) { self.active_slider = Some(id); out.ui_consumed_mouse = true; }
        let active = drag_enabled && self.active_slider == Some(id);
        draw_rectangle(knob_x - 5.0, track_y - 4.0, 10.0, 14.0, if active || hovering { COL_HIGHLIGHT } else { COL_BUTTON_HOVER });
        draw_rectangle_lines(knob_x - 5.0, track_y - 4.0, 10.0, 14.0, 1.0, COL_TEXT);
        if active && is_mouse_button_down(MouseButton::Left) {
            out.ui_consumed_mouse = true;
            let nv = min + ((mouse.x - x) / w.max(1.0)).clamp(0.0, 1.0) * span;
            if (nv - value).abs() > 1e-6 { return Some(nv); }
        }
        None
    }


}

// Immediate-mode Helper Widgets (Cell Lab Holo/Material Dark Aesthetic)

fn push_scissor_rect(x: f32, y: f32, w: f32, h: f32) {
    let dpi = macroquad::window::screen_dpi_scale();
    let (sx, sy) = ((x * dpi).floor().max(0.0) as i32, (y * dpi).floor().max(0.0) as i32);
    let (sw, sh) = ((w * dpi).ceil().max(0.0) as i32, (h * dpi).ceil().max(0.0) as i32);
    unsafe { macroquad::window::get_internal_gl().quad_gl.scissor(Some((sx, sy, sw, sh))); }
}

fn clear_scissor_rect() {
    unsafe { macroquad::window::get_internal_gl().quad_gl.scissor(None); }
}

fn point_in_rect(p: Vec2, x: f32, y: f32, w: f32, h: f32) -> bool {
    p.x >= x && p.x <= x + w && p.y >= y && p.y <= y + h
}

fn anchored_popup_pos(anchor: Rect, popup_w: f32, popup_h: f32, sw: f32, sh: f32) -> (f32, f32) {
    let x = anchor.x.clamp(4.0, (sw - popup_w - 4.0).max(4.0));
    let mut y = anchor.y + anchor.h + 2.0;
    if y + popup_h > sh - 4.0 {
        let above_y = anchor.y - popup_h - 2.0;
        y = if above_y >= 4.0 { above_y } else { (sh - popup_h - 4.0).max(4.0) };
    }
    (x, y)
}

fn draw_scrollbar(x: f32, y: f32, track_h: f32, scroll: f32, max_scroll: f32) {
    if max_scroll <= 0.5 || track_h <= 16.0 { return; }
    draw_rectangle(x, y, 5.0, track_h, COL_TRACK);
    let thumb_h = (track_h * (track_h / (track_h + max_scroll)).clamp(0.10, 0.90)).max(20.0);
    let frac = (scroll / max_scroll).clamp(0.0, 1.0);
    draw_rectangle(x, y + (track_h - thumb_h) * frac, 5.0, thumb_h, COL_BORDER);
}

fn draw_tab_button(x: f32, y: f32, w: f32, h: f32, label: &str, active: bool, enabled: bool) -> bool {
    let mouse: Vec2 = mouse_position().into();
    let hov = enabled && point_in_rect(mouse, x, y, w, h);
    let bg = if active { Color::new(0.24, 0.24, 0.24, 1.0) } else if hov { Color::new(0.22, 0.22, 0.22, 1.0) } else { COL_PANEL };
    draw_rectangle(x, y, w, h, bg);
    if active { draw_line(x, y + h - 2.0, x + w, y + h - 2.0, 3.0, COL_BORDER); }
    let tw = measure_text(label, None, 16, 1.0).width;
    let col = if active { COL_HIGHLIGHT } else if hov { COL_TEXT } else { COL_TEXT_DIM };
    draw_text(label, x + (w - tw) * 0.5, y + h * 0.5 + 5.0, 16.0, col);
    let clicked = hov && take_ui_left_click();
    if clicked {
        push_audio_cue(AudioSlot::Button2);
    }
    clicked
}

#[allow(clippy::too_many_arguments)]
fn draw_flat_button(x: f32, y: f32, w: f32, h: f32, label: &str, accent: bool, danger: bool, enabled: bool) -> bool {
    draw_flat_button_muted(x, y, w, h, label, accent, danger, enabled, false)
}

#[allow(clippy::too_many_arguments)]
fn draw_flat_button_muted(x: f32, y: f32, w: f32, h: f32, label: &str, accent: bool, danger: bool, enabled: bool, muted: bool) -> bool {
    let mouse: Vec2 = mouse_position().into();
    let hov = enabled && !muted && point_in_rect(mouse, x, y, w, h);
    let down = hov && is_mouse_button_down(MouseButton::Left);
    let bg = if muted { Color::new(0.22, 0.22, 0.22, 1.0) }
        else if danger { if hov { Color::new(0.55, 0.16, 0.16, 1.0) } else { Color::new(0.40, 0.13, 0.13, 1.0) } }
        else if accent { if hov { Color::new(0.24, 0.45, 0.08, 1.0) } else { Color::new(0.18, 0.36, 0.06, 1.0) } }
        else if down { COL_BUTTON_DOWN } else if hov { COL_BUTTON_HOVER } else { COL_BUTTON };
    draw_rectangle(x, y, w, h, bg);
    draw_rectangle_lines(x, y, w, h, 1.0, if muted { Color::new(0.16, 0.16, 0.16, 1.0) } else if accent { COL_HIGHLIGHT } else if hov { COL_BORDER } else { Color::new(0.16, 0.16, 0.16, 1.0) });
    let tw = measure_text(label, None, 15, 1.0).width;
    draw_text(label, x + (w - tw).max(4.0) * 0.5, y + h * 0.5 + 5.0, 15.0, if muted { Color::new(0.46, 0.46, 0.46, 1.0) } else if accent { COL_HIGHLIGHT } else { COL_TEXT });
    let clicked = hov && take_ui_left_click();
    if clicked {
        push_audio_cue(AudioSlot::Button);
    }
    clicked
}

#[allow(clippy::too_many_arguments)]
fn draw_checkbox_clipped(x: f32, y: f32, w: f32, label: &str, checked: bool, clip_top: f32, clip_bot: f32, enabled: bool) -> Option<bool> {
    draw_checkbox_clipped_muted(x, y, w, label, checked, clip_top, clip_bot, enabled, false)
}

#[allow(clippy::too_many_arguments)]
fn draw_icon_flat_button(x: f32, y: f32, w: f32, h: f32, icon: Option<&Texture2D>, label: &str, accent: bool, danger: bool, enabled: bool) -> bool {
    let mouse: Vec2 = mouse_position().into();
    let hov = enabled && point_in_rect(mouse, x, y, w, h);
    let down = hov && is_mouse_button_down(MouseButton::Left);
    let bg = if danger { if hov { Color::new(0.55, 0.16, 0.16, 1.0) } else { Color::new(0.40, 0.13, 0.13, 1.0) } }
        else if accent { if hov { Color::new(0.24, 0.45, 0.08, 1.0) } else { Color::new(0.18, 0.36, 0.06, 1.0) } }
        else if down { COL_BUTTON_DOWN } else if hov { COL_BUTTON_HOVER } else { COL_BUTTON };
    draw_rectangle(x, y, w, h, bg);
    draw_rectangle_lines(x, y, w, h, 1.0, if accent { COL_HIGHLIGHT } else if hov { COL_BORDER } else { Color::new(0.16, 0.16, 0.16, 1.0) });
    let txt_col = if accent { COL_HIGHLIGHT } else { COL_TEXT };
    if let Some(tex) = icon {
        let icon_sz = (h - 8.0).clamp(14.0, 22.0);
        let tw = measure_text(label, None, 15, 1.0).width;
        let total_w = icon_sz + 5.0 + tw;
        let start_x = x + ((w - total_w) * 0.5).max(5.0);
        draw_icon_tex(tex, start_x, y + (h - icon_sz) * 0.5, icon_sz, if accent { COL_HIGHLIGHT } else { WHITE });
        draw_text(label, start_x + icon_sz + 5.0, y + h * 0.5 + 5.0, 15.0, txt_col);
    } else {
        let tw = measure_text(label, None, 15, 1.0).width;
        draw_text(label, x + (w - tw).max(4.0) * 0.5, y + h * 0.5 + 5.0, 15.0, txt_col);
    }
    let clicked = hov && take_ui_left_click();
    if clicked {
        push_audio_cue(AudioSlot::Button);
    }
    clicked
}

#[allow(clippy::too_many_arguments)]
fn draw_checkbox_clipped_muted(x: f32, y: f32, w: f32, label: &str, checked: bool, clip_top: f32, clip_bot: f32, enabled: bool, muted: bool) -> Option<bool> {
    if y + 24.0 < clip_top || y > clip_bot { return None; }
    let mouse: Vec2 = mouse_position().into();
    let hov = enabled && point_in_rect(mouse, x, y, w, 24.0);
    let icons = cell_lab_icons();
    let tex = if checked { &icons.check_on } else { &icons.check_off };
    let tint = if muted { Color::new(0.45, 0.45, 0.45, 0.75) } else if checked { COL_HIGHLIGHT } else if hov { WHITE } else { Color::new(0.78, 0.78, 0.78, 1.0) };
    draw_icon_tex(tex, x - 2.0, y + 1.0, 22.0, tint);
    let text_col = if hov { COL_HIGHLIGHT } else if muted { Color::new(0.55, 0.55, 0.55, 1.0) } else { COL_TEXT };
    draw_text(label, x + 24.0, y + 17.0, 15.0, text_col);
    if hov && take_ui_left_click() {
        push_audio_cue(AudioSlot::Button2);
        Some(!checked)
    } else {
        None
    }
}

fn draw_radio(x: f32, y: f32, w: f32, label: &str, selected: bool, enabled: bool) -> bool {
    let mouse: Vec2 = mouse_position().into();
    let hov = enabled && point_in_rect(mouse, x, y, w, 24.0);
    let icons = cell_lab_icons();
    let tex = if selected { &icons.radio_on } else { &icons.radio_off };
    let tint = if selected { COL_HIGHLIGHT } else if hov { WHITE } else { Color::new(0.78, 0.78, 0.78, 1.0) };
    draw_icon_tex(tex, x - 2.0, y + 1.0, 22.0, tint);
    draw_text(label, x + 24.0, y + 17.0, 15.0, if selected { COL_HIGHLIGHT } else { COL_TEXT });
    let clicked = hov && take_ui_left_click();
    if clicked {
        push_audio_cue(AudioSlot::Button2);
    }
    clicked
}
fn draw_text_field(x: f32, y: f32, w: f32, h: f32, text: &str, focused: bool, enabled: bool) -> bool {
    let mouse: Vec2 = mouse_position().into();
    let hov = enabled && point_in_rect(mouse, x, y, w, h);
    draw_rectangle(x, y, w, h, COL_BG);
    draw_rectangle_lines(x, y, w, h, 1.5, if focused { COL_HIGHLIGHT } else { COL_BORDER });
    let display = if focused { format!("{}_", text) } else { text.to_string() };
    draw_text(&display, x + 8.0, y + h * 0.5 + 5.0, 16.0, COL_TEXT);
    hov && take_ui_left_click()
}

static UI_CLICK_CONSUMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
fn reset_ui_click_latch() { UI_CLICK_CONSUMED.store(false, std::sync::atomic::Ordering::Relaxed); }
static DIALOG_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static LAST_DIALOG_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn now_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}
fn can_open_dialog() -> bool {
    let now = now_ms();
    let last = LAST_DIALOG_MS.load(std::sync::atomic::Ordering::Relaxed);
    if now.saturating_sub(last) < 350 { return false; }
    !DIALOG_ACTIVE.swap(true, std::sync::atomic::Ordering::SeqCst)
}
fn finish_dialog() {
    LAST_DIALOG_MS.store(now_ms(), std::sync::atomic::Ordering::Relaxed);
    DIALOG_ACTIVE.store(false, std::sync::atomic::Ordering::SeqCst);
}
fn pick_file_guarded(filter_name: &str, exts: &[&str]) -> Option<std::path::PathBuf> {
    if !can_open_dialog() { return None; }
    let fname = filter_name.to_string();
    let ext_vec: Vec<String> = exts.iter().map(|s| s.to_string()).collect();
    let res = std::thread::spawn(move || {
        let ext_refs: Vec<&str> = ext_vec.iter().map(|s| s.as_str()).collect();
        rfd::FileDialog::new().add_filter(&fname, &ext_refs).pick_file()
    }).join().ok().flatten();
    finish_dialog();
    res
}
fn pick_folder_guarded() -> Option<std::path::PathBuf> {
    if !can_open_dialog() { return None; }
    let res = std::thread::spawn(|| rfd::FileDialog::new().pick_folder()).join().ok().flatten();
    finish_dialog();
    res
}
fn save_file_guarded(filter_name: &str, exts: &[&str], default_name: &str) -> Option<std::path::PathBuf> {
    if !can_open_dialog() { return None; }
    let fname = filter_name.to_string();
    let ext_vec: Vec<String> = exts.iter().map(|s| s.to_string()).collect();
    let dname = default_name.to_string();
    let res = std::thread::spawn(move || {
        let ext_refs: Vec<&str> = ext_vec.iter().map(|s| s.as_str()).collect();
        rfd::FileDialog::new().add_filter(&fname, &ext_refs).set_file_name(&dname).save_file()
    }).join().ok().flatten();
    finish_dialog();
    res
}

fn take_ui_left_click() -> bool {
    is_mouse_button_pressed(MouseButton::Left)
        && !UI_CLICK_CONSUMED.swap(true, std::sync::atomic::Ordering::Relaxed)
}

fn chart_line_color(rgb: [f32; 3]) -> Color {
    let max_c = rgb[0].max(rgb[1]).max(rgb[2]).max(1e-4);
    let lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
    let scale = if lum < 0.42 { (0.68 / max_c).clamp(1.25, 3.5) } else { 1.0 };
    Color::new((rgb[0] * scale).clamp(0.28, 1.0), (rgb[1] * scale).clamp(0.28, 1.0), (rgb[2] * scale).clamp(0.28, 1.0), 1.0)
}

fn format_with_commas(n: usize) -> String {
    if n == 0 {
        return "0 (Hidden)".to_string();
    }
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    let len = s.len();
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (len - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn wrap_text_lines(text: &str, font_size: u16, max_w: f32) -> Vec<String> {
    let mut lines = Vec::new();
    let usable = max_w.max(60.0);
    for raw_para in text.split('\n') {
        let para = raw_para.trim_end();
        if para.trim().is_empty() {
            lines.push(String::new());
            continue;
        }
        let mut cur = String::new();
        for word in para.split_whitespace() {
            let cand = if cur.is_empty() {
                word.to_string()
            } else {
                format!("{} {}", cur, word)
            };
            if measure_text(&cand, None, font_size, 1.0).width <= usable {
                cur = cand;
            } else {
                if !cur.is_empty() {
                    lines.push(cur);
                }
                cur = word.to_string();
            }
        }
        if !cur.is_empty() {
            lines.push(cur);
        }
    }
    lines
}

fn truncate_text_to_width(text: &str, font_size: u16, max_w: f32) -> String {
    if measure_text(text, None, font_size, 1.0).width <= max_w { return text.to_string(); }
    let ew = measure_text("...", None, font_size, 1.0).width;
    let mut out = String::new();
    for ch in text.chars() {
        out.push(ch);
        if measure_text(&out, None, font_size, 1.0).width + ew > max_w { out.pop(); break; }
    }
    out.push_str("...");
    out
}

fn cell_type_adjective(ct: CellType) -> &'static str {
    match ct {
        CellType::Phagocyte => "Phagocytic",
        CellType::Flagellocyte => "Flagellated",
        CellType::Photocyte => "Photosynthetic",
        CellType::Keratinocyte => "Armored",
        CellType::Lipocyte => "Lipid-Rich",
        CellType::Buoyocyte => "Buoyant",
        CellType::Devorocyte => "Predatory",
        CellType::Glueocyte => "Adhesive",
        CellType::Virocyte => "Viral",
        CellType::Nitrocyte => "Nitrogen-Fixing",
        CellType::Stereocyte => "Stereo-Sensing",
        CellType::Senseocyte => "Sensory",
        CellType::Myocyte => "Muscular",
        CellType::Neurocyte => "Neural",
        CellType::Secrocyte => "Secretory",
        CellType::Stemocyte => "Differentiating",
        CellType::Gamete => "Gametic",
        CellType::Ciliocyte => "Ciliated",
    }
}

fn auto_species_name(species_id: usize, genome: &Genome) -> String {
    let init_m = genome.initial_mode.min(MAX_MODES - 1);
    let init_ct = genome.modes[init_m].cell_type;
    let mut visited = [false; MAX_MODES];
    let mut stack = vec![init_m];
    let mut counts = [0usize; NUM_CELL_TYPES];
    let mut mode_count = 0usize;
    while let Some(mi) = stack.pop() {
        if mi >= MAX_MODES || visited[mi] { continue; }
        let m = &genome.modes[mi];
        visited[mi] = true;
        mode_count += 1;
        let idx = m.cell_type.idx();
        if idx < NUM_CELL_TYPES { counts[idx] += 1; }
        if m.cell_type == CellType::Stemocyte {
            let s1 = m.stem_path1_mode.min(MAX_MODES - 1);
            let s2 = m.stem_path2_mode.min(MAX_MODES - 1);
            if !visited[s1] { stack.push(s1); }
            if !visited[s2] { stack.push(s2); }
        }
        if m.cell_type == CellType::Gamete {
            let cp = m.copy_from_mode.min(MAX_MODES - 1);
            if !visited[cp] { stack.push(cp); }
        } else if m.split_mass <= MAX_MASS {
            let c1 = m.child1_mode.min(MAX_MODES - 1);
            if !visited[c1] { stack.push(c1); }
            let c2 = m.child2_mode.min(MAX_MODES - 1);
            if !visited[c2] { stack.push(c2); }
        }
        if m.cell_type == CellType::Virocyte {
            let cp = m.copy_from_mode.min(MAX_MODES - 1);
            if !visited[cp] { stack.push(cp); }
        }
    }
    mode_count = mode_count.max(1);
    let distinct: Vec<(CellType, usize)> = CellType::ALL.iter().copied()
        .filter_map(|ct| { let c = counts[ct.idx()]; if c > 0 { Some((ct, c)) } else { None } })
        .collect();
    if distinct.len() <= 1 {
        let ct = distinct.first().map(|&(ct, _)| ct).unwrap_or(init_ct);
        return format!("Sp. #{}: {} ({}M)", species_id, ct.name(), mode_count);
    }
    let noun = if counts[CellType::Phagocyte.idx()] > 0 { CellType::Phagocyte }
        else if counts[CellType::Photocyte.idx()] > 0 { CellType::Photocyte }
        else { distinct.iter().copied().max_by(|&(cta, ca), &(ctb, cb)| ca.cmp(&cb).then_with(|| (cta == init_ct).cmp(&(ctb == init_ct)))).map(|(ct, _)| ct).unwrap_or(init_ct) };
    let adj = distinct.iter().copied().filter(|&(ct, _)| ct != noun)
        .max_by(|&(cta, ca), &(ctb, cb)| ca.cmp(&cb).then_with(|| cta.idx().cmp(&ctb.idx())))
        .map(|(ct, _)| ct).unwrap_or(init_ct);
    format!("Sp. #{}: {} {} ({}M)", species_id, cell_type_adjective(adj), noun.name(), mode_count)
}

fn cell_abbr(ct: CellType) -> &'static str { ct.abbr() }
fn cell_name(ct: CellType) -> &'static str { ct.name() }

fn sense_type_label(st: u8) -> &'static str {
    match st { 0 => "Cell", 1 => "Food", 2 => "Coated food", 3 => "Light", 4 => "Velocity", _ => "Wall" }
}

fn secretion_type_label(st: u8) -> &'static str {
    match st {
        0 => "Food smell", 1 => "Cyanide", 2 => "Lipase", 3 => "Protease", 4 => "Coated food",
        5 => "Light", 6 => "Wall", 7 => "-S1", 8 => "-S2", 9 => "-S3", 10 => "-S4",
        11 => "+S1", 12 => "+S2", 13 => "+S3", _ => "+S4",
    }
}

fn signal_source_short(src: usize) -> &'static str {
    match src { 0 => "S1", 1 => "S2", 2 => "S3", 3 => "S4", 4 => "Mas", 5 => "Age", 6 => "Nit", 7 => "Bnd", _ => "S+" }
}

fn draw_input_source_selector(
    lx: f32,
    y: f32,
    cw: f32,
    source: &mut u8,
    enabled: bool,
) -> bool {
    let mut changed = false;
    let src_u = *source as usize;
    draw_text("Input:", lx, y + 16.0, 14.0, COL_TEXT_DIM);
    let sig_lim = crate::constants::active_signals();
    if sig_lim <= crate::constants::VANILLA_SIGNALS {
        let src_w = (cw - 52.0) / 8.0 - 2.0;
        for s in 0..8usize {
            if draw_flat_button(lx + 52.0 + (s as f32) * (src_w + 2.0), y, src_w, 22.0, signal_source_short(s), src_u == s, false, enabled) {
                *source = s as u8;
                changed = true;
            }
        }
        return changed;
    }

    let cur_ch = if src_u < 4 {
        Some(src_u)
    } else if src_u >= 8 && src_u < 8 + (sig_lim - 4) {
        Some(src_u - 4)
    } else {
        None
    };
    let ch_to_src = |ch: usize| -> u8 { (if ch < 4 { ch } else { ch + 4 }) as u8 };
    let display_ch = cur_ch.unwrap_or(0);
    let bx = lx + 52.0;
    if draw_flat_button(bx, y, 32.0, 22.0, "-10", false, false, enabled) {
        *source = ch_to_src((display_ch + sig_lim - 10) % sig_lim);
        changed = true;
    }
    if draw_flat_button(bx + 34.0, y, 22.0, 22.0, "<", false, false, enabled) {
        *source = ch_to_src((display_ch + sig_lim - 1) % sig_lim);
        changed = true;
    }
    if draw_flat_button(bx + 58.0, y, 52.0, 22.0, &format!("S{}", display_ch + 1), cur_ch.is_some(), false, enabled) {
        *source = ch_to_src(display_ch);
        changed = true;
    }
    if draw_flat_button(bx + 112.0, y, 22.0, 22.0, ">", false, false, enabled) {
        *source = ch_to_src((display_ch + 1) % sig_lim);
        changed = true;
    }
    if draw_flat_button(bx + 136.0, y, 32.0, 22.0, "+10", false, false, enabled) {
        *source = ch_to_src((display_ch + 10) % sig_lim);
        changed = true;
    }
    let rx = bx + 172.0;
    let rw = ((lx + cw) - rx).max(120.0) / 4.0 - 2.0;
    for (i, s) in (4usize..8).enumerate() {
        if draw_flat_button(rx + (i as f32) * (rw + 2.0), y, rw, 22.0, signal_source_short(s), src_u == s, false, enabled) {
            *source = s as u8;
            changed = true;
        }
    }
    changed
}




fn build_default_gene_bank() -> Vec<GeneBankEntry> {
    Vec::new()
}
fn is_same_species_cluster(founder: &Genome, cand: &Genome) -> bool {
    if founder.initial_mode != cand.initial_mode {
        return false;
    }
    let mut visited = [false; MAX_MODES];
    let mut stack = [0usize; MAX_MODES];
    let mut sp = 0usize;
    let init = founder.initial_mode.min(MAX_MODES - 1);
    visited[init] = true;
    stack[sp] = init;
    sp += 1;
    while sp > 0 {
        sp -= 1;
        let idx = stack[sp];
        let fm = &founder.modes[idx];
        let cm = &cand.modes[idx];
        if fm.cell_type != cm.cell_type
            || fm.make_adhesin != cm.make_adhesin
            || fm.child1_mode != cm.child1_mode
            || fm.child2_mode != cm.child2_mode
            || fm.secretion_type != cm.secretion_type
            || (fm.split_mass - cm.split_mass).abs() > 0.065
            || Cell::wrap_angle(fm.split_angle - cm.split_angle).abs() > 0.62
            || Cell::wrap_angle(fm.child1_angle - cm.child1_angle).abs() > 0.62
            || Cell::wrap_angle(fm.child2_angle - cm.child2_angle).abs() > 0.62
        {
            return false;
        }
        let c1 = fm.child1_mode.min(MAX_MODES - 1);
        let c2 = fm.child2_mode.min(MAX_MODES - 1);
        if !visited[c1] { visited[c1] = true; stack[sp] = c1; sp += 1; }
        if !visited[c2] { visited[c2] = true; stack[sp] = c2; sp += 1; }
    }
    true
}

const BUG_REPORT_URL: &str =
    "https://github.com/goodguypromaxidk/cell-lab-rust/issues/new?template=bug_report.md";

fn copy_text_to_clipboard(text: &str) -> bool {
    use std::io::Write;
    use std::process::{Command, Stdio};

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        if let Ok(mut child) = Command::new("clip")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()
        {
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(text.as_bytes());
            }
            return child.wait().map(|s| s.success()).unwrap_or(false);
        }
        false
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(mut child) = Command::new("pbcopy")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(text.as_bytes());
            }
            return child.wait().map(|s| s.success()).unwrap_or(false);
        }
        false
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        for (bin, args) in [
            ("xclip", &["-selection", "clipboard"][..]),
            ("xsel", &["--clipboard", "--input"][..]),
            ("wl-copy", &[][..]),
        ] {
            if let Ok(mut child) = Command::new(bin)
                .args(args)
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
            {
                if let Some(mut stdin) = child.stdin.take() {
                    let _ = stdin.write_all(text.as_bytes());
                }
                if child.wait().map(|s| s.success()).unwrap_or(false) {
                    return true;
                }
            }
        }
        false
    }
}

fn open_url_in_browser(url: &str) {
    use std::process::{Command, Stdio};

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let _ = Command::new("cmd")
            .args(["/C", "start", "", url])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW)
            .spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = Command::new("open")
            .arg(url)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let _ = Command::new("xdg-open")
            .arg(url)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
    }
}
