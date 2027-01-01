use std::f64::consts::{PI, TAU};

use crate::constants::MAX_MODES;
use crate::world::FastRng;

pub const NUM_CELL_TYPES: usize = 18;
pub const TELOMERE_VALUES: [i32; 6] = [-1, 5, 10, 20, 40, 80];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CellType {
    Phagocyte = 0,
    Flagellocyte = 1,
    Photocyte = 2,
    Devorocyte = 3,
    Lipocyte = 4,
    Keratinocyte = 5,
    Buoyocyte = 6,
    Glueocyte = 7,
    Virocyte = 8,
    Nitrocyte = 9,
    Stereocyte = 10,
    Senseocyte = 11,
    Myocyte = 12,
    Neurocyte = 13,
    Secrocyte = 14,
    Stemocyte = 15,
    Gamete = 16,
    Ciliocyte = 17,
}

impl CellType {
    pub const ALL: [CellType; NUM_CELL_TYPES] = [
        CellType::Phagocyte,
        CellType::Flagellocyte,
        CellType::Photocyte,
        CellType::Devorocyte,
        CellType::Lipocyte,
        CellType::Keratinocyte,
        CellType::Buoyocyte,
        CellType::Glueocyte,
        CellType::Virocyte,
        CellType::Nitrocyte,
        CellType::Stereocyte,
        CellType::Senseocyte,
        CellType::Myocyte,
        CellType::Neurocyte,
        CellType::Secrocyte,
        CellType::Stemocyte,
        CellType::Gamete,
        CellType::Ciliocyte,
    ];

    #[inline]
    pub fn idx(self) -> usize {
        self as usize
    }

    /// Basal metabolic multiplier `u` from `h.java` (with Kr & Lp at 0.05)
    #[inline]
    pub fn metabolism_u(self) -> f64 {
        match self {
            CellType::Phagocyte => 0.1,
            CellType::Flagellocyte => 0.1,
            CellType::Photocyte => 0.25,
            CellType::Devorocyte => 0.1,
            CellType::Lipocyte => 0.005,
            CellType::Keratinocyte => 0.01,
            CellType::Buoyocyte => 0.02,
            CellType::Glueocyte => 0.01,
            CellType::Virocyte => 0.2,
            CellType::Nitrocyte => 0.02,
            CellType::Stereocyte => 0.01,
            CellType::Senseocyte => 0.01,
            CellType::Myocyte => 0.02,
            CellType::Neurocyte => 0.02,
            CellType::Secrocyte => 0.03,
            CellType::Stemocyte => 0.02,
            CellType::Gamete => 0.005,
            CellType::Ciliocyte => 0.005,
        }
    }

    /// Extra mass cost `v` from `h.java`
    #[inline]
    pub fn cytoskeleton_mass(self) -> f64 {
        0.0
    }

    /// Whether cell type gets ambient feeding in preview (`h.s` in `h.java`)
    #[inline]
    pub fn eats_preview_food(self) -> bool {
        matches!(
            self,
            CellType::Phagocyte | CellType::Photocyte | CellType::Devorocyte | CellType::Glueocyte
        )
    }

    #[inline]
    pub fn abbr(self) -> &'static str {
        match self {
            CellType::Phagocyte => "Pg",
            CellType::Flagellocyte => "Fl",
            CellType::Photocyte => "Pt",
            CellType::Devorocyte => "Dv",
            CellType::Lipocyte => "Lp",
            CellType::Keratinocyte => "Kr",
            CellType::Buoyocyte => "By",
            CellType::Glueocyte => "Gl",
            CellType::Virocyte => "Vr",
            CellType::Nitrocyte => "Nt",
            CellType::Stereocyte => "St",
            CellType::Senseocyte => "Sn",
            CellType::Myocyte => "My",
            CellType::Neurocyte => "Nr",
            CellType::Secrocyte => "Sc",
            CellType::Stemocyte => "Sm",
            CellType::Gamete => "Gm",
            CellType::Ciliocyte => "Cl",
        }
    }

    #[inline]
    pub fn name(self) -> &'static str {
        match self {
            CellType::Phagocyte => "Phagocyte",
            CellType::Flagellocyte => "Flagellocyte",
            CellType::Photocyte => "Photocyte",
            CellType::Devorocyte => "Devorocyte",
            CellType::Lipocyte => "Lipocyte",
            CellType::Keratinocyte => "Keratinocyte",
            CellType::Buoyocyte => "Buoyocyte",
            CellType::Glueocyte => "Glueocyte",
            CellType::Virocyte => "Virocyte",
            CellType::Nitrocyte => "Nitrocyte",
            CellType::Stereocyte => "Stereocyte",
            CellType::Senseocyte => "Senseocyte",
            CellType::Myocyte => "Myocyte",
            CellType::Neurocyte => "Neurocyte",
            CellType::Secrocyte => "Secrocyte",
            CellType::Stemocyte => "Stemocyte",
            CellType::Gamete => "Gamete",
            CellType::Ciliocyte => "Ciliocyte",
        }
    }
}

/// Exact 1:1 port of `Gene.a` (`Gene.t[0..11]`):
/// - `eq_type`: 0 = fixed, 1 = linear (`input * a + b`), 2 = heaviside (`if input < c { a } else { b }`)
/// - `source`: 0..=3 = S1..S4, 4 = mass/0.36, 5 = age/240.0, 6 = nitrate, 7 = bond_count/20.0
#[inline]
pub fn eval_source_value(source: usize, inputs: &[f64; 8], extra: Option<&[f64; 96]>) -> f64 {
    if source < 8 {
        inputs[source]
    } else if source < 104 {
        extra.map_or(0.0, |b| b[source - 8])
    } else {
        0.0
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SignalParam {
    pub a: f32,
    pub b: f32,
    pub c: f32,
    pub source: u8,
    pub eq_type: u8,
}
const _: () = assert!(std::mem::size_of::<SignalParam>() == 16);

impl Default for SignalParam {
    fn default() -> Self {
        Self {
            source: 0,
            eq_type: 0,
            a: 0.0,
            b: 0.0,
            c: 0.0,
        }
    }
}

impl SignalParam {
    #[inline]
    pub fn fixed(norm_b: f64) -> Self {
        Self { source: 0, eq_type: 0, a: 0.0, b: norm_b.clamp(-1.0, 1.0) as f32, c: 0.0 }
    }

    #[inline]
    pub fn linear(source: usize, a: f64, b: f64) -> Self {
        Self { source: source.min(7) as u8, eq_type: 1, a: a.clamp(-8.0, 8.0) as f32, b: b.clamp(-8.0, 8.0) as f32, c: 0.0 }
    }

    #[inline]
    pub fn heaviside(source: usize, low_a: f64, high_b: f64, threshold_c: f64) -> Self {
        Self { source: source.min(7) as u8, eq_type: 2, a: low_a.clamp(-8.0, 8.0) as f32, b: high_b.clamp(-8.0, 8.0) as f32, c: threshold_c.clamp(-8.0, 8.0) as f32 }
    }

    /// Evaluates normalized signal response clamped to `[-1.0, 1.0]` (`Cell.a(int, int)`)
    #[inline]
    pub fn eval_normalized(&self, inputs: &[f64; 8]) -> f64 {
        let raw = if self.eq_type == 0 { self.b as f64 }
        else {
            let x = inputs[(self.source as usize).min(7)];
            if self.eq_type == 1 { x * (self.a as f64) + (self.b as f64) }
            else if x < (self.c as f64) { self.a as f64 }
            else { self.b as f64 }
        };
        raw.clamp(-1.0, 1.0)
    }

    /// Maps normalized `[-1.0, 1.0]` output into `[min, max]`
    #[inline]
    pub fn eval_range(&self, inputs: &[f64; 8], min: f64, max: f64) -> f64 {
        let n = self.eval_normalized(inputs);
        ((n + 1.0) * (max - min) * 0.5) + min
    }
}

/// Signal output node used by Neurocyte (`Gene.u[5..9]` channel + `Gene.t[7..11]` equation)
#[derive(Clone, Copy, Debug)]
pub struct SignalOutput {
    pub a: f32,
    pub b: f32,
    pub c: f32,
    pub channel: u8,    // target S1..S4 (`0..4`)
    pub source: u8,     // input 0..8 (S1..S4, mass, age, nitrate, bonds)
    pub eq_type: u8,    // 0 = fixed, 1 = linear, 2 = heaviside
}
const _: () = assert!(std::mem::size_of::<SignalOutput>() == 16);

impl Default for SignalOutput {
    fn default() -> Self {
        Self {
            channel: 0,
            source: 0,
            eq_type: 0,
            a: 0.0,
            b: 0.0,
            c: 0.0,
        }
    }
}

impl SignalOutput {
    #[inline]
    pub fn eval(&self, inputs: &[f64; 8]) -> f64 {
        let raw = if self.eq_type == 0 { self.b as f64 }
        else {
            let x = inputs[(self.source as usize).min(7)];
            if self.eq_type == 1 { x * (self.a as f64) + (self.b as f64) }
            else if x < (self.c as f64) { self.a as f64 }
            else { self.b as f64 }
        };
        raw.clamp(-1.0, 1.0) * 20.0
    }
}

/// Exact port of `Gene.java` mode definition covering all 18 cell types and S1–S4 neural signals
#[derive(Clone, Copy, Debug)]
pub struct Mode {
    pub color: [f32; 3],
    pub split_mass: f64,        // Gene.b
    pub split_ratio: f64,       // Gene.c (fraction given to Child 2; Child 1 gets 1 - c)
    pub split_angle: f64,       // Gene.d
    pub child1_angle: f64,      // Gene.e
    pub child2_angle: f64,      // Gene.f
    pub nutrient_priority: f64, // Gene.g
    pub adhesin_stiffness: f64, // Gene.h
    pub child1_mode: usize,     // Gene.i
    pub child2_mode: usize,     // Gene.j
    pub max_connections: usize, // Gene.u[9]
    pub make_adhesin: bool,     // Gene.l
    pub keep_adhesin1: bool,    // Gene.m
    pub keep_adhesin2: bool,    // Gene.n
    pub prioritize: bool,       // Gene.o
    pub active: bool,           // Gene.p
    pub child1_mirror: bool,    // Gene.q
    pub child2_mirror: bool,    // Gene.r
    pub cell_type: CellType,    // Gene.s
    pub swim_force: f64,        // Base swim force in [0.0, 1.0]
    pub swim_signal: SignalParam,
    pub density: f64, // Base Buoyocyte density in [-3.3, 3.3]
    pub density_signal: SignalParam,
    pub copy_from_mode: usize, // Virocyte Gene.u[0] in 0..MAX_MODES
    pub stiffness: f64,        // Gene.v[6] in [0.5, 2.0]
    pub adhesin_length: f64,   // Gene.v[5] in [0.0, 0.01]

    // Myocyte parameters (`Gene.t[2..=4]`: bend [-1,1], contract [-0.5,0.5], lift [-1,1])
    pub myocyte_bend: f64,
    pub myocyte_contract: f64,
    pub myocyte_lift: f64,
    pub bend_signal: SignalParam,
    pub contract_signal: SignalParam,
    pub lift_signal: SignalParam,

    // Ciliocyte left/right tangential surface speeds (`Gene.t[2]`, `Gene.t[4]` in [-1,1])
    pub cilia_left: f64,
    pub cilia_right: f64,

    // Stemocyte differentiation target modes (`Gene.u[0]`, `Gene.u[1]`) & thresholds (`Gene.t[5]`, `Gene.t[6]`)
    pub stem_path1_mode: usize,
    pub stem_path2_mode: usize,
    pub stem_signal1: SignalParam,
    pub stem_signal2: SignalParam,

    // Senseocyte / Stereocyte (`Gene.u[2]` channel, `Gene.u[3]` type, `Gene.v[0..=4]`)
    pub sense_type: u8,       // 0=Cell, 1=Food, 2=CoatedFood, 3=Light, 4=Velocity, 5=Wall
    pub sense_channel: usize, // 0..4 (S1..S4)
    pub sense_amount: f64,    // [-60.0, 60.0]
    pub sense_color: [f32; 3],
    pub sense_threshold: f64, // [0.0, sqrt(3.0)]

    // Secrocyte (`Gene.u[4]`: 0=FoodSmell, 1=Cyanide, 2=Lipase, 3=Protease, 4=CoatedFood, 5=Light, 6=Wall, 7..11=-S1..S4, 11..15=+S1..S4)
    pub secretion_type: u8,

    // Neurocyte 4-channel signal outputs (`Gene.u[5..9]` + `Gene.t[7..11]`)
    pub neuro_outputs: [SignalOutput; 4],

    // Gamete compatibility & telomere limit (`Gene.u[1]`, `Gene.u[10]`)
    pub gamete_comp_mode: usize,
    pub telomeres_idx: usize, // index into TELOMERE_VALUES (`0` => infinite)
}

impl Default for Mode {
    fn default() -> Self {
        Self {
            color: [0.85, 0.35, 0.35],
            split_mass: 0.254,
            split_ratio: 0.5,
            split_angle: 0.0,
            child1_angle: 0.0,
            child2_angle: 0.0,
            nutrient_priority: 1.0,
            adhesin_stiffness: 15.0,
            child1_mode: 0,
            child2_mode: 0,
            max_connections: 19,
            make_adhesin: false,
            keep_adhesin1: false,
            keep_adhesin2: false,
            prioritize: false,
            active: false,
            child1_mirror: false,
            child2_mirror: false,
            cell_type: CellType::Phagocyte,
            swim_force: 0.0,
            swim_signal: SignalParam::default(),
            density: 0.0,
            density_signal: SignalParam::default(),
            copy_from_mode: 0,
            stiffness: 1.0,
            adhesin_length: 0.0,
            myocyte_bend: 0.0,
            myocyte_contract: 0.0,
            myocyte_lift: 0.0,
            bend_signal: SignalParam::default(),
            contract_signal: SignalParam::default(),
            lift_signal: SignalParam::default(),
            cilia_left: 0.0,
            cilia_right: 0.0,
            stem_path1_mode: 0,
            stem_path2_mode: 0,
            stem_signal1: SignalParam::linear(0, 1.0, 0.0),
            stem_signal2: SignalParam::linear(1, 1.0, 0.0),
            sense_type: 1,
            sense_channel: 0,
            sense_amount: 20.0,
            sense_color: [0.5, 0.5, 0.5],
            sense_threshold: 1.0,
            secretion_type: 1,
            neuro_outputs: [
                SignalOutput {
                    channel: 0,
                    ..SignalOutput::default()
                },
                SignalOutput {
                    channel: 1,
                    ..SignalOutput::default()
                },
                SignalOutput {
                    channel: 2,
                    ..SignalOutput::default()
                },
                SignalOutput {
                    channel: 3,
                    ..SignalOutput::default()
                },
            ],
            gamete_comp_mode: 0,
            telomeres_idx: 0,
        }
    }
}

impl Mode {
    #[inline]
    pub fn eval_swim_force(&self, inputs: &[f64; 8]) -> f64 {
        if self.swim_signal.eq_type == 0 {
            self.swim_force.clamp(0.0, 1.0)
        } else {
            self.swim_signal.eval_range(inputs, 0.0, 1.0)
        }
    }

    #[inline]
    pub fn eval_density(&self, inputs: &[f64; 8]) -> f64 {
        if self.density_signal.eq_type == 0 {
            self.density.clamp(-3.3, 3.3)
        } else {
            self.density_signal.eval_range(inputs, -3.0, 3.0)
        }
    }

    #[inline]
    pub fn eval_myocyte_bend(&self, inputs: &[f64; 8]) -> f64 {
        if self.bend_signal.eq_type == 0 {
            self.myocyte_bend.clamp(-1.0, 1.0)
        } else {
            self.bend_signal.eval_range(inputs, -1.0, 1.0)
        }
    }

    #[inline]
    pub fn eval_myocyte_contract(&self, inputs: &[f64; 8]) -> f64 {
        if self.contract_signal.eq_type == 0 {
            self.myocyte_contract.clamp(-0.5, 0.5)
        } else {
            self.contract_signal.eval_range(inputs, -0.5, 0.5)
        }
    }

    #[inline]
    pub fn eval_myocyte_lift(&self, inputs: &[f64; 8]) -> f64 {
        if self.lift_signal.eq_type == 0 {
            self.myocyte_lift.clamp(-1.0, 1.0)
        } else {
            self.lift_signal.eval_range(inputs, -1.0, 1.0)
        }
    }

    #[inline]
    pub fn eval_cilia_left(&self, inputs: &[f64; 8]) -> f64 {
        if self.bend_signal.eq_type == 0 {
            self.cilia_left.clamp(-1.0, 1.0)
        } else {
            self.bend_signal.eval_range(inputs, -1.0, 1.0)
        }
    }

    #[inline]
    pub fn eval_cilia_right(&self, inputs: &[f64; 8]) -> f64 {
        if self.lift_signal.eq_type == 0 {
            self.cilia_right.clamp(-1.0, 1.0)
        } else {
            self.lift_signal.eval_range(inputs, -1.0, 1.0)
        }
    }

    #[inline]
    pub fn eval_stem_signal1(&self, inputs: &[f64; 8]) -> f64 {
        self.stem_signal1.eval_normalized(inputs)
    }

    #[inline]
    pub fn eval_stem_signal2(&self, inputs: &[f64; 8]) -> f64 {
        self.stem_signal2.eval_normalized(inputs)
    }

    #[inline]
    pub fn telomere_limit(&self) -> i32 {
        TELOMERE_VALUES[self.telomeres_idx.min(TELOMERE_VALUES.len() - 1)]
    }
}

#[derive(Clone, Debug)]
pub struct Genome {
    pub name: &'static str,
    pub initial_mode: usize,
    pub mutation_count: u32,
    pub modes: [Mode; MAX_MODES],
}

impl Genome {
    pub fn empty(name: &'static str) -> Self {
        Self {
            name,
            initial_mode: 0,
            mutation_count: 0,
            modes: [Mode::default(); MAX_MODES],
        }
    }

    /// 1:1 Android Cell Lab default genome: single active Phagocyte in M1 with standard defaults.
    pub fn default_phagocyte() -> Self {
        let mut g = Self::empty("Default Phagocyte");
        g.modes[0].active = true;
        g
    }

    /// Generates a randomized 40-mode genome matching `CellWorld.b(d, d2)` for contamination
    pub fn random(rng: &mut FastRng, allowed_types: &[bool; NUM_CELL_TYPES]) -> Self {
        let mut g = Self::empty("Random Contaminant");
        let mut candidates = [CellType::Phagocyte; NUM_CELL_TYPES];
        let mut count = 0usize;
        for (idx, &ct) in CellType::ALL.iter().enumerate() {
            if allowed_types[idx] {
                candidates[count] = ct;
                count += 1;
            }
        }
        if count == 0 {
            candidates[0] = CellType::Phagocyte;
            count = 1;
        }
        let has_neural = allowed_types[CellType::Neurocyte.idx()]
            || allowed_types[CellType::Senseocyte.idx()]
            || allowed_types[CellType::Stereocyte.idx()];

        for m in 0..MAX_MODES {
            let ct = candidates[rng.next_usize(count)];
            let mut mode = Mode {
                color: [
                    rng.next_f64() as f32,
                    rng.next_f64() as f32,
                    rng.next_f64() as f32,
                ],
                split_mass: 0.072 + rng.next_f64() * 0.288,
                split_ratio: 0.5 + rng.next_signed() * 0.2,
                split_angle: rng.next_signed() * PI,
                child1_angle: rng.next_signed() * PI,
                child2_angle: rng.next_signed() * PI,
                nutrient_priority: (10.0 + rng.next_signed() * 3.0).clamp(0.1, 10.0),
                adhesin_stiffness: rng.next_f64() * 35.0,
                child1_mode: rng.next_usize(crate::constants::active_modes()),
                child2_mode: rng.next_usize(crate::constants::active_modes()),
                max_connections: 1 + rng.next_usize(20),
                make_adhesin: rng.next_usize(2) == 0,
                keep_adhesin1: rng.next_usize(2) == 0,
                keep_adhesin2: rng.next_usize(2) == 0,
                prioritize: rng.next_usize(2) == 0,
                active: m == 0,
                child1_mirror: rng.next_usize(2) == 0,
                child2_mirror: rng.next_usize(2) == 0,
                cell_type: ct,
                swim_force: rng.next_f64(),
                density: rng.next_signed() * 3.3,
                copy_from_mode: rng.next_usize(crate::constants::active_modes()),
                stiffness: 0.5 + rng.next_f64() * 1.5,
                adhesin_length: rng.next_f64().powi(3) * 0.01,
                myocyte_bend: rng.next_signed(),
                myocyte_contract: rng.next_signed() * 0.5,
                myocyte_lift: rng.next_signed(),
                cilia_left: rng.next_signed(),
                cilia_right: rng.next_signed(),
                stem_path1_mode: rng.next_usize(crate::constants::active_modes()),
                stem_path2_mode: rng.next_usize(crate::constants::active_modes()),
                sense_type: rng.next_usize(6) as u8,
                sense_channel: rng.next_usize(4),
                sense_amount: rng.next_signed() * 60.0,
                sense_color: [
                    rng.next_f64() as f32,
                    rng.next_f64() as f32,
                    rng.next_f64() as f32,
                ],
                sense_threshold: rng.next_f64() * 3.0_f64.sqrt(),
                secretion_type: rng.next_usize(15) as u8,
                gamete_comp_mode: rng.next_usize(crate::constants::active_modes()),
                telomeres_idx: rng.next_usize(TELOMERE_VALUES.len()),
                ..Mode::default()
            };
            if has_neural {
                let eq = (1 + rng.next_usize(2)) as u8;
                mode.swim_signal = SignalParam { source: rng.next_usize(8) as u8, eq_type: eq, a: (rng.next_signed() * 4.0) as f32, b: (rng.next_signed() * 2.0) as f32, c: (rng.next_signed() * 2.0) as f32 };
                for k in 0..4 {
                    mode.neuro_outputs[k] = SignalOutput { channel: rng.next_usize(4) as u8, source: rng.next_usize(8) as u8, eq_type: eq, a: (rng.next_signed() * 4.0) as f32, b: (rng.next_signed() * 2.0) as f32, c: (rng.next_signed() * 2.0) as f32 };
                }
            }
            g.modes[m] = mode;
        }
        g.initial_mode = rng.next_usize(crate::constants::active_modes());
        g.modes[g.initial_mode].active = true;
        g
    }

    #[inline]
    fn wrap_angle(a: f64) -> f64 {
        if !a.is_finite() {
            return 0.0;
        }
        let w = (a + PI).rem_euclid(TAU) - PI;
        if w <= -PI {
            PI
        } else {
            w
        }
    }

    /// Collects modes reachable from `initial_mode` plus any marked `active`
    fn collect_active_modes(&self) -> Vec<usize> {
        let mut seen = [false; MAX_MODES];
        let mut list = Vec::with_capacity(MAX_MODES);
        let mut stack = [0usize; MAX_MODES];
        let mut top = 0usize;

        let init = self.initial_mode.min(MAX_MODES - 1);
        seen[init] = true;
        stack[top] = init;
        top += 1;

        while top > 0 {
            top -= 1;
            let m = stack[top];
            list.push(m);
            let c1 = self.modes[m].child1_mode.min(MAX_MODES - 1);
            if !seen[c1] {
                seen[c1] = true;
                stack[top] = c1;
                top += 1;
            }
            let c2 = self.modes[m].child2_mode.min(MAX_MODES - 1);
            if !seen[c2] {
                seen[c2] = true;
                stack[top] = c2;
                top += 1;
            }
            if self.modes[m].cell_type == CellType::Stemocyte {
                let s1 = self.modes[m].stem_path1_mode.min(MAX_MODES - 1);
                if !seen[s1] {
                    seen[s1] = true;
                    stack[top] = s1;
                    top += 1;
                }
                let s2 = self.modes[m].stem_path2_mode.min(MAX_MODES - 1);
                if !seen[s2] {
                    seen[s2] = true;
                    stack[top] = s2;
                    top += 1;
                }
            }
            if self.modes[m].cell_type == CellType::Virocyte {
                let cp = self.modes[m].copy_from_mode.min(MAX_MODES - 1);
                if !seen[cp] {
                    seen[cp] = true;
                    stack[top] = cp;
                    top += 1;
                }
            }
        }

        for m in 0..MAX_MODES {
            if self.modes[m].active && !seen[m] {
                seen[m] = true;
                list.push(m);
            }
        }
        list
    }

    /// Exact port of `i.java`'s coupled Neurocyte oscillator period solver
    pub fn apply_oscillator_preset(
        &mut self,
        mode_idx: usize,
        ch1: usize,
        ch2: usize,
        target_period_h: f64,
        connections: usize,
    ) {
        let ch1 = ch1.min(3);
        let ch2 = if ch2.min(3) == ch1 {
            (ch1 + 1) % 4
        } else {
            ch2.min(3)
        };
        let period = target_period_h.clamp(0.25, 9.25);
        let conn = connections.min(5);
        let f5 = 7.5 + (conn as f64) * 4.0;

        let mut lo = 0.0_f64;
        let mut hi = 160.0_f64;
        let mut mid = 80.0_f64;
        for _ in 0..25 {
            if Self::measure_osc_period(conn, f5, mid) - period < 0.0 {
                hi = mid;
            } else {
                lo = mid;
            }
            mid = 0.5 * (lo + hi);
        }

        let m = &mut self.modes[mode_idx.min(MAX_MODES - 1)];
        m.active = true;
        m.neuro_outputs[0] = SignalOutput { channel: ch1 as u8, source: ch2 as u8, eq_type: 1, a: (mid / 20.0).clamp(-8.0, 8.0) as f32, b: 0.0, c: 0.0 };
        m.neuro_outputs[1] = SignalOutput { channel: ch2 as u8, source: ch1 as u8, eq_type: 1, a: (-mid / 20.0).clamp(-8.0, 8.0) as f32, b: 0.0, c: 0.0 };
        m.neuro_outputs[2] = SignalOutput { channel: ch1 as u8, source: ch1 as u8, eq_type: 1, a: (f5 / 20.0).clamp(-8.0, 8.0) as f32, b: 0.0, c: 0.0 };
        m.neuro_outputs[3] = SignalOutput { channel: ch2 as u8, source: ch2 as u8, eq_type: 1, a: (f5 / 20.0).clamp(-8.0, 8.0) as f32, b: 0.0, c: 0.0 };
    }

    fn measure_osc_period(connections: usize, self_gain: f64, cross_gain: f64) -> f64 {
        let mut n1 = [0.0_f64; 5];
        let mut n2 = [0.0_f64; 5];
        let mut s1 = 1.0_f64;
        let mut s2 = 0.0_f64;
        let mut t_start = 0.0_f64;
        let mut crossings = 0usize;
        let mut step = 1usize;

        while step < 20_000 {
            let mut ns1 = s1
                + (-5.0 * s1
                    + (self_gain * s1).clamp(-20.0, 20.0)
                    + (cross_gain * s2).clamp(-20.0, 20.0))
                    * 0.005;
            let mut ns2 = s2
                + (-5.0 * s2
                    + (self_gain * s2).clamp(-20.0, 20.0)
                    + (-cross_gain * s1).clamp(-20.0, 20.0))
                    * 0.005;
            for k in 0..connections {
                ns1 -= 5.0 * (s1 - n1[k]) * 0.005;
                ns2 -= 5.0 * (s2 - n2[k]) * 0.005;
                n1[k] += (5.0 * (s1 - n1[k]) - 5.0 * n1[k]) * 0.005;
                n2[k] += (5.0 * (s2 - n2[k]) - 5.0 * n2[k]) * 0.005;
            }
            if ns2 * s2 < 0.0 {
                crossings += 1;
                if crossings == 6 {
                    t_start = (step as f64) * 0.005;
                }
                if crossings == 14 {
                    break;
                }
            }
            s1 = ns1.clamp(-1.0, 1.0);
            s2 = ns2.clamp(-1.0, 1.0);
            step += 1;
        }
        ((step as f64) * 0.005 - t_start) / 4.0
    }

    /// 1:1 port of `Gene.a(min, max, val, rng)` from `Gene.java`:
    /// 50% chance to jump uniformly across `[min, max]`, 50% chance to nudge by Gaussian * 0.03
    #[inline]
    fn mutate_range(min: f64, max: f64, cur: f64, rng: &mut FastRng, only_point: bool) -> f64 {
        if !only_point && rng.next_usize(2) == 0 {
            min + (max - min) * rng.next_f64()
        } else {
            let step = (max - min) * rng.next_gaussian() * 0.03;
            (cur + step).clamp(min, max)
        }
    }

    fn mutate_signal_param(p: &mut SignalParam, rng: &mut FastRng, only_point: bool) {
        if only_point {
            match rng.next_usize(3) {
                0 => p.a = Self::mutate_range(-8.0, 8.0, p.a as f64, rng, true) as f32,
                1 => p.b = Self::mutate_range(-8.0, 8.0, p.b as f64, rng, true) as f32,
                _ => p.c = Self::mutate_range(-8.0, 8.0, p.c as f64, rng, true) as f32,
            }
        } else {
            match rng.next_usize(5) {
                0 => p.source = rng.next_usize(8) as u8,
                1 => p.eq_type = rng.next_usize(3) as u8,
                2 => p.a = Self::mutate_range(-8.0, 8.0, p.a as f64, rng, false) as f32,
                3 => p.b = Self::mutate_range(-8.0, 8.0, p.b as f64, rng, false) as f32,
                _ => p.c = Self::mutate_range(-8.0, 8.0, p.c as f64, rng, false) as f32,
            }
        }
    }

    fn mutate_signal_output(o: &mut SignalOutput, rng: &mut FastRng, only_point: bool) {
        if only_point {
            match rng.next_usize(3) {
                0 => o.a = Self::mutate_range(-8.0, 8.0, o.a as f64, rng, true) as f32,
                1 => o.b = Self::mutate_range(-8.0, 8.0, o.b as f64, rng, true) as f32,
                _ => o.c = Self::mutate_range(-8.0, 8.0, o.c as f64, rng, true) as f32,
            }
        } else {
            match rng.next_usize(6) {
                0 => o.channel = rng.next_usize(4) as u8,
                1 => o.source = rng.next_usize(8) as u8,
                2 => o.eq_type = rng.next_usize(3) as u8,
                3 => o.a = Self::mutate_range(-8.0, 8.0, o.a as f64, rng, false) as f32,
                4 => o.b = Self::mutate_range(-8.0, 8.0, o.b as f64, rng, false) as f32,
                _ => o.c = Self::mutate_range(-8.0, 8.0, o.c as f64, rng, false) as f32,
            }
        }
    }

    /// Exact port of `CellWorld.java` (lines 3552–3762) + `Gene.java` radiation mutation logic
    pub fn mutate(
        &mut self,
        rng: &mut FastRng,
        only_point_mutations: bool,
        allowed_types: &[bool; NUM_CELL_TYPES],
    ) {
        self.mutation_count = self.mutation_count.saturating_add(1);
        let active_modes = self.collect_active_modes();

        // 1/5 structural mode-graph copy/insert/splice when discrete mutations are enabled
        if !only_point_mutations && rng.next_usize(5) == 0 {
            let m_a = active_modes[rng.next_usize(active_modes.len())];
            let mut m_b = rng.next_usize(crate::constants::active_modes());
            if m_b == m_a {
                m_b = (m_a + 1) % MAX_MODES;
            }

            match rng.next_usize(3) {
                0 => {
                    if rng.next_usize(2) == 0 {
                        let src = self.modes[m_a].child1_mode.min(MAX_MODES - 1);
                        self.modes[m_b] = self.modes[src];
                        self.modes[m_a].child1_mode = m_b;
                    } else {
                        let src = self.modes[m_a].child2_mode.min(MAX_MODES - 1);
                        self.modes[m_b] = self.modes[src];
                        self.modes[m_a].child2_mode = m_b;
                    }
                    self.modes[m_b].active = true;
                }
                1 => {
                    self.modes[m_b].active = true;
                    self.modes[m_b].make_adhesin = true;
                    if rng.next_usize(2) == 0 {
                        let next_m = self.modes[m_a].child1_mode.min(MAX_MODES - 1);
                        self.modes[m_b].child1_mode = next_m;
                        self.modes[m_b].child2_mode = next_m;
                        self.modes[m_a].child1_mode = m_b;
                    } else {
                        let next_m = self.modes[m_a].child2_mode.min(MAX_MODES - 1);
                        self.modes[m_b].child1_mode = next_m;
                        self.modes[m_b].child2_mode = next_m;
                        self.modes[m_a].child2_mode = m_b;
                    }
                }
                _ => {
                    let mut m_c = rng.next_usize(crate::constants::active_modes());
                    while m_c == m_a || m_c == m_b {
                        m_c = (m_c + 1) % MAX_MODES;
                    }
                    self.modes[m_b].active = true;
                    self.modes[m_c].active = true;
                    if rng.next_usize(2) == 0 {
                        let old_c2 = self.modes[m_a].child2_mode.min(MAX_MODES - 1);
                        self.modes[m_a].child2_mode = m_b;
                        if rng.next_usize(2) == 0 {
                            self.modes[m_b].child1_mode = m_c;
                            self.modes[m_b].child2_mode = old_c2;
                        } else {
                            self.modes[m_b].child1_mode = old_c2;
                            self.modes[m_b].child2_mode = m_c;
                        }
                    } else {
                        let old_c1 = self.modes[m_a].child1_mode.min(MAX_MODES - 1);
                        self.modes[m_a].child1_mode = m_b;
                        if rng.next_usize(2) == 0 {
                            self.modes[m_b].child1_mode = m_c;
                            self.modes[m_b].child2_mode = old_c1;
                        } else {
                            self.modes[m_b].child1_mode = old_c1;
                            self.modes[m_b].child2_mode = m_c;
                        }
                    }
                }
            }
            return;
        }

        let m_idx = if only_point_mutations || rng.next_usize(4) != 0 {
            active_modes[rng.next_usize(active_modes.len())]
        } else {
            rng.next_usize(crate::constants::active_modes())
        };

        let mode = &mut self.modes[m_idx];
        mode.active = true;

        if only_point_mutations {
            match rng.next_usize(21) {
                0 => {
                    for ch in 0..3 {
                        mode.color[ch] =
                            (mode.color[ch] + (rng.next_gaussian() * 0.15) as f32).clamp(0.0, 1.0);
                    }
                }
                1 => mode.split_angle = Self::wrap_angle(mode.split_angle + rng.next_gaussian()),
                2 => mode.child1_angle = Self::wrap_angle(mode.child1_angle + rng.next_gaussian()),
                3 => mode.child2_angle = Self::wrap_angle(mode.child2_angle + rng.next_gaussian()),
                4 => {
                    mode.nutrient_priority =
                        (mode.nutrient_priority * (rng.next_gaussian() * 0.5).exp()).clamp(0.1, 10.0);
                }
                5 => {
                    mode.split_mass =
                        (mode.split_mass * (rng.next_gaussian() * 0.5).exp()).clamp(0.0648, 0.3672);
                }
                6 => mode.split_ratio = (mode.split_ratio + rng.next_gaussian() * 0.2).clamp(0.1, 0.9),
                7 => mode.adhesin_stiffness = Self::mutate_range(0.0, 35.0, mode.adhesin_stiffness, rng, true),
                8 => mode.swim_force = Self::mutate_range(0.0, 1.0, mode.swim_force, rng, true),
                9 => mode.adhesin_length = Self::mutate_range(0.0, 0.01, mode.adhesin_length, rng, true),
                10 => mode.stiffness = Self::mutate_range(0.5, 2.0, mode.stiffness, rng, true),
                11 => mode.density = Self::mutate_range(-3.3, 3.3, mode.density, rng, true),
                12 => mode.myocyte_bend = Self::mutate_range(-1.0, 1.0, mode.myocyte_bend, rng, true),
                13 => mode.myocyte_contract = Self::mutate_range(-0.5, 0.5, mode.myocyte_contract, rng, true),
                14 => mode.myocyte_lift = Self::mutate_range(-1.0, 1.0, mode.myocyte_lift, rng, true),
                15 => mode.cilia_left = Self::mutate_range(-1.0, 1.0, mode.cilia_left, rng, true),
                16 => mode.cilia_right = Self::mutate_range(-1.0, 1.0, mode.cilia_right, rng, true),
                17 => mode.sense_amount = Self::mutate_range(-60.0, 60.0, mode.sense_amount, rng, true),
                18 => {
                    let ch = rng.next_usize(3);
                    mode.sense_color[ch] =
                        Self::mutate_range(0.0, 1.0, mode.sense_color[ch] as f64, rng, true) as f32;
                }
                19 => {
                    mode.sense_threshold =
                        Self::mutate_range(0.0, 3.0_f64.sqrt(), mode.sense_threshold, rng, true);
                }
                _ => {
                    let slot = rng.next_usize(11);
                    match slot {
                        0 => Self::mutate_signal_param(&mut mode.swim_signal, rng, true),
                        1 => Self::mutate_signal_param(&mut mode.density_signal, rng, true),
                        2 => Self::mutate_signal_param(&mut mode.bend_signal, rng, true),
                        3 => Self::mutate_signal_param(&mut mode.contract_signal, rng, true),
                        4 => Self::mutate_signal_param(&mut mode.lift_signal, rng, true),
                        5 => Self::mutate_signal_param(&mut mode.stem_signal1, rng, true),
                        6 => Self::mutate_signal_param(&mut mode.stem_signal2, rng, true),
                        k => Self::mutate_signal_output(&mut mode.neuro_outputs[k - 7], rng, true),
                    }
                }
            }
        } else {
            match rng.next_usize(36) {
                0 => {
                    for ch in 0..3 {
                        mode.color[ch] =
                            (mode.color[ch] + (rng.next_gaussian() * 0.15) as f32).clamp(0.0, 1.0);
                    }
                }
                1 => mode.split_angle = Self::wrap_angle(mode.split_angle + rng.next_gaussian()),
                2 => mode.child1_angle = Self::wrap_angle(mode.child1_angle + rng.next_gaussian()),
                3 => mode.child2_angle = Self::wrap_angle(mode.child2_angle + rng.next_gaussian()),
                4 => {
                    mode.nutrient_priority =
                        (mode.nutrient_priority * (rng.next_gaussian() * 0.5).exp()).clamp(0.1, 10.0);
                }
                5 => {
                    mode.split_mass =
                        (mode.split_mass * (rng.next_gaussian() * 0.5).exp()).clamp(0.0648, 0.3672);
                }
                6 => mode.split_ratio = (mode.split_ratio + rng.next_gaussian() * 0.2).clamp(0.1, 0.9),
                7 => {
                    let next = rng.next_usize(crate::constants::active_modes());
                    mode.child1_mode = next;
                    self.modes[next].active = true;
                }
                8 => {
                    let next = rng.next_usize(crate::constants::active_modes());
                    mode.child2_mode = next;
                    self.modes[next].active = true;
                }
                9 => mode.make_adhesin = !mode.make_adhesin,
                10 => mode.keep_adhesin1 = !mode.keep_adhesin1,
                11 => mode.keep_adhesin2 = !mode.keep_adhesin2,
                12 => {
                    let mut candidates = [CellType::Phagocyte; NUM_CELL_TYPES];
                    let mut count = 0usize;
                    for (idx, &ct) in CellType::ALL.iter().enumerate() {
                        if allowed_types[idx] {
                            candidates[count] = ct;
                            count += 1;
                        }
                    }
                    if count > 0 {
                        let next_type = candidates[rng.next_usize(count)];
                        if next_type == CellType::Flagellocyte && mode.swim_force < 0.05 {
                            mode.swim_force = 0.25 + 0.55 * rng.next_f64();
                        }
                        mode.cell_type = next_type;
                    }
                }
                13 => mode.prioritize = !mode.prioritize,
                14 => mode.child1_mirror = !mode.child1_mirror,
                15 => mode.child2_mirror = !mode.child2_mirror,
                16 => mode.adhesin_stiffness = Self::mutate_range(0.0, 35.0, mode.adhesin_stiffness, rng, false),
                17 => mode.max_connections = 1 + rng.next_usize(20),
                18 => mode.swim_force = Self::mutate_range(0.0, 1.0, mode.swim_force, rng, false),
                19 => mode.adhesin_length = Self::mutate_range(0.0, 0.01, mode.adhesin_length, rng, false),
                20 => mode.stiffness = Self::mutate_range(0.5, 2.0, mode.stiffness, rng, false),
                21 => mode.density = Self::mutate_range(-3.3, 3.3, mode.density, rng, false),
                22 => {
                    let next = rng.next_usize(crate::constants::active_modes());
                    if mode.cell_type == CellType::Stemocyte {
                        if rng.next_usize(2) == 0 {
                            mode.stem_path1_mode = next;
                        } else {
                            mode.stem_path2_mode = next;
                        }
                    } else {
                        mode.copy_from_mode = next;
                    }
                    self.modes[next].active = true;
                }
                23 => mode.myocyte_bend = Self::mutate_range(-1.0, 1.0, mode.myocyte_bend, rng, false),
                24 => mode.myocyte_contract = Self::mutate_range(-0.5, 0.5, mode.myocyte_contract, rng, false),
                25 => mode.myocyte_lift = Self::mutate_range(-1.0, 1.0, mode.myocyte_lift, rng, false),
                26 => mode.cilia_left = Self::mutate_range(-1.0, 1.0, mode.cilia_left, rng, false),
                27 => mode.cilia_right = Self::mutate_range(-1.0, 1.0, mode.cilia_right, rng, false),
                28 => mode.sense_type = rng.next_usize(6) as u8,
                29 => mode.sense_channel = rng.next_usize(4),
                30 => mode.sense_amount = Self::mutate_range(-60.0, 60.0, mode.sense_amount, rng, false),
                31 => {
                    let ch = rng.next_usize(3);
                    mode.sense_color[ch] =
                        Self::mutate_range(0.0, 1.0, mode.sense_color[ch] as f64, rng, false) as f32;
                }
                32 => {
                    mode.sense_threshold =
                        Self::mutate_range(0.0, 3.0_f64.sqrt(), mode.sense_threshold, rng, false);
                }
                33 => mode.secretion_type = rng.next_usize(15) as u8,
                34 => mode.gamete_comp_mode = rng.next_usize(crate::constants::active_modes()),
                _ => {
                    let slot = rng.next_usize(11);
                    match slot {
                        0 => Self::mutate_signal_param(&mut mode.swim_signal, rng, false),
                        1 => Self::mutate_signal_param(&mut mode.density_signal, rng, false),
                        2 => Self::mutate_signal_param(&mut mode.bend_signal, rng, false),
                        3 => Self::mutate_signal_param(&mut mode.contract_signal, rng, false),
                        4 => Self::mutate_signal_param(&mut mode.lift_signal, rng, false),
                        5 => Self::mutate_signal_param(&mut mode.stem_signal1, rng, false),
                        6 => Self::mutate_signal_param(&mut mode.stem_signal2, rng, false),
                        k => Self::mutate_signal_output(&mut mode.neuro_outputs[k - 7], rng, false),
                    }
                }
            }
        }
    }
}

pub fn preset_dividing_phagocyte() -> Genome {
    let mut g = Genome::empty("Dividing Phagocyte");
    g.initial_mode = 0;
    g.modes[0] = Mode {
        color: [0.85, 0.35, 0.35],
        split_mass: 0.254,
        split_ratio: 0.5,
        child1_mode: 0,
        child2_mode: 0,
        make_adhesin: false,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g
}

pub fn preset_two_cell_swimmer() -> Genome {
    let mut g = Genome::empty("2-Cell Swimmer");
    g.initial_mode = 0;
    g.modes[0] = Mode {
        color: [0.35, 0.85, 0.45],
        split_mass: 0.22,
        split_ratio: 0.5,
        child1_mode: 1,
        child2_mode: 2,
        make_adhesin: true,
        keep_adhesin1: false,
        keep_adhesin2: false,
        adhesin_stiffness: 18.0,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g.modes[1] = Mode {
        color: [0.25, 0.65, 0.95],
        split_mass: 0.40,
        swim_force: 0.34,
        prioritize: true,
        active: true,
        cell_type: CellType::Flagellocyte,
        ..Mode::default()
    };
    g.modes[2] = Mode {
        color: [0.45, 0.92, 0.42],
        split_mass: 0.25,
        split_ratio: 0.5,
        child1_mode: 2,
        child2_mode: 0,
        make_adhesin: false,
        keep_adhesin1: true,
        keep_adhesin2: false,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g
}

pub fn preset_adhesive_colony() -> Genome {
    let mut g = Genome::empty("Adhesive Colony");
    g.initial_mode = 0;
    g.modes[0] = Mode {
        color: [0.22, 0.84, 0.36],
        split_mass: 0.24,
        split_ratio: 0.5,
        child1_mode: 1,
        child2_mode: 2,
        child1_angle: 0.35,
        child2_angle: -0.35,
        make_adhesin: true,
        keep_adhesin1: true,
        keep_adhesin2: true,
        adhesin_stiffness: 20.0,
        active: true,
        cell_type: CellType::Photocyte,
        ..Mode::default()
    };
    g.modes[1] = Mode {
        color: [0.90, 0.72, 0.28],
        split_mass: 0.26,
        split_ratio: 0.5,
        child1_mode: 1,
        child2_mode: 2,
        child1_angle: 0.5,
        child2_angle: -0.5,
        make_adhesin: true,
        keep_adhesin1: true,
        keep_adhesin2: false,
        adhesin_stiffness: 18.0,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g.modes[2] = Mode {
        color: [0.18, 0.74, 0.44],
        split_mass: 0.254,
        split_ratio: 0.5,
        child1_mode: 0,
        child2_mode: 2,
        child1_angle: -0.4,
        child2_angle: 0.4,
        make_adhesin: true,
        keep_adhesin1: true,
        keep_adhesin2: false,
        adhesin_stiffness: 18.0,
        active: true,
        cell_type: CellType::Photocyte,
        ..Mode::default()
    };
    g
}

pub fn preset_predator_vs_armor() -> Genome {
    let mut g = Genome::empty("Predator vs. Armored Keratinocyte");
    g.initial_mode = 0;
    g.modes[0] = Mode {
        color: [0.85, 0.75, 0.30],
        split_mass: 0.24,
        split_ratio: 0.5,
        child1_mode: 1,
        child2_mode: 6,
        child1_angle: 0.0,
        child2_angle: 1.6,
        make_adhesin: false,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g.modes[1] = Mode {
        color: [0.95, 0.38, 0.22],
        split_mass: 0.24,
        split_ratio: 0.5,
        child1_mode: 2,
        child2_mode: 3,
        child1_angle: 0.22,
        child2_angle: 0.0,
        make_adhesin: true,
        adhesin_stiffness: 24.0,
        nutrient_priority: 1.5,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g.modes[2] = Mode {
        color: [0.85, 0.20, 0.20],
        split_mass: 0.40,
        swim_force: 0.44,
        prioritize: true,
        nutrient_priority: 1.2,
        active: true,
        cell_type: CellType::Flagellocyte,
        ..Mode::default()
    };
    g.modes[3] = Mode {
        color: [0.92, 0.48, 0.22],
        split_mass: 0.24,
        split_ratio: 0.5,
        child1_mode: 4,
        child2_mode: 5,
        make_adhesin: true,
        keep_adhesin1: true,
        keep_adhesin2: false,
        adhesin_stiffness: 24.0,
        nutrient_priority: 1.5,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g.modes[4] = Mode {
        color: [0.76, 0.78, 0.84],
        split_mass: 0.40,
        stiffness: 1.1,
        nutrient_priority: 1.0,
        active: true,
        cell_type: CellType::Keratinocyte,
        ..Mode::default()
    };
    g.modes[5] = Mode {
        color: [0.96, 0.14, 0.14],
        split_mass: 0.254,
        split_ratio: 0.5,
        child1_mode: 5,
        child2_mode: 1,
        keep_adhesin1: true,
        keep_adhesin2: false,
        nutrient_priority: 1.3,
        active: true,
        cell_type: CellType::Devorocyte,
        ..Mode::default()
    };
    g.modes[6] = Mode {
        color: [0.55, 0.85, 0.55],
        split_mass: 0.26,
        split_ratio: 0.5,
        child1_mode: 7,
        child2_mode: 8,
        make_adhesin: true,
        adhesin_stiffness: 22.0,
        nutrient_priority: 1.2,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g.modes[7] = Mode {
        color: [0.76, 0.78, 0.84],
        split_mass: 0.40,
        stiffness: 1.2,
        nutrient_priority: 0.7,
        active: true,
        cell_type: CellType::Keratinocyte,
        ..Mode::default()
    };
    g.modes[8] = Mode {
        color: [0.35, 0.88, 0.55],
        split_mass: 0.24,
        split_ratio: 0.5,
        child1_mode: 8,
        child2_mode: 6,
        child2_angle: 0.45,
        keep_adhesin1: true,
        keep_adhesin2: false,
        nutrient_priority: 1.2,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g
}

pub fn preset_devorocyte_predator() -> Genome {
    let mut g = Genome::empty("Devorocyte Predator");
    g.initial_mode = 0;
    g.modes[0] = Mode {
        color: [0.95, 0.35, 0.22],
        split_mass: 0.24,
        split_ratio: 0.5,
        child1_mode: 1,
        child2_mode: 2,
        child1_angle: 0.22,
        child2_angle: 0.0,
        make_adhesin: true,
        adhesin_stiffness: 24.0,
        nutrient_priority: 1.5,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g.modes[1] = Mode {
        color: [0.85, 0.20, 0.20],
        split_mass: 0.40,
        swim_force: 0.44,
        prioritize: true,
        nutrient_priority: 1.2,
        active: true,
        cell_type: CellType::Flagellocyte,
        ..Mode::default()
    };
    g.modes[2] = Mode {
        color: [0.92, 0.48, 0.22],
        split_mass: 0.24,
        split_ratio: 0.5,
        child1_mode: 3,
        child2_mode: 4,
        make_adhesin: true,
        keep_adhesin1: true,
        keep_adhesin2: false,
        adhesin_stiffness: 24.0,
        nutrient_priority: 1.5,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g.modes[3] = Mode {
        color: [0.76, 0.78, 0.84],
        split_mass: 0.40,
        stiffness: 1.1,
        nutrient_priority: 1.0,
        active: true,
        cell_type: CellType::Keratinocyte,
        ..Mode::default()
    };
    g.modes[4] = Mode {
        color: [0.96, 0.12, 0.12],
        split_mass: 0.254,
        split_ratio: 0.5,
        child1_mode: 4,
        child2_mode: 0,
        keep_adhesin1: true,
        keep_adhesin2: false,
        nutrient_priority: 1.3,
        active: true,
        cell_type: CellType::Devorocyte,
        ..Mode::default()
    };
    g
}

pub fn preset_armored_colony() -> Genome {
    let mut g = Genome::empty("Armored Keratinocyte Colony");
    g.initial_mode = 0;
    g.modes[0] = Mode {
        color: [0.65, 0.78, 0.85],
        split_mass: 0.26,
        split_ratio: 0.5,
        child1_mode: 1,
        child2_mode: 2,
        make_adhesin: true,
        adhesin_stiffness: 22.0,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g.modes[1] = Mode {
        color: [0.78, 0.80, 0.86],
        split_mass: 0.40,
        stiffness: 1.4,
        nutrient_priority: 0.6,
        active: true,
        cell_type: CellType::Keratinocyte,
        ..Mode::default()
    };
    g.modes[2] = Mode {
        color: [0.32, 0.84, 0.68],
        split_mass: 0.254,
        split_ratio: 0.5,
        child1_mode: 2,
        child2_mode: 3,
        child1_angle: 0.55,
        child2_angle: -0.55,
        make_adhesin: true,
        keep_adhesin1: true,
        keep_adhesin2: true,
        adhesin_stiffness: 20.0,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g.modes[3] = Mode {
        color: [0.90, 0.74, 0.28],
        split_mass: 0.40,
        nutrient_priority: 1.0,
        active: true,
        cell_type: CellType::Lipocyte,
        ..Mode::default()
    };
    g
}

pub fn preset_lipocyte_tank() -> Genome {
    let mut g = Genome::empty("Lipocyte Nutrient Tank");
    g.initial_mode = 0;
    g.modes[0] = Mode {
        color: [0.92, 0.74, 0.25],
        split_mass: 0.26,
        split_ratio: 0.5,
        child1_mode: 1,
        child2_mode: 2,
        make_adhesin: true,
        adhesin_stiffness: 18.0,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g.modes[1] = Mode {
        color: [0.94, 0.76, 0.24],
        split_mass: 0.40,
        nutrient_priority: 1.0,
        active: true,
        cell_type: CellType::Lipocyte,
        ..Mode::default()
    };
    g.modes[2] = Mode {
        color: [0.85, 0.55, 0.28],
        split_mass: 0.26,
        split_ratio: 0.5,
        child1_mode: 2,
        child2_mode: 0,
        keep_adhesin1: true,
        keep_adhesin2: false,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g
}

pub fn preset_buoyocyte_diver() -> Genome {
    let mut g = Genome::empty("Buoyocyte Diver");
    g.initial_mode = 0;
    g.modes[0] = Mode {
        color: [0.35, 0.78, 0.90],
        split_mass: 0.24,
        split_ratio: 0.45,
        child1_mode: 3,
        child2_mode: 1,
        child1_angle: 0.4,
        child2_angle: -0.4,
        make_adhesin: false,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g.modes[1] = Mode {
        color: [0.55, 0.90, 1.0],
        split_mass: 0.40,
        density: -2.2,
        nutrient_priority: 1.0,
        active: true,
        cell_type: CellType::Buoyocyte,
        ..Mode::default()
    };
    g.modes[2] = Mode {
        color: [0.22, 0.46, 0.80],
        split_mass: 0.40,
        density: 2.2,
        nutrient_priority: 1.0,
        active: true,
        cell_type: CellType::Buoyocyte,
        ..Mode::default()
    };
    g.modes[3] = Mode {
        color: [0.30, 0.86, 0.76],
        split_mass: 0.24,
        split_ratio: 0.45,
        child1_mode: 0,
        child2_mode: 2,
        child1_angle: -0.4,
        child2_angle: 0.4,
        make_adhesin: false,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g
}

pub fn preset_glue_cluster() -> Genome {
    let mut g = Genome::empty("Glueocyte Sticky Cluster");
    g.initial_mode = 0;
    g.modes[0] = Mode {
        color: [0.88, 0.58, 0.20],
        split_mass: 0.24,
        split_ratio: 0.5,
        child1_mode: 1,
        child2_mode: 0,
        make_adhesin: false,
        max_connections: 8,
        adhesin_stiffness: 18.0,
        active: true,
        cell_type: CellType::Glueocyte,
        ..Mode::default()
    };
    g.modes[1] = Mode {
        color: [0.95, 0.80, 0.35],
        split_mass: 0.26,
        split_ratio: 0.5,
        child1_mode: 1,
        child2_mode: 0,
        make_adhesin: false,
        max_connections: 8,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g
}

pub fn preset_virocyte_infector() -> Genome {
    let mut g = Genome::empty("Virocyte Infector");
    g.initial_mode = 0;
    g.modes[0] = Mode {
        color: [0.70, 0.30, 0.88],
        split_mass: 0.24,
        split_ratio: 0.5,
        child1_mode: 1,
        child2_mode: 2,
        child1_angle: 0.20,
        child2_angle: 0.0,
        make_adhesin: true,
        adhesin_stiffness: 24.0,
        nutrient_priority: 1.5,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g.modes[1] = Mode {
        color: [0.40, 0.30, 0.95],
        split_mass: 0.40,
        swim_force: 0.46,
        prioritize: true,
        nutrient_priority: 1.2,
        active: true,
        cell_type: CellType::Flagellocyte,
        ..Mode::default()
    };
    g.modes[2] = Mode {
        color: [0.64, 0.46, 0.86],
        split_mass: 0.24,
        split_ratio: 0.5,
        child1_mode: 3,
        child2_mode: 4,
        make_adhesin: true,
        keep_adhesin1: true,
        keep_adhesin2: false,
        adhesin_stiffness: 24.0,
        nutrient_priority: 1.5,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g.modes[3] = Mode {
        color: [0.74, 0.76, 0.82],
        split_mass: 0.40,
        keep_adhesin1: true,
        nutrient_priority: 1.0,
        active: true,
        cell_type: CellType::Keratinocyte,
        ..Mode::default()
    };
    g.modes[4] = Mode {
        color: [0.85, 0.20, 0.92],
        split_mass: 0.40,
        copy_from_mode: 5,
        keep_adhesin1: true,
        adhesin_length: 0.002,
        nutrient_priority: 1.2,
        active: true,
        cell_type: CellType::Virocyte,
        ..Mode::default()
    };
    g.modes[5] = Mode {
        color: [0.65, 0.08, 0.75],
        split_mass: 0.26,
        split_ratio: 0.5,
        child1_mode: 5,
        child2_mode: 5,
        make_adhesin: false,
        nutrient_priority: 1.0,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g
}

/// 4-cell smart steering swimmer:
/// - `M4 (Stereocyte)` detects food left vs right and outputs signed error to `S1`
/// - `M5 (Fl_R)` & `M6 (Fl_L)` differentially adjust swim thrust from `S1` to steer straight into food
/// - `M3 (Phagocyte)` belly eats food and buds off new `M0` babies while staying bonded to the swimmer
pub fn preset_stereocyte_hunter() -> Genome {
    let mut g = Genome::empty("Smart Stereocyte Prey-Hunter");
    g.initial_mode = 0;
    g.modes[0] = Mode {
        color: [0.95, 0.82, 0.28],
        split_mass: 0.24,
        split_ratio: 0.5,
        child1_mode: 1,
        child2_mode: 2,
        make_adhesin: true,
        adhesin_stiffness: 22.0,
        nutrient_priority: 1.5,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g.modes[1] = Mode {
        color: [0.35, 0.82, 0.92],
        split_mass: 0.24,
        split_ratio: 0.5,
        split_angle: PI * 0.5,
        child1_mode: 5,
        child2_mode: 6,
        child1_angle: -PI * 0.5,
        child2_angle: -PI * 0.5,
        make_adhesin: true,
        keep_adhesin1: true,
        keep_adhesin2: true,
        adhesin_stiffness: 22.0,
        nutrient_priority: 1.5,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g.modes[2] = Mode {
        color: [0.95, 0.72, 0.22],
        split_mass: 0.24,
        split_ratio: 0.5,
        child1_mode: 3,
        child2_mode: 4,
        make_adhesin: true,
        keep_adhesin1: true,
        keep_adhesin2: false,
        adhesin_stiffness: 22.0,
        nutrient_priority: 1.5,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g.modes[3] = Mode {
        color: [0.45, 0.92, 0.48],
        split_mass: 0.254,
        split_ratio: 0.5,
        child1_mode: 3,
        child2_mode: 0,
        keep_adhesin1: true,
        keep_adhesin2: false,
        nutrient_priority: 1.3,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g.modes[4] = Mode {
        color: [0.95, 0.58, 0.18],
        split_mass: 0.40,
        sense_type: 1, // Food
        sense_channel: 0,
        sense_amount: 45.0,
        nutrient_priority: 1.0,
        active: true,
        cell_type: CellType::Stereocyte,
        ..Mode::default()
    };
    // Right thruster: accelerates when food is LEFT (S1 > 0) to steer left
    g.modes[5] = Mode {
        color: [0.22, 0.62, 0.98],
        split_mass: 0.40,
        swim_force: 0.35,
        swim_signal: SignalParam::linear(0, 0.9, 0.0),
        prioritize: true,
        nutrient_priority: 1.1,
        active: true,
        cell_type: CellType::Flagellocyte,
        ..Mode::default()
    };
    // Left thruster: accelerates when food is RIGHT (S1 < 0) to steer right
    g.modes[6] = Mode {
        color: [0.18, 0.48, 0.95],
        split_mass: 0.40,
        swim_force: 0.35,
        swim_signal: SignalParam::linear(0, -0.9, 0.0),
        prioritize: true,
        nutrient_priority: 1.1,
        active: true,
        cell_type: CellType::Flagellocyte,
        ..Mode::default()
    };
    g
}

/// Oscillating Neurocyte + striated Myocyte inchworm contracting & bending via S1/S2
pub fn preset_neuro_myocyte_inchworm() -> Genome {
    let mut g = Genome::empty("Neuro-Myocyte Inchworm");
    g.initial_mode = 0;
    g.modes[0] = Mode {
        color: [0.95, 0.45, 0.55],
        split_mass: 0.24,
        split_ratio: 0.5,
        child1_mode: 1,
        child2_mode: 2,
        make_adhesin: true,
        adhesin_stiffness: 20.0,
        nutrient_priority: 1.5,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g.modes[1] = Mode {
        color: [0.92, 0.80, 0.25],
        split_mass: 0.40,
        nutrient_priority: 1.1,
        active: true,
        cell_type: CellType::Neurocyte,
        ..Mode::default()
    };
    g.modes[2] = Mode {
        color: [0.88, 0.32, 0.42],
        split_mass: 0.24,
        split_ratio: 0.5,
        child1_mode: 3,
        child2_mode: 4,
        make_adhesin: true,
        keep_adhesin1: true,
        keep_adhesin2: false,
        adhesin_stiffness: 20.0,
        nutrient_priority: 1.5,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g.modes[3] = Mode {
        color: [0.84, 0.22, 0.34],
        split_mass: 0.40,
        contract_signal: SignalParam::linear(0, 0.95, 0.0),
        bend_signal: SignalParam::linear(1, 0.75, 0.0),
        lift_signal: SignalParam::linear(0, 0.65, 0.0),
        nutrient_priority: 1.0,
        active: true,
        cell_type: CellType::Myocyte,
        ..Mode::default()
    };
    g.modes[4] = Mode {
        color: [0.96, 0.56, 0.40],
        split_mass: 0.254,
        split_ratio: 0.5,
        child1_mode: 4,
        child2_mode: 0,
        keep_adhesin1: true,
        keep_adhesin2: false,
        nutrient_priority: 1.3,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g.apply_oscillator_preset(1, 0, 1, 1.8, 1);
    g
}

/// Stemocyte driven by a pulsing Neurocyte core differentiating into Photocyte or Flagellocyte
pub fn preset_stemocyte_metamorphosis() -> Genome {
    let mut g = Genome::empty("Stemocyte Metamorphosis");
    g.initial_mode = 0;
    g.modes[0] = Mode {
        color: [0.42, 0.88, 0.76],
        split_mass: 0.24,
        split_ratio: 0.5,
        child1_mode: 1,
        child2_mode: 2,
        make_adhesin: true,
        adhesin_stiffness: 20.0,
        nutrient_priority: 1.5,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g.modes[1] = Mode {
        color: [0.92, 0.78, 0.24],
        split_mass: 0.40,
        nutrient_priority: 1.1,
        active: true,
        cell_type: CellType::Neurocyte,
        ..Mode::default()
    };
    g.modes[2] = Mode {
        color: [0.76, 0.88, 0.96],
        split_mass: 0.40,
        stem_path1_mode: 3, // S1 > 0.5 -> Photocyte
        stem_path2_mode: 4, // S2 > 0.5 -> Flagellocyte
        stem_signal1: SignalParam::linear(0, 1.0, 0.0),
        stem_signal2: SignalParam::linear(1, 1.0, 0.0),
        keep_adhesin1: true,
        keep_adhesin2: false,
        nutrient_priority: 1.2,
        active: true,
        cell_type: CellType::Stemocyte,
        ..Mode::default()
    };
    g.modes[3] = Mode {
        color: [0.22, 0.86, 0.40],
        split_mass: 0.254,
        split_ratio: 0.5,
        child1_mode: 3,
        child2_mode: 0,
        make_adhesin: false,
        keep_adhesin1: true,
        keep_adhesin2: false,
        active: true,
        cell_type: CellType::Photocyte,
        ..Mode::default()
    };
    g.modes[4] = Mode {
        color: [0.30, 0.65, 0.96],
        split_mass: 0.40,
        swim_force: 0.42,
        prioritize: true,
        active: true,
        cell_type: CellType::Flagellocyte,
        ..Mode::default()
    };
    g.apply_oscillator_preset(1, 0, 1, 2.2, 1);
    g
}

/// Sexual haploid Gametes recombining both parents' genomes (50/50 crossover) into a zygote
pub fn preset_gamete_recombiner() -> Genome {
    let mut g = Genome::empty("Sexual Gamete Recombiner");
    g.initial_mode = 0;
    g.modes[0] = Mode {
        color: [0.95, 0.65, 0.78],
        split_mass: 0.24,
        split_ratio: 0.5,
        child1_mode: 1,
        child2_mode: 2,
        child1_angle: 0.35,
        child2_angle: -0.35,
        make_adhesin: false,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g.modes[1] = Mode {
        color: [0.96, 0.42, 0.62],
        split_mass: 0.40,
        child1_mode: 3, // Kept in sync for UI preview
        copy_from_mode: 3, // Gene.u[0]: Android zygote mode after fusion
        gamete_comp_mode: 2,
        telomeres_idx: 2, // 10 divisions
        active: true,
        cell_type: CellType::Gamete,
        ..Mode::default()
    };
    g.modes[2] = Mode {
        color: [0.42, 0.72, 0.98],
        split_mass: 0.40,
        child1_mode: 3, // Kept in sync for UI preview
        copy_from_mode: 3, // Gene.u[0]: Android zygote mode after fusion
        gamete_comp_mode: 1,
        telomeres_idx: 2, // 10 divisions
        active: true,
        cell_type: CellType::Gamete,
        ..Mode::default()
    };
    g.modes[3] = Mode {
        color: [0.85, 0.42, 0.92],
        split_mass: 0.26,
        split_ratio: 0.5,
        child1_mode: 0,
        child2_mode: 3,
        child1_angle: 0.5,
        child2_angle: -0.5,
        make_adhesin: false,
        active: true,
        cell_type: CellType::Phagocyte,
        ..Mode::default()
    };
    g
}

pub fn builtin_presets() -> [Genome; 3] {
    [
        preset_dividing_phagocyte(),
        preset_two_cell_swimmer(),
        preset_adhesive_colony(),
    ]
}