use std::f64::consts::TAU;
use std::sync::Arc;

use crate::constants::*;
use crate::genome::{CellType, Genome};

/// Fixed-size adhesin bond matching `Link.java` (zero heap allocations)
#[derive(Clone, Copy, Debug, Default)]
pub struct AdhesinBond {
    pub partner: u32,
    pub angle1: f32,
    pub angle2: f32,
    pub stiffness: f32,
    pub length_offset: f32,
    pub is_birth_bond: bool,
}
const _: () = assert!(std::mem::size_of::<AdhesinBond>() == 24);

/// Parallel per-cell bond storage kept on `World::bonds` to shrink `Cell` for L1/L2 locality.
pub type BondRow = [AdhesinBond; MAX_BONDS];

#[derive(Clone, Copy, Debug)]
pub struct Food {
    pub x: f32,
    pub y: f32,
    pub mass: f32,
    pub vx: f32,
    pub vy: f32,
    pub toxicity: f32,
    pub coating: f32,
}

impl Food {
    #[inline]
    pub fn new(x: f64, y: f64, mass: f64) -> Self {
        Self {
            x: x as f32,
            y: y as f32,
            mass: mass as f32,
            vx: 0.0,
            vy: 0.0,
            toxicity: 0.0,
            coating: 0.0,
        }
    }

    #[inline]
    pub fn new_coated(x: f64, y: f64, mass: f64, coating: f64) -> Self {
        let c = coating.clamp(0.0, 1.0) as f32;
        Self {
            x: x as f32,
            y: y as f32,
            mass: mass as f32,
            vx: 0.0,
            vy: 0.0,
            toxicity: 0.0,
            coating: c,
        }
    }
}

/// Complete cell state matching `Cell.java`, stored contiguously with copy-on-write `Arc<Genome>`
#[derive(Clone, Debug)]
pub struct Cell {
    pub id: u64,
    pub x: f64,
    pub y: f64,
    pub vx: f64,
    pub vy: f64,
    pub fx: f64,
    pub fy: f64,
    pub angle: f64,
    pub ang_vel: f64,
    pub torque: f64,
    pub spin_angle: f64,
    pub spin_vel: f64,
    pub radius: f64,
    pub mass: f64,
    pub nitrate: f64,
    pub age: f64,
    pub dna_damage: f32,
    pub d_dna_damage: f32,
    pub injury: f32,
    pub tail_phase: f32,
    pub cilia_phase_r: f32,
    pub myo_contract: f32,
    pub myo_bend: f32,
    pub myo_lift: f32,
    pub lift: f64,
    pub d_lift: f64,
    pub signals: [f64; 4],
    pub signal_targets: [f64; 4],
    pub extra_signals: Option<Box<[f64; 96]>>,
    pub extra_signal_targets: Option<Box<[f64; 96]>>,
    pub telomeres: i32,
    pub color: [f32; 3],
    pub cell_type: CellType,
    pub swim_force_cache: f64,
    pub genome: Arc<Genome>,
    pub mode_idx: usize,
    pub mutation_tick: u8,
    pub bond_count: usize,
    pub prev_bond_count: usize,
    pub mirror: bool,
    pub tag: u8,
    pub dead: bool,
    pub sleeping: bool,
    pub split_suppress: i32,
}

impl Cell {
    /// Reads signal channel `ch` (0-based: `0 = S1`, `3 = S4`, `4 = S5`, ..., `99 = S100`).
    #[inline]
    pub fn get_signal(&self, ch: usize) -> f64 {
        if ch < 4 {
            self.signals[ch]
        } else if ch < crate::constants::MAX_SIGNALS {
            self.extra_signals.as_ref().map_or(0.0, |b| b[ch - 4])
        } else {
            0.0
        }
    }

    /// Writes signal channel `ch` (0-based). Lazily allocates S5..S100 only when
    /// Extended Limits is enabled and the value is non-zero.
    #[inline]
    pub fn set_signal(&mut self, ch: usize, value: f64) {
        let v = if value.is_finite() { value.clamp(-10.0, 10.0) } else { 0.0 };
        if ch < 4 {
            self.signals[ch] = v;
        } else if ch < crate::constants::MAX_SIGNALS && crate::constants::extended_limits_enabled() {
            if let Some(ref mut buf) = self.extra_signals {
                buf[ch - 4] = v;
            } else if v.abs() > 1e-12 {
                let mut buf = Box::new([0.0; 96]);
                buf[ch - 4] = v;
                self.extra_signals = Some(buf);
            }
        }
    }

    #[inline]
    pub fn get_signal_target(&self, ch: usize) -> f64 {
        if ch < 4 {
            self.signal_targets[ch]
        } else if ch < crate::constants::MAX_SIGNALS {
            self.extra_signal_targets.as_ref().map_or(0.0, |b| b[ch - 4])
        } else {
            0.0
        }
    }

    #[inline]
    pub fn set_signal_target(&mut self, ch: usize, value: f64) {
        let v = if value.is_finite() { value.clamp(-10.0, 10.0) } else { 0.0 };
        if ch < 4 {
            self.signal_targets[ch] = v;
        } else if ch < crate::constants::MAX_SIGNALS && crate::constants::extended_limits_enabled() {
            if let Some(ref mut buf) = self.extra_signal_targets {
                buf[ch - 4] = v;
            } else if v.abs() > 1e-12 {
                let mut buf = Box::new([0.0; 96]);
                buf[ch - 4] = v;
                self.extra_signal_targets = Some(buf);
            }
        }
    }

    #[inline]
    pub fn clear_extra_signals(&mut self) {
        self.extra_signals = None;
        self.extra_signal_targets = None;
    }

    pub fn new(
        x: f64,
        y: f64,
        angle: f64,
        mass: f64,
        genome: Arc<Genome>,
        mode_idx: usize,
        mutation_tick: u8,
    ) -> Self {
        let mode_idx = mode_idx.min(MAX_MODES - 1);
        let color = genome.modes[mode_idx].color;
        let cell_type = genome.modes[mode_idx].cell_type;
        let swim_force_cache = genome.modes[mode_idx].swim_force;
        let radius_mass = if cell_type == CellType::Lipocyte {
            mass.min(MAX_MASS)
        } else {
            mass
        };
        let radius = (radius_mass / MASS_TO_RADIUS_DIVISOR)
            .sqrt()
            .clamp(MIN_R, MAX_R);
        Self {
            id: 0,
            x,
            y,
            vx: 0.0,
            vy: 0.0,
            fx: 0.0,
            fy: 0.0,
            angle,
            ang_vel: 0.0,
            torque: 0.0,
            spin_angle: 0.0,
            spin_vel: 0.0,
            radius,
            mass,
            nitrate: NITRATE_ENV,
            age: 0.0,
            dna_damage: 0.0,
            d_dna_damage: 0.0,
            injury: 0.0,
            tail_phase: 0.0,
            cilia_phase_r: 0.0,
            myo_contract: 0.0,
            myo_bend: 0.0,
            myo_lift: 0.0,
            lift: 0.0,
            d_lift: 0.0,
            signals: [0.01, 0.01, 0.01, 0.01],
            signal_targets: [0.0; 4],
            extra_signals: None,
            extra_signal_targets: None,
            telomeres: -1,
            color,
            cell_type,
            swim_force_cache,
            genome,
            mode_idx,
            mutation_tick: mutation_tick % 15,
            bond_count: 0,
            prev_bond_count: 0,
            mirror: false,
            tag: 1,
            dead: false,
            sleeping: false,
            split_suppress: 0,
        }
    }

    /// 8-element signal input vector matching `Cell.a(int, int)`:
    /// `[S1, S2, S3, S4, mass / 0.36, age / 240.0, nitrate, bond_count / 20.0]`
    /// Active cytoplasmic body mass matching `Cell.w` (`<= 0.36`, excludes Lipocyte lipid reserve `Cell.S`).
    #[inline]
    pub fn body_mass(&self) -> f64 {
        if self.cell_type == CellType::Lipocyte {
            self.mass.min(MAX_MASS)
        } else {
            self.mass
        }
    }

    #[inline]
    pub fn signal_inputs(&self) -> [f64; 8] {
        [
            self.signals[0],
            self.signals[1],
            self.signals[2],
            self.signals[3],
            (self.body_mass() / MAX_MASS).clamp(0.0, 1.0),
            (self.age * (1.0 / 240.0)).clamp(0.0, 2.0),
            self.nitrate.clamp(0.0, 1.0),
            (self.bond_count as f64) / (MAX_BONDS as f64),
        ]
    }

    /// Maximum mass capacity (`2.16` = 6x `MAX_MASS` for Lipocytes, `MAX_MASS` for others)
    #[inline]
    pub fn max_mass(&self) -> f64 {
        if self.cell_type == CellType::Lipocyte {
            MAX_MASS * 6.0
        } else {
            MAX_MASS
        }
    }

    /// Normalized mass used for adhesin nutrient equilibrium (`Cell.a()` in `Cell.java`)
    #[inline]
    pub fn sharing_mass(&self) -> f64 {
        if self.cell_type == CellType::Lipocyte {
            self.mass / 6.0
        } else {
            self.mass
        }
    }

    /// Returns true if `cells[idx]` is a Keratinocyte or directly bonded to one via adhesin
    #[inline]
    pub fn is_keratinized(cells: &[Cell], bonds: &[BondRow], idx: usize) -> bool {
        let c = &cells[idx];
        if c.cell_type == CellType::Keratinocyte {
            return true;
        }
        let bc = c.bond_count.min(MAX_BONDS);
        if bc == 0 {
            return false;
        }
        let row = &bonds[idx];
        for b in 0..bc {
            let partner = row[b].partner as usize;
            if partner < cells.len() && cells[partner].cell_type == CellType::Keratinocyte {
                return true;
            }
        }
        false
    }

    #[inline]
    pub fn wrap_angle(a: f64) -> f64 {
        if !a.is_finite() {
            return 0.0;
        }
        let w = (a + std::f64::consts::PI).rem_euclid(TAU) - std::f64::consts::PI;
        if w <= -std::f64::consts::PI {
            std::f64::consts::PI
        } else {
            w
        }
    }

    /// Exact radius relaxation and vitality checks from `CellWorld.f(d)`
    #[inline]
    pub fn update_radius_and_vitality(&mut self, dt: f64) {
        if self.age > 5.0 * dt && self.radius > 1e-6 {
            let radius_mass = if self.cell_type == CellType::Lipocyte {
                self.mass.min(MAX_MASS)
            } else {
                self.mass
            };
            let target = (radius_mass / MASS_TO_RADIUS_DIVISOR) / self.radius;
            self.radius += (target - self.radius) * 0.5 * 10.0 * dt;
            if self.radius > MAX_R {
                self.radius = MAX_R;
            }
        }
        if !self.spin_vel.is_finite() {
            self.spin_vel = 0.0;
        } else {
            self.spin_vel = self.spin_vel.clamp(-50.0, 50.0);
        }
        self.spin_angle = Self::wrap_angle(self.spin_angle + self.spin_vel * dt);
        if !self.radius.is_finite()
            || self.radius > MAX_R
            || self.radius < MIN_R
            || self.mass < MIN_MASS
            || self.dna_damage > 1.0
            || self.injury > 1.0
            || !self.x.is_finite()
            || !self.y.is_finite()
            || !self.mass.is_finite()
        {
            self.dead = true;
        }
        self.prev_bond_count = self.bond_count;
    }

    /// Evaluates Stemocyte differentiation into `stem_path1_mode` / `stem_path2_mode` (`Gene.u[0]` / `Gene.u[1]`).
    /// Must run before cell division so a Stemocyte ready to both split and differentiate differentiates instead.
    #[inline]
    pub fn try_differentiate_stemocyte(&mut self) -> bool {
        if self.dead || self.cell_type != CellType::Stemocyte || self.age <= 0.5 {
            return false;
        }
        let mode = self.genome.modes[self.mode_idx.min(MAX_MODES - 1)];
        let inputs = self.signal_inputs();
        let sig1 = mode.eval_stem_signal1(&inputs);
        let sig2 = mode.eval_stem_signal2(&inputs);
        let next_mode = if sig1 > 0.5 {
            Some(mode.stem_path1_mode.min(MAX_MODES - 1))
        } else if sig2 > 0.5 {
            Some(mode.stem_path2_mode.min(MAX_MODES - 1))
        } else {
            None
        };
        if let Some(nm) = next_mode {
            let new_m = self.genome.modes[nm];
            self.mode_idx = nm;
            self.cell_type = new_m.cell_type;
            self.swim_force_cache = new_m.swim_force;
            self.age = 0.0;
            let max_m = self.max_mass();
            self.mass = self.mass.min(max_m);
            return true;
        }
        false
    }

    /// Exact Flagellocyte thrust, Myocyte actuation, Stemocyte differentiation, Secrocyte cycle,
    /// Nitrocyte fixation, Ciliocyte phase, and basal metabolic drain from `CellWorld.e(d)` & `CellWorld.g(d)`
    #[inline]
    pub fn step_metabolism_and_thrust(&mut self, dt: f64, salinity: f64, nitrate_env: f64) {
        let mode = self.genome.modes[self.mode_idx.min(MAX_MODES - 1)];
        self.cell_type = mode.cell_type;
        let inputs = self.signal_inputs();

        // Color interpolation towards target mode RGB (subtle tint for toxin/injury)
        for c in 0..3 {
            self.color[c] += (mode.color[c] - self.color[c]) * (8.0 * dt as f32).min(1.0);
        }

        // DNA repair & radiation/cyanide damage relaxation
        self.d_dna_damage -= 0.05 * self.d_dna_damage * (dt as f32);
        self.dna_damage += (self.d_dna_damage.min(10.0) - self.dna_damage) * 0.05 * (dt as f32);

        // Environmental nitrate regeneration toward configured substrate nitrate baseline (`e.z`)
        if self.nitrate < nitrate_env {
            self.nitrate = (self.nitrate + 1.2 * (nitrate_env - self.nitrate) * dt).min(1.0);
        }

        // Lift relaxation seed (`CellWorld.e()`); integrated after Myocyte bond forces in `integrate_cell_velocity`
        self.d_lift = -self.lift * 0.3;

        self.age += dt;

        let max_phase = (20.0 * std::f64::consts::PI / TAIL_PHASE_TO_RAD) as f32;
        match mode.cell_type {
            CellType::Flagellocyte => {
                let thrust = mode.eval_swim_force(&inputs);
                self.swim_force_cache = thrust;
                self.mass -= thrust * (0.008 + thrust * 0.0409756) * dt;

                self.tail_phase += (thrust * dt) as f32;
                if !self.tail_phase.is_finite() {
                    self.tail_phase = 0.0;
                } else if self.tail_phase > max_phase || self.tail_phase < -max_phase {
                    self.tail_phase = self.tail_phase.rem_euclid(max_phase);
                }

                self.fx += self.angle.cos() * thrust;
                self.fy += self.angle.sin() * thrust;
            }
            CellType::Stemocyte => {
                // Evaluated prior to splitting in World::step_division_and_metabolism
            }
            CellType::Myocyte => {
                if dt > 0.0 {
                    let contract = mode.eval_myocyte_contract(&inputs) as f32;
                    let mirror_sign = if self.mirror { -1.0 } else { 1.0 };
                    let bend = (mode.eval_myocyte_bend(&inputs) * mirror_sign) as f32;
                    let lift = mode.eval_myocyte_lift(&inputs) as f32;
                    let dc = contract - self.myo_contract;
                    let db = bend - self.myo_bend;
                    let dl = lift - self.myo_lift;
                    self.mass -= (8.0e-5 / dt) * ((dc * dc + db * db + dl * dl) as f64);
                    self.myo_contract = contract;
                    self.myo_bend = bend;
                    self.myo_lift = lift;
                }
            }
            CellType::Nitrocyte => {
                self.nitrate = 1.0;
            }
            CellType::Photocyte | CellType::Buoyocyte | CellType::Gamete => {
                if !self.spin_vel.is_finite() {
                    self.spin_vel = 0.0;
                }
                if self.ang_vel.is_finite() {
                    let dv = self.ang_vel - self.spin_vel;
                    let raw_step = dv * dv.abs() * dt;
                    let step = if raw_step.is_finite() {
                        if dv >= 0.0 { raw_step.min(dv) } else { raw_step.max(dv) }
                    } else {
                        dv
                    };
                    self.spin_vel = (self.spin_vel + step).clamp(-50.0, 50.0);
                } else {
                    self.spin_vel = 0.0;
                }
            }
            CellType::Ciliocyte => {
                let cl = mode.eval_cilia_left(&inputs) * dt;
                let cr = mode.eval_cilia_right(&inputs) * dt;
                self.mass -= (cl.abs() + cr.abs()) * 0.001;
                self.tail_phase += (cl * 0.3) as f32;
                self.cilia_phase_r += (cr * 0.3) as f32;
                if !self.tail_phase.is_finite() {
                    self.tail_phase = 0.0;
                } else if self.tail_phase > max_phase || self.tail_phase < -max_phase {
                    self.tail_phase = self.tail_phase.rem_euclid(max_phase);
                }
                if !self.cilia_phase_r.is_finite() {
                    self.cilia_phase_r = 0.0;
                } else if self.cilia_phase_r > max_phase || self.cilia_phase_r < -max_phase {
                    self.cilia_phase_r = self.cilia_phase_r.rem_euclid(max_phase);
                }
            }
            CellType::Secrocyte => {
                if self.nitrate > 0.25 {
                    self.nitrate = (self.nitrate - 0.45 * dt).max(0.25);
                }
                if self.nitrate >= 0.20 {
                    self.tail_phase += dt as f32;
                    if !self.tail_phase.is_finite() {
                        self.tail_phase = 0.0;
                    } else if self.tail_phase > 1000.0 || self.tail_phase < -1000.0 {
                        self.tail_phase = self.tail_phase.rem_euclid(1000.0);
                    }
                }
            }
            _ => {
                self.swim_force_cache = mode.swim_force;
            }
        }

        // Basal metabolism scaled by osmotic salinity cost (salinity 0.3 = 1.0x, 1.0 = 0.1x)
        let final_mode = &self.genome.modes[self.mode_idx.min(MAX_MODES - 1)];
        let salinity_scale = (1.38571428571 - 1.28571428571 * salinity).max(0.1);
        let basal = final_mode.cell_type.metabolism_u()
            * salinity_scale
            * 400.0
            * (self.radius + 0.0075)
            * self.radius
            * dt;
        self.mass -= basal;
    }

    /// Nutrient sharing priority computation (`CellWorld.g()` lines 3774–3780)
    #[inline]
    pub fn effective_priority(&self) -> f64 {
        let mode = &self.genome.modes[self.mode_idx.min(MAX_MODES - 1)];
        let mut p = mode.nutrient_priority;
        if mode.split_mass > MAX_MASS && self.sharing_mass() > 0.3456 {
            p = 0.0;
        }
        if mode.prioritize && self.mass < 0.0936 {
            p += 462.962_962_962_962_76 * (0.0936 - self.mass);
        }
        p
    }

    /// Phagocyte momentum-conserving food absorption (`CellWorld.d()` lines 3013–3038).
    /// Blocked when food is coated (`coating > 0.0`) or toxic (`toxicity > 0.0`).
    #[inline]
    pub fn eat_food(&mut self, food: &mut Food, dt: f64) -> bool {
        if self.cell_type != CellType::Phagocyte
            || food.coating > 0.0
            || food.toxicity > 0.0
            || self.dead
        {
            return false;
        }
        let max_food_take = (food.mass as f64).min((MAX_MASS - self.mass).max(0.0));
        if max_food_take <= 0.0 {
            return false;
        }
        let bite = (FOOD_EAT_RATE * dt).min(max_food_take);
        let old_m = self.mass.max(1e-9);
        let new_m = old_m + bite;
        self.vx = (self.vx * old_m) / new_m;
        self.vy = (self.vy * old_m) / new_m;
        self.mass = new_m;
        food.mass -= bite as f32;
        food.mass <= 0.0
    }

    #[inline]
    pub fn remove_bond_slot(&mut self, bond_row: &mut BondRow, slot: usize) {
        self.bond_count = self.bond_count.min(MAX_BONDS);
        if slot < self.bond_count {
            self.bond_count -= 1;
            bond_row[slot] = bond_row[self.bond_count];
            bond_row[self.bond_count] = AdhesinBond::default();
        }
    }

    #[inline]
    pub fn has_partner(&self, bond_row: &BondRow, partner: usize) -> bool {
        for b in 0..self.bond_count.min(MAX_BONDS) {
            if bond_row[b].partner as usize == partner {
                return true;
            }
        }
        false
    }
}