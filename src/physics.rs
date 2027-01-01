use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;

use rayon::prelude::*;

use crate::cell::{AdhesinBond, BondRow, Cell, Food};
use crate::constants::*;
use crate::genome::{CellType, Genome, Mode, SignalOutput, SignalParam};
use crate::gpu_compute::GpuForceOut;
use crate::mods::CellZonePhysics;
use crate::spatial_grid::SpatialHashGrid;
use crate::world::SubstrateConfig;

#[inline]
fn sig_p_eq(a: &SignalParam, b: &SignalParam) -> bool {
    a.source == b.source && a.eq_type == b.eq_type && a.a == b.a && a.b == b.b && a.c == b.c
}

#[inline]
fn sig_o_eq(a: &SignalOutput, b: &SignalOutput) -> bool {
    a.channel == b.channel
        && a.source == b.source
        && a.eq_type == b.eq_type
        && a.a == b.a
        && a.b == b.b
        && a.c == b.c
}

#[inline]
fn mode_eq(a: &Mode, b: &Mode) -> bool {
    a.cell_type == b.cell_type
        && a.child1_mode == b.child1_mode
        && a.child2_mode == b.child2_mode
        && a.make_adhesin == b.make_adhesin
        && a.keep_adhesin1 == b.keep_adhesin1
        && a.keep_adhesin2 == b.keep_adhesin2
        && a.prioritize == b.prioritize
        && a.child1_mirror == b.child1_mirror
        && a.child2_mirror == b.child2_mirror
        && a.color == b.color
        && a.split_mass == b.split_mass
        && a.split_ratio == b.split_ratio
        && a.split_angle == b.split_angle
        && a.child1_angle == b.child1_angle
        && a.child2_angle == b.child2_angle
        && a.nutrient_priority == b.nutrient_priority
        && a.adhesin_stiffness == b.adhesin_stiffness
        && a.max_connections == b.max_connections
        && a.swim_force == b.swim_force
        && a.density == b.density
        && a.copy_from_mode == b.copy_from_mode
        && a.stiffness == b.stiffness
        && a.adhesin_length == b.adhesin_length
        && a.myocyte_bend == b.myocyte_bend
        && a.myocyte_contract == b.myocyte_contract
        && a.myocyte_lift == b.myocyte_lift
        && a.cilia_left == b.cilia_left
        && a.cilia_right == b.cilia_right
        && a.stem_path1_mode == b.stem_path1_mode
        && a.stem_path2_mode == b.stem_path2_mode
        && a.sense_type == b.sense_type
        && a.sense_channel == b.sense_channel
        && a.sense_amount == b.sense_amount
        && a.sense_color == b.sense_color
        && a.sense_threshold == b.sense_threshold
        && a.secretion_type == b.secretion_type
        && a.gamete_comp_mode == b.gamete_comp_mode
        && a.telomeres_idx == b.telomeres_idx
        && sig_p_eq(&a.swim_signal, &b.swim_signal)
        && sig_p_eq(&a.density_signal, &b.density_signal)
        && sig_p_eq(&a.bend_signal, &b.bend_signal)
        && sig_p_eq(&a.contract_signal, &b.contract_signal)
        && sig_p_eq(&a.lift_signal, &b.lift_signal)
        && sig_p_eq(&a.stem_signal1, &b.stem_signal1)
        && sig_p_eq(&a.stem_signal2, &b.stem_signal2)
        && (0..4).all(|k| sig_o_eq(&a.neuro_outputs[k], &b.neuro_outputs[k]))
}

#[inline]
fn hash_viral_subtree(g: &Genome, copy_mode: usize) -> u64 {
    let sm = &g.modes;
    let m0 = &sm[copy_mode];
    let c1 = m0.child1_mode.min(MAX_MODES - 1);
    let c2 = m0.child2_mode.min(MAX_MODES - 1);
    let m1 = &sm[c1];
    let m2 = &sm[c2];
    let mut h = 0xCBF2_9CE4_8422_2325_u64;
    for idx in [
        copy_mode,
        c1,
        c2,
        m1.child1_mode.min(MAX_MODES - 1),
        m1.child2_mode.min(MAX_MODES - 1),
        m2.child1_mode.min(MAX_MODES - 1),
        m2.child2_mode.min(MAX_MODES - 1),
    ] {
        let m = &sm[idx];
        h = (h ^ (m.cell_type as u64)).wrapping_mul(0x100000001B3);
        h = (h ^ ((m.child1_mode as u64) | ((m.child2_mode as u64) << 8))).wrapping_mul(0x100000001B3);
        h = (h ^ (m.split_mass.to_bits())).wrapping_mul(0x100000001B3);
        h = (h ^ (m.swim_force.to_bits())).wrapping_mul(0x100000001B3);
        h = (h ^ (m.color[0].to_bits() as u64 | ((m.color[1].to_bits() as u64) << 32))).wrapping_mul(0x100000001B3);
    }
    h
}

#[inline]
pub(crate) fn copy_viral_modes_cached(
    src_g: &Arc<Genome>,
    dst_g: &mut Arc<Genome>,
    copy_mode: usize,
) {
    type ViroKey = (u64, usize, usize);
    type ViroVal = (std::sync::Weak<Genome>, std::sync::Weak<Genome>, std::sync::Weak<Genome>);
    thread_local! {
        static VIRO_CACHE: std::cell::RefCell<std::collections::HashMap<ViroKey, ViroVal>> =
            std::cell::RefCell::new(std::collections::HashMap::new());
    }

    let vhash = hash_viral_subtree(src_g, copy_mode);
    let key: ViroKey = (vhash, Arc::as_ptr(dst_g) as usize, copy_mode);
    let cached = VIRO_CACHE.with(|cache| {
        let map = cache.borrow();
        let (sw, dw, ow) = map.get(&key)?;
        let (s, d, o) = (sw.upgrade()?, dw.upgrade()?, ow.upgrade()?);
        if Arc::ptr_eq(&d, dst_g) && (Arc::ptr_eq(&s, src_g) || viral_modes_match(&s, src_g, copy_mode)) {
            Some(o)
        } else {
            None
        }
    });
    if let Some(reused) = cached {
        *dst_g = reused;
        return;
    }

    let sm = &src_g.modes;
    let src_m = sm[copy_mode];
    let c1 = src_m.child1_mode.min(MAX_MODES - 1);
    let c2 = src_m.child2_mode.min(MAX_MODES - 1);
    let c1_m = sm[c1];
    let c2_m = sm[c2];
    let c11 = c1_m.child1_mode.min(MAX_MODES - 1);
    let c12 = c1_m.child2_mode.min(MAX_MODES - 1);
    let c21 = c2_m.child1_mode.min(MAX_MODES - 1);
    let c22 = c2_m.child2_mode.min(MAX_MODES - 1);

    let mut new_g = (**dst_g).clone();
    new_g.modes[copy_mode] = src_m;
    new_g.modes[c1] = c1_m;
    new_g.modes[c2] = c2_m;
    new_g.modes[c11] = sm[c11];
    new_g.modes[c12] = sm[c12];
    new_g.modes[c21] = sm[c21];
    new_g.modes[c22] = sm[c22];
    let new_arc = Arc::new(new_g);

    VIRO_CACHE.with(|cache| {
        let mut map = cache.borrow_mut();
        if map.len() >= 4096 {
            map.retain(|_, (sw, dw, ow)| sw.strong_count() > 0 && dw.strong_count() > 0 && ow.strong_count() > 0);
            if map.len() >= 2048 { map.clear(); }
        }
        map.insert(key, (Arc::downgrade(src_g), Arc::downgrade(dst_g), Arc::downgrade(&new_arc)));
    });
    *dst_g = new_arc;
}

pub(crate) fn viral_modes_match(src_g: &Genome, dst_g: &Genome, copy_mode: usize) -> bool {
    let sm = &src_g.modes;
    let dm = &dst_g.modes;
    let src_m = &sm[copy_mode];
    let c1 = src_m.child1_mode.min(MAX_MODES - 1);
    let c2 = src_m.child2_mode.min(MAX_MODES - 1);
    let c1_m = &sm[c1];
    let c2_m = &sm[c2];
    let c11 = c1_m.child1_mode.min(MAX_MODES - 1);
    let c12 = c1_m.child2_mode.min(MAX_MODES - 1);
    let c21 = c2_m.child1_mode.min(MAX_MODES - 1);
    let c22 = c2_m.child2_mode.min(MAX_MODES - 1);
    mode_eq(&dm[copy_mode], src_m)
        && mode_eq(&dm[c1], c1_m)
        && mode_eq(&dm[c2], c2_m)
        && mode_eq(&dm[c11], &sm[c11])
        && mode_eq(&dm[c12], &sm[c12])
        && mode_eq(&dm[c21], &sm[c21])
        && mode_eq(&dm[c22], &sm[c22])
}

const MAX_SENSOR_CHECKS: usize = 64;
const MAX_SHADE_CHECKS: usize = 48;
pub const ZONE_SHADE_K: f64 = 0.95;
const PHYSICS_PAR_THRESHOLD: usize = 800;

const SENSOR_OFFSET_COUNT: usize = 109;
const SENSOR_OFFSETS_030: [(i8, i8); SENSOR_OFFSET_COUNT] = build_sensor_offsets_030();

const fn build_sensor_offsets_030() -> [(i8, i8); SENSOR_OFFSET_COUNT] {
    let mut out = [(0i8, 0i8); SENSOR_OFFSET_COUNT];
    let mut k = 0usize;
    let mut dy = -5i32;
    while dy <= 5 {
        let mut dx = -5i32;
        while dx <= 5 {
            let adx = if dx < 0 { -dx } else { dx };
            let ady = if dy < 0 { -dy } else { dy };
            let ox = if adx > 1 { adx - 1 } else { 0 };
            let oy = if ady > 1 { ady - 1 } else { 0 };
            if ox * ox + oy * oy < 21 {
                out[k] = (dx as i8, dy as i8);
                k += 1;
            }
            dx += 1;
        }
        dy += 1;
    }
    let mut i = 1usize;
    while i < k {
        let cur = out[i];
        let cur_d2 = (cur.0 as i32) * (cur.0 as i32) + (cur.1 as i32) * (cur.1 as i32);
        let mut j = i;
        while j > 0 {
            let prev = out[j - 1];
            let prev_d2 = (prev.0 as i32) * (prev.0 as i32) + (prev.1 as i32) * (prev.1 as i32);
            if prev_d2 <= cur_d2 {
                break;
            }
            out[j] = prev;
            j -= 1;
        }
        out[j] = cur;
        i += 1;
    }
    out
}

#[inline]
fn query_sensor_030<F>(grid: &SpatialHashGrid, x: f64, y: f64, max_checks: usize, mut visitor: F)
where
    F: FnMut(usize) -> bool,
{
    if max_checks == 0 || !x.is_finite() || !y.is_finite() || grid.bucket_count() == 0 {
        return;
    }
    if 0.30 * grid.inv_cell_size > 4.56 {
        grid.query_radius(x, y, 0.30, max_checks, visitor);
        return;
    }
    let (cx, cy) = grid.bucket_coords(x, y);
    let mut seen_ht = [u32::MAX; 256];
    let mut checks = 0usize;
    for &(dx, dy) in &SENSOR_OFFSETS_030 {
        let hash = grid.hash_bucket(cx.wrapping_add(dx as i32), cy.wrapping_add(dy as i32));
        let h32 = hash as u32;
        let mut slot = (hash ^ (hash >> 8)) & 255;
        let mut duplicate = false;
        loop {
            let entry = seen_ht[slot];
            if entry == h32 {
                duplicate = true;
                break;
            }
            if entry == u32::MAX {
                seen_ht[slot] = h32;
                break;
            }
            slot = (slot + 1) & 255;
        }
        if duplicate {
            continue;
        }
        let mut cur = grid.bucket_head(hash);
        while cur >= 0 {
            let idx = cur as usize;
            cur = grid.next_in_bucket(idx);
            checks += 1;
            if visitor(idx) || checks >= max_checks {
                return;
            }
        }
    }
}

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
    Devour { eater: u32, target: u32 },
    Glue { a: u32, b: u32 },
    Infect { src: u32, target: u32 },
    Secrete { src: u32, target: u32 },
    Cilia { cilio: u32, other: u32 },
    CiliaWall { cilio: u32 },
    Fuse { a: u32, b: u32 },
}

pub const HOT_FLAG_DEAD: u8 = 1 << 0;
pub const HOT_FLAG_PHAGO_HUNGRY: u8 = 1 << 1;
pub const HOT_FLAG_SECRO_ACTIVE: u8 = 1 << 2;
pub const HOT_FLAG_LIPASE_SEC: u8 = 1 << 3;
pub const HOT_FLAG_CILIO: u8 = 1 << 4;
pub const HOT_FLAG_GAMETE: u8 = 1 << 5;
pub const HOT_FLAG_SENSOR: u8 = 1 << 6;
const HOT_PACK_PAR_THRESHOLD: usize = 4_096;

#[inline(always)]
fn pack_hot_one(c: &Cell) -> (u8, f32, u8, u8) {
    if c.dead {
        return (HOT_FLAG_DEAD, 1.0, 0, 0);
    }
    let m = &c.genome.modes[c.mode_idx.min(MAX_MODES - 1)];
    let stiff = m.stiffness as f32;
    let mut fl = 0u8;
    let mut sec_t = 0u8;
    let mut beacon_bit = 0u8;
    match c.cell_type {
        CellType::Phagocyte if c.mass < MAX_MASS => fl |= HOT_FLAG_PHAGO_HUNGRY,
        CellType::Secrocyte if c.nitrate >= 0.2 => {
            fl |= HOT_FLAG_SECRO_ACTIVE;
            sec_t = m.secretion_type;
            if sec_t == 2 {
                fl |= HOT_FLAG_LIPASE_SEC;
            }
            beacon_bit = match sec_t {
                0 => 1 << 0,
                4 => 1 << 1,
                5 => 1 << 2,
                6 => 1 << 3,
                _ => 0,
            };
        }
        CellType::Ciliocyte => fl |= HOT_FLAG_CILIO,
        CellType::Gamete => fl |= HOT_FLAG_GAMETE,
        CellType::Senseocyte | CellType::Stereocyte => fl |= HOT_FLAG_SENSOR,
        _ => {}
    }
    (fl, stiff, sec_t, beacon_bit)
}

/// Contiguous SoA cache of hot read-only per-step cell fields for SpatialHashGrid queries.
pub struct HotCellCache {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub radius: Vec<f32>,
    pub mass: Vec<f32>,
    pub cell_type: Vec<u8>,
    pub flags: Vec<u8>,
    pub stiffness: Vec<f32>,
    pub color: Vec<[f32; 3]>,
    pub secretion_type: Vec<u8>,
    pub secro_beacon_indices: Vec<usize>,
    chunk_beacons: Vec<Vec<usize>>,
    pub secro_beacon_mask: u8,
    pub has_keratinocyte: bool,
    pub has_sensor: bool,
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
            stiffness: Vec::with_capacity(cap),
            color: Vec::with_capacity(cap),
            secretion_type: Vec::with_capacity(cap),
            secro_beacon_indices: Vec::with_capacity(128),
            chunk_beacons: Vec::new(),
            secro_beacon_mask: 0,
            has_keratinocyte: false,
            has_sensor: false,
            len: 0,
        }
    }

    pub fn pack(&mut self, cells: &[Cell]) {
        let n = cells.len();
        self.len = n;
        self.secro_beacon_indices.clear();
        self.secro_beacon_mask = 0;
        self.has_keratinocyte = false;
        self.has_sensor = false;
        if n == 0 {
            return;
        }
        if self.x.len() < n {
            self.x.resize(n, 0.0);
            self.y.resize(n, 0.0);
            self.radius.resize(n, 0.0);
            self.mass.resize(n, 0.0);
            self.cell_type.resize(n, 0);
            self.flags.resize(n, 0);
            self.stiffness.resize(n, 1.0);
            self.color.resize(n, [0.0; 3]);
            self.secretion_type.resize(n, 0);
        }
        let ker_ct = CellType::Keratinocyte as u8;
        if n < HOT_PACK_PAR_THRESHOLD {
            let mut has_ker = false;
            let mut has_sens = false;
            let mut bmask = 0u8;
            for (i, c) in cells.iter().enumerate() {
                let (fl, stiff, sec_t, bbit) = pack_hot_one(c);
                let ct = c.cell_type as u8;
                self.x[i] = c.x;
                self.y[i] = c.y;
                self.radius[i] = c.radius as f32;
                self.mass[i] = c.mass as f32;
                self.cell_type[i] = ct;
                self.flags[i] = fl;
                self.stiffness[i] = stiff;
                self.color[i] = c.color;
                self.secretion_type[i] = sec_t;
                if ct == ker_ct && (fl & HOT_FLAG_DEAD) == 0 {
                    has_ker = true;
                }
                if (fl & HOT_FLAG_SENSOR) != 0 {
                    has_sens = true;
                }
                if bbit != 0 {
                    bmask |= bbit;
                    self.secro_beacon_indices.push(i);
                }
            }
            self.has_keratinocyte = has_ker;
            self.has_sensor = has_sens;
            self.secro_beacon_mask = bmask;
        } else {
            const CHUNK: usize = 1024;
            let num_chunks = (n + CHUNK - 1) / CHUNK;
            if self.chunk_beacons.len() < num_chunks {
                self.chunk_beacons.resize_with(num_chunks, Vec::new);
            }
            for bv in &mut self.chunk_beacons[..num_chunks] {
                bv.clear();
            }
            let (hk, hs, bm) = self.x[..n]
                .par_chunks_mut(CHUNK)
                .zip(self.y[..n].par_chunks_mut(CHUNK))
                .zip(self.radius[..n].par_chunks_mut(CHUNK))
                .zip(self.mass[..n].par_chunks_mut(CHUNK))
                .zip(self.cell_type[..n].par_chunks_mut(CHUNK))
                .zip(self.flags[..n].par_chunks_mut(CHUNK))
                .zip(self.stiffness[..n].par_chunks_mut(CHUNK))
                .zip(self.color[..n].par_chunks_mut(CHUNK))
                .zip(self.secretion_type[..n].par_chunks_mut(CHUNK))
                .zip(self.chunk_beacons[..num_chunks].par_iter_mut())
                .enumerate()
                .map(|(ci, (((((((((xc, yc), rc), mc), ctc), flc), stc), colc), sectc), beacons))| {
                    let base = ci * CHUNK;
                    let mut has_ker = false;
                    let mut has_sens = false;
                    let mut bmask = 0u8;
                    for k in 0..xc.len() {
                        let idx = base + k;
                        let c = &cells[idx];
                        let (fl, stiff, sec_t, bbit) = pack_hot_one(c);
                        let ct = c.cell_type as u8;
                        xc[k] = c.x;
                        yc[k] = c.y;
                        rc[k] = c.radius as f32;
                        mc[k] = c.mass as f32;
                        ctc[k] = ct;
                        flc[k] = fl;
                        stc[k] = stiff;
                        colc[k] = c.color;
                        sectc[k] = sec_t;
                        if ct == ker_ct && (fl & HOT_FLAG_DEAD) == 0 {
                            has_ker = true;
                        }
                        if (fl & HOT_FLAG_SENSOR) != 0 {
                            has_sens = true;
                        }
                        if bbit != 0 {
                            bmask |= bbit;
                            beacons.push(idx);
                        }
                    }
                    (has_ker, has_sens, bmask)
                })
                .reduce(|| (false, false, 0u8), |a, b| (a.0 || b.0, a.1 || b.1, a.2 | b.2));
            self.has_keratinocyte = hk;
            self.has_sensor = hs;
            self.secro_beacon_mask = bm;
            for bv in &self.chunk_beacons[..num_chunks] {
                if !bv.is_empty() {
                    self.secro_beacon_indices.extend_from_slice(bv);
                }
            }
        }
    }
}

/// Pre-allocated buffers so physics steps never allocate on the heap per frame
pub struct PhysicsScratch {
    pub deltas: Vec<ForceDelta>,
    pub broken_pairs: Vec<(usize, usize)>,
    pub contact_events: Vec<ContactEvent>,
    pub cilia_events: Vec<(u32, u32)>,
    pub hot: HotCellCache,
    pub keratinized: Vec<u8>,
    pub secro_grid: SpatialHashGrid,
    chunk_events: Vec<Vec<ContactEvent>>,
    chunk_cilia: Vec<Vec<(u32, u32)>>,
    infected_gen: Vec<u32>,
    infected_epoch: u32,
    pub last_par_ms: f64,
    pub last_events_ms: f64,
    pub last_int_ms: f64,
    pub last_cilia_ms: f64,
    pending_infects: Vec<(u32, u32, u16, Option<Arc<Genome>>)>,
}

impl PhysicsScratch {
    pub fn new(capacity: usize) -> Self {
        Self {
            deltas: Vec::with_capacity(capacity),
            broken_pairs: Vec::with_capacity(256),
            contact_events: Vec::with_capacity(256),
            cilia_events: Vec::with_capacity(128),
            hot: HotCellCache::with_capacity(capacity),
            keratinized: Vec::with_capacity(capacity),
            secro_grid: SpatialHashGrid::new(0.30, 512),
            chunk_events: Vec::new(),
            chunk_cilia: Vec::new(),
            infected_gen: Vec::new(),
            infected_epoch: 0,
            last_par_ms: 0.0,
            last_events_ms: 0.0,
            last_int_ms: 0.0,
            last_cilia_ms: 0.0,
            pending_infects: Vec::new(),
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

#[inline]
fn smell_kernel_idx(r_norm: f64) -> usize {
    let i = (r_norm / 0.01).round() as isize;
    if i <= 0 {
        0
    } else if i >= 500 {
        499
    } else {
        i as usize
    }
}

#[inline]
fn smell_kernel_a(r_norm: f64) -> f64 {
    const TABLE: [f64; 500] = [
        4.72124, 4.02846, 3.62353, 3.33654, 3.11423, 2.93288, 2.77982, 2.64749, 2.53102, 2.42707,
        2.33327, 2.24786, 2.1695, 2.09717, 2.03003, 1.96742, 1.9088, 1.85371, 1.80179, 1.7527,
        1.70619, 1.662, 1.61994, 1.57983, 1.54151, 1.50484, 1.46971, 1.436, 1.40361, 1.37246,
        1.34247, 1.31356, 1.28567, 1.25873, 1.23271, 1.20754, 1.18317, 1.15958, 1.13671, 1.11453,
        1.09301, 1.07212, 1.05182, 1.03209, 1.01291, 0.994256, 0.976098, 0.958418, 0.941198, 0.924419,
        0.908064, 0.892116, 0.87656, 0.861382, 0.846568, 0.832105, 0.81798, 0.804182, 0.7907, 0.777522,
        0.76464, 0.752042, 0.739721, 0.727668, 0.715873, 0.70433, 0.69303, 0.681966, 0.671132, 0.66052,
        0.650124, 0.639938, 0.629956, 0.620173, 0.610582, 0.60118, 0.591959, 0.582917, 0.574048, 0.565347,
        0.556811, 0.548434, 0.540214, 0.532146, 0.524226, 0.516451, 0.508818, 0.501322, 0.49396, 0.48673,
        0.479629, 0.472652, 0.465798, 0.459064, 0.452447, 0.445944, 0.439552, 0.43327, 0.427095, 0.421024,
        0.415056, 0.409188, 0.403418, 0.397743, 0.392163, 0.386674, 0.381276, 0.375966, 0.370742, 0.365602,
        0.360546, 0.355571, 0.350675, 0.345858, 0.341117, 0.336451, 0.331858, 0.327338, 0.322888, 0.318508,
        0.314196, 0.309951, 0.305771, 0.301655, 0.297603, 0.293613, 0.289683, 0.285813, 0.282002, 0.278248,
        0.27455, 0.270908, 0.267321, 0.263787, 0.260305, 0.256876, 0.253497, 0.250167, 0.246887, 0.243655,
        0.24047, 0.237332, 0.234239, 0.231191, 0.228188, 0.225227, 0.22231, 0.219434, 0.216599, 0.213806,
        0.211052, 0.208337, 0.20566, 0.203022, 0.200421, 0.197857, 0.195329, 0.192836, 0.190378, 0.187955,
        0.185565, 0.183209, 0.180886, 0.178594, 0.176335, 0.174107, 0.171909, 0.169742, 0.167604, 0.165496,
        0.163417, 0.161366, 0.159343, 0.157348, 0.15538, 0.153438, 0.151523, 0.149634, 0.14777, 0.145931,
        0.144117, 0.142328, 0.140562, 0.13882, 0.137102, 0.135406, 0.133733, 0.132082, 0.130453, 0.128846,
        0.12726, 0.125695, 0.124151, 0.122627, 0.121123, 0.119638, 0.118174, 0.116728, 0.115302, 0.113894,
        0.112504, 0.111133, 0.109779, 0.108444, 0.107125, 0.105823, 0.104539, 0.103271, 0.102019, 0.100784,
        0.0995642, 0.0983604, 0.097172, 0.0959989, 0.0948408, 0.0936976, 0.092569, 0.0914549, 0.0903549, 0.089269,
        0.0881969, 0.0871385, 0.0860935, 0.0850618, 0.0840431, 0.0830374, 0.0820444, 0.0810639, 0.0800958, 0.0791399,
        0.0781961, 0.0772642, 0.0763439, 0.0754352, 0.074538, 0.073652, 0.072777, 0.071913, 0.0710599, 0.0702173,
        0.0693853, 0.0685637, 0.0677523, 0.0669509, 0.0661596, 0.065378, 0.0646062, 0.0638439, 0.0630911, 0.0623476,
        0.0616132, 0.060888, 0.0601716, 0.0594642, 0.0587654, 0.0580752, 0.0573935, 0.0567202, 0.0560552, 0.0553983,
        0.0547495, 0.0541086, 0.0534755, 0.0528502, 0.0522326, 0.0516224, 0.0510198, 0.0504244, 0.0498363, 0.0492554,
        0.0486815, 0.0481146, 0.0475546, 0.0470014, 0.0464549, 0.045915, 0.0453817, 0.0448548, 0.0443342, 0.04382,
        0.0433119, 0.04281, 0.0423142, 0.0418243, 0.0413403, 0.0408621, 0.0403897, 0.039923, 0.0394618, 0.0390062,
        0.0385561, 0.0381113, 0.0376719, 0.0372377, 0.0368088, 0.0363849, 0.0359661, 0.0355523, 0.0351435, 0.0347395,
        0.0343403, 0.0339459, 0.0335562, 0.0331711, 0.0327906, 0.0324146, 0.0320431, 0.031676, 0.0313132, 0.0309547,
        0.0306005, 0.0302504, 0.0299046, 0.0295627, 0.029225, 0.0288912, 0.0285614, 0.0282354, 0.0279133, 0.027595,
        0.0272804, 0.0269696, 0.0266624, 0.0263588, 0.0260588, 0.0257623, 0.0254692, 0.0251797, 0.0248935, 0.0246106,
        0.0243311, 0.0240549, 0.0237819, 0.023512, 0.0232454, 0.0229818, 0.0227213, 0.0224639, 0.0222095, 0.021958,
        0.0217095, 0.0214639, 0.0212211, 0.0209811, 0.020744, 0.0205096, 0.0202779, 0.0200489, 0.0198226, 0.0195989,
        0.0193778, 0.0191593, 0.0189433, 0.0187298, 0.0185187, 0.0183101, 0.018104, 0.0179002, 0.0176987, 0.0174996,
        0.0173028, 0.0171083, 0.016916, 0.0167259, 0.0165381, 0.0163524, 0.0161688, 0.0159873, 0.015808, 0.0156307,
        0.0154554, 0.0152821, 0.0151109, 0.0149416, 0.0147743, 0.0146088, 0.0144453, 0.0142836, 0.0141239, 0.0139659,
        0.0138097, 0.0136554, 0.0135028, 0.0133519, 0.0132028, 0.0130554, 0.0129096, 0.0127655, 0.0126231, 0.0124823,
        0.0123431, 0.0122055, 0.0120695, 0.011935, 0.0118021, 0.0116706, 0.0115407, 0.0114122, 0.0112852, 0.0111597,
        0.0110356, 0.0109128, 0.0107915, 0.0106716, 0.010553, 0.0104358, 0.0103199, 0.0102053, 0.010092, 0.00998001,
        0.00986928, 0.0097598, 0.00965157, 0.00954456, 0.00943876, 0.00933416, 0.00923074, 0.00912849, 0.0090274, 0.00892745,
        0.00882863, 0.00873093, 0.00863433, 0.00853882, 0.00844439, 0.00835102, 0.00825871, 0.00816744, 0.00807719, 0.00798797,
        0.00789974, 0.00781252, 0.00772627, 0.007641, 0.00755668, 0.00747331, 0.00739088, 0.00730938, 0.00722879, 0.00714911,
        0.00707032, 0.00699242, 0.00691539, 0.00683923, 0.00676392, 0.00668946, 0.00661583, 0.00654303, 0.00647104, 0.00639986,
        0.00632947, 0.00625988, 0.00619106, 0.00612301, 0.00605573, 0.0059892, 0.00592341, 0.00585836, 0.00579403, 0.00573042,
        0.00566753, 0.00560533, 0.00554383, 0.00548302, 0.00542288, 0.00536342, 0.00530462, 0.00524648, 0.00518898, 0.00513212,
        0.0050759, 0.00502031, 0.00496533, 0.00491096, 0.0048572, 0.00480404, 0.00475147, 0.00469949, 0.00464808, 0.00459725,
        0.00454698, 0.00449726, 0.0044481, 0.00439949, 0.00435142, 0.00430388, 0.00425687, 0.00421038, 0.0041644, 0.00411894,
        0.00407398, 0.00402951, 0.00398554, 0.00394206, 0.00389906, 0.00385654, 0.00381448, 0.0037729, 0.00373177, 0.0036911,
    ];
    TABLE[smell_kernel_idx(r_norm)]
}

#[inline]
fn smell_kernel_b(r_norm: f64) -> f64 {
    const TABLE: [f64; 500] = [
        99.9739, 49.9547, 33.2715, 24.9233, 19.9097, 16.5637, 14.171, 12.3742, 10.9749, 9.85384,
        8.93534, 8.16878, 7.51919, 6.96154, 6.4775, 6.0533, 5.67842, 5.34467, 5.04558, 4.77597,
        4.53167, 4.30923, 4.10582, 3.91908, 3.74703, 3.58797, 3.44049, 3.30335, 3.17549, 3.05599,
        2.94406, 2.83898, 2.74016, 2.64703, 2.55912, 2.47601, 2.3973, 2.32265, 2.25176, 2.18435,
        2.12018, 2.059, 2.00062, 1.94485, 1.89152, 1.84048, 1.79157, 1.74467, 1.69967, 1.65644,
        1.61489, 1.57492, 1.53645, 1.49938, 1.46366, 1.42921, 1.39596, 1.36385, 1.33282, 1.30283,
        1.27383, 1.24576, 1.21859, 1.19227, 1.16676, 1.14204, 1.11806, 1.09479, 1.07221, 1.05028,
        1.02898, 1.00829, 0.98817, 0.968608, 0.94958, 0.931067, 0.913049, 0.895507, 0.878423, 0.861782,
        0.845566, 0.829762, 0.814355, 0.799331, 0.784676, 0.770379, 0.756427, 0.74281, 0.729515, 0.716534,
        0.703855, 0.691469, 0.679367, 0.66754, 0.65598, 0.644678, 0.633627, 0.62282, 0.612249, 0.601907,
        0.591788, 0.581885, 0.572193, 0.562705, 0.553415, 0.544318, 0.53541, 0.526683, 0.518135, 0.50976,
        0.501553, 0.493511, 0.485628, 0.477901, 0.470325, 0.462897, 0.455614, 0.448471, 0.441465, 0.434592,
        0.42785, 0.421236, 0.414745, 0.408375, 0.402124, 0.395988, 0.389965, 0.384053, 0.378247, 0.372547,
        0.36695, 0.361453, 0.356055, 0.350752, 0.345543, 0.340426, 0.335399, 0.330459, 0.325606, 0.320836,
        0.316148, 0.311542, 0.307013, 0.302562, 0.298187, 0.293885, 0.289656, 0.285498, 0.281409, 0.277388,
        0.273434, 0.269545, 0.26572, 0.261958, 0.258257, 0.254616, 0.251035, 0.247512, 0.244045, 0.240634,
        0.237278, 0.233975, 0.230724, 0.227526, 0.224378, 0.221279, 0.218229, 0.215227, 0.212272, 0.209362,
        0.206498, 0.203679, 0.200902, 0.198169, 0.195477, 0.192827, 0.190217, 0.187647, 0.185116, 0.182623,
        0.180168, 0.17775, 0.175368, 0.173022, 0.170711, 0.168434, 0.166191, 0.163982, 0.161805, 0.15966,
        0.157547, 0.155465, 0.153414, 0.151392, 0.1494, 0.147437, 0.145503, 0.143596, 0.141718, 0.139866,
        0.138041, 0.136242, 0.134469, 0.132722, 0.130999, 0.129301, 0.127627, 0.125977, 0.12435, 0.122746,
        0.121165, 0.119607, 0.11807, 0.116554, 0.11506, 0.113587, 0.112134, 0.110702, 0.10929, 0.107897,
        0.106523, 0.105169, 0.103833, 0.102516, 0.101216, 0.0999349, 0.0986711, 0.0974246, 0.0961951, 0.0949824,
        0.0937863, 0.0926064, 0.0914426, 0.0902946, 0.0891621, 0.0880449, 0.0869428, 0.0858556, 0.084783, 0.0837248,
        0.0826809, 0.0816509, 0.0806347, 0.0796321, 0.0786429, 0.0776669, 0.0767039, 0.0757536, 0.074816, 0.0738908,
        0.0729779, 0.072077, 0.071188, 0.0703108, 0.069445, 0.0685907, 0.0677476, 0.0669156, 0.0660944, 0.065284,
        0.0644842, 0.0636949, 0.0629158, 0.0621469, 0.0613879, 0.0606389, 0.0598995, 0.0591697, 0.0584494, 0.0577384,
        0.0570366, 0.0563438, 0.0556599, 0.0549849, 0.0543185, 0.0536607, 0.0530113, 0.0523703, 0.0517374, 0.0511127,
        0.0504959, 0.049887, 0.0492859, 0.0486924, 0.0481064, 0.047528, 0.0469568, 0.0463929, 0.0458361, 0.0452864,
        0.0447437, 0.0442078, 0.0436786, 0.0431561, 0.0426402, 0.0421308, 0.0416279, 0.0411312, 0.0406407, 0.0401564,
        0.0396782, 0.039206, 0.0387396, 0.0382791, 0.0378243, 0.0373752, 0.0369317, 0.0364937, 0.0360612, 0.0356341,
        0.0352122, 0.0347956, 0.0343841, 0.0339778, 0.0335764, 0.0331801, 0.0327886, 0.0324019, 0.0320201, 0.0316429,
        0.0312704, 0.0309024, 0.030539, 0.0301801, 0.0298255, 0.0294753, 0.0291294, 0.0287878, 0.0284503, 0.0281169,
        0.0277877, 0.0274624, 0.0271411, 0.0268237, 0.0265102, 0.0262005, 0.0258946, 0.0255924, 0.0252939, 0.024999,
        0.0247077, 0.0244199, 0.0241356, 0.0238547, 0.0235772, 0.0233031, 0.0230323, 0.0227648, 0.0225005, 0.0222394,
        0.0219814, 0.0217266, 0.0214748, 0.021226, 0.0209803, 0.0207374, 0.0204975, 0.0202605, 0.0200263, 0.019795,
        0.0195664, 0.0193405, 0.0191173, 0.0188968, 0.018679, 0.0184637, 0.018251, 0.0180409, 0.0178332, 0.017628,
        0.0174253, 0.017225, 0.017027, 0.0168315, 0.0166382, 0.0164472, 0.0162585, 0.0160721, 0.0158878, 0.0157057,
        0.0155258, 0.015348, 0.0151723, 0.0149987, 0.0148272, 0.0146576, 0.0144901, 0.0143246, 0.014161, 0.0139993,
        0.0138395, 0.0136816, 0.0135256, 0.0133714, 0.013219, 0.0130684, 0.0129196, 0.0127725, 0.0126271, 0.0124835,
        0.0123415, 0.0122012, 0.0120626, 0.0119255, 0.0117901, 0.0116562, 0.0115239, 0.0113932, 0.011264, 0.0111363,
        0.0110101, 0.0108853, 0.010762, 0.0106402, 0.0105197, 0.0104007, 0.010283, 0.0101667, 0.0100518, 0.0099382,
        0.00982592, 0.00971495, 0.00960526, 0.00949684, 0.00938968, 0.00928376, 0.00917907, 0.00907559, 0.00897331, 0.00887221,
        0.00877228, 0.0086735, 0.00857587, 0.00847936, 0.00838397, 0.00828967, 0.00819647, 0.00810434, 0.00801327, 0.00792325,
        0.00783427, 0.00774631, 0.00765937, 0.00757342, 0.00748846, 0.00740448, 0.00732147, 0.0072394, 0.00715828, 0.00707809,
        0.00699883, 0.00692046, 0.006843, 0.00676643, 0.00669073, 0.0066159, 0.00654193, 0.0064688, 0.00639651, 0.00632504,
        0.0062544, 0.00618456, 0.00611551, 0.00604726, 0.00597978, 0.00591308, 0.00584713, 0.00578194, 0.00571749, 0.00565378,
        0.00559079, 0.00552852, 0.00546695, 0.00540609, 0.00534592, 0.00528644, 0.00522763, 0.00516949, 0.005112, 0.00505518,
        0.00499899, 0.00494345, 0.00488853, 0.00483424, 0.00478057, 0.0047275, 0.00467503, 0.00462316, 0.00457187, 0.00452117,
        0.00447104, 0.00442148, 0.00437247, 0.00432402, 0.00427612, 0.00422876, 0.00418194, 0.00413564, 0.00408987, 0.00404461,
    ];
    TABLE[smell_kernel_idx(r_norm)]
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

#[allow(dead_code)]
pub fn step_physics(
    cells: &mut [Cell],
    bonds: &mut [BondRow],
    foods: &[Food],
    cell_grid: &SpatialHashGrid,
    food_grid: &SpatialHashGrid,
    dt: f64,
    config: &SubstrateConfig,
    sim_time: f64,
    scratch: &mut PhysicsScratch,
) {
    step_physics_with_zone(cells, bonds, foods, cell_grid, food_grid, dt, config, sim_time, scratch, None);
}

#[allow(clippy::too_many_arguments)]
pub fn step_physics_with_zone(
    cells: &mut [Cell],
    bonds: &mut [BondRow],
    foods: &[Food],
    cell_grid: &SpatialHashGrid,
    food_grid: &SpatialHashGrid,
    dt: f64,
    config: &SubstrateConfig,
    sim_time: f64,
    scratch: &mut PhysicsScratch,
    zone_physics: Option<CellZonePhysics>,
) {
    step_physics_impl(cells, bonds, foods, cell_grid, food_grid, dt, config, sim_time, scratch, zone_physics, None, false);
}

#[allow(clippy::too_many_arguments)]
pub fn step_physics_hybrid(
    cells: &mut [Cell],
    bonds: &mut [BondRow],
    foods: &[Food],
    cell_grid: &SpatialHashGrid,
    food_grid: &SpatialHashGrid,
    dt: f64,
    config: &SubstrateConfig,
    sim_time: f64,
    scratch: &mut PhysicsScratch,
    zone_physics: Option<CellZonePhysics>,
    gpu_forces: &[GpuForceOut],
) {
    step_physics_impl(cells, bonds, foods, cell_grid, food_grid, dt, config, sim_time, scratch, zone_physics, Some(gpu_forces), false);
}

#[allow(clippy::too_many_arguments)]
pub fn step_physics_hybrid_nobonds(
    cells: &mut [Cell],
    bonds: &mut [BondRow],
    foods: &[Food],
    cell_grid: &SpatialHashGrid,
    food_grid: &SpatialHashGrid,
    dt: f64,
    config: &SubstrateConfig,
    sim_time: f64,
    scratch: &mut PhysicsScratch,
    zone_physics: Option<CellZonePhysics>,
    gpu_forces: &[GpuForceOut],
) {
    step_physics_impl(cells, bonds, foods, cell_grid, food_grid, dt, config, sim_time, scratch, zone_physics, Some(gpu_forces), true);
}

pub fn step_physics_hybrid_nobonds_independent(
    cells: &mut [Cell],
    dt: f64,
    config: &SubstrateConfig,
    gpu_forces: &[GpuForceOut],
) {
    let n = cells.len();
    if n == 0 || gpu_forces.len() != n {
        return;
    }
    let dish_radius = config.dish_radius;
    let kill_at_edge = config.kill_at_edge;
    let viscosity = config.viscosity;
    let gravity = config.gravity;
    let base_density = config.density;
    let density_gradient = config.density_gradient;
    let inv_dish_radius = 1.0 / dish_radius.max(0.05);
    let static_fric = config.static_friction.max(0.0);
    let dynamic_fric = config.dynamic_friction.max(0.0);
    let use_friction = static_fric > 1e-6 || dynamic_fric > 1e-6;

    let step_one = |(cell, gf): (&mut Cell, &GpuForceOut)| {
        let mut fx = cell.fx;
        let mut fy = cell.fy;
        let mut torque = cell.torque;
        if gf.fx.is_finite() && gf.fy.is_finite() {
            fx += gf.fx.clamp(-1.0e6, 1.0e6) as f64;
            fy += gf.fy.clamp(-1.0e6, 1.0e6) as f64;
        }
        let cx = cell.x;
        let cy = cell.y;
        let r1 = cell.radius;
        let r1_sq = r1 * r1;
        let r_origin_sq = cx * cx + cy * cy;
        let inner_wall = dish_radius - r1;
        if !kill_at_edge && r_origin_sq.is_finite() && r_origin_sq >= inner_wall * inner_wall && r_origin_sq > 1e-18 {
            let stiff_i = cell.genome.modes[cell.mode_idx.min(MAX_MODES - 1)].stiffness;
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
        }
        let m_body = cell.body_mass();
        let drag = r1 * viscosity;
        let drag_factor = drag * (1.0 - (dt * drag * 0.5) / m_body.max(1e-9)).max(0.0);
        fx -= cell.vx * drag_factor;
        fy -= cell.vy * drag_factor;
        if gravity.abs() > 1e-6 {
            let cell_density = if cell.cell_type == CellType::Buoyocyte {
                let mode_i = &cell.genome.modes[cell.mode_idx.min(MAX_MODES - 1)];
                let inputs_i = cell.signal_inputs();
                mode_i.eval_density(&inputs_i)
            } else {
                0.0
            };
            let fluid_density = base_density + density_gradient * (cy * inv_dish_radius);
            fy -= (cell_density - fluid_density) * gravity * m_body;
        }
        torque -= cell.ang_vel * r1_sq * r1 * viscosity * 0.5;
        let d = ForceDelta {
            fx,
            fy,
            torque,
            d_lift: cell.d_lift,
            shade_depth: 0.0,
            signal_targets: [0.0; 4],
            write_signals: false,
            broken_mask: 0,
        };
        integrate_cell_velocity(cell, &d, dt, static_fric, dynamic_fric, use_friction);
    };

    if n < PHYSICS_PAR_THRESHOLD {
        for item in cells.iter_mut().zip(gpu_forces.iter()) {
            step_one(item);
        }
    } else {
        cells
            .par_iter_mut()
            .zip(gpu_forces.par_iter())
            .with_min_len(512)
            .for_each(step_one);
    }
}
pub fn eval_adhesin_only(
    cells: &mut [Cell],
    bonds: &mut [BondRow],
    scratch: &mut PhysicsScratch,
    dt: f64,
) {
    let n = cells.len();
    if n == 0 {
        return;
    }
    if scratch.deltas.len() < n {
        scratch.deltas.resize(n, ForceDelta::default());
    }
    scratch.broken_pairs.clear();
    let any_broken = AtomicBool::new(false);
    {
        let cells_ref: &[Cell] = cells;
        let bonds_ref: &[BondRow] = bonds;
        let eval_one = |i: usize| -> ForceDelta {
            let cell = &cells_ref[i];
            let bcount = cell.bond_count.min(MAX_BONDS);
            if cell.dead || bcount == 0 {
                return ForceDelta {
                    fx: cell.fx,
                    fy: cell.fy,
                    torque: cell.torque,
                    d_lift: cell.d_lift,
                    shade_depth: 0.0,
                    signal_targets: [0.0; 4],
                    write_signals: false,
                    broken_mask: 0,
                };
            }
            let (mut fx, mut fy, mut torque, mut d_lift, mut broken_mask) =
                (cell.fx, cell.fy, cell.torque, cell.d_lift, 0u32);
            let row = &bonds_ref[i];
            for b in 0..bcount {
                let bond = row[b];
                let j = bond.partner as usize;
                if j >= n || j == i {
                    broken_mask |= 1u32 << b;
                    continue;
                }
                let other = &cells_ref[j];
                let (d_min, d_max) = (cell.radius.min(other.radius), cell.radius.max(other.radius));
                let (mut d16, mut a1, mut a2, mut ld) =
                    (d_min * 0.4, bond.angle1 as f64, bond.angle2 as f64, -cell.lift + other.lift);
                if cell.cell_type == CellType::Myocyte {
                    let c1 = a1.cos();
                    ld -= (cell.myo_lift as f64) * c1;
                    d16 += c1 * c1 * cell.radius * (cell.myo_contract as f64);
                    a1 += c1 * (cell.myo_bend as f64);
                }
                if other.cell_type == CellType::Myocyte {
                    let c2 = a2.cos();
                    ld += (other.myo_lift as f64) * c2;
                    d16 += c2 * c2 * other.radius * (other.myo_contract as f64);
                    a2 += c2 * (other.myo_bend as f64);
                }
                d16 = d16.clamp(0.0, d_min);
                let (s1, c1) = (cell.angle + a1).sin_cos();
                let (s2, c2) = (other.angle + a2).sin_cos();
                let (arm_i, arm_j) = (
                    (cell.radius - d16) + bond.length_offset as f64,
                    (other.radius - d16) + bond.length_offset as f64,
                );
                let (r1x, r1y, r2x, r2y) = (c1 * arm_i, s1 * arm_i, c2 * arm_j, s2 * arm_j);
                let (dx, dy) = ((other.x + r2x) - (cell.x + r1x), (other.y + r2y) - (cell.y + r1y));
                let dist_sq = dx * dx + dy * dy;
                if dist_sq > 4.0 * d_max * d_max {
                    broken_mask |= 1u32 << b;
                    continue;
                }
                let (v1x, v1y) = (cell.vx - cell.ang_vel * r1y, cell.vy + cell.ang_vel * r1x);
                let (v2x, v2y) = (other.vx - other.ang_vel * r2y, other.vy + other.ang_vel * r2x);
                let (mi, mj) = (cell.body_mass(), other.body_mass());
                let damp = ((25.0 * mi * mj) / (mi + mj).max(1e-9))
                    / (cell.bond_count.max(other.bond_count).max(1) as f64);
                let k = (30.0 * MIN_R) / (MIN_R + 2.0 * bond.length_offset as f64);
                let stretch = 1.0 + (2.0 * dist_sq) / 0.0036;
                let (fbx, fby) = (
                    (v2x - v1x) * damp + dx * stretch * k,
                    (v2y - v1y) * damp + dy * stretch * k,
                );
                fx += fbx;
                fy += fby;
                d_lift += ld;
                torque += (-fbx) * (0.5 * (cell.y + r1y + other.y + r2y) - cell.y)
                    + (0.5 * (cell.x + r1x + other.x + r2x) - cell.x) * fby;
                let cross = r1y * r2x - r1x * r2y;
                torque += cross.abs().sqrt() * cross.signum() * d_min * (bond.stiffness as f64);
            }
            if broken_mask != 0 {
                any_broken.store(true, Ordering::Relaxed);
            }
            ForceDelta {
                fx,
                fy,
                torque,
                d_lift,
                shade_depth: 0.0,
                signal_targets: [0.0; 4],
                write_signals: false,
                broken_mask,
            }
        };
        if n < PHYSICS_PAR_THRESHOLD {
            for (i, d) in scratch.deltas[..n].iter_mut().enumerate() {
                *d = eval_one(i);
            }
        } else {
            scratch.deltas[..n]
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, d)| *d = eval_one(i));
        }
    }
    if any_broken.load(Ordering::Relaxed) {
        for (i, d) in scratch.deltas[..n].iter().enumerate() {
            if d.broken_mask != 0 {
                let row = &bonds[i];
                for b in 0..cells[i].bond_count.min(MAX_BONDS) {
                    if (d.broken_mask & (1u32 << b)) != 0 {
                        scratch.broken_pairs.push((i, row[b].partner as usize));
                    }
                }
            }
        }
        for &(i, j) in &scratch.broken_pairs {
            if i < n {
                if let Some(p) = (0..cells[i].bond_count.min(MAX_BONDS)).find(|&s| bonds[i][s].partner as usize == j) {
                    cells[i].remove_bond_slot(&mut bonds[i], p);
                }
            }
            if j < n {
                if let Some(p) = (0..cells[j].bond_count.min(MAX_BONDS)).find(|&s| bonds[j][s].partner as usize == i) {
                    cells[j].remove_bond_slot(&mut bonds[j], p);
                }
            }
        }
    }
    let _ = dt;
    let apply_d = |(c, d): (&mut Cell, &ForceDelta)| {
        if c.bond_count > 0
            || !c.fx.is_finite()
            || !c.fy.is_finite()
            || !c.torque.is_finite()
            || d.fx != c.fx
            || d.fy != c.fy
            || d.torque != c.torque
            || d.d_lift != c.d_lift
        {
            c.fx = if d.fx.is_finite() { d.fx.clamp(-1e6, 1e6) } else { 0.0 };
            c.fy = if d.fy.is_finite() { d.fy.clamp(-1e6, 1e6) } else { 0.0 };
            c.torque = if d.torque.is_finite() { d.torque.clamp(-1e6, 1e6) } else { 0.0 };
            c.d_lift = d.d_lift;
        }
    };
    if n < PHYSICS_PAR_THRESHOLD {
        for item in cells.iter_mut().zip(scratch.deltas[..n].iter()) {
            apply_d(item);
        }
    } else {
        cells
            .par_iter_mut()
            .zip(scratch.deltas[..n].par_iter())
            .with_min_len(1024)
            .for_each(apply_d);
    }
}

#[allow(clippy::too_many_arguments)]
fn step_physics_impl(
    cells: &mut [Cell],
    bonds: &mut [BondRow],
    foods: &[Food],
    cell_grid: &SpatialHashGrid,
    food_grid: &SpatialHashGrid,
    dt: f64,
    config: &SubstrateConfig,
    sim_time: f64,
    scratch: &mut PhysicsScratch,
    zone_physics: Option<CellZonePhysics>,
    gpu_forces: Option<&[GpuForceOut]>,
    skip_bonds: bool,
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
    if scratch.keratinized.len() < n {
        scratch.keratinized.resize(n, 0);
    }
    let skip_ker = skip_bonds
        && gpu_forces.map_or(false, |gf| {
            gf.len() == n && !gf.par_iter().any(|f| (f.needs_cpu_contacts & 1) != 0)
        });
    if !scratch.hot.has_keratinocyte || skip_ker {
        scratch.keratinized[..n].fill(0);
    } else {
        let hot_ref = &scratch.hot;
        let cells_ref: &[Cell] = cells;
        let bonds_ref: &[BondRow] = bonds;
        let ker_ct = CellType::Keratinocyte as u8;
        let compute_ker = |i: usize| -> u8 {
            if (hot_ref.flags[i] & HOT_FLAG_DEAD) != 0 {
                return 0;
            }
            if hot_ref.cell_type[i] == ker_ct {
                return 1;
            }
            let bc = cells_ref[i].bond_count.min(MAX_BONDS);
            if bc == 0 {
                return 0;
            }
            let row = &bonds_ref[i];
            for b in 0..bc {
                let p = row[b].partner as usize;
                if p < n && hot_ref.cell_type[p] == ker_ct {
                    return 1;
                }
            }
            0
        };
        if n < PHYSICS_PAR_THRESHOLD {
            for (i, k) in scratch.keratinized[..n].iter_mut().enumerate() {
                *k = compute_ker(i);
            }
        } else {
            scratch.keratinized[..n]
                .par_iter_mut()
                .enumerate()
                .with_min_len(1024)
                .for_each(|(i, k)| *k = compute_ker(i));
        }
    }

    if scratch.hot.has_sensor && !scratch.hot.secro_beacon_indices.is_empty() {
        let sec_ids = &scratch.hot.secro_beacon_indices;
        let hx = &scratch.hot.x;
        let hy = &scratch.hot.y;
        scratch.secro_grid.clear_and_insert(sec_ids.len(), |k| {
            let idx = sec_ids[k];
            (hx[idx], hy[idx])
        });
    }

    if !skip_bonds {
        scratch.broken_pairs.clear();
    }
    scratch.contact_events.clear();
    scratch.cilia_events.clear();

    static VIRAL_MATCH_EPOCH: AtomicU32 = AtomicU32::new(1);
    let viral_epoch = VIRAL_MATCH_EPOCH.fetch_add(1, Ordering::Relaxed);
    let par_t0 = std::time::Instant::now();
    let inv_dish_radius = 1.0 / config.dish_radius.max(0.05);
    let (sun_sin, sun_cos) = config.sun_angle.sin_cos();
    let sim_time_bits = sim_time.to_bits();
    let infect_prob = dt * 5.0;
    let any_broken = AtomicBool::new(false);

    let num_ev_chunks = {
        let cells_ref: &[Cell] = cells;
        let bonds_ref: &[BondRow] = bonds;
        let hot_ref: &HotCellCache = &scratch.hot;
        let ker_ref: &[u8] = &scratch.keratinized[..n];
        let secro_grid_ref: &SpatialHashGrid = &scratch.secro_grid;
        if n < PHYSICS_PAR_THRESHOLD {
            if scratch.chunk_events.is_empty() { scratch.chunk_events.push(Vec::new()); }
            scratch.chunk_events[0].clear();
            let ev_out = &mut scratch.chunk_events[0];
            let cil_out = &mut scratch.cilia_events;
            for (i, delta) in scratch.deltas[..n].iter_mut().enumerate() {
                let d = eval_cell_physics(i, n, cells_ref, bonds_ref, hot_ref, ker_ref, foods, cell_grid, food_grid, secro_grid_ref, dt, config, inv_dish_radius, sun_cos, sun_sin, sim_time_bits, infect_prob, zone_physics, gpu_forces.and_then(|gf| gf.get(i)), skip_bonds, viral_epoch, |evs| ev_out.extend_from_slice(evs), |c| cil_out.push(c));
                if d.broken_mask != 0 && !skip_bonds { any_broken.store(true, Ordering::Relaxed); }
                *delta = d;
            }
            1usize
        } else {
            const EVENT_CHUNK: usize = 1024;
            let num_chunks = (n + EVENT_CHUNK - 1) / EVENT_CHUNK;
            if scratch.chunk_events.len() < num_chunks { scratch.chunk_events.resize_with(num_chunks, Vec::new); }
            if scratch.chunk_cilia.len() < num_chunks { scratch.chunk_cilia.resize_with(num_chunks, Vec::new); }
            for ch in &mut scratch.chunk_events[..num_chunks] { ch.clear(); }
            for ch in &mut scratch.chunk_cilia[..num_chunks] { ch.clear(); }
            scratch.deltas[..n].par_chunks_mut(EVENT_CHUNK).zip(scratch.chunk_events[..num_chunks].par_iter_mut()).zip(scratch.chunk_cilia[..num_chunks].par_iter_mut()).enumerate().for_each(|(ci, ((d_chunk, ev_buf), cil_buf))| {
                let base = ci * EVENT_CHUNK; let mut local_broken = false;
                for (k, delta) in d_chunk.iter_mut().enumerate() {
                    let i = base + k;
                    let d = eval_cell_physics(i, n, cells_ref, bonds_ref, hot_ref, ker_ref, foods, cell_grid, food_grid, secro_grid_ref, dt, config, inv_dish_radius, sun_cos, sun_sin, sim_time_bits, infect_prob, zone_physics, gpu_forces.and_then(|gf| gf.get(i)), skip_bonds, viral_epoch, |evs| ev_buf.extend_from_slice(evs), |c| cil_buf.push(c));
                    local_broken |= d.broken_mask != 0; *delta = d;
                }
                if local_broken && !skip_bonds { any_broken.store(true, Ordering::Relaxed); }
            });
            for ch in &scratch.chunk_cilia[..num_chunks] { if !ch.is_empty() { scratch.cilia_events.extend_from_slice(ch); } }
            num_chunks
        }
    };

    if !skip_bonds && any_broken.load(Ordering::Relaxed) {
        for (i, d) in scratch.deltas[..n].iter().enumerate() {
            if d.broken_mask != 0 {
                let bcount = cells[i].bond_count.min(MAX_BONDS);
                for b in 0..bcount {
                    if (d.broken_mask & (1u32 << b)) != 0 {
                        scratch.broken_pairs.push((i, bonds[i][b].partner as usize));
                    }
                }
            }
        }
        let has_ker = scratch.hot.has_keratinocyte;
        for &(i, j) in &scratch.broken_pairs {
            if i < n {
                let bcount_i = cells[i].bond_count.min(MAX_BONDS);
                if let Some(pos) = (0..bcount_i).find(|&s| bonds[i][s].partner as usize == j) {
                    cells[i].remove_bond_slot(&mut bonds[i], pos);
                }
                if has_ker {
                    scratch.keratinized[i] = u8::from(Cell::is_keratinized(cells, bonds, i));
                }
            }
            if j < n {
                let bcount_j = cells[j].bond_count.min(MAX_BONDS);
                if let Some(pos) = (0..bcount_j).find(|&s| bonds[j][s].partner as usize == i) {
                    cells[j].remove_bond_slot(&mut bonds[j], pos);
                }
                if has_ker {
                    scratch.keratinized[j] = u8::from(Cell::is_keratinized(cells, bonds, j));
                }
            }
        }
    }

    scratch.last_par_ms = par_t0.elapsed().as_secs_f64() * 1000.0;
    let ev_t0 = std::time::Instant::now();
    let has_ker = scratch.hot.has_keratinocyte;
    let ev_chunks = &scratch.chunk_events[..num_ev_chunks];
    let ker_mut = &mut scratch.keratinized[..n];
    let infected_gen = &mut scratch.infected_gen;
    let infected_epoch = &mut scratch.infected_epoch;
    let pending_infects = &mut scratch.pending_infects;
    pending_infects.clear();
    let mut inf_ready = false;

    for ch in ev_chunks {
    for &event in ch {
        match event {
            ContactEvent::Devour { eater, target } => {
                let eater = eater as usize;
                let target = target as usize;
                if eater >= n
                    || target >= n
                    || eater == target
                    || cells[eater].dead
                    || cells[target].dead
                    || cells[eater].cell_type != CellType::Devorocyte
                    || ker_mut[target] != 0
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
                    if cells[target].nitrate > 0.0 {
                        let nit_xfer = ((cells[target].nitrate * drain) / post_target_m)
                            .min(cells[target].nitrate);
                        cells[eater].nitrate = (cells[eater].nitrate + nit_xfer).min(1.0);
                        cells[target].nitrate = (cells[target].nitrate - nit_xfer).max(0.0);
                    }
                    if cells[target].d_dna_damage > 0.0 {
                        let dmg_xfer = ((cells[target].d_dna_damage * (drain as f32))
                            / (post_target_m as f32))
                            .min(cells[target].d_dna_damage);
                        cells[eater].d_dna_damage += dmg_xfer;
                        cells[target].d_dna_damage = (cells[target].d_dna_damage - dmg_xfer).max(0.0);
                    }
                    if cells[target].body_mass() < MIN_MASS {
                        cells[target].dead = true;
                    }
                }
            }
            ContactEvent::Glue { a, b } => {
                let a = a as usize;
                let b = b as usize;
                if a >= n
                    || b >= n
                    || a == b
                    || cells[a].dead
                    || cells[b].dead
                    || cells[a].has_partner(&bonds[a], b)
                    || cells[b].has_partner(&bonds[b], a)
                {
                    continue;
                }
                let a_is_glue = cells[a].cell_type == CellType::Glueocyte;
                let b_is_glue = cells[b].cell_type == CellType::Glueocyte;
                let a_ker = ker_mut[a] != 0;
                let b_ker = ker_mut[b] != 0;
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
                bonds[a][sa] = AdhesinBond { partner: b as u32, is_birth_bond: false, angle1: a1 as f32, angle2: a2 as f32, stiffness: stiff, length_offset: len_off };
                cells[a].bond_count = sa + 1;
                bonds[b][sb] = AdhesinBond { partner: a as u32, is_birth_bond: false, angle1: a2 as f32, angle2: a1 as f32, stiffness: stiff, length_offset: len_off };
                cells[b].bond_count = sb + 1;
            }
            ContactEvent::Infect { src, target } => {
                let src = src as usize; let target = target as usize;
                if src >= n || target >= n || src == target || cells[src].dead || cells[target].dead || cells[src].cell_type != CellType::Virocyte || ker_mut[target] != 0 { continue; }
                if !inf_ready {
                    inf_ready = true;
                    if infected_gen.len() < n { infected_gen.resize(n, 0); }
                    if *infected_epoch == u32::MAX { infected_gen.fill(0); *infected_epoch = 1; } else { *infected_epoch += 1; }
                }
                let ep = *infected_epoch;
                if infected_gen[target] == ep { continue; }
                if Arc::ptr_eq(&cells[src].genome, &cells[target].genome) { continue; }
                if contact_rand(sim_time_bits, src, target) >= infect_prob { continue; }
                infected_gen[target] = ep;
                let copy_mode = cells[src].genome.modes[cells[src].mode_idx.min(MAX_MODES - 1)].copy_from_mode.min(MAX_MODES - 1);
                if !viral_modes_match(&cells[src].genome, &cells[target].genome, copy_mode) {
                    pending_infects.push((src as u32, target as u32, copy_mode as u16, None));
                } else {
                    cells[target].tag = match cells[target].tag { 0 => 3, 1 => 4, 2 => 5, other => other };
                }
            }
            ContactEvent::Secrete { src, target } => {
                let src = src as usize;
                let target = target as usize;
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
                let target_is_sec = cells[target].cell_type == CellType::Secrocyte;
                match sec_t {
                    1 => {
                        let target_sec = if target_is_sec {
                            cells[target].genome.modes[cells[target].mode_idx.min(MAX_MODES - 1)]
                                .secretion_type
                        } else {
                            0
                        };
                        if ker_mut[target] == 0 && !(target_is_sec && target_sec == 1) {
                            cells[target].d_dna_damage += (60.0 * dt) as f32;
                        }
                    }
                    2 => {
                        let target_sec = if target_is_sec {
                            cells[target].genome.modes[cells[target].mode_idx.min(MAX_MODES - 1)]
                                .secretion_type
                        } else {
                            0
                        };
                        if cells[target].cell_type != CellType::Keratinocyte
                            && !(target_is_sec && target_sec == 2)
                        {
                            cells[target].injury += (0.1 * dt) as f32;
                        }
                    }
                    3 => {
                        if cells[src].age > 0.5 && cells[target].bond_count > 0 {
                            let sx = cells[src].x;
                            let sy = cells[src].y;
                            let sr = cells[src].radius;
                            let mut b = 0usize;
                            let mut broke_any = false;
                            while b < cells[target].bond_count.min(MAX_BONDS) {
                                let partner = bonds[target][b].partner as usize;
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
                                    broke_any = true;
                                    cells[target].remove_bond_slot(&mut bonds[target], b);
                                    if partner < n {
                                        let pb = cells[partner].bond_count.min(MAX_BONDS);
                                        if let Some(slot) = (0..pb)
                                            .find(|&s| bonds[partner][s].partner as usize == target)
                                        {
                                            cells[partner].remove_bond_slot(&mut bonds[partner], slot);
                                        }
                                        if has_ker {
                                            ker_mut[partner] =
                                                u8::from(Cell::is_keratinized(cells, bonds, partner));
                                        }
                                    }
                                } else {
                                    b += 1;
                                }
                            }
                            if broke_any && has_ker {
                                ker_mut[target] =
                                    u8::from(Cell::is_keratinized(cells, bonds, target));
                            }
                        }
                    }
                    7..=10 => {
                        if cells[target].cell_type != CellType::Lipocyte {
                            let ch = ((sec_t - 7) as usize).min(3);
                            cells[target].signals[ch] =
                                (cells[target].signals[ch] - 60.0 * dt).clamp(-1.0, 1.0);
                        }
                    }
                    11..=14 => {
                        if cells[target].cell_type != CellType::Lipocyte {
                            let ch = ((sec_t - 11) as usize).min(3);
                            cells[target].signals[ch] =
                                (cells[target].signals[ch] + 60.0 * dt).clamp(-1.0, 1.0);
                        }
                    }
                    _ => {}
                }
            }
            ContactEvent::Fuse { a, b } => {
                let a = a as usize;
                let b = b as usize;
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
                let overlap_tol = (MIN_R * MIN_R) * 0.01;
                if d5.abs() <= d_sq - overlap_tol {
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
                if new_mode.cell_type == CellType::Keratinocyte {
                    ker_mut[surv] = 1;
                    let bc = cells[surv].bond_count.min(MAX_BONDS);
                    for bi in 0..bc {
                        let p = bonds[surv][bi].partner as usize;
                        if p < n {
                            ker_mut[p] = 1;
                        }
                    }
                }
                cells[absorb].dead = true;
                cells[absorb].mass = 0.0;
            }
            ContactEvent::Cilia { .. } | ContactEvent::CiliaWall { .. } => {}
        }
    }
    }
    if !pending_infects.is_empty() {
        type RecipeEntry = (u32, u32, u16, Option<Arc<Genome>>);
        thread_local! {
            static RECIPE_MAP: std::cell::RefCell<(std::collections::HashMap<(u64, usize, u16), usize>, Vec<RecipeEntry>)> =
                std::cell::RefCell::new((std::collections::HashMap::with_capacity(256), Vec::with_capacity(256)));
        }
        RECIPE_MAP.with(|cell| {
            let mut guard = cell.borrow_mut();
            let (ref mut map, ref mut recipes) = *guard;
            map.clear();
            recipes.clear();
            for item in pending_infects.iter_mut() {
                let src = item.0 as usize;
                let target = item.1 as usize;
                let cm = item.2;
                let vhash = hash_viral_subtree(&cells[src].genome, cm as usize);
                let dst_ptr = Arc::as_ptr(&cells[target].genome) as usize;
                let key = (vhash, dst_ptr, cm);
                let ridx = if let Some(&idx) = map.get(&key) {
                    if viral_modes_match(&cells[recipes[idx].0 as usize].genome, &cells[src].genome, cm as usize) {
                        idx
                    } else {
                        let idx = recipes.len();
                        recipes.push((item.0, item.1, cm, None));
                        idx
                    }
                } else {
                    let idx = recipes.len();
                    map.insert(key, idx);
                    recipes.push((item.0, item.1, cm, None));
                    idx
                };
                item.0 = ridx as u32;
            }
            for rec in recipes.iter_mut() {
                let src_g = &cells[rec.0 as usize].genome;
                let mut ng = Arc::clone(&cells[rec.1 as usize].genome);
                copy_viral_modes_cached(src_g, &mut ng, rec.2 as usize);
                rec.3 = Some(ng);
            }
            for (ridx, target_u32, _, _) in pending_infects.drain(..) {
                let target = target_u32 as usize;
                if let Some(ref ng) = recipes[ridx as usize].3 {
                    cells[target].genome = Arc::clone(ng);
                }
                cells[target].tag = match cells[target].tag { 0 => 3, 1 => 4, 2 => 5, other => other };
            }
        });
    }

    scratch.last_events_ms = ev_t0.elapsed().as_secs_f64() * 1000.0;
    let int_t0 = std::time::Instant::now();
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
    scratch.last_int_ms = int_t0.elapsed().as_secs_f64() * 1000.0;
    let cil_t0 = std::time::Instant::now();

    for &(a_u32, b_u32) in &scratch.cilia_events {
        let a = a_u32 as usize;
        if a >= n || cells[a].dead {
            continue;
        }
        if b_u32 == u32::MAX {
            if cells[a].cell_type != CellType::Ciliocyte {
                continue;
            }
            let cx = cells[a].x;
            let cy = cells[a].y;
            let d_origin = (cx * cx + cy * cy).sqrt();
            if d_origin <= 1e-12 {
                continue;
            }
            let nx = cx / d_origin;
            let ny = cy / d_origin;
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
        } else {
            let b = b_u32 as usize;
            if b >= n || a == b || cells[b].dead {
                continue;
            }
            let (x1, y1, r1, m1) = (
                cells[a].x,
                cells[a].y,
                cells[a].radius,
                cells[a].body_mass().max(1e-9),
            );
            let (x2, y2, r2, m2) = (
                cells[b].x,
                cells[b].y,
                cells[b].radius,
                cells[b].body_mass().max(1e-9),
            );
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
    }
    scratch.last_cilia_ms = cil_t0.elapsed().as_secs_f64() * 1000.0;
}

#[inline]
fn eval_hybrid_independent_cell(
    cell: &Cell,
    gf: &GpuForceOut,
    hot_stiff: f32,
    dt: f64,
    config: &SubstrateConfig,
    inv_dish_radius: f64,
) -> ForceDelta {
    let mut fx = cell.fx;
    let mut fy = cell.fy;
    let mut torque = cell.torque;
    if gf.fx.is_finite() && gf.fy.is_finite() {
        fx += gf.fx.clamp(-1.0e6, 1.0e6) as f64;
        fy += gf.fy.clamp(-1.0e6, 1.0e6) as f64;
    }
    let cx = cell.x;
    let cy = cell.y;
    let r1 = cell.radius;
    let r1_sq = r1 * r1;
    let r_origin_sq = cx * cx + cy * cy;
    let inner_wall = config.dish_radius - r1;
    if !config.kill_at_edge && r_origin_sq.is_finite() && r_origin_sq >= inner_wall * inner_wall && r_origin_sq > 1e-18 {
        let stiff_i = (hot_stiff as f64).max(0.05);
        let d_origin = r_origin_sq.sqrt();
        let chord = (((-d_origin + r1 - config.dish_radius)
            * (-d_origin - r1 + config.dish_radius)
            * (-d_origin + r1 + config.dish_radius)
            * (d_origin + r1 + config.dish_radius))
            .max(0.0)
            .sqrt())
            / d_origin;
        let wall_f = (WALL_REPULSION_K / d_origin) * chord * chord * 2.0 * stiff_i;
        if wall_f.is_finite() {
            let wf = wall_f.clamp(-1e6, 1e6);
            fx -= cx * wf;
            fy -= cy * wf;
        }
    }
    let m_body = cell.body_mass();
    let drag = r1 * config.viscosity;
    let drag_factor = drag * (1.0 - (dt * drag * 0.5) / m_body.max(1e-9)).max(0.0);
    fx -= cell.vx * drag_factor;
    fy -= cell.vy * drag_factor;
    if config.gravity.abs() > 1e-6 {
        let cell_density = if cell.cell_type == CellType::Buoyocyte {
            let mode_i = &cell.genome.modes[cell.mode_idx.min(MAX_MODES - 1)];
            let inputs_i = cell.signal_inputs();
            mode_i.eval_density(&inputs_i)
        } else {
            0.0
        };
        let fluid_density = config.density + config.density_gradient * (cy * inv_dish_radius);
        fy -= (cell_density - fluid_density) * config.gravity * m_body;
    }
    torque -= cell.ang_vel * r1_sq * r1 * config.viscosity * 0.5;
    ForceDelta {
        fx,
        fy,
        torque,
        d_lift: cell.d_lift,
        shade_depth: 0.0,
        signal_targets: [0.0; 4],
        write_signals: false,
        broken_mask: 0,
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_cell_physics<F, C>(
    i: usize,
    n: usize,
    cells_ref: &[Cell],
    bonds_ref: &[BondRow],
    hot: &HotCellCache,
    ker_ref: &[u8],
    foods: &[Food],
    cell_grid: &SpatialHashGrid,
    food_grid: &SpatialHashGrid,
    secro_grid: &SpatialHashGrid,
    dt: f64,
    config: &SubstrateConfig,
    inv_dish_radius: f64,
    sun_cos: f64,
    sun_sin: f64,
    sim_time_bits: u64,
    infect_prob: f64,
    zone_physics: Option<CellZonePhysics>,
    gpu_force: Option<&GpuForceOut>,
    skip_bonds: bool,
    viral_epoch: u32,
    mut emit_events: F,
    mut emit_cilia: C,
) -> ForceDelta
where
    F: FnMut(&[ContactEvent]),
    C: FnMut((u32, u32)),
{
    if skip_bonds && zone_physics.is_none() {
        if let Some(gf) = gpu_force {
            if (gf.needs_cpu_contacts & 1) == 0
                && !matches!(cells_ref[i].cell_type, CellType::Senseocyte | CellType::Stereocyte)
                && !(cells_ref[i].cell_type == CellType::Ciliocyte && !config.kill_at_edge)
            {
                return eval_hybrid_independent_cell(&cells_ref[i], gf, hot.stiffness[i], dt, config, inv_dish_radius);
            }
        }
    }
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

    let stiff_i = (hot.stiffness[i] as f64).max(0.05);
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

    // 0. Senseocyte & Stereocyte sensing (center-first radial scan + HotCellCache + secro_grid)
    if ctype == CellType::Senseocyte || ctype == CellType::Stereocyte {
        let mode_i = &cell.genome.modes[cell.mode_idx.min(MAX_MODES - 1)];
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
                    let thr_sq = (mode_i.sense_threshold * mode_i.sense_threshold) as f32;
                    query_sensor_030(cell_grid, cx, cy, MAX_SENSOR_CHECKS, |j| {
                        if j >= n || j == i || (hot.flags[j] & HOT_FLAG_DEAD) != 0 {
                            return false;
                        }
                        let dx = cx - hot.x[j];
                        let dy = cy - hot.y[j];
                        let d2 = dx * dx + dy * dy;
                        if d2 <= 1e-18 || d2 >= 0.09 {
                            return false;
                        }
                        let oc = hot.color[j];
                        let dr = mode_i.sense_color[0] - oc[0];
                        let dg = mode_i.sense_color[1] - oc[1];
                        let db = mode_i.sense_color[2] - oc[2];
                        if dr * dr + dg * dg + db * db >= thr_sq {
                            return false;
                        }
                        let d = d2.sqrt();
                        let om = hot.mass[j] as f64;
                        if !is_stereo {
                            sense_val += om * smell_kernel_a(d / 0.09) * 10.0;
                        } else {
                            sense_val +=
                                ((om * smell_kernel_b(d / 0.09) * (dx * s_dir - dy * c_dir)) / d)
                                    * 10.0;
                        }
                        false
                    });
                }
                1 | 2 => {
                    if n_foods > 0 {
                        query_sensor_030(food_grid, cx, cy, MAX_SENSOR_CHECKS, |fi| {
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
                                    sense_val +=
                                        (fm * smell_kernel_b(d / 0.09) * (dx * s_dir - dy * c_dir))
                                            / d;
                                }
                            }
                            false
                        });
                    }
                    let (target_sec, sec_bit) = if stype == 1 { (0u8, 1u8) } else { (4u8, 2u8) };
                    if (hot.secro_beacon_mask & sec_bit) != 0 {
                        secro_grid.query_3x3(cx, cy, MAX_SENSOR_CHECKS, |k| {
                            if k >= hot.secro_beacon_indices.len() {
                                return false;
                            }
                            let j = hot.secro_beacon_indices[k];
                            if j == i
                                || (hot.flags[j] & HOT_FLAG_DEAD) != 0
                                || hot.secretion_type[j] != target_sec
                            {
                                return false;
                            }
                            let dx = 0.25 * (cx - hot.x[j]);
                            let dy = 0.25 * (cy - hot.y[j]);
                            let d2 = dx * dx + dy * dy;
                            if d2 > 1e-18 && d2 < 0.09 {
                                let d = d2.sqrt();
                                let om = hot.mass[j] as f64;
                                if !is_stereo {
                                    sense_val += om * smell_kernel_a(d / 0.09) * 10.0;
                                } else {
                                    sense_val +=
                                        ((om * smell_kernel_b(d / 0.09) * (dx * s_dir - dy * c_dir))
                                            / d)
                                            * 10.0;
                                }
                            }
                            false
                        });
                    }
                }
                3 => {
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
                            let sd = compute_zone_shade_depth(
                                i, n, hot, cell_grid, cx, cy, cell.radius, sun_cos, sun_sin,
                            );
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
                                let sdl = compute_zone_shade_depth(
                                    i,
                                    n,
                                    hot,
                                    cell_grid,
                                    cx - s_dir * eps,
                                    cy + c_dir * eps,
                                    cell.radius,
                                    sun_cos,
                                    sun_sin,
                                );
                                lx *= (-(sdl as f64) * ZONE_SHADE_K).exp();
                            }
                            if rx > 1e-6 {
                                let sdr = compute_zone_shade_depth(
                                    i,
                                    n,
                                    hot,
                                    cell_grid,
                                    cx + s_dir * eps,
                                    cy - c_dir * eps,
                                    cell.radius,
                                    sun_cos,
                                    sun_sin,
                                );
                                rx *= (-(sdr as f64) * ZONE_SHADE_K).exp();
                            }
                        }
                        sense_val += ((lx - rx) / (2.0 * eps)) * 0.2;
                    }
                    if (hot.secro_beacon_mask & 4) != 0 {
                        secro_grid.query_3x3(cx, cy, MAX_SENSOR_CHECKS, |k| {
                            if k >= hot.secro_beacon_indices.len() {
                                return false;
                            }
                            let j = hot.secro_beacon_indices[k];
                            if j == i
                                || (hot.flags[j] & HOT_FLAG_DEAD) != 0
                                || hot.secretion_type[j] != 5
                            {
                                return false;
                            }
                            let dx = 0.25 * (cx - hot.x[j]);
                            let dy = 0.25 * (cy - hot.y[j]);
                            let d2 = dx * dx + dy * dy;
                            if d2 > 1e-18 && d2 < 0.09 {
                                let d = d2.sqrt();
                                let bm = hot.mass[j] as f64;
                                if !is_stereo {
                                    sense_val += bm * smell_kernel_a(d / 0.09) * 10.0;
                                } else {
                                    sense_val +=
                                        ((bm * smell_kernel_b(d / 0.09) * (dx * s_dir - dy * c_dir))
                                            / d)
                                            * 10.0;
                                }
                            }
                            false
                        });
                    }
                }
                4 => {
                    if !is_stereo {
                        sense_val += (cell.vx * cell.vx + cell.vy * cell.vy).sqrt() * 3.0;
                    } else {
                        sense_val += (cell.vx * s_dir - cell.vy * c_dir) * 3.0;
                    }
                }
                _ => {
                    let d_origin = (cx * cx + cy * cy).sqrt();
                    let wall_sig = (1.0 - (dish_radius - d_origin) / 0.27).clamp(0.0, 1.0);
                    if !is_stereo {
                        sense_val += wall_sig;
                    } else if d_origin > 1e-9 {
                        sense_val += (-wall_sig * (cx * s_dir - cy * c_dir)) / d_origin;
                    }
                    if (hot.secro_beacon_mask & 8) != 0 {
                        secro_grid.query_3x3(cx, cy, MAX_SENSOR_CHECKS, |k| {
                            if k >= hot.secro_beacon_indices.len() {
                                return false;
                            }
                            let j = hot.secro_beacon_indices[k];
                            if j == i
                                || (hot.flags[j] & HOT_FLAG_DEAD) != 0
                                || hot.secretion_type[j] != 6
                            {
                                return false;
                            }
                            let dx = 0.25 * (cx - hot.x[j]);
                            let dy = 0.25 * (cy - hot.y[j]);
                            let d2 = dx * dx + dy * dy;
                            if d2 > 1e-18 && d2 < 0.09 {
                                let d = d2.sqrt();
                                let bm = hot.mass[j] as f64;
                                if !is_stereo {
                                    sense_val += bm * smell_kernel_a(d / 0.09) * 10.0;
                                } else {
                                    sense_val +=
                                        ((bm * smell_kernel_b(d / 0.09) * (dx * s_dir - dy * c_dir))
                                            / d)
                                            * 10.0;
                                }
                            }
                            false
                        });
                    }
                }
            }

            if is_stereo && cell.mirror {
                sense_val = -sense_val;
            }
            let out_ch = mode_i.sense_channel;
            if out_ch < 4 {
                signal_targets[out_ch] = (mode_i.sense_amount * sense_val).clamp(-20.0, 20.0) as f32;
            }
        }
    }

    // 1. Adhesin bonds
    if !skip_bonds {
        let bcount = cell.bond_count.min(MAX_BONDS);
        if bcount > 0 {
            let bond_row = &bonds_ref[i];
            for b in 0..bcount {
                let bond = bond_row[b];
                let j = bond.partner as usize;
                if j >= n || j == i {
                    broken_mask |= 1u32 << b;
                    continue;
                }
                let other = &cells_ref[j];
                let d_min = cell.radius.min(other.radius);
                let d_max = cell.radius.max(other.radius);
                let mut d16 = d_min * 0.4;
                let mut angle1 = bond.angle1 as f64;
                let mut angle2 = bond.angle2 as f64;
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
    }

    // 2. Soft-body cell-cell lens repulsion & special contacts
    let cx = cell.x;
    let cy = cell.y;
    let r1 = cell.radius;
    let r1_sq = r1 * r1;

    let (gpu_valid, need_cpu_query, skip_repulsion) = match gpu_force {
        Some(gf) => {
            if gf.needs_cpu_contacts == 0 {
                (true, false, true)
            } else if (gf.needs_cpu_contacts & 2) != 0 {
                (true, (gf.needs_cpu_contacts & 1) != 0, true)
            } else {
                (false, true, false)
            }
        }
        None => (false, true, false),
    };
    if gpu_valid {
        let gf = gpu_force.unwrap();
        if gf.fx.is_finite() && gf.fy.is_finite() {
            fx += gf.fx.clamp(-1.0e6, 1.0e6) as f64;
            fy += gf.fy.clamp(-1.0e6, 1.0e6) as f64;
        }
    }

    if need_cpu_query && !cell.dead {
        let mut local_events = [ContactEvent::Devour { eater: 0, target: 0 }; 16];
        let mut local_count = 0usize;
        let can_glue_i = is_glue && ker_ref[i] == 0 && cell.age >= 0.1 && cell.bond_count < 5;
        let mut glue_rem = if can_glue_i { 5usize - cell.bond_count } else { 0 };
        let sec_t_i = hot.secretion_type[i];
        let is_active_contact_secro =
            is_secro && cell.nitrate >= 0.2 && matches!(sec_t_i, 1 | 2 | 3 | 7..=14);
        let viro_copy_mode = if is_viro {
            cell.genome.modes[cell.mode_idx.min(MAX_MODES - 1)]
                .copy_from_mode
                .min(MAX_MODES - 1)
        } else {
            0
        };
        let glue_ct = CellType::Glueocyte as u8;
        let ker_ct = CellType::Keratinocyte as u8;
        let secro_ct = CellType::Secrocyte as u8;
        let lipo_ct = CellType::Lipocyte as u8;

        cell_grid.query_3x3(cx, cy, MAX_NEIGHBOR_CHECKS, |j| {
            if j >= n || j == i {
                return false;
            }
            let other_fl = hot.flags[j];
            if (other_fl & HOT_FLAG_DEAD) != 0 {
                return false;
            }
            let ox = hot.x[j];
            let oy = hot.y[j];
            let dx = cx - ox;
            let dy = cy - oy;
            let dist_sq = dx * dx + dy * dy;
            let r2 = hot.radius[j] as f64;
            let sum_r = r1 + r2;
            if !dist_sq.is_finite() || dist_sq <= 1e-10 || dist_sq >= sum_r * sum_r {
                return false;
            }

            let other_is_cilio = (other_fl & HOT_FLAG_CILIO) != 0;
            let other_is_gamete = (other_fl & HOT_FLAG_GAMETE) != 0;
            let need_dist = !skip_repulsion || is_cilio || other_is_cilio;
            let dist = if need_dist { dist_sq.sqrt() } else { 0.0 };

            if !skip_repulsion {
                let lens_area_term = ((-dist + r1 - r2)
                    * (-dist - r1 + r2)
                    * (-dist + r1 + r2)
                    * (dist + r1 + r2))
                    / dist_sq;
                let stiff_j = (hot.stiffness[j] as f64).max(0.05);
                let eff_stiff = 1.0 / ((0.5 / stiff_i) + (0.5 / stiff_j));
                let mut f_rep = (lens_area_term * CELL_REPULSION_K * eff_stiff) / dist;
                if !f_rep.is_finite() {
                    f_rep = 0.0;
                } else {
                    f_rep = f_rep.clamp(-1e6, 1e6);
                }
                if is_gamete
                    && other_is_gamete
                    && cell.age > 0.5
                    && !cell.has_partner(&bonds_ref[i], j)
                {
                    let other = &cells_ref[j];
                    if other.age > 0.5 {
                        let mode_i = &cell.genome.modes[cell.mode_idx.min(MAX_MODES - 1)];
                        let mode_j = &other.genome.modes[other.mode_idx.min(MAX_MODES - 1)];
                        let comp_i = mode_i.gamete_comp_mode.min(MAX_MODES - 1);
                        let comp_j = mode_j.gamete_comp_mode.min(MAX_MODES - 1);
                        if cell.mode_idx == comp_j && comp_i == other.mode_idx {
                            f_rep *= -0.6;
                        } else if cell.mode_idx == comp_j || comp_i == other.mode_idx {
                            f_rep = 0.0;
                        }
                    }
                }
                fx += dx * f_rep;
                fy += dy * f_rep;
            }

            if is_cilio || other_is_cilio {
                let other = &cells_ref[j];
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

            if is_special {
                let mut push_ev =
                    |ev: ContactEvent, buf: &mut [ContactEvent; 16], cnt: &mut usize| {
                        if *cnt == buf.len() {
                            emit_events(&buf[..*cnt]);
                            *cnt = 0;
                        }
                        buf[*cnt] = ev;
                        *cnt += 1;
                    };

                if is_devor && ker_ref[j] == 0 && hot.mass[j] > 0.036 {
                    push_ev(
                        ContactEvent::Devour {
                            eater: i as u32,
                            target: j as u32,
                        },
                        &mut local_events,
                        &mut local_count,
                    );
                }
                if glue_rem > 0 && ker_ref[j] == 0 {
                    let other_ct = hot.cell_type[j];
                    let other = &cells_ref[j];
                    let dup_with_lower = other_ct == glue_ct
                        && i > j
                        && other.age >= 0.1
                        && other.bond_count < 5;
                    if !dup_with_lower
                        && other.age >= 0.1
                        && other.bond_count < MAX_BONDS
                        && !cell.has_partner(&bonds_ref[i], j)
                    {
                        glue_rem -= 1;
                        push_ev(
                            ContactEvent::Glue {
                                a: i as u32,
                                b: j as u32,
                            },
                            &mut local_events,
                            &mut local_count,
                        );
                    }
                }
                if is_viro && ker_ref[j] == 0 {
                    let other = &cells_ref[j];
                    if !Arc::ptr_eq(&cell.genome, &other.genome) && contact_rand(sim_time_bits, i, j) < infect_prob {
                        let sp = Arc::as_ptr(&cell.genome) as usize;
                        let dp = Arc::as_ptr(&other.genome) as usize;
                        #[derive(Clone, Copy)]
                        struct VSlot { sp: usize, dp: usize, mode: u16, ep: u32, m: bool }
                        thread_local! {
                            static V_MATCH: std::cell::RefCell<[VSlot; 1024]> =
                                const { std::cell::RefCell::new([VSlot { sp: 0, dp: 0, mode: 0, ep: 0, m: false }; 1024]) };
                        }
                        let idx = ((sp >> 4) ^ (dp >> 5) ^ viro_copy_mode) & 1023;
                        let already_ok = V_MATCH.with(|tbl| {
                            let mut arr = tbl.borrow_mut();
                            let s = &mut arr[idx];
                            if s.ep == viral_epoch && s.sp == sp && s.dp == dp && s.mode == viro_copy_mode as u16 {
                                s.m
                            } else {
                                let res = viral_modes_match(&cell.genome, &other.genome, viro_copy_mode);
                                *s = VSlot { sp, dp, mode: viro_copy_mode as u16, ep: viral_epoch, m: res };
                                res
                            }
                        });
                        if !already_ok {
                            push_ev(ContactEvent::Infect { src: i as u32, target: j as u32 }, &mut local_events, &mut local_count);
                        }
                    }
                }
                if is_active_contact_secro {
                    let oct = hot.cell_type[j];
                    let emit_sec = match sec_t_i {
                        1 => {
                            ker_ref[j] == 0
                                && !(oct == secro_ct && hot.secretion_type[j] == 1)
                        }
                        2 => {
                            oct != ker_ct
                                && !(oct == secro_ct && hot.secretion_type[j] == 2)
                        }
                        3 => cell.age > 0.5 && cells_ref[j].bond_count > 0,
                        7..=14 => oct != lipo_ct,
                        _ => false,
                    };
                    if emit_sec {
                        push_ev(
                            ContactEvent::Secrete {
                                src: i as u32,
                                target: j as u32,
                            },
                            &mut local_events,
                            &mut local_count,
                        );
                    }
                }
                if is_cilio
                    && (i < j || !other_is_cilio)
                    && !cell.has_partner(&bonds_ref[i], j)
                {
                    emit_cilia((i as u32, j as u32));
                }
                if is_gamete && i < j && other_is_gamete && cell.age > 0.5 {
                    let fuse_thresh_sq = (r1 * r1 - r2 * r2).abs() + (MIN_R * MIN_R) * 0.01;
                    if dist_sq < fuse_thresh_sq && cells_ref[j].age > 0.5 {
                        push_ev(
                            ContactEvent::Fuse {
                                a: i as u32,
                                b: j as u32,
                            },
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

    // 3. Petri dish circular wall collision
    let r_origin_sq = cx * cx + cy * cy;
    let inner_wall = dish_radius - r1;
    if !kill_at_edge
        && r_origin_sq.is_finite()
        && r_origin_sq >= inner_wall * inner_wall
        && r_origin_sq > 1e-18
    {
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
        if is_cilio {
            emit_cilia((i as u32, u32::MAX));
        }
    }

    // 4. Viscous fluid drag, rotational drag, gravity, base fluid density & density gradient
    let m_body = cell.body_mass();
    if let Some(zone) = zone_physics {
        let y_up = -cy;
        let sub = ((zone.surface_y - (y_up - r1)) / (2.0 * r1).max(1e-9)).clamp(0.0, 1.0);
        let thrust_sub = ((zone.surface_y - y_up) / (3.0 * r1).max(1e-9)).clamp(0.0, 1.0);
        if ctype == CellType::Flagellocyte && thrust_sub < 1.0 {
            let (sa, ca) = cell.angle.sin_cos();
            let air_frac = 1.0 - thrust_sub;
            fx -= ca * cell.swim_force_cache * air_frac;
            fy -= sa * cell.swim_force_cache * air_frac;
        }
        let breach = y_up - (zone.surface_y - r1 * 0.5);
        let meniscus_band = (r1 * 2.5).max(1e-6);
        if breach > 0.0 && breach < meniscus_band && zone.air_gravity_mult > 0.0 && gravity.abs() > 1e-6 {
            let meniscus_fade = 1.0 - (breach / meniscus_band);
            let tension_scale = zone.air_gravity_mult.min(10.0) * 0.25 * meniscus_fade;
            fy += breach.min(r1) * 18.0 * tension_scale * m_body;
            if cell.vy < 0.0 {
                fy -= cell.vy * 4.5 * tension_scale * m_body;
            }
            if ctype == CellType::Flagellocyte {
                let (sa, ca) = cell.angle.sin_cos();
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
                let mode_i = &cell.genome.modes[cell.mode_idx.min(MAX_MODES - 1)];
                let inputs_i = cell.signal_inputs();
                mode_i.eval_density(&inputs_i)
            } else {
                0.0
            };
            let eff_water_base = zone.water_density.unwrap_or(base_density);
            let water_density = eff_water_base + density_gradient * (cy * inv_dish_radius);
            let water_fy = (cell_density - water_density) * gravity * m_body;
            let air_fy = (1.0 - zone.air_density) * gravity * zone.air_gravity_mult * m_body;
            fy -= water_fy * sub + air_fy * (1.0 - sub);
        }

        torque -= cell.ang_vel * r1_sq * r1 * eff_visc * 0.5;
    } else {
        let drag = r1 * viscosity;
        let drag_factor = drag * (1.0 - (dt * drag * 0.5) / m_body.max(1e-9)).max(0.0);
        fx -= cell.vx * drag_factor;
        fy -= cell.vy * drag_factor;

        if gravity.abs() > 1e-6 {
            let cell_density = if ctype == CellType::Buoyocyte {
                let mode_i = &cell.genome.modes[cell.mode_idx.min(MAX_MODES - 1)];
                let inputs_i = cell.signal_inputs();
                mode_i.eval_density(&inputs_i)
            } else {
                0.0
            };
            let fluid_density = base_density + density_gradient * (cy * inv_dish_radius);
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

    cell.fx = 0.0;
    cell.fy = 0.0;
    cell.torque = 0.0;
}
