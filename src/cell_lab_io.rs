use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{ErrorKind, Read, Write};
use std::path::Path;
use std::sync::Arc;

use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;
use flate2::Compression;

use crate::cell::{AdhesinBond, Cell, Food};
use crate::constants::*;
use crate::genome::{
    CellType, Genome, Mode, SignalOutput, SignalParam, NUM_CELL_TYPES, TELOMERE_VALUES,
};
use crate::ui::GeneBankEntry;
use crate::world::{SubstrateConfig, World};

const JAVA_STREAM_MAGIC: [u8; 4] = [0xAC, 0xED, 0x00, 0x05];
const GZIP_MAGIC: [u8; 2] = [0x1F, 0x8B];
const TC_NULL: u8 = 0x70;
const TC_STRING: u8 = 0x74;
const TC_BLOCKDATA: u8 = 0x77;
const TC_ENDBLOCKDATA: u8 = 0x78;
const TC_RESET: u8 = 0x79;
const TC_BLOCKDATALONG: u8 = 0x7A;

const GENOME_VERSION_V95: i32 = 95;
const GENOME_MODE_SIZE_V95: usize = 315;
const GENOME_MODE_SIZE_V13: usize = 277;
const SUBSTRATE_HEADER_LEN: usize = 121; // 0x79 bytes (`AC ED 00 05 77 79`) for legacy CLRS files
const CLRS_SUBSTRATE_TAG: &[u8; 4] = b"CLRS";

// Verified Android Cell Lab populated `.substrate` record constants:
// - `dig3.substrate` / `nervous2.substrate` (`cw_ver=23`):
//   199-byte (`0xC7`) outer header, `link_slots=20`, `link_size=45`, `pre_pad=17`,
//   `mode_count=40`, `mode_ver=23`, `mode_size=315` (`u` before `v`), `tail_len=117`.
// - `balansnolip.substrate` (`cw_ver=24`): same cell layout with 4-byte leading offset and 7-double env header
// - `balans2.substrate` (`cw_ver=13`): link_size=41, pre_pad=17, mode_count=20, mode_size=277, tail_len probed at runtime
const ANDROID_SUBSTRATE_V23: i32 = 23;
const ANDROID_SUBSTRATE_HEADER_LEN_V23: usize = 199; // 0xC7 bytes
const ANDROID_LINK_SLOTS_V23: usize = 20; // exact `Cell.java` fixed `Link[20]` array length
const ANDROID_LINK_SIZE_V23: usize = 45;
const ANDROID_CELL_TAIL_LEN_V23: usize = 117;
const ANDROID_MAX_LINK_SLOTS: usize = 64; // loader upper-bound sanity cap
const ANDROID_MAX_GENOME_MODES: usize = 64;
const ANDROID_DEFAULT_ADHESIN_STIFFNESS: f32 = 15.0;

// Strict original Android Cell Lab UI slider export bounds (prevents crashes on BlueStacks/Android import)
const ANDROID_EXPORT_MAX_CELLS: usize = 2500;
const ANDROID_EXPORT_MAX_FOODS: usize = 10_000;
const ANDROID_EXPORT_MIN_DISH_RADIUS: f64 = 0.25;
const ANDROID_EXPORT_MAX_DISH_RADIUS: f64 = 4.0;

// Default Android Cell Lab dish geometry (verified from `level5.substrate` & `input_file_26.txt`)
const ANDROID_DEFAULT_MAX_CELLS: usize = 800;
const ANDROID_DEFAULT_MAX_FOODS: usize = 3500;
const ANDROID_DEFAULT_DISH_RADIUS: f64 = 1.0;

struct ByteReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "Binary offset overflow".to_string())?;
        if end > self.buf.len() {
            return Err(format!(
                "Unexpected EOF at byte {} (needed {}, remaining {})",
                self.pos,
                n,
                self.remaining()
            ));
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_bool(&mut self) -> Result<bool, String> {
        Ok(self.read_u8()? != 0)
    }

    fn read_i16(&mut self) -> Result<i16, String> {
        let b = self.read_bytes(2)?;
        Ok(i16::from_be_bytes([b[0], b[1]]))
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    fn read_i32(&mut self) -> Result<i32, String> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f64(&mut self) -> Result<f64, String> {
        let b = self.read_bytes(8)?;
        Ok(f64::from_be_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
}

struct ByteWriter {
    buf: Vec<u8>,
}

impl ByteWriter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    fn write_bool(&mut self, v: bool) {
        self.buf.push(if v { 1 } else { 0 });
    }

    fn write_i16(&mut self, v: i16) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }

    fn write_i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }

    fn write_f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }

    fn write_f64(&mut self, v: f64) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }
}

#[derive(Clone, Copy, Debug)]
struct AndroidCellLayout {
    start_off: usize,
    link_size: usize,
    pre_pad: usize,
    mode_size: usize,
    tail_len: usize,
    u_first: bool,
}

struct PendingAndroidLink {
    raw_idx: usize,
    world_a: usize,
    raw_partner: usize,
    is_birth_bond: bool,
    angle1: f64,
    angle2: f64,
    stiffness: f32,
    length_offset: f32,
}

#[inline]
fn peek_i32(buf: &[u8], off: usize) -> Option<i32> {
    let b = buf.get(off..off.checked_add(4)?)?;
    Some(i32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

#[inline]
fn peek_f32(buf: &[u8], off: usize) -> Option<f32> {
    let b = buf.get(off..off.checked_add(4)?)?;
    Some(f32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

#[inline]
fn peek_f64(buf: &[u8], off: usize) -> Option<f64> {
    let b = buf.get(off..off.checked_add(8)?)?;
    Some(f64::from_be_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
    ]))
}

#[inline]
fn finite_clamp(v: f64, min: f64, max: f64, fallback: f64) -> f64 {
    if v.is_finite() {
        v.clamp(min, max)
    } else {
        fallback
    }
}

#[inline]
fn finite_clamp_f32(v: f32, min: f32, max: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(min, max)
    } else {
        fallback
    }
}

#[inline]
fn norm_to_range(n: f64, min: f64, max: f64) -> f64 {
    ((n.clamp(-1.0, 1.0) + 1.0) * 0.5 * (max - min) + min).clamp(min, max)
}

#[inline]
fn range_to_norm(v: f64, min: f64, max: f64) -> f64 {
    if !v.is_finite() || (max - min).abs() < 1e-12 {
        0.0
    } else {
        (((v - min) / (max - min)) * 2.0 - 1.0).clamp(-1.0, 1.0)
    }
}

#[inline]
fn decode_cell_type(id: i32) -> CellType {
    if id >= 0 && (id as usize) < NUM_CELL_TYPES {
        CellType::ALL[id as usize]
    } else {
        // Safely fall back for modded/unknown cell type IDs (>= 18)
        CellType::Phagocyte
    }
}

pub fn sanitize_filename(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.trim().chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch);
        } else if ch.is_whitespace() {
            out.push('_');
        }
    }
    if out.is_empty() {
        "custom_genome".to_string()
    } else {
        out
    }
}

/// Standard IEEE-802.3 CRC-32 for RFC-1952 GZIP trailers (no extra crate dependency).
fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

/// Compresses `payload` into a strict RFC-1952 GZIP stream (`1F 8B 08 00 ...` + deflate + CRC32 + ISIZE)
/// readable by Android's `java.util.zip.GZIPInputStream` and `decompress_gzip_lenient`.
fn compress_gzip(payload: &[u8]) -> Result<Vec<u8>, String> {
    let mut encoder = DeflateEncoder::new(Vec::new(), Compression::default());
    encoder
        .write_all(payload)
        .map_err(|e| format!("Failed to deflate GZIP body: {}", e))?;
    let deflate_body = encoder
        .finish()
        .map_err(|e| format!("Failed to finish GZIP deflate stream: {}", e))?;

    let mut out = Vec::with_capacity(10 + deflate_body.len() + 8);
    out.extend_from_slice(&[0x1F, 0x8B, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
    out.extend_from_slice(&deflate_body);
    out.extend_from_slice(&crc32_ieee(payload).to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    Ok(out)
}

/// Decompresses RFC-1952 GZIP streams, including Android Cell Lab's `Z_SYNC_FLUSH`
/// streams (`... 00 00 00 FF FF`) and truncated slices that omit the final deflate trailer.
fn decompress_gzip_lenient(raw: &[u8]) -> Result<Vec<u8>, String> {
    if raw.len() < 10 || raw[0] != 0x1F || raw[1] != 0x8B || raw[2] != 0x08 {
        return Err("Invalid GZIP header".to_string());
    }
    let flg = raw[3];
    let mut pos = 10usize;
    if (flg & 0x04) != 0 {
        if pos + 2 > raw.len() {
            return Err("Truncated GZIP FEXTRA field".to_string());
        }
        let xlen = u16::from_le_bytes([raw[pos], raw[pos + 1]]) as usize;
        pos = (pos + 2 + xlen).min(raw.len());
    }
    if (flg & 0x08) != 0 {
        while pos < raw.len() && raw[pos] != 0 {
            pos += 1;
        }
        pos = (pos + 1).min(raw.len());
    }
    if (flg & 0x10) != 0 {
        while pos < raw.len() && raw[pos] != 0 {
            pos += 1;
        }
        pos = (pos + 1).min(raw.len());
    }
    if (flg & 0x02) != 0 {
        pos = (pos + 2).min(raw.len());
    }

    let mut decoder = DeflateDecoder::new(&raw[pos..]);
    let mut out = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        match decoder.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => out.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) if !out.is_empty() => break,
            Err(e) => return Err(format!("Failed to decompress GZIP deflate body: {}", e)),
        }
    }
    if out.is_empty() {
        return Err("GZIP stream decompressed to 0 bytes".to_string());
    }
    Ok(out)
}

/// Reads Java `ObjectOutputStream` block data (`0x77` / `0x7A`) and returns `(payload, next_pos)`.
/// Stopping cleanly at an unexpected tag allows callers to detect an embedded GZIP body (`1F 8B`).
fn unwrap_java_blocks_with_tail_ex(
    data: &[u8],
    allow_truncated_block: bool,
) -> Result<(Vec<u8>, usize), String> {
    if data.len() < 4 || data[..4] != JAVA_STREAM_MAGIC {
        if data.len() == 4 + crate::constants::VANILLA_MODES * GENOME_MODE_SIZE_V95 {
            return Ok((data.to_vec(), data.len()));
        }
        return Err("Missing Java ObjectOutputStream magic header (AC ED 00 05)".to_string());
    }

    let mut pos = 4usize;
    let mut out = Vec::with_capacity(data.len());
    while pos < data.len() {
        let tag = data[pos];
        pos += 1;
        match tag {
            TC_BLOCKDATA => {
                if pos >= data.len() {
                    if allow_truncated_block && !out.is_empty() {
                        break;
                    }
                    return Err("Truncated TC_BLOCKDATA length byte".to_string());
                }
                let len = data[pos] as usize;
                pos += 1;
                if pos + len > data.len() {
                    if allow_truncated_block {
                        out.extend_from_slice(&data[pos..]);
                        pos = data.len();
                        break;
                    }
                    return Err("Truncated TC_BLOCKDATA block".to_string());
                }
                out.extend_from_slice(&data[pos..pos + len]);
                pos += len;
            }
            TC_BLOCKDATALONG => {
                if pos + 4 > data.len() {
                    if allow_truncated_block && !out.is_empty() {
                        break;
                    }
                    return Err("Truncated TC_BLOCKDATALONG length bytes".to_string());
                }
                let len = u32::from_be_bytes([
                    data[pos],
                    data[pos + 1],
                    data[pos + 2],
                    data[pos + 3],
                ]) as usize;
                pos += 4;
                if pos + len > data.len() {
                    if allow_truncated_block {
                        out.extend_from_slice(&data[pos..]);
                        pos = data.len();
                        break;
                    }
                    return Err("Truncated TC_BLOCKDATALONG block".to_string());
                }
                out.extend_from_slice(&data[pos..pos + len]);
                pos += len;
            }
            TC_NULL | TC_ENDBLOCKDATA | TC_RESET => continue,
            TC_STRING => {
                if pos + 2 > data.len() {
                    pos = data.len();
                    break;
                }
                let slen = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
                pos = (pos + 2 + slen).min(data.len());
            }
            _ => {
                pos -= 1;
                if !out.is_empty() {
                    break;
                }
                return Err(format!(
                    "Unsupported Java stream tag 0x{:02X} at offset {}",
                    tag, pos
                ));
            }
        }
    }

    if out.is_empty() {
        return Err("Java ObjectOutputStream contained no block data".to_string());
    }
    Ok((out, pos))
}

fn unwrap_java_blocks_with_tail(data: &[u8]) -> Result<(Vec<u8>, usize), String> {
    unwrap_java_blocks_with_tail_ex(data, false)
}

/// Strips GZIP compression (if present) and Java `ObjectOutputStream` framing (`AC ED 00 05`),
/// concatenating all `TC_BLOCKDATA` (`0x77`) and `TC_BLOCKDATALONG` (`0x7A`) payloads.
pub fn unwrap_java_object_stream(raw: &[u8]) -> Result<Vec<u8>, String> {
    if raw.is_empty() {
        return Err("File is empty".to_string());
    }
    let decompressed_owned;
    let data: &[u8] = if raw.len() >= 2 && raw[..2] == GZIP_MAGIC {
        decompressed_owned = decompress_gzip_lenient(raw)?;
        &decompressed_owned
    } else {
        raw
    };
    let (payload, _tail) = unwrap_java_blocks_with_tail(data)?;
    Ok(payload)
}

/// Frames a raw binary payload in Java `ObjectOutputStream` format (`AC ED 00 05`),
/// emitting `0x77` short blocks for chunks `<= 255` bytes and `0x7A` 1024-byte blocks otherwise.
pub fn wrap_java_object_stream(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + (payload.len() / 1024 + 2) * 5 + 4);
    out.extend_from_slice(&JAVA_STREAM_MAGIC);
    for chunk in payload.chunks(1024) {
        if chunk.len() <= 255 {
            out.push(TC_BLOCKDATA);
            out.push(chunk.len() as u8);
        } else {
            out.push(TC_BLOCKDATALONG);
            out.extend_from_slice(&(chunk.len() as u32).to_be_bytes());
        }
        out.extend_from_slice(chunk);
    }
    out
}

fn read_signal_param(r: &mut ByteReader<'_>) -> Result<SignalParam, String> {
    let source = r.read_i16()?.clamp(0, (crate::constants::active_signals() + 3) as i16) as u8;
    let eq_type = r.read_i16()?.clamp(0, 2) as u8;
    let a = finite_clamp_f32(r.read_f32()?, -8.0, 8.0, 0.0);
    let b = finite_clamp_f32(r.read_f32()?, -8.0, 8.0, 0.0);
    let c = finite_clamp_f32(r.read_f32()?, -8.0, 8.0, 0.0);
    Ok(SignalParam { source, eq_type, a, b, c })
}

/// Parses 14-byte `Gene.a` signal entry observed in `balans2.substrate` (`cw_ver=13`, mode_size=277):
/// `[src: i16, a: f32, b: f32, c: f32]` (`src < 0` => fixed `b`; `src >= 0` => heaviside if `c != 0` else linear).
fn read_signal_param_v13(r: &mut ByteReader<'_>) -> Result<SignalParam, String> {
    let raw_src = r.read_i16()?;
    let a = finite_clamp_f32(r.read_f32()?, -8.0, 8.0, 0.0);
    let b = finite_clamp_f32(r.read_f32()?, -8.0, 8.0, 0.0);
    let c = finite_clamp_f32(r.read_f32()?, -8.0, 8.0, 0.0);
    if raw_src < 0 { Ok(SignalParam { source: 0, eq_type: 0, a: 0.0, b, c: 0.0 }) }
    else { Ok(SignalParam { source: (raw_src as u8).min(7), eq_type: if c.abs() > 1e-6 { 2 } else { 1 }, a, b, c }) }
}

fn write_signal_param(w: &mut ByteWriter, p: &SignalParam) {
    let src_max = if crate::constants::extended_limits_enabled() { 103 } else { 7 }; w.write_i16(p.source.min(src_max) as i16);
    w.write_i16(p.eq_type.min(2) as i16);
    w.write_f32(finite_clamp_f32(p.a, -8.0, 8.0, 0.0));
    w.write_f32(finite_clamp_f32(p.b, -8.0, 8.0, 0.0));
    w.write_f32(finite_clamp_f32(p.c, -8.0, 8.0, 0.0));
}

fn write_mode_basic_and_signals(
    w: &mut ByteWriter,
    m: &Mode,
    m_idx: usize,
    init_mode: usize,
    mode_ver: i32,
) {
    w.write_i32(mode_ver);

    // 63 bytes: Basic settings
    w.write_f32(finite_clamp_f32(m.color[0], 0.0, 1.0, 0.85));
    w.write_f32(finite_clamp_f32(m.color[1], 0.0, 1.0, 0.35));
    w.write_f32(finite_clamp_f32(m.color[2], 0.0, 1.0, 0.35));
    w.write_f32(finite_clamp(m.split_mass, 0.0648, 0.42, 0.28) as f32);
    w.write_f32(finite_clamp(m.split_ratio, 0.05, 0.95, 0.5) as f32);
    w.write_f32(Cell::wrap_angle(finite_clamp(m.split_angle, -1e6, 1e6, 0.0)) as f32);
    w.write_f32(Cell::wrap_angle(finite_clamp(m.child1_angle, -1e6, 1e6, 0.0)) as f32);
    w.write_f32(Cell::wrap_angle(finite_clamp(m.child2_angle, -1e6, 1e6, 0.0)) as f32);
    w.write_f32(finite_clamp(m.nutrient_priority, 0.1, 10.0, 1.0) as f32);
    w.write_i32(m.child1_mode.min(MAX_MODES - 1) as i32);
    w.write_i32(m.child2_mode.min(MAX_MODES - 1) as i32);
    w.write_bool(m.make_adhesin);
    w.write_bool(m.keep_adhesin1);
    w.write_bool(m.keep_adhesin2);
    w.write_i32(m.cell_type.idx() as i32);
    w.write_i32(0); // reserved zero (Gene.java)
    w.write_bool(m.prioritize);
    w.write_bool(m_idx == init_mode);
    w.write_bool(m.child1_mirror);
    w.write_bool(m.child2_mirror);
    w.write_f32(finite_clamp(m.adhesin_stiffness, 0.0, 35.0, 15.0) as f32);

    // 11 Ãƒâ€” 16 = 176 bytes: Programmable values (`Gene.t[0..11]`)
    let p0 = if m.swim_signal.eq_type == 0 {
        SignalParam::fixed(range_to_norm(m.swim_force, 0.0, 1.0))
    } else {
        m.swim_signal
    };
    let p1 = if m.density_signal.eq_type == 0 {
        SignalParam::fixed(range_to_norm(m.density, -3.3, 3.3))
    } else {
        m.density_signal
    };
    let p2 = if m.bend_signal.eq_type == 0 {
        let val = if m.cell_type == CellType::Ciliocyte {
            m.cilia_left
        } else {
            m.myocyte_bend
        };
        SignalParam::fixed(finite_clamp(val, -1.0, 1.0, 0.0))
    } else {
        m.bend_signal
    };
    let p3 = if m.contract_signal.eq_type == 0 {
        SignalParam::fixed(range_to_norm(m.myocyte_contract, -0.5, 0.5))
    } else {
        m.contract_signal
    };
    let p4 = if m.lift_signal.eq_type == 0 {
        let val = if m.cell_type == CellType::Ciliocyte {
            m.cilia_right
        } else {
            m.myocyte_lift
        };
        SignalParam::fixed(finite_clamp(val, -1.0, 1.0, 0.0))
    } else {
        m.lift_signal
    };

    write_signal_param(w, &p0);
    write_signal_param(w, &p1);
    write_signal_param(w, &p2);
    write_signal_param(w, &p3);
    write_signal_param(w, &p4);
    write_signal_param(w, &m.stem_signal1);
    write_signal_param(w, &m.stem_signal2);
    for k in 0..4 {
        let o = m.neuro_outputs[k];
        let sp = SignalParam {
            source: o.source.min(if crate::constants::extended_limits_enabled() { 103 } else { 7 }),
            eq_type: o.eq_type.min(2),
            a: o.a,
            b: o.b,
            c: o.c,
        };
        write_signal_param(w, &sp);
    }
}

fn write_mode_float_values(w: &mut ByteWriter, m: &Mode) {
    // 7 Ãƒâ€” 4 = 28 bytes: Other float values (`Gene.v[0..7]`)
    w.write_f32(finite_clamp(m.sense_amount, -60.0, 60.0, 20.0) as f32);
    w.write_f32(finite_clamp_f32(m.sense_color[0], 0.0, 1.0, 0.5));
    w.write_f32(finite_clamp_f32(m.sense_color[1], 0.0, 1.0, 0.5));
    w.write_f32(finite_clamp_f32(m.sense_color[2], 0.0, 1.0, 0.5));
    w.write_f32(finite_clamp(m.sense_threshold, 0.0, 3.0_f64.sqrt(), 1.0) as f32);
    w.write_f32(finite_clamp(m.adhesin_length, 0.0, 0.01, 0.0) as f32);
    w.write_f32(finite_clamp(m.stiffness, 0.5, 2.0, 1.0) as f32);
}

fn write_mode_int_values(w: &mut ByteWriter, m: &Mode) {
    // 11 Ãƒâ€” 4 = 44 bytes: Other int values (`Gene.u[0..11]`)
    let u0 = if m.cell_type == CellType::Stemocyte {
        m.stem_path1_mode
    } else {
        m.copy_from_mode
    };
    let u1 = if m.cell_type == CellType::Stemocyte {
        m.stem_path2_mode
    } else {
        m.gamete_comp_mode
    };
    w.write_i32(u0.min(MAX_MODES - 1) as i32);
    w.write_i32(u1.min(MAX_MODES - 1) as i32);
    w.write_i32(m.sense_channel.min(crate::constants::active_signals() - 1) as i32);
    w.write_i32(m.sense_type.min(5) as i32);
    w.write_i32(m.secretion_type.min(14) as i32);
    for k in 0..4 {
        w.write_i32(m.neuro_outputs[k].channel.min((crate::constants::active_signals() - 1) as u8) as i32);
    }
    w.write_i32(m.max_connections.clamp(1, MAX_BONDS) as i32);
    w.write_i32(m.telomeres_idx.min(TELOMERE_VALUES.len() - 1) as i32);
}

fn read_mode_float_values(r: &mut ByteReader<'_>, mode: &mut Mode) -> Result<(), String> {
    mode.sense_amount = finite_clamp(r.read_f32()? as f64, -60.0, 60.0, 20.0);
    mode.sense_color[0] = finite_clamp_f32(r.read_f32()?, 0.0, 1.0, 0.5);
    mode.sense_color[1] = finite_clamp_f32(r.read_f32()?, 0.0, 1.0, 0.5);
    mode.sense_color[2] = finite_clamp_f32(r.read_f32()?, 0.0, 1.0, 0.5);
    mode.sense_threshold = finite_clamp(r.read_f32()? as f64, 0.0, 3.0_f64.sqrt(), 1.0);
    mode.adhesin_length = finite_clamp(r.read_f32()? as f64, 0.0, 0.01, 0.0);
    mode.stiffness = finite_clamp(r.read_f32()? as f64, 0.5, 2.0, 1.0);
    Ok(())
}

fn read_mode_int_values(r: &mut ByteReader<'_>, mode: &mut Mode) -> Result<(), String> {
    let u0 = (r.read_i32()?.max(0) as usize).min(MAX_MODES - 1);
    let u1 = (r.read_i32()?.max(0) as usize).min(MAX_MODES - 1);
    mode.copy_from_mode = u0;
    mode.stem_path1_mode = u0;
    mode.gamete_comp_mode = u1;
    mode.stem_path2_mode = u1;
    mode.sense_channel = (r.read_i32()?.max(0) as usize).min(crate::constants::active_signals() - 1);
    mode.sense_type = r.read_i32()?.clamp(0, 5) as u8;
    mode.secretion_type = r.read_i32()?.clamp(0, 14) as u8;
    for k in 0..4 {
        mode.neuro_outputs[k].channel = (r.read_i32()?.max(0) as usize).min(crate::constants::active_signals().saturating_sub(1)) as u8;
    }
    mode.max_connections = r.read_i32()?.clamp(1, MAX_BONDS as i32) as usize;
    mode.telomeres_idx = (r.read_i32()?.max(0) as usize).min(TELOMERE_VALUES.len() - 1);
    Ok(())
}

fn apply_mode_signals(mode: &mut Mode, sigs: &[SignalParam; 11]) {
    mode.swim_signal = sigs[0];
    mode.swim_force = if sigs[0].eq_type == 0 { norm_to_range(sigs[0].b as f64, 0.0, 1.0) } else { 0.5 };
    mode.density_signal = sigs[1];
    mode.density = if sigs[1].eq_type == 0 { norm_to_range(sigs[1].b as f64, -3.3, 3.3) } else { 0.0 };
    mode.bend_signal = sigs[2];
    if sigs[2].eq_type == 0 { let v = (sigs[2].b as f64).clamp(-1.0, 1.0); mode.myocyte_bend = v; mode.cilia_left = v; }
    mode.contract_signal = sigs[3];
    if sigs[3].eq_type == 0 { mode.myocyte_contract = norm_to_range(sigs[3].b as f64, -0.5, 0.5); }
    mode.lift_signal = sigs[4];
    if sigs[4].eq_type == 0 { let v = (sigs[4].b as f64).clamp(-1.0, 1.0); mode.myocyte_lift = v; mode.cilia_right = v; }
    mode.stem_signal1 = sigs[5];
    mode.stem_signal2 = sigs[6];
    for k in 0..4 {
        let s = sigs[7 + k];
        let saved_ch = mode.neuro_outputs[k].channel.min(crate::constants::active_signals().saturating_sub(1) as u8); mode.neuro_outputs[k] = SignalOutput { channel: saved_ch, source: s.source.min(if crate::constants::extended_limits_enabled() { 103 } else { 7 }), eq_type: s.eq_type.min(2), a: s.a, b: s.b, c: s.c };
    }
}

/// Detects whether a 315-byte mode stores `Gene.u[0..11]` (44 bytes) before `Gene.v[0..7]`
/// (28 bytes), as verified in Android Cell Lab `dig3.substrate` (`v23`), or `v` before `u`
/// as written by legacy app-saved `.genome` and `CLRS` streams.
fn detect_genome_u_first(payload: &[u8], mode_stride: usize) -> bool {
    if mode_stride < GENOME_MODE_SIZE_V95 || payload.len() < 4 + GENOME_MODE_SIZE_V95 {
        return false;
    }
    let is_stiffness_bits = |bits: u32| (0x3F00_0000..=0x4000_0000).contains(&bits);
    let m0 = &payload[4..4 + GENOME_MODE_SIZE_V95];
    let bits_267 = u32::from_be_bytes([m0[267], m0[268], m0[269], m0[270]]);
    let bits_311 = u32::from_be_bytes([m0[311], m0[312], m0[313], m0[314]]);
    if is_stiffness_bits(bits_311) && !is_stiffness_bits(bits_267) {
        return true;
    }
    if is_stiffness_bits(bits_267) && bits_311 <= 16 {
        return false;
    }
    for m_idx in 1..4usize {
        let off = 4 + m_idx * mode_stride;
        if off + GENOME_MODE_SIZE_V95 > payload.len() {
            break;
        }
        let mm = &payload[off..off + GENOME_MODE_SIZE_V95];
        let mb_267 = u32::from_be_bytes([mm[267], mm[268], mm[269], mm[270]]);
        let mb_311 = u32::from_be_bytes([mm[311], mm[312], mm[313], mm[314]]);
        if is_stiffness_bits(mb_311) && !is_stiffness_bits(mb_267) {
            return true;
        }
        if is_stiffness_bits(mb_267) && mb_311 <= 16 {
            return false;
        }
        let mu0 = i32::from_be_bytes([mm[243], mm[244], mm[245], mm[246]]);
        let mu1 = i32::from_be_bytes([mm[247], mm[248], mm[249], mm[250]]);
        if is_stiffness_bits(mb_311) && (0..64).contains(&mu0) && (0..64).contains(&mu1) {
            return true;
        }
    }
    false
}

/// Encodes standalone `.genome` payload (`v95`, `Gene.u[0..11]` before `Gene.v[0..7]`, matching `Gene.java:274-279`).
fn encode_genome_payload(genome: &Genome) -> Vec<u8> {
    let mut w = ByteWriter::with_capacity(4 + crate::constants::VANILLA_MODES * GENOME_MODE_SIZE_V95);
    w.write_i32(GENOME_VERSION_V95);
    let init_mode = genome.initial_mode.min(crate::constants::VANILLA_MODES - 1);
    for m_idx in 0..crate::constants::VANILLA_MODES {
        let m = &genome.modes[m_idx];
        write_mode_basic_and_signals(&mut w, m, m_idx, init_mode, GENOME_VERSION_V95);
        write_mode_int_values(&mut w, m);
        write_mode_float_values(&mut w, m);
    }
    w.buf
}

/// Encodes an embedded genome payload in exact Android Cell Lab `cw_ver = 23` `.substrate` format
/// (`dig3.substrate` / `nervous2.substrate`):
/// `mode_count = 40` (`i32`), then 40 Ãƒâ€” 315-byte modes with `mode_ver = 23` and `Gene.u[0..11]`
/// written BEFORE `Gene.v[0..7]`.
fn encode_android_genome_v23_payload(genome: &Genome) -> Vec<u8> {
    let mut w = ByteWriter::with_capacity(4 + crate::constants::VANILLA_MODES * GENOME_MODE_SIZE_V95);
    w.write_i32(crate::constants::VANILLA_MODES as i32);
    let init_mode = genome.initial_mode.min(crate::constants::VANILLA_MODES - 1);
    for m_idx in 0..crate::constants::VANILLA_MODES {
        let m = &genome.modes[m_idx];
        write_mode_basic_and_signals(&mut w, m, m_idx, init_mode, ANDROID_SUBSTRATE_V23);
        write_mode_int_values(&mut w, m);
        write_mode_float_values(&mut w, m);
    }
    w.buf
}

fn decode_genome_payload_with_layout(
    payload: &[u8],
    expected_modes: usize,
    force_u_first: Option<bool>,
) -> Result<Genome, String> {
    if payload.len() < 4 + 67 {
        return Err(format!("Genome payload too short ({} bytes)", payload.len()));
    }
    let mut r = ByteReader::new(payload);
    let header_int = r.read_i32()?;
    if !(1..=1000).contains(&header_int) {
        return Err(format!("Unexpected genome version header: {}", header_int));
    }

    let mode_count = expected_modes.max(1);
    let mode_stride = if (payload.len() - 4) % mode_count == 0 {
        (payload.len() - 4) / mode_count
    } else if payload.len() >= 4 + mode_count * GENOME_MODE_SIZE_V95 {
        GENOME_MODE_SIZE_V95
    } else if payload.len() >= 4 + mode_count * GENOME_MODE_SIZE_V13 {
        GENOME_MODE_SIZE_V13
    } else {
        (payload.len() - 4) / mode_count
    };

    let is_v13_mode = mode_stride == GENOME_MODE_SIZE_V13;
    let u_first = if is_v13_mode {
        false
    } else {
        force_u_first.unwrap_or_else(|| detect_genome_u_first(payload, mode_stride))
    };

    let mut genome = Genome::empty("Imported Genome");
    let mut found_initial: Option<usize> = None;
    let modes_to_read = mode_count.min(MAX_MODES);

    for m_idx in 0..modes_to_read {
        let mode_start = 4 + m_idx * mode_stride;
        if mode_start + 67 > payload.len() {
            break;
        }
        let mode_end = (mode_start + mode_stride).min(payload.len());
        r.pos = mode_start;

        let mode_ver = r.read_i32()?;
        let mut mode = Mode::default();

        mode.color[0] = finite_clamp_f32(r.read_f32()?, 0.0, 1.0, 0.85);
        mode.color[1] = finite_clamp_f32(r.read_f32()?, 0.0, 1.0, 0.35);
        mode.color[2] = finite_clamp_f32(r.read_f32()?, 0.0, 1.0, 0.35);
        mode.split_mass = finite_clamp(r.read_f32()? as f64, 0.0648, 0.42, 0.28);
        mode.split_ratio = finite_clamp(r.read_f32()? as f64, 0.05, 0.95, 0.5);
        mode.split_angle = Cell::wrap_angle(finite_clamp(
            r.read_f32()? as f64,
            -1e6,
            1e6,
            0.0,
        ));
        mode.child1_angle = Cell::wrap_angle(finite_clamp(
            r.read_f32()? as f64,
            -1e6,
            1e6,
            0.0,
        ));
        mode.child2_angle = Cell::wrap_angle(finite_clamp(
            r.read_f32()? as f64,
            -1e6,
            1e6,
            0.0,
        ));
        mode.nutrient_priority = finite_clamp(r.read_f32()? as f64, 0.1, 10.0, 1.0);
        mode.child1_mode = (r.read_i32()?.max(0) as usize).min(MAX_MODES - 1);
        mode.child2_mode = (r.read_i32()?.max(0) as usize).min(MAX_MODES - 1);
        mode.make_adhesin = r.read_bool()?;
        mode.keep_adhesin1 = r.read_bool()?;
        mode.keep_adhesin2 = r.read_bool()?;
        mode.cell_type = decode_cell_type(r.read_i32()?);
        let _reserved_zero = r.read_i32()?;
        mode.prioritize = r.read_bool()?;
        let is_initial = r.read_bool()?;
        if is_initial {
            found_initial = Some(m_idx);
        }
        mode.child1_mirror = r.read_bool()?;
        mode.child2_mirror = r.read_bool()?;
        let raw_adh_stiff = r.read_f32()? as f64;
        let scaled_adh_stiff = if mode_ver < 16 {
            raw_adh_stiff * 35.0
        } else {
            raw_adh_stiff
        };
        mode.adhesin_stiffness = finite_clamp(scaled_adh_stiff, 0.0, 35.0, 15.0);

        if is_v13_mode {
            // Verified against `balans2.substrate` (`cw_ver=13`, 277-byte mode):
            // 11 Ãƒâ€” 14-byte signals (+67..+221), `copy_from_mode`/`gamete_comp_mode` (+221..+229),
            // `stiffness` (+261..+265), `max_connections` (+273..+277).
            let mut sigs = [SignalParam::default(); 11];
            for slot in &mut sigs {
                if r.pos + 14 <= mode_end {
                    *slot = read_signal_param_v13(&mut r)?;
                }
            }
            apply_mode_signals(&mut mode, &sigs);
            if mode_start + 257 <= mode_end {
                r.pos = mode_start + 221;
                let u0 = (r.read_i32()?.max(0) as usize).min(MAX_MODES - 1);
                let u1 = (r.read_i32()?.max(0) as usize).min(MAX_MODES - 1);
                mode.copy_from_mode = u0;
                mode.stem_path1_mode = u0;
                mode.gamete_comp_mode = u1;
                mode.stem_path2_mode = u1;
                mode.sense_channel = (r.read_i32()?.max(0) as usize).min(crate::constants::active_signals() - 1);
                mode.sense_type = r.read_i32()?.clamp(0, 5) as u8;
                mode.secretion_type = r.read_i32()?.clamp(0, 14) as u8;
                for k in 0..4 {
                    mode.neuro_outputs[k].channel = r.read_i32()?.clamp(0, crate::constants::active_signals().saturating_sub(1) as i32) as u8;
                }
            }
            if mode_start + 277 <= mode_end {
                r.pos = mode_start + 257;
                mode.sense_amount = finite_clamp(r.read_f32()? as f64, -60.0, 60.0, 20.0);
                mode.sense_color[0] = finite_clamp_f32(r.read_f32()?, 0.0, 1.0, 0.5);
                mode.sense_color[1] = finite_clamp_f32(r.read_f32()?, 0.0, 1.0, 0.5);
                mode.sense_color[2] = finite_clamp_f32(r.read_f32()?, 0.0, 1.0, 0.5);
                mode.sense_threshold = finite_clamp(r.read_f32()? as f64, 0.0, 3.0_f64.sqrt(), 1.0);
            }
        } else {
            // 11 Ãƒâ€” 16-byte programmable `SignalParam` / `SignalOutput` entries
            let mut sigs = [SignalParam::default(); 11];
            for slot in &mut sigs {
                if r.pos + 16 <= mode_end {
                    *slot = read_signal_param(&mut r)?;
                }
            }
            apply_mode_signals(&mut mode, &sigs);

            if u_first {
                // Android Cell Lab (`dig3.substrate` v23, `balansnolip` v24): 11 ints (`Gene.u`) then 7 floats (`Gene.v`)
                if r.pos + 44 <= mode_end {
                    read_mode_int_values(&mut r, &mut mode)?;
                }
                if r.pos + 28 <= mode_end {
                    read_mode_float_values(&mut r, &mut mode)?;
                }
            } else {
                // Legacy app-saved `.genome` / `CLRS` layout: 7 floats (`Gene.v`) then 11 ints (`Gene.u`)
                if r.pos + 28 <= mode_end {
                    read_mode_float_values(&mut r, &mut mode)?;
                }
                if r.pos + 44 <= mode_end {
                    read_mode_int_values(&mut r, &mut mode)?;
                }
            }
        }

        mode.active = is_initial;
        genome.modes[m_idx] = mode;
    }

    genome.initial_mode = found_initial.unwrap_or(0);
    let mut visited = [false; MAX_MODES];
    let mut stack = vec![genome.initial_mode];
    while let Some(mi) = stack.pop() {
        if mi >= MAX_MODES || visited[mi] {
            continue;
        }
        visited[mi] = true;
        genome.modes[mi].active = true;
        let m = genome.modes[mi];
        stack.push(m.child1_mode);
        stack.push(m.child2_mode);
        if m.cell_type == CellType::Virocyte || m.cell_type == CellType::Gamete {
            stack.push(m.copy_from_mode);
        } else if m.cell_type == CellType::Stemocyte {
            stack.push(m.stem_path1_mode);
            stack.push(m.stem_path2_mode);
        }
    }
    Ok(genome)
}

fn decode_genome_payload(payload: &[u8]) -> Result<Genome, String> {
    decode_genome_payload_with_layout(payload, crate::constants::VANILLA_MODES, None)
}

fn genome_uses_extended_modes(genome: &Genome) -> bool {
    let vm = crate::constants::VANILLA_MODES;
    if genome.initial_mode >= vm {
        return true;
    }
    for m_idx in 0..MAX_MODES {
        let m = &genome.modes[m_idx];
        if m_idx >= vm && m.active {
            return true;
        }
        if m.active
            && (m.child1_mode >= vm
                || m.child2_mode >= vm
                || m.copy_from_mode >= vm
                || m.gamete_comp_mode >= vm
                || m.stem_path1_mode >= vm
                || m.stem_path2_mode >= vm)
        {
            return true;
        }
    }
    false
}

fn encode_clx1_genome(genome: &Genome) -> Vec<u8> {
    let mut w = ByteWriter::with_capacity(14 + MAX_MODES * GENOME_MODE_SIZE_V95);
    w.buf.extend_from_slice(b"CLX1");
    w.buf.extend_from_slice(&1u16.to_le_bytes()); // version
    w.buf.extend_from_slice(&(MAX_MODES as u16).to_le_bytes());
    w.buf.extend_from_slice(&(crate::constants::MAX_SIGNALS as u16).to_le_bytes());
    w.write_i32(GENOME_VERSION_V95);
    let init_mode = genome.initial_mode.min(MAX_MODES - 1);
    for m_idx in 0..MAX_MODES {
        let m = &genome.modes[m_idx];
        write_mode_basic_and_signals(&mut w, m, m_idx, init_mode, GENOME_VERSION_V95);
        write_mode_int_values(&mut w, m);
        write_mode_float_values(&mut w, m);
    }
    w.buf
}

fn decode_clx1_genome(raw: &[u8]) -> Result<Genome, String> {
    if raw.len() < 14 {
        return Err("CLX1 genome file is too short".to_string());
    }
    let _ver = u16::from_le_bytes([raw[4], raw[5]]);
    let mode_count = u16::from_le_bytes([raw[6], raw[7]]) as usize;
    if mode_count > crate::constants::VANILLA_MODES && !crate::constants::extended_limits_enabled() {
        crate::constants::set_extended_limits_enabled(true);
    }
    let payload = &raw[10..];
    decode_genome_payload_with_layout(payload, mode_count, Some(true))
}

pub fn load_android_genome(path: &Path) -> Result<Genome, String> {
    let raw = fs::read(path).map_err(|e| format!("Failed to read genome file: {}", e))?;
    if raw.starts_with(b"CLX1") {
        return decode_clx1_genome(&raw);
    }
    let payload = unwrap_java_object_stream(&raw)?;
    decode_genome_payload(&payload)
}

pub fn save_android_genome(path: &Path, genome: &Genome) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create directory: {}", e))?;
        }
    }
    if genome_uses_extended_modes(genome) {
        let clx = encode_clx1_genome(genome);
        return fs::write(path, clx).map_err(|e| format!("Failed to write CLX1 genome file: {}", e));
    }
    let payload = encode_genome_payload(genome);
    let framed = wrap_java_object_stream(&payload);
    fs::write(path, framed).map_err(|e| format!("Failed to write genome file: {}", e))
}

/// Scans `dir` for `*.genome` files on startup and returns valid `GeneBankEntry` records.
pub fn load_saved_genomes_from_dir(dir: &Path) -> Vec<GeneBankEntry> {
    let mut entries = Vec::new();
    let Ok(rd) = fs::read_dir(dir) else {
        return entries;
    };
    let mut paths: Vec<_> = rd
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|s| s.to_str())
                    .map(|ext| ext.eq_ignore_ascii_case("genome"))
                    .unwrap_or(false)
        })
        .collect();
    paths.sort();

    for path in paths {
        if let Ok(genome) = load_android_genome(&path) {
            let name = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("Imported Genome")
                .to_string();
            entries.push(GeneBankEntry {
                name,
                summary: "Saved .genome file (saves/genomes)",
                genome,
            });
        }
    }
    entries
}

/// Encodes `world` into an authentic Android Cell Lab `cw_ver = 23, env_ver = 23` `.substrate`
/// binary (`dig3.substrate` / `nervous2.substrate` layout):
/// - Outer Java `ObjectOutputStream`: `AC ED 00 05 77 C7` + strictly 199-byte `Environment` v23 header
///   (no Rust-only fields such as `climate_era_hours` or drift state).
/// - All parameters clamped strictly inside original Android Cell Lab UI slider limits (`dish_radius`
///   in `0.25..=4.0`, `max_cells` in `10..=2500`, `max_foods` in `0..=10000`, etc.) with finite checks.
/// - Inner RFC-1952 GZIP stream (`1F 8B 08 00 ...`): Java `ObjectOutputStream` (`0x7A` 1024-byte blocks /
///   `0x77` short tail) wrapping `cell_count` Ãƒâ€” 13,734-byte `Cell` records (`link_slots=20`,
///   `link_size=45`, `pre_pad=17`, `mode_count=40`, `mode_ver=23`, `u`-first 315-byte modes,
///   117-byte cell tail), followed by `food_count: i32` and `food_count` Ãƒâ€” 12-byte pellets `(x, y, mass)`.
pub fn encode_android_v23_substrate(world: &World) -> Result<Vec<u8>, String> {
    let cfg = &world.config;
    let dish_radius = finite_clamp(
        cfg.dish_radius,
        ANDROID_EXPORT_MIN_DISH_RADIUS,
        ANDROID_EXPORT_MAX_DISH_RADIUS,
        ANDROID_DEFAULT_DISH_RADIUS,
    );
    let max_cells = cfg.max_cells.clamp(10, ANDROID_EXPORT_MAX_CELLS);
    let max_foods = cfg.max_foods.clamp(0, ANDROID_EXPORT_MAX_FOODS);
    let export_cell_count = world.cells.len().min(max_cells);
    let nitrate_env = finite_clamp(cfg.nitrates, 0.0, 1.0, NITRATE_ENV);

    // 1. Outer 199-byte (`0xC7`) v23 header Ã¢â‚¬â€ zero Rust-only fields written
    let mut hdr = ByteWriter::with_capacity(ANDROID_SUBSTRATE_HEADER_LEN_V23);
    hdr.write_i32(ANDROID_SUBSTRATE_V23); // 0..4: cw_ver = 23
    hdr.write_f64(finite_clamp(world.time, 0.0, 1e9, 0.0)); // 4..12: saved_time
    hdr.write_i32(export_cell_count as i32); // 12..16: cell_count (<= max_cells <= 2500)
    hdr.write_i32(ANDROID_SUBSTRATE_V23); // 16..20: env_ver = 23

    // 8 environment f64 doubles (20..84)
    hdr.write_f64(finite_clamp(cfg.nutrient_rate, 0.0, 15.0, 0.0)); // 20..28
    hdr.write_f64(finite_clamp(cfg.nutrient_size, 0.02, 1.15, FOOD_MASS)); // 28..36
    hdr.write_f64(finite_clamp(cfg.radiation, 0.0, 0.09, 0.0)); // 36..44
    hdr.write_f64(finite_clamp(cfg.light_amount, 0.0, 2.0, 0.0)); // 44..52
    hdr.write_f64(finite_clamp(cfg.light_dir_change, 0.0, 1.0, 0.0)); // 52..60
    hdr.write_f64(finite_clamp(cfg.light_range, 0.1, 2.0, 0.72)); // 60..68
    hdr.write_f64(Cell::wrap_angle(-finite_clamp(
        cfg.sun_angle,
        -1e6,
        1e6,
        std::f64::consts::FRAC_PI_2,
    ))); // 68..76
    hdr.write_f64(finite_clamp(cfg.viscosity, 0.0, 150.0, VISCOSITY)); // 76..84

    // 18-item gene pool (84..106)
    hdr.write_i32(NUM_CELL_TYPES as i32); // 84..88: allowed_len = 18
    for i in 0..NUM_CELL_TYPES {
        hdr.write_bool(cfg.allowed_cell_types[i]);
    }

    // 93-byte v23 tail (106..199)
    hdr.write_bool(cfg.contaminate); // 106
    hdr.write_f64(finite_clamp(cfg.gravity, -1.0, 1.0, 0.0)); // 107..115
    hdr.write_f64(finite_clamp(cfg.density, -3.3, 3.3, 0.0)); // 115..123
    hdr.write_f64(finite_clamp(cfg.density_gradient, 0.0, 1.0, 0.0)); // 123..131
    hdr.write_bool(cfg.mobile_food); // 131
    hdr.write_f64(nitrate_env); // 132..140
    hdr.write_i32(max_cells as i32); // 140..144 (10..=2500)
    hdr.write_i32(max_foods as i32); // 144..148 (0..=10000)
    hdr.write_f64(dish_radius); // 148..156 (0.25..=4.0)
    hdr.write_f64(finite_clamp(cfg.dynamic_friction, 0.0, 8.0, 0.0)); // 156..164
    hdr.write_f64(finite_clamp(cfg.static_friction, 0.0, 8.0, 0.0)); // 164..172
    hdr.write_bool(world.only_point_mutations); // 172
    hdr.write_f32(finite_clamp(cfg.salinity, 0.0, 1.0, SALINITY) as f32); // 173..177
    hdr.write_bool(cfg.cell_aging); // 177
    hdr.write_f64(finite_clamp(cfg.nutrient_lumpiness, 0.0, 100.0, 0.0)); // 178..186
    hdr.write_f64(finite_clamp(cfg.nutrient_lump_size, 0.01, 0.20, 0.03)); // 186..194
    hdr.write_bool(!cfg.kill_at_edge); // 194 (Android stores true = walls bounce / tolerate edge)
    hdr.write_f32(finite_clamp(cfg.nutrient_coating, 0.0, 1.0, 0.0) as f32); // 195..199
    debug_assert_eq!(hdr.buf.len(), ANDROID_SUBSTRATE_HEADER_LEN_V23);

    // 2. Inner stream: 13,734 bytes per cell + 4-byte food_count + 12 bytes per food pellet
    const CELL_STRIDE_V23: usize = 96
        + ANDROID_LINK_SLOTS_V23 * ANDROID_LINK_SIZE_V23
        + 17
        + 4
        + MAX_MODES * GENOME_MODE_SIZE_V95
        + ANDROID_CELL_TAIL_LEN_V23;
    let mut inner = ByteWriter::with_capacity(
        export_cell_count * CELL_STRIDE_V23 + 4 + world.foods.len().min(max_foods) * 12,
    );
    let mut genome_cache: HashMap<usize, Vec<u8>> = HashMap::new();

    for (cell_idx, c) in world.cells.iter().take(export_cell_count).enumerate() {
        let cell_radius = finite_clamp(c.radius, MIN_R, MAX_R, MIN_R);
        let mut cx = finite_clamp(c.x, -dish_radius, dish_radius, 0.0);
        let mut cy = finite_clamp(c.y, -dish_radius, dish_radius, 0.0);
        let max_cell_r = (dish_radius - cell_radius).max(0.0);
        let d2 = cx * cx + cy * cy;
        if d2 > max_cell_r * max_cell_r && d2 > 1e-12 {
            let sc = max_cell_r / d2.sqrt();
            cx *= sc;
            cy *= sc;
        }
        let telomeres = if c.telomeres == -1 || (0..=1000).contains(&c.telomeres) {
            c.telomeres
        } else {
            -1
        };

        // 96-byte kinematics header
        inner.write_i32(ANDROID_SUBSTRATE_V23); // +0..+4
        inner.write_f64(cx); // +4..+12
        inner.write_f64(-cy); // +12..+20
        inner.write_f64(Cell::wrap_angle(-finite_clamp(c.angle, -1e6, 1e6, 0.0))); // +20..+28
        inner.write_f64(finite_clamp(c.tail_phase as f64, -1000.0, 1000.0, 0.0)); // +28..+36
        inner.write_f64(finite_clamp(c.vx, -50.0, 50.0, 0.0)); // +36..+44
        inner.write_f64(-finite_clamp(c.vy, -50.0, 50.0, 0.0)); // +44..+52
        inner.write_f64(0.0); // +52..+60: internal field (`_d6`)
        inner.write_f64(-finite_clamp(c.ang_vel, -50.0, 50.0, 0.0)); // +60..+68
        inner.write_f64(cell_radius); // +68..+76
        inner.write_f64(finite_clamp(c.body_mass(), MIN_MASS, MAX_MASS, DEFAULT_SPAWN_MASS)); // +76..+84
        inner.write_f64(finite_clamp(c.age, 0.0, 10_000.0, 0.1)); // +84..+92
        inner.write_i32(ANDROID_LINK_SLOTS_V23 as i32); // +92..+96: 20 fixed link slots

        // 20 Ãƒâ€” 45 = 900 bytes of adhesin link slots (compacting valid in-range links to the front)
        let mut written_links = 0usize;
        for b in 0..c.bond_count.min(MAX_BONDS) {
            if written_links >= ANDROID_LINK_SLOTS_V23 {
                break;
            }
            let bond = world.bonds[cell_idx][b];
            if (bond.partner as usize) < export_cell_count && bond.partner as usize != cell_idx {
                inner.write_i32(bond.partner as i32);
                inner.write_f64(Cell::wrap_angle(-finite_clamp(bond.angle1 as f64, -1e6, 1e6, 0.0)));
                inner.write_f64(Cell::wrap_angle(-finite_clamp(bond.angle2 as f64, -1e6, 1e6, 0.0)));
                inner.write_bool(bond.is_birth_bond);
                inner.write_bytes(&[0u8; 16]);
                inner.write_f32(finite_clamp_f32(
                    bond.stiffness,
                    0.0,
                    35.0,
                    ANDROID_DEFAULT_ADHESIN_STIFFNESS,
                ));
                inner.write_f32(finite_clamp_f32(bond.length_offset, 0.0, 0.01, 0.0));
                written_links += 1;
            }
        }
        for _ in written_links..ANDROID_LINK_SLOTS_V23 {
            inner.write_i32(-1);
            inner.write_f64(0.0);
            inner.write_f64(0.0);
            inner.write_bool(true); // matches empty slots in `dig3.substrate`
            inner.write_bytes(&[0u8; 24]);
        }

        // 17-byte pre-genome pad (`+996..+1013`)
        inner.write_i32(0); // +0..+4: cell state default
        inner.write_bool(c.mirror); // +4
        inner.write_f32(finite_clamp_f32(c.color[0], 0.0, 1.0, 0.85)); // +5..+9
        inner.write_f32(finite_clamp_f32(c.color[1], 0.0, 1.0, 0.35)); // +9..+13
        inner.write_f32(finite_clamp_f32(c.color[2], 0.0, 1.0, 0.35)); // +13..+17

        // 4 + 40 Ãƒâ€” 315 = 12,604-byte embedded v23 genome (`u` before `v`, cached by Arc pointer)
        let g_key = Arc::as_ptr(&c.genome) as usize;
        let g_bytes = genome_cache
            .entry(g_key)
            .or_insert_with(|| encode_android_genome_v23_payload(&c.genome));
        inner.write_bytes(g_bytes);

        // 117-byte cell tail (`+13617..+13734`)
        inner.write_i32(c.mode_idx.min(MAX_MODES - 1) as i32); // tail+0..+4
        inner.write_i32(1); // tail+4..+8: active flag (`1` in all 124/124 cells of `dig3.substrate`)
        inner.write_i32(0); // tail+8..+12: pad
        inner.write_f64(finite_clamp(c.signals[0], -1.0, 1.0, 0.0)); // tail+12..+20
        inner.write_f64(finite_clamp(c.signals[1], -1.0, 1.0, 0.0)); // tail+20..+28
        inner.write_f64(finite_clamp(c.signals[2], -1.0, 1.0, 0.0)); // tail+28..+36
        inner.write_f64(finite_clamp(c.nitrate, 0.0, 1.0, nitrate_env)); // tail+36..+44
        inner.write_bool(c.mirror); // tail+44..+45
        for k in 0..4usize {
            inner.write_f32(finite_clamp(c.signals[k], -1.0, 1.0, 0.0) as f32);
            inner.write_f32(finite_clamp(c.signal_targets[k], -20.0, 20.0, 0.0) as f32);
        } // tail+45..+77
        inner.write_f32(finite_clamp_f32(c.d_dna_damage, 0.0, 10.0, 0.0)); // tail+77..+81
        inner.write_f32(finite_clamp_f32(c.injury, 0.0, 10.0, 0.0)); // tail+81..+85
        inner.write_f32(finite_clamp_f32(c.myo_contract, -0.5, 0.5, 0.0)); // tail+85..+89
        inner.write_f32(finite_clamp_f32(c.myo_bend, -1.0, 1.0, 0.0)); // tail+89..+93
        inner.write_f32(finite_clamp_f32(c.myo_lift, -1.0, 1.0, 0.0)); // tail+93..+97
        let lipid_reserve = if c.cell_type == CellType::Lipocyte {
            finite_clamp(c.mass - c.body_mass(), 0.0, MAX_MASS * 5.0, 0.0) as f32
        } else {
            0.0
        };
        inner.write_f32(lipid_reserve); // tail+97..+101: Lipocyte reserve (`Cell.S`)
        inner.write_bytes(&[0u8; 4]); // tail+101..+105
        inner.write_i32(telomeres); // tail+105..+109 (`-1` for infinite)
        inner.write_f64(finite_clamp(c.lift, -1.0, 1.0, 0.0)); // tail+109..+117: Myocyte lift
    }

    // Trailing food pellets: finite, positive mass, inside clamped dish_radius, capped to max_foods (<= 10000)
    let dish_r2 = (dish_radius * dish_radius) as f32;
    let valid_foods: Vec<&Food> = world
        .foods
        .iter()
        .filter(|f| {
            f.x.is_finite()
                && f.y.is_finite()
                && f.mass.is_finite()
                && f.mass > 0.0
                && (f.x * f.x + f.y * f.y) < dish_r2
        })
        .take(max_foods)
        .collect();
    inner.write_i32(valid_foods.len() as i32);
    for f in valid_foods {
        inner.write_f32(f.x);
        inner.write_f32(-f.y);
        inner.write_f32(f.mass);
    }

    // 3. Wrap inner stream in Java ObjectOutputStream blocks and GZIP-compress it
    let inner_framed = wrap_java_object_stream(&inner.buf);
    let inner_gzip = compress_gzip(&inner_framed)?;

    // 4. Combine outer `AC ED 00 05 77 C7` header + inner GZIP stream
    let mut out =
        Vec::with_capacity(4 + 2 + ANDROID_SUBSTRATE_HEADER_LEN_V23 + inner_gzip.len());
    out.extend_from_slice(&JAVA_STREAM_MAGIC);
    out.push(TC_BLOCKDATA);
    out.push(hdr.buf.len() as u8);
    out.extend_from_slice(&hdr.buf);
    out.extend_from_slice(&inner_gzip);
    Ok(out)
}

pub fn save_android_substrate(path: &Path, world: &World) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create directory: {}", e))?;
        }
    }
    let encoded = encode_android_v23_substrate(world)?;
    fs::write(path, encoded).map_err(|e| format!("Failed to write substrate file: {}", e))
}

fn load_clrs_substrate(payload: &[u8], world: &mut World) -> Result<(), String> {
    let mut r = ByteReader::new(payload);
    let _version = r.read_i32()?;
    let mut cfg = SubstrateConfig::default();
    cfg.dish_radius = finite_clamp(
        r.read_f32()? as f64,
        0.25 * DISH_RADIUS,
        10.0 * DISH_RADIUS,
        DISH_RADIUS,
    );
    cfg.viscosity = finite_clamp(r.read_f32()? as f64, 0.0, 150.0, VISCOSITY);
    cfg.gravity = finite_clamp(r.read_f32()? as f64, -1.0, 1.0, GRAVITY);
    cfg.density = finite_clamp(r.read_f32()? as f64, -3.3, 3.3, 0.0);
    cfg.density_gradient = finite_clamp(r.read_f32()? as f64, 0.0, 1.0, 0.0);
    cfg.nutrient_rate = finite_clamp(r.read_f32()? as f64, 0.0, 15.0, FOOD_SPAWN_RATE);
    cfg.nutrient_size = finite_clamp(r.read_f32()? as f64, 0.02, 1.15, FOOD_MASS);
    cfg.nutrient_lumpiness = finite_clamp(r.read_f32()? as f64, 0.0, 100.0, 0.0);
    cfg.nutrient_lump_size = finite_clamp(r.read_f32()? as f64, 0.01, 0.20, 0.03);
    cfg.nutrient_coating = finite_clamp(r.read_f32()? as f64, 0.0, 1.0, 0.0);
    cfg.light_amount = finite_clamp(r.read_f32()? as f64, 0.0, 2.0, 0.0);
    cfg.light_range = finite_clamp(r.read_f32()? as f64, 0.1, 2.0, 0.72);
    cfg.light_dir_change = finite_clamp(r.read_f32()? as f64, 0.0, 1.0, 0.0);
    cfg.sun_angle = finite_clamp(
        r.read_f32()? as f64,
        -std::f64::consts::PI,
        std::f64::consts::PI,
        std::f64::consts::FRAC_PI_2,
    );
    cfg.salinity = finite_clamp(r.read_f32()? as f64, 0.0, 1.0, SALINITY);
    cfg.nitrates = finite_clamp(r.read_f32()? as f64, 0.0, 1.0, NITRATE_ENV);
    cfg.radiation = finite_clamp(r.read_f32()? as f64, 0.0, 0.09, 0.0);
    cfg.static_friction = finite_clamp(r.read_f32()? as f64, 0.0, 8.0, 0.0);
    cfg.dynamic_friction = finite_clamp(r.read_f32()? as f64, 0.0, 8.0, 0.0);
    cfg.max_cells = r.read_i32()?.clamp(10, 100_000) as usize;
    cfg.max_foods = r.read_i32()?.clamp(0, 100_000) as usize;
    cfg.climate_era_hours = r.read_i32()?.max(0) as u32;
    let allowed_mask = r.read_u32()?;
    for i in 0..NUM_CELL_TYPES {
        cfg.allowed_cell_types[i] = (allowed_mask & (1u32 << i)) != 0;
    }
    let flags = r.read_u8()?;
    cfg.kill_at_edge = (flags & 1) != 0;
    cfg.cell_aging = (flags & 2) != 0;
    cfg.mobile_food = (flags & 4) != 0;
    cfg.contaminate = (flags & 8) != 0;
    cfg.safe_env_drift = (flags & 16) != 0;
    let only_point = (flags & 32) != 0;
    let saved_time = finite_clamp(r.read_f64()?, 0.0, 1e9, 0.0);

    r.pos = SUBSTRATE_HEADER_LEN;
    world.reset_plate(cfg, 0, false);
    world.only_point_mutations = only_point;
    world.time = saved_time;

    if r.remaining() >= 4 {
        let g_count = r.read_u32()? as usize;
        let mut genomes: Vec<Arc<Genome>> = Vec::with_capacity(g_count.min(4096));
        for _ in 0..g_count {
            let gl = r.read_u32()? as usize;
            let gbytes = r.read_bytes(gl)?;
            genomes.push(Arc::new(decode_genome_payload(gbytes)?));
        }

        let f_count = (r.read_u32()? as usize).min(cfg.max_foods);
        for _ in 0..f_count {
            let x = r.read_f32()?;
            let y = r.read_f32()?;
            let mass = r.read_f32()?;
            let vx = r.read_f32()?;
            let vy = r.read_f32()?;
            let toxicity = r.read_f32()?;
            let coating = r.read_f32()?;
            if x.is_finite() && y.is_finite() && mass.is_finite() && mass > 0.0 {
                world.foods.push(Food {
                    x,
                    y,
                    mass,
                    vx: if vx.is_finite() { vx } else { 0.0 },
                    vy: if vy.is_finite() { vy } else { 0.0 },
                    toxicity: finite_clamp_f32(toxicity, 0.0, 1.0, 0.0),
                    coating: finite_clamp_f32(coating, 0.0, 1.0, 0.0),
                });
            }
        }

        let c_count = (r.read_u32()? as usize).min(cfg.max_cells);
        let max_r = (cfg.dish_radius * 0.999).max(0.01);
        for _ in 0..c_count {
            let mut x = r.read_f64()?;
            let mut y = r.read_f64()?;
            let vx = r.read_f64()?;
            let vy = r.read_f64()?;
            let angle = r.read_f64()?;
            let ang_vel = r.read_f64()?;
            let radius = r.read_f64()?;
            let mass = r.read_f64()?;
            let nitrate = r.read_f64()?;
            let age = r.read_f64()?;
            let mut signals = [0.0f64; 4];
            for s in &mut signals {
                *s = finite_clamp(r.read_f32()? as f64, -1.0, 1.0, 0.0);
            }
            let dna_damage = finite_clamp_f32(r.read_f32()?, 0.0, 10.0, 0.0);
            let injury = finite_clamp_f32(r.read_f32()?, 0.0, 10.0, 0.0);
            let tail_phase = finite_clamp_f32(r.read_f32()?, -1000.0, 1000.0, 0.0);
            let telomeres = r.read_i32()?;
            let g_idx = r.read_u32()? as usize;
            let mode_idx = (r.read_u16()? as usize).min(MAX_MODES - 1);
            let mirror = r.read_bool()?;

            if !x.is_finite() || !y.is_finite() {
                continue;
            }
            let d2 = x * x + y * y;
            if d2 >= max_r * max_r {
                let sc = max_r / d2.sqrt().max(1e-6);
                x *= sc;
                y *= sc;
            }
            let genome = genomes
                .get(g_idx)
                .cloned()
                .unwrap_or_else(|| Arc::clone(&world.working_genome));
            if world.spawn_genome_cell(x, y, angle, Arc::clone(&genome), mass.max(MIN_MASS)) {
                if let Some(cell) = world.cells.last_mut() {
                    let m = &genome.modes[mode_idx];
                    cell.vx = finite_clamp(vx, -50.0, 50.0, 0.0);
                    cell.vy = finite_clamp(vy, -50.0, 50.0, 0.0);
                    cell.ang_vel = finite_clamp(ang_vel, -50.0, 50.0, 0.0);
                    cell.mode_idx = mode_idx;
                    cell.cell_type = m.cell_type;
                    cell.color = m.color;
                    cell.swim_force_cache = m.swim_force;
                    cell.radius = finite_clamp(radius, MIN_R, MAX_R, MIN_R);
                    cell.mass = finite_clamp(mass, MIN_MASS, cell.max_mass(), DEFAULT_SPAWN_MASS);
                    cell.nitrate = finite_clamp(nitrate, 0.0, 1.0, NITRATE_ENV);
                    cell.age = finite_clamp(age, 0.0, 1e9, 0.1);
                    cell.signals = signals;
                    cell.dna_damage = dna_damage;
                    cell.injury = injury;
                    cell.tail_phase = tail_phase;
                    cell.telomeres = telomeres;
                    cell.mirror = mirror;
                }
            }
        }

        if r.remaining() >= 4 {
            let b_count = r.read_u32()? as usize;
            let n_cells = world.cells.len();
            for _ in 0..b_count {
                if r.remaining() < 33 {
                    break;
                }
                let a = r.read_u32()? as usize;
                let b = r.read_u32()? as usize;
                let is_birth_bond = r.read_bool()?;
                let angle1 = finite_clamp(r.read_f64()?, -1e6, 1e6, 0.0);
                let angle2 = finite_clamp(r.read_f64()?, -1e6, 1e6, 0.0);
                let stiffness = finite_clamp_f32(r.read_f32()?, 0.0, 35.0, 15.0);
                let length_offset = finite_clamp_f32(r.read_f32()?, 0.0, 0.01, 0.0);
                if a < n_cells
                    && b < n_cells
                    && a != b
                    && world.cells[a].bond_count < MAX_BONDS
                    && world.cells[b].bond_count < MAX_BONDS
                    && !world.cells[a].has_partner(&world.bonds[a], b)
                {
                    let sa = world.cells[a].bond_count;
                    world.bonds[a][sa] = AdhesinBond { partner: b as u32, is_birth_bond, angle1: Cell::wrap_angle(angle1) as f32, angle2: Cell::wrap_angle(angle2) as f32, stiffness, length_offset };
                    world.cells[a].bond_count = sa + 1;
                    let sb = world.cells[b].bond_count;
                    world.bonds[b][sb] = AdhesinBond { partner: a as u32, is_birth_bond, angle1: Cell::wrap_angle(angle2) as f32, angle2: Cell::wrap_angle(angle1) as f32, stiffness, length_offset };
                    world.cells[b].bond_count = sb + 1;
                }
            }
        }
    }

    world.drift_anchor = Some(world.config);
    Ok(())
}

/// Reads Android `allowed_cell_types` supporting both length-prefixed arrays
/// (`10` in `level1`/`level5`, `16` in `balans2`/`file26`, `18` in `dig3`/`nervous2`/`balansnolip`)
/// and unprefixed 10-boolean arrays found in early `cw_ver < 10` files (e.g. `amoeba.substrate`,
/// where the first 4 bytes decode as `0x01010101 = 16843009`).
fn read_allowed_cell_types(
    r: &mut ByteReader<'_>,
    cfg: &mut SubstrateConfig,
) -> Result<(), String> {
    if r.remaining() < 4 {
        return Err("Truncated allowed_cell_types header".to_string());
    }
    let p = r.pos;
    let b0 = r.buf[p];
    let b1 = r.buf[p + 1];
    let b2 = r.buf[p + 2];
    let b3 = r.buf[p + 3];
    let candidate_len = i32::from_be_bytes([b0, b1, b2, b3]);

    let all_bool_10 = r.remaining() >= 10 && r.buf[p..p + 10].iter().all(|&x| x <= 1);
    let is_raw_10_bools = all_bool_10 && (b0 <= 1 && b1 <= 1 && b2 <= 1 && b3 <= 1) && {
        if candidate_len == 0 || candidate_len == 1 {
            true
        } else {
            !(b0 == 0 && b1 == 0 && b2 == 0 && (2..=64).contains(&candidate_len))
        }
    };

    let allowed_len = if is_raw_10_bools {
        10usize
    } else if b0 == 0 && b1 == 0 && b2 == 0 && (0..=64).contains(&candidate_len) {
        let len = r.read_i32()? as usize;
        if len > r.remaining() {
            return Err(format!("Truncated allowed_cell_types array (len={})", len));
        }
        len
    } else if all_bool_10 {
        10usize
    } else {
        return Err(format!("Invalid allowed_cell_types length: {}", candidate_len));
    };

    let mut allowed = [false; NUM_CELL_TYPES];
    let mut any_allowed = false;
    for i in 0..allowed_len {
        let ok = r.read_bool()?;
        if i < NUM_CELL_TYPES {
            allowed[i] = ok;
            any_allowed |= ok;
        }
    }
    if any_allowed {
        cfg.allowed_cell_types = allowed;
    }
    Ok(())
}

fn mode_header_looks_valid(
    buf: &[u8],
    off: usize,
    expected_ver: i32,
    mode_count: usize,
) -> bool {
    if off + 67 > buf.len() {
        return false;
    }
    let Some(ver) = peek_i32(buf, off) else {
        return false;
    };
    if ver != expected_ver {
        return false;
    }
    let (Some(r), Some(g), Some(b), Some(sm), Some(sr)) = (
        peek_f32(buf, off + 4),
        peek_f32(buf, off + 8),
        peek_f32(buf, off + 12),
        peek_f32(buf, off + 16),
        peek_f32(buf, off + 20),
    ) else {
        return false;
    };
    if !r.is_finite()
        || !g.is_finite()
        || !b.is_finite()
        || !sm.is_finite()
        || !sr.is_finite()
        || !(0.0..=1.0).contains(&r)
        || !(0.0..=1.0).contains(&g)
        || !(0.0..=1.0).contains(&b)
        || !(0.04..=0.50).contains(&sm)
        || !(0.0..=1.0).contains(&sr)
    {
        return false;
    }
    let (Some(c1), Some(c2), Some(ct)) = (
        peek_i32(buf, off + 40),
        peek_i32(buf, off + 44),
        peek_i32(buf, off + 51),
    ) else {
        return false;
    };
    let mode_limit = mode_count.max(MAX_MODES) as i32;
    if !(0..mode_limit).contains(&c1)
        || !(0..mode_limit).contains(&c2)
        || !(0..=32).contains(&ct)
    {
        return false;
    }
    if buf[off + 48] > 1
        || buf[off + 49] > 1
        || buf[off + 50] > 1
        || buf[off + 59] > 1
        || buf[off + 60] > 1
        || buf[off + 61] > 1
        || buf[off + 62] > 1
    {
        return false;
    }
    true
}

fn cell_kinematics_valid(body: &[u8], off: usize) -> Option<(i32, usize)> {
    let cv = peek_i32(body, off)?;
    if !(1..=1000).contains(&cv) {
        return None;
    }
    let (Some(x), Some(y), Some(ang), Some(rad), Some(mass), Some(age), Some(ls)) = (
        peek_f64(body, off + 4),
        peek_f64(body, off + 12),
        peek_f64(body, off + 20),
        peek_f64(body, off + 68),
        peek_f64(body, off + 76),
        peek_f64(body, off + 84),
        peek_i32(body, off + 92),
    ) else {
        return None;
    };
    if !(0..=(ANDROID_MAX_LINK_SLOTS as i32)).contains(&ls)
        || !x.is_finite()
        || !y.is_finite()
        || !ang.is_finite()
        || !rad.is_finite()
        || !mass.is_finite()
        || !age.is_finite()
        || x.abs() > 20.0
        || y.abs() > 20.0
        || !(0.0..=0.25).contains(&rad)
        || !(0.0..=20.0).contains(&mass)
        || !(0.0..=1e9).contains(&age)
    {
        return None;
    }
    Some((cv, ls as usize))
}

fn link_slots_look_valid(
    body: &[u8],
    links_start: usize,
    link_slots: usize,
    link_size: usize,
    expected_cells: usize,
) -> bool {
    let max_partner = (expected_cells as i32).saturating_add(64);
    for s in 0..link_slots {
        let Some(so) = s.checked_mul(link_size).and_then(|d| links_start.checked_add(d)) else {
            return false;
        };
        if so + link_size > body.len() {
            return false;
        }
        let Some(pj) = peek_i32(body, so) else {
            return false;
        };
        if pj != -1 {
            if !(0..max_partner).contains(&pj) {
                return false;
            }
            let (Some(a1), Some(a2)) = (peek_f64(body, so + 4), peek_f64(body, so + 12)) else {
                return false;
            };
            if !a1.is_finite() || !a2.is_finite() || a1.abs() > 100.0 || a2.abs() > 100.0 {
                return false;
            }
            if link_size >= 21 && body[so + 20] > 1 {
                return false;
            }
        }
    }
    true
}

/// Detects the exact binary `Cell` record layout at runtime:
/// - Fast path: verified `v23`/`v24` layout (`link_size=45, pre_pad=17, mode_size=315, tail_len=117, u_first=true`)
///   at `start_off = 0` (`dig3`, `nervous2`) or `start_off = 4` (`balansnolip`).
/// - General probe: handles `cw_ver = 13` (`balans2`: `link_size=41, pre_pad=17, mode_count=20, mode_size=277`)
///   and other versions by validating 3 consecutive mode headers, link slots, and `cell_1`/`cell_2` offsets.
fn detect_android_cell_layout(body: &[u8], expected_cells: usize) -> Option<AndroidCellLayout> {
    // 1. Fast path for verified v23 / v24 layout
    for start_off in [0usize, 4usize] {
        let Some((cv, ls)) = cell_kinematics_valid(body, start_off) else {
            continue;
        };
        let Some(links_bytes) = ls.checked_mul(ANDROID_LINK_SIZE_V23) else {
            continue;
        };
        let Some(g_off) = start_off
            .checked_add(96)
            .and_then(|v| v.checked_add(links_bytes))
            .and_then(|v| v.checked_add(17))
        else {
            continue;
        };
        let Some(mc_i32) = peek_i32(body, g_off) else {
            continue;
        };
        if !(1..=(ANDROID_MAX_GENOME_MODES as i32)).contains(&mc_i32) {
            continue;
        }
        let mc = mc_i32 as usize;
        let Some(modes_bytes) = mc.checked_mul(GENOME_MODE_SIZE_V95) else {
            continue;
        };
        let Some(tail_start) = g_off.checked_add(4).and_then(|v| v.checked_add(modes_bytes)) else {
            continue;
        };
        if tail_start + ANDROID_CELL_TAIL_LEN_V23 > body.len() {
            continue;
        }
        let modes_ok = (0..mc.min(3))
            .all(|k| mode_header_looks_valid(body, g_off + 4 + k * GENOME_MODE_SIZE_V95, cv, mc));
        if !modes_ok {
            continue;
        }
        if expected_cells >= 2 {
            let c1 = tail_start + ANDROID_CELL_TAIL_LEN_V23;
            if c1 + 96 <= body.len() {
                let Some((cv1, ls1)) = cell_kinematics_valid(body, c1) else {
                    continue;
                };
                if cv1 != cv || ls1 != ls {
                    continue;
                }
            }
        }
        return Some(AndroidCellLayout {
            start_off,
            link_size: ANDROID_LINK_SIZE_V23,
            pre_pad: 17,
            mode_size: GENOME_MODE_SIZE_V95,
            tail_len: ANDROID_CELL_TAIL_LEN_V23,
            u_first: true,
        });
    }

    // 2. General structural probe (prioritizing verified v13 `link_size=41, mode_size=277`)
    const PRIORITY_LINKS: [usize; 14] = [45, 41, 44, 40, 37, 36, 33, 32, 29, 28, 25, 24, 21, 20];
    let mut link_candidates = Vec::with_capacity(41);
    link_candidates.extend_from_slice(&PRIORITY_LINKS);
    for k in 20..=60usize {
        if !PRIORITY_LINKS.contains(&k) {
            link_candidates.push(k);
        }
    }

    for start_off in [0usize, 4, 8, 12, 16] {
        let Some((cv, ls)) = cell_kinematics_valid(body, start_off) else {
            continue;
        };
        for &link_size in &link_candidates {
            let Some(links_bytes) = ls.checked_mul(link_size) else {
                continue;
            };
            let Some(links_end) = start_off
                .checked_add(96)
                .and_then(|v| v.checked_add(links_bytes))
            else {
                continue;
            };
            if links_end + 25 > body.len() {
                continue;
            }
            if !link_slots_look_valid(body, start_off + 96, ls, link_size, expected_cells) {
                continue;
            }
            for pre_pad in [17usize, 13, 21, 9, 5] {
                let g_off = links_end + pre_pad;
                let Some(mc_i32) = peek_i32(body, g_off) else {
                    continue;
                };
                if !(1..=(ANDROID_MAX_GENOME_MODES as i32)).contains(&mc_i32) {
                    continue;
                }
                let mc = mc_i32 as usize;
                for mode_size in [GENOME_MODE_SIZE_V95, GENOME_MODE_SIZE_V13] {
                    let Some(modes_bytes) = mc.checked_mul(mode_size) else {
                        continue;
                    };
                    let Some(tail_start) =
                        g_off.checked_add(4).and_then(|v| v.checked_add(modes_bytes))
                    else {
                        continue;
                    };
                    if tail_start > body.len() {
                        continue;
                    }
                    let modes_ok = (0..mc.min(3))
                        .all(|k| mode_header_looks_valid(body, g_off + 4 + k * mode_size, cv, mc));
                    if !modes_ok {
                        continue;
                    }
                    let u_first = if mode_size == GENOME_MODE_SIZE_V95 {
                        detect_genome_u_first(&body[g_off..tail_start], mode_size)
                    } else {
                        false
                    };
                    if expected_cells == 1 {
                        let tail_len = (body.len() - tail_start).min(ANDROID_CELL_TAIL_LEN_V23);
                        return Some(AndroidCellLayout {
                            start_off,
                            link_size,
                            pre_pad,
                            mode_size,
                            tail_len,
                            u_first,
                        });
                    }
                    for tail_len in 0..=256usize {
                        let c1 = tail_start + tail_len;
                        if c1 + 96 > body.len() {
                            break;
                        }
                        let Some((cv1, ls1)) = cell_kinematics_valid(body, c1) else {
                            continue;
                        };
                        if cv1 != cv || ls1 != ls {
                            continue;
                        }
                        let stride = c1 - start_off;
                        if expected_cells >= 3 && c1 + stride + 96 <= body.len() {
                            let c2 = c1 + stride;
                            let Some((cv2, ls2)) = cell_kinematics_valid(body, c2) else {
                                continue;
                            };
                            if cv2 != cv || ls2 != ls {
                                continue;
                            }
                        }
                        return Some(AndroidCellLayout {
                            start_off,
                            link_size,
                            pre_pad,
                            mode_size,
                            tail_len,
                            u_first,
                        });
                    }
                }
            }
        }
    }
    None
}

fn find_and_load_embedded_genome(slices: &[&[u8]], world: &mut World) -> bool {
    let g_len_40 = 4 + crate::constants::VANILLA_MODES * GENOME_MODE_SIZE_V95;
    let marker_v95: [u8; 8] = [0x00, 0x00, 0x00, 0x5F, 0x00, 0x00, 0x00, 0x5F];
    for buf in slices {
        if buf.len() >= g_len_40 {
            if let Some(off) = buf
                .windows(marker_v95.len())
                .position(|w| w == marker_v95)
                .filter(|&o| o + g_len_40 <= buf.len())
            {
                if let Ok(genome) = decode_genome_payload(&buf[off..off + g_len_40]) {
                    world.load_working_genome(Arc::new(genome));
                    return true;
                }
            }
        }
    }
    for (mc, ms) in [
        (crate::constants::VANILLA_MODES, GENOME_MODE_SIZE_V95),
        (20usize, GENOME_MODE_SIZE_V13),
    ] {
        let g_len = 4 + mc * ms;
        let marker_mc = (mc as i32).to_be_bytes();
        for buf in slices {
            if buf.len() < g_len {
                continue;
            }
            let mut search_from = 0usize;
            while search_from + g_len <= buf.len() {
                let Some(rel) = buf[search_from..buf.len() - g_len + 4]
                    .windows(4)
                    .position(|w| w == marker_mc)
                else {
                    break;
                };
                let off = search_from + rel;
                if let Some(m0_ver) = peek_i32(buf, off + 4) {
                    if (1..=1000).contains(&m0_ver)
                        && mode_header_looks_valid(buf, off + 4, m0_ver, mc)
                        && mode_header_looks_valid(buf, off + 4 + ms, m0_ver, mc)
                    {
                        if let Ok(genome) =
                            decode_genome_payload_with_layout(&buf[off..off + g_len], mc, None)
                        {
                            world.load_working_genome(Arc::new(genome));
                            return true;
                        }
                    }
                }
                search_from = off + 4;
            }
        }
    }
    false
}

/// Parses populated Android Cell Lab `Cell`, `Link` (`AdhesinBond`), and embedded genome records
/// across `cw_ver = 13` (`balans2.substrate`: `link_size=41, mode_size=277`), `cw_ver = 23`
/// (`dig3.substrate`, `nervous2.substrate`: `link_size=45, mode_size=315, tail_len=117`), and
/// `cw_ver = 24` (`balansnolip.substrate`: same layout with leading 4-byte offset).
///
/// Deduplicates identical `Arc<Genome>` instances by raw byte slice and returns
/// `(spawned_count, parsed_all_cells)`.
fn load_android_cells_and_links(
    body: &[u8],
    body_reader: &mut ByteReader<'_>,
    expected_cells: usize,
    cfg: &SubstrateConfig,
    world: &mut World,
) -> (usize, bool) {
    let Some(layout) = detect_android_cell_layout(&body[body_reader.pos..], expected_cells) else {
        return (0, false);
    };
    body_reader.pos += layout.start_off;

    let max_r = (cfg.dish_radius * 0.999).max(0.01);
    let mut genome_cache: HashMap<&[u8], Arc<Genome>> = HashMap::new();
    let mut first_genome: Option<Arc<Genome>> = None;
    let mut raw_to_world: HashMap<usize, usize> = HashMap::with_capacity(expected_cells.min(4096));
    let mut pending_links: Vec<PendingAndroidLink> = Vec::new();
    let mut spawned = 0usize;
    let mut parsed_all = true;

    for raw_idx in 0..expected_cells {
        let cell_start = body_reader.pos;
        if body_reader.remaining() < 96 {
            parsed_all = false;
            break;
        }

        let Some((_cell_ver, link_slots)) = cell_kinematics_valid(body, cell_start) else {
            body_reader.pos = cell_start;
            parsed_all = false;
            break;
        };

        let (Ok(_cv), Ok(mut x), Ok(mut y), Ok(angle), Ok(spin_phase), Ok(vx), Ok(vy), Ok(_d6), Ok(ang_vel), Ok(radius), Ok(mass), Ok(age), Ok(_ls)) = (
            body_reader.read_i32(),
            body_reader.read_f64(),
            body_reader.read_f64(),
            body_reader.read_f64(),
            body_reader.read_f64(),
            body_reader.read_f64(),
            body_reader.read_f64(),
            body_reader.read_f64(),
            body_reader.read_f64(),
            body_reader.read_f64(),
            body_reader.read_f64(),
            body_reader.read_f64(),
            body_reader.read_i32(),
        ) else {
            body_reader.pos = cell_start;
            parsed_all = false;
            break;
        };

        let Some(links_bytes) = link_slots.checked_mul(layout.link_size) else {
            body_reader.pos = cell_start;
            parsed_all = false;
            break;
        };
        let Some(after_links_needed) = links_bytes
            .checked_add(layout.pre_pad)
            .and_then(|v| v.checked_add(4))
        else {
            body_reader.pos = cell_start;
            parsed_all = false;
            break;
        };
        if body_reader.remaining() < after_links_needed {
            body_reader.pos = cell_start;
            parsed_all = false;
            break;
        }

        let mut cell_links: Vec<(usize, bool, f64, f64, Option<(f32, f32)>)> = Vec::new();
        let links_ok = (|| -> Result<(), String> {
            for _ in 0..link_slots {
                let slot_start = body_reader.pos;
                let partner_i32 = body_reader.read_i32()?;
                let angle1 = body_reader.read_f64()?;
                let angle2 = body_reader.read_f64()?;
                let is_birth_bond = if layout.link_size >= 21 {
                    body_reader.read_bool()?
                } else {
                    true
                };
                let link_kl = if layout.link_size == ANDROID_LINK_SIZE_V23 {
                    match (peek_f32(body, slot_start + 37), peek_f32(body, slot_start + 41)) {
                        (Some(k), Some(l)) if k.is_finite() && l.is_finite() && k >= 0.0 => {
                            Some((k.clamp(0.0, 35.0), l.clamp(0.0, 0.01)))
                        }
                        _ => None,
                    }
                } else if layout.link_size == 41 {
                    match peek_f32(body, slot_start + 37) {
                        Some(k) if k.is_finite() && k >= 0.0 => Some((k.clamp(0.0, 35.0), 0.0)),
                        _ => None,
                    }
                } else {
                    None
                };
                body_reader.pos = slot_start + layout.link_size;
                if partner_i32 >= 0
                    && partner_i32 as usize != raw_idx
                    && angle1.is_finite()
                    && angle2.is_finite()
                {
                    cell_links.push((partner_i32 as usize, is_birth_bond, angle1, angle2, link_kl));
                }
            }
            Ok(())
        })();
        if links_ok.is_err() {
            body_reader.pos = cell_start;
            parsed_all = false;
            break;
        }

        let mut mirror = false;
        let mut color_opt: Option<[f32; 3]> = None;
        if layout.pre_pad >= 17 {
            body_reader.pos += layout.pre_pad - 17;
            let _bond_count = body_reader.read_i32();
            let _dead_flag = body_reader.read_bool();
            if let (Ok(cr), Ok(cg), Ok(cb)) = (
                body_reader.read_f32(),
                body_reader.read_f32(),
                body_reader.read_f32(),
            ) {
                color_opt = Some([cr, cg, cb]);
            }
        } else if layout.pre_pad >= 13 {
            body_reader.pos += layout.pre_pad - 13;
            let _dead_flag = body_reader.read_bool();
            if let (Ok(cr), Ok(cg), Ok(cb)) = (
                body_reader.read_f32(),
                body_reader.read_f32(),
                body_reader.read_f32(),
            ) {
                color_opt = Some([cr, cg, cb]);
            }
        } else {
            body_reader.pos += layout.pre_pad;
        }

        let Ok(mode_count_i32) = body_reader.read_i32() else {
            body_reader.pos = cell_start;
            parsed_all = false;
            break;
        };
        if !(1..=(ANDROID_MAX_GENOME_MODES as i32)).contains(&mode_count_i32) {
            body_reader.pos = cell_start;
            parsed_all = false;
            break;
        }
        let mode_count = mode_count_i32 as usize;
        let Some(modes_bytes) = mode_count.checked_mul(layout.mode_size) else {
            body_reader.pos = cell_start;
            parsed_all = false;
            break;
        };
        let Some(after_count_needed) = modes_bytes.checked_add(layout.tail_len) else {
            body_reader.pos = cell_start;
            parsed_all = false;
            break;
        };
        if body_reader.remaining() < after_count_needed {
            body_reader.pos = cell_start;
            parsed_all = false;
            break;
        }

        let g_start = body_reader.pos - 4;
        let g_end = g_start + 4 + modes_bytes;
        let g_slice = &body[g_start..g_end];
        let Some(mode0_ver) = peek_i32(g_slice, 4) else {
            body_reader.pos = cell_start;
            parsed_all = false;
            break;
        };
        if !(1..=1000).contains(&mode0_ver) {
            body_reader.pos = cell_start;
            parsed_all = false;
            break;
        }

        let genome = if let Some(cached) = genome_cache.get(g_slice) {
            Arc::clone(cached)
        } else {
            let force_u = if layout.mode_size == GENOME_MODE_SIZE_V95 {
                Some(layout.u_first)
            } else {
                None
            };
            let Ok(decoded) = decode_genome_payload_with_layout(g_slice, mode_count, force_u)
            else {
                body_reader.pos = cell_start;
                parsed_all = false;
                break;
            };
            let arc = Arc::new(decoded);
            genome_cache.insert(g_slice, Arc::clone(&arc));
            arc
        };

        let tail_start = g_end;
        let mut mode_idx = genome.initial_mode.min(MAX_MODES - 1);
        let mut signals = [0.0f64; 4];
        let mut signal_targets = [0.0f64; 4];
        let mut d_dna_damage = 0.0_f32;
        let mut injury = 0.0_f32;
        let mut myo_contract = 0.0_f32;
        let mut myo_bend = 0.0_f32;
        let mut myo_lift = 0.0_f32;
        let mut lipid_s = 0.0_f64;
        let mut lift = 0.0_f64;
        let mut nitrate = cfg.nitrates;
        let mut telomeres: Option<i32> = None;

        if layout.tail_len >= 4 {
            if let Some(mi) = peek_i32(body, tail_start) {
                if !(0..mode_count_i32).contains(&mi) {
                    if layout.tail_len == ANDROID_CELL_TAIL_LEN_V23 {
                        body_reader.pos = cell_start;
                        parsed_all = false;
                        break;
                    }
                } else {
                    mode_idx = (mi as usize).min(MAX_MODES - 1);
                }
            }
        }
        if layout.tail_len >= 44 {
            if let Some(nit) = peek_f64(body, tail_start + 36) {
                if nit.is_finite() {
                    nitrate = nit.clamp(0.0, 1.0);
                }
            }
        }
        if layout.tail_len >= 45 {
            mirror = body[tail_start + 44] != 0;
        }
        if layout.tail_len >= 77 {
            for k in 0..4usize {
                if let Some(u_val) = peek_f32(body, tail_start + 45 + k * 8) {
                    signals[k] = finite_clamp(u_val as f64, -1.0, 1.0, 0.0);
                }
                if let Some(w_val) = peek_f32(body, tail_start + 49 + k * 8) {
                    signal_targets[k] = finite_clamp(w_val as f64, -20.0, 20.0, 0.0);
                }
            }
        }
        if layout.tail_len >= 97 {
            if let Some(v) = peek_f32(body, tail_start + 77) { d_dna_damage = finite_clamp_f32(v, 0.0, 10.0, 0.0); }
            if let Some(v) = peek_f32(body, tail_start + 81) { injury = finite_clamp_f32(v, 0.0, 10.0, 0.0); }
            if let Some(v) = peek_f32(body, tail_start + 85) { myo_contract = finite_clamp_f32(v, -0.5, 0.5, 0.0); }
            if let Some(v) = peek_f32(body, tail_start + 89) { myo_bend = finite_clamp_f32(v, -1.0, 1.0, 0.0); }
            if let Some(v) = peek_f32(body, tail_start + 93) { myo_lift = finite_clamp_f32(v, -1.0, 1.0, 0.0); }
        }
        if layout.tail_len >= 101 {
            if let Some(s) = peek_f32(body, tail_start + 97) {
                lipid_s = finite_clamp(s as f64, 0.0, MAX_MASS * 5.0, 0.0);
            }
        }
        if layout.tail_len >= 109 {
            if let Some(telo) = peek_i32(body, tail_start + 105) {
                telomeres = Some(telo);
            }
        }
        if layout.tail_len >= 117 {
            if let Some(q) = peek_f64(body, tail_start + 109) {
                lift = finite_clamp(q, -1.0, 1.0, 0.0);
            }
        }
        body_reader.pos = tail_start + layout.tail_len;

        let d2 = x * x + y * y;
        if d2 >= max_r * max_r {
            let sc = max_r / d2.sqrt().max(1e-6);
            x *= sc;
            y *= sc;
        }

        if world.spawn_genome_cell(
            x,
            -y,
            Cell::wrap_angle(-angle),
            Arc::clone(&genome),
            mass.max(MIN_MASS),
        ) {
            let world_idx = world.cells.len() - 1;
            let m = &genome.modes[mode_idx];
            if let Some(cell) = world.cells.last_mut() {
                cell.vx = finite_clamp(vx, -50.0, 50.0, 0.0);
                cell.vy = finite_clamp(-vy, -50.0, 50.0, 0.0);
                cell.ang_vel = finite_clamp(-ang_vel, -50.0, 50.0, 0.0);
                cell.mode_idx = mode_idx;
                cell.cell_type = m.cell_type;
                cell.color = if let Some([cr, cg, cb]) = color_opt {
                    [
                        finite_clamp_f32(cr, 0.0, 1.0, m.color[0]),
                        finite_clamp_f32(cg, 0.0, 1.0, m.color[1]),
                        finite_clamp_f32(cb, 0.0, 1.0, m.color[2]),
                    ]
                } else {
                    m.color
                };
                cell.swim_force_cache = m.swim_force;
                let full_mass = if m.cell_type == CellType::Lipocyte { mass + lipid_s } else { mass };
                cell.radius = finite_clamp(radius, MIN_R, MAX_R, MIN_R);
                cell.mass = finite_clamp(full_mass, MIN_MASS, cell.max_mass(), DEFAULT_SPAWN_MASS);
                cell.nitrate = nitrate;
                cell.age = finite_clamp(age, 0.0, 1e9, 0.1);
                cell.signals = signals;
                cell.signal_targets = signal_targets;
                cell.d_dna_damage = d_dna_damage;
                cell.dna_damage = injury;
                cell.injury = injury;
                cell.myo_contract = myo_contract;
                cell.myo_bend = myo_bend;
                cell.myo_lift = myo_lift;
                cell.lift = lift;
                cell.tail_phase = if m.cell_type == CellType::Secrocyte {
                    finite_clamp_f32(spin_phase as f32, -1000.0, 1000.0, 0.0)
                } else {
                    finite_clamp_f32(Cell::wrap_angle(spin_phase) as f32, -1000.0, 1000.0, 0.0)
                };
                cell.telomeres = match telomeres {
                    Some(t) if t == -1 || (0..=1000).contains(&t) => t,
                    _ => m.telomere_limit(),
                };
                cell.mirror = mirror;
            }

            if first_genome.is_none() {
                first_genome = Some(Arc::clone(&genome));
            }
            raw_to_world.insert(raw_idx, world_idx);
            spawned += 1;

            let bond_stiffness = finite_clamp_f32(
                m.adhesin_stiffness as f32,
                0.0,
                35.0,
                ANDROID_DEFAULT_ADHESIN_STIFFNESS,
            );
            let length_offset = finite_clamp_f32(m.adhesin_length as f32, 0.0, 0.01, 0.0);
            for (raw_partner, is_birth_bond, angle1, angle2, link_kl) in cell_links {
                let (stiff, len_off) = link_kl.unwrap_or((bond_stiffness, length_offset));
                pending_links.push(PendingAndroidLink {
                    raw_idx,
                    world_a: world_idx,
                    raw_partner,
                    is_birth_bond,
                    angle1: -angle1,
                    angle2: -angle2,
                    stiffness: stiff,
                    length_offset: len_off,
                });
            }
        }
    }

    if let Some(fg) = first_genome {
        world.load_working_genome(fg);
    }

    // Reconstruct undirected adhesin bonds: reciprocal links first, then valid near one-way links.
    // Android Cell Lab can leave out-of-bounds, stale far, or overwritten one-way partner slots
    // during division when both `keep_adhesin1` and `keep_adhesin2` are enabled.
    let raw_pairs: HashSet<(usize, usize)> = pending_links
        .iter()
        .map(|l| (l.raw_idx, l.raw_partner))
        .collect();
    let n_cells = world.cells.len();

    for pass_recip in [true, false] {
        for link in &pending_links {
            let is_recip = raw_pairs.contains(&(link.raw_partner, link.raw_idx));
            if is_recip != pass_recip {
                continue;
            }
            let Some(&wb) = raw_to_world.get(&link.raw_partner) else {
                continue;
            };
            let wa = link.world_a;
            if wa == wb || wa >= n_cells || wb >= n_cells {
                continue;
            }
            if world.cells[wa].bond_count >= MAX_BONDS
                || world.cells[wb].bond_count >= MAX_BONDS
                || world.cells[wa].has_partner(&world.bonds[wa], wb)
            {
                continue;
            }
            let dx = world.cells[wb].x - world.cells[wa].x;
            let dy = world.cells[wb].y - world.cells[wa].y;
            let dist = (dx * dx + dy * dy).sqrt();
            let max_dist = (world.cells[wa].radius + world.cells[wb].radius) * 2.5 + 0.01;
            if !dist.is_finite() || dist > max_dist {
                continue;
            }

            let a1 = Cell::wrap_angle(link.angle1);
            let a2 = Cell::wrap_angle(link.angle2);

            let sa = world.cells[wa].bond_count;
            world.bonds[wa][sa] = AdhesinBond { partner: wb as u32, is_birth_bond: link.is_birth_bond, angle1: a1 as f32, angle2: a2 as f32, stiffness: link.stiffness, length_offset: link.length_offset };
            world.cells[wa].bond_count = sa + 1;
            let sb = world.cells[wb].bond_count;
            world.bonds[wb][sb] = AdhesinBond { partner: wa as u32, is_birth_bond: link.is_birth_bond, angle1: a2 as f32, angle2: a1 as f32, stiffness: link.stiffness, length_offset: link.length_offset };
            world.cells[wb].bond_count = sb + 1;
        }
    }

    (spawned, parsed_all)
}

/// Parses verified Android Cell Lab `CellWorld` `.substrate` files:
/// - `cw_ver<10, env_ver=1..3`: supports both `allowed_len=10` (`level1`, `level5`) and unprefixed 10-bool `amoeba.substrate`
/// - `cw_ver=13, env_ver=13` (`input_file_26.txt`, `balans2.substrate`: 168-byte header, 8 doubles, `allowed_len=16`, 64-byte tail)
/// - `cw_ver=23, env_ver=23` (`dig3.substrate`, `nervous2.substrate`: 199-byte header, 8 doubles, `allowed_len=18`, 93-byte tail)
/// - `cw_ver=24, env_ver=24` (`balansnolip.substrate`: 191-byte header, 7 doubles omitting `sun_angle`, `allowed_len=18`, 93-byte tail)
fn load_external_android_substrate(
    hdr_payload: &[u8],
    inner_payload: Option<&[u8]>,
    cw_ver: i32,
    world: &mut World,
) -> Result<(), String> {
    let mut r = ByteReader::new(hdr_payload);
    let _ver = r.read_i32()?;
    let saved_time = finite_clamp(r.read_f64()?, 0.0, 1e9, 0.0);
    let cell_count = r.read_i32()?;
    if cell_count < 0 {
        return Err(format!("Invalid negative cell count: {}", cell_count));
    }

    let env_ver = r.read_i32()?;
    if !(1..=100).contains(&env_ver) {
        return Err(format!("Unsupported Android Environment version: {}", env_ver));
    }

    let mut cfg = SubstrateConfig::default();
    let mut only_point_mutations = false;
    let mut has_only_point = false;

    if env_ver == 1 {
        // Legacy Env v1 layout (`level1.substrate`, early `amoeba.substrate`):
        // 7 doubles (no `radiation` before `light_amount`).
        cfg.nutrient_rate = finite_clamp(r.read_f64()?, 0.0, 15.0, 0.0);
        let raw_nutrient_size = finite_clamp(r.read_f64()?, 0.0, 1.15, 0.0);
        cfg.nutrient_size = if raw_nutrient_size > 0.0 {
            raw_nutrient_size.clamp(0.02, 1.15)
        } else {
            FOOD_MASS
        };
        cfg.light_amount = finite_clamp(r.read_f64()?, 0.0, 2.0, 0.0);
        cfg.light_dir_change = finite_clamp(r.read_f64()?, 0.0, 1.0, 0.0);
        let raw_light_range = finite_clamp(r.read_f64()?, 0.0, 2.0, 0.1);
        cfg.light_range = raw_light_range.clamp(0.1, 2.0);
        cfg.sun_angle = Cell::wrap_angle(finite_clamp(
            r.read_f64()?,
            -1e6,
            1e6,
            std::f64::consts::FRAC_PI_2,
        ));
        cfg.viscosity = finite_clamp(r.read_f64()?, 0.0, 150.0, VISCOSITY);
        read_allowed_cell_types(&mut r, &mut cfg)?;

        if r.remaining() >= 27 {
            cfg.contaminate = r.read_bool()?;
            cfg.gravity = finite_clamp(r.read_f64()?, -1.0, 1.0, 0.0);
            cfg.radiation = finite_clamp(r.read_f64()?, 0.0, 0.09, 0.0);
            let raw_density_grad = r.read_f64()?;
            cfg.density_gradient = finite_clamp(raw_density_grad.abs(), 0.0, 1.0, 0.0);
            cfg.mobile_food = r.read_bool()?;
            cfg.kill_at_edge = !r.read_bool()?;
        }
        cfg.max_cells = ANDROID_DEFAULT_MAX_CELLS;
        cfg.max_foods = ANDROID_DEFAULT_MAX_FOODS;
        cfg.dish_radius = ANDROID_DEFAULT_DISH_RADIUS;
    } else {
        // Env v2..v24+: detect whether `sun_angle` was omitted (7 doubles, verified in `balansnolip.substrate` v24)
        let has_7_doubles = if hdr_payload.len() >= 80 {
            let b = &hdr_payload[76..80];
            let alen = i32::from_be_bytes([b[0], b[1], b[2], b[3]]);
            b[0] == 0
                && b[1] == 0
                && b[2] == 0
                && (2..=64).contains(&alen)
                && hdr_payload.len() >= 80 + (alen as usize)
                && hdr_payload[80..80 + (alen as usize)]
                    .iter()
                    .all(|&x| x <= 1)
        } else {
            false
        };

        // Verified across `balans2` (v13), `dig3` (v23), `nervous2` (v23), and `balansnolip` (v24):
        // [20..28] nutrient_rate, [28..36] nutrient_size, [36..44] radiation,
        // [44..52] light_amount, [52..60] light_dir_change, [60..68] light_range,
        // [optional 68..76] sun_angle, [next 8B] viscosity.
        cfg.nutrient_rate = finite_clamp(r.read_f64()?, 0.0, 15.0, 0.0);
        let raw_nutrient_size = finite_clamp(r.read_f64()?, 0.0, 1.15, 0.0);
        cfg.nutrient_size = if raw_nutrient_size > 0.0 {
            raw_nutrient_size.clamp(0.02, 1.15)
        } else {
            FOOD_MASS
        };
        cfg.radiation = finite_clamp(r.read_f64()?, 0.0, 0.09, 0.0);
        cfg.light_amount = finite_clamp(r.read_f64()?, 0.0, 2.0, 0.0);
        cfg.light_dir_change = finite_clamp(r.read_f64()?, 0.0, 1.0, 0.0);
        let raw_light_range = finite_clamp(r.read_f64()?, 0.0, 2.0, 0.1);
        cfg.light_range = raw_light_range.clamp(0.1, 2.0);
        cfg.sun_angle = if has_7_doubles {
            std::f64::consts::FRAC_PI_2
        } else {
            Cell::wrap_angle(finite_clamp(
                r.read_f64()?,
                -1e6,
                1e6,
                std::f64::consts::FRAC_PI_2,
            ))
        };
        cfg.viscosity = finite_clamp(r.read_f64()?, 0.0, 150.0, VISCOSITY);

        read_allowed_cell_types(&mut r, &mut cfg)?;

        let use_v23_tail = env_ver >= 23 || (env_ver >= 14 && r.remaining() >= 93);
        if use_v23_tail {
            // Verified 93-byte tail (`dig3`, `nervous2`, `balansnolip`)
            if r.remaining() >= 26 {
                cfg.contaminate = r.read_bool()?;
                cfg.gravity = finite_clamp(r.read_f64()?, -1.0, 1.0, 0.0);
                cfg.density = finite_clamp(r.read_f64()?, -3.3, 3.3, 0.0);
                let raw_density_grad = r.read_f64()?;
                cfg.density_gradient = finite_clamp(raw_density_grad.abs(), 0.0, 1.0, 0.0);
                cfg.mobile_food = r.read_bool()?;
            }
            if r.remaining() >= 24 {
                cfg.nitrates = finite_clamp(r.read_f64()?, 0.0, 1.0, NITRATE_ENV);
                cfg.max_cells = r.read_i32()?.clamp(10, 100_000) as usize;
                cfg.max_foods = r.read_i32()?.clamp(0, 100_000) as usize;
                cfg.dish_radius = finite_clamp(
                    r.read_f64()?,
                    0.25,
                    10.0 * DISH_RADIUS,
                    ANDROID_DEFAULT_DISH_RADIUS,
                );
            } else {
                cfg.max_cells = ANDROID_DEFAULT_MAX_CELLS;
                cfg.max_foods = ANDROID_DEFAULT_MAX_FOODS;
                cfg.dish_radius = ANDROID_DEFAULT_DISH_RADIUS;
            }
            if r.remaining() >= 17 {
                cfg.dynamic_friction = finite_clamp(r.read_f64()?, 0.0, 8.0, 0.0);
                cfg.static_friction = finite_clamp(r.read_f64()?, 0.0, 8.0, 0.0);
                only_point_mutations = r.read_bool()?;
                has_only_point = true;
            }
            if r.remaining() >= 4 {
                cfg.salinity = finite_clamp(r.read_f32()? as f64, 0.0, 1.0, SALINITY);
            }
            if r.remaining() >= 22 {
                cfg.cell_aging = r.read_bool()?;
                cfg.nutrient_lumpiness = finite_clamp(r.read_f64()?, 0.0, 100.0, 0.0);
                cfg.nutrient_lump_size = finite_clamp(r.read_f64()?, 0.01, 0.20, 0.03);
                cfg.kill_at_edge = !r.read_bool()?;
                cfg.nutrient_coating = finite_clamp(r.read_f32()? as f64, 0.0, 1.0, 0.0);
            }
        } else {
            // Verified v2..v13 tail (`level5` v3, `input_file_26` v13, `balans2` v13)
            if r.remaining() >= 27 {
                cfg.contaminate = r.read_bool()?;
                cfg.gravity = finite_clamp(r.read_f64()?, -1.0, 1.0, 0.0);
                cfg.density = finite_clamp(r.read_f64()?, -3.3, 3.3, 0.0);
                let raw_density_grad = r.read_f64()?;
                cfg.density_gradient = finite_clamp(raw_density_grad.abs(), 0.0, 1.0, 0.0);
                cfg.mobile_food = r.read_bool()?;
                cfg.kill_at_edge = !r.read_bool()?;
            }
            if cw_ver >= 4 && r.remaining() >= 16 {
                cfg.max_cells = r.read_i32()?.clamp(10, 100_000) as usize;
                cfg.max_foods = r.read_i32()?.clamp(0, 100_000) as usize;
                cfg.dish_radius = finite_clamp(
                    r.read_f64()?,
                    0.25,
                    10.0 * DISH_RADIUS,
                    ANDROID_DEFAULT_DISH_RADIUS,
                );
            } else {
                cfg.max_cells = ANDROID_DEFAULT_MAX_CELLS;
                cfg.max_foods = ANDROID_DEFAULT_MAX_FOODS;
                cfg.dish_radius = ANDROID_DEFAULT_DISH_RADIUS;
            }
            if env_ver >= 10 && r.remaining() >= 21 {
                cfg.dynamic_friction = finite_clamp(r.read_f64()?, 0.0, 8.0, 0.0);
                cfg.static_friction = finite_clamp(r.read_f64()?, 0.0, 8.0, 0.0);
                only_point_mutations = r.read_bool()?;
                has_only_point = true;
                cfg.salinity = finite_clamp(r.read_f32()? as f64, 0.0, 1.0, SALINITY);
            }
        }
    }

    cfg.sun_angle = Cell::wrap_angle(-cfg.sun_angle);
    // Never spawn random food on import (keeps empty `nutrient_rate == 0.0` levels clean)
    world.reset_plate(cfg, 0, false);
    if has_only_point {
        world.only_point_mutations = only_point_mutations;
    }
    world.time = saved_time;

    // Load cells, adhesin bonds, and food pellets either from the embedded GZIP inner stream
    // (`cw_ver >= 10`) or inline (`cw_ver <= 9`).
    let body_slice: &[u8] = inner_payload.unwrap_or(&hdr_payload[r.pos..]);
    let mut body_reader = ByteReader::new(body_slice);
    let mut can_read_foods = true;

    if cw_ver > 23 && body_reader.remaining() >= 8 {
        let inner_sun = body_reader.read_f64()?;
        if inner_sun.is_finite() {
            world.config.sun_angle = Cell::wrap_angle(-inner_sun);
        }
    }

    if cell_count > 0 {
        let start_pos = body_reader.pos;
        let (spawned, parsed_all) = load_android_cells_and_links(
            body_slice,
            &mut body_reader,
            cell_count as usize,
            &cfg,
            world,
        );
        if spawned == 0 {
            body_reader.pos = start_pos;
            let mut slices = vec![hdr_payload];
            if let Some(ip) = inner_payload {
                slices.push(ip);
            }
            if find_and_load_embedded_genome(&slices, world) {
                world.drift_anchor = Some(world.config);
                return Ok(());
            }
            return Err(format!(
                "Android v{} substrate has {} pre-placed cells; failed to parse Cell/Link records",
                cw_ver, cell_count
            ));
        }
        can_read_foods = parsed_all;
    }

    if can_read_foods && body_reader.remaining() >= 4 {
        let food_count = body_reader.read_i32()?.max(0) as usize;
        let max_load = food_count.min(cfg.max_foods);
        let use_v22_food = cw_ver >= 22 && body_reader.remaining() >= food_count.saturating_mul(24);
        for _ in 0..max_load {
            if cw_ver < 8 {
                if body_reader.remaining() < 24 {
                    break;
                }
                let x = body_reader.read_f64()?;
                let y = body_reader.read_f64()?;
                let mass = body_reader.read_f64()?;
                if x.is_finite() && y.is_finite() && mass.is_finite() && mass > 0.0 {
                    world.foods.push(Food::new_coated(x, -y, mass, cfg.nutrient_coating));
                }
            } else if use_v22_food {
                if body_reader.remaining() < 24 {
                    break;
                }
                let x = body_reader.read_f32()?;
                let y = body_reader.read_f32()?;
                let mass = body_reader.read_f32()?;
                let vx = body_reader.read_f32()?;
                let vy = body_reader.read_f32()?;
                let coating = body_reader.read_f32()?;
                if x.is_finite() && y.is_finite() && mass.is_finite() && mass > 0.0 {
                    let mut f = Food::new_coated(
                        x as f64,
                        -(y as f64),
                        mass as f64,
                        finite_clamp(coating as f64, 0.0, 1.0, 0.0),
                    );
                    f.vx = if vx.is_finite() { vx } else { 0.0 };
                    f.vy = if vy.is_finite() { -vy } else { 0.0 };
                    world.foods.push(f);
                }
            } else {
                if body_reader.remaining() < 12 {
                    break;
                }
                let x = body_reader.read_f32()?;
                let y = body_reader.read_f32()?;
                let mass = body_reader.read_f32()?;
                if x.is_finite() && y.is_finite() && mass.is_finite() && mass > 0.0 {
                    world.foods.push(Food::new_coated(
                        x as f64,
                        -(y as f64),
                        mass as f64,
                        cfg.nutrient_coating,
                    ));
                }
            }
        }
    }

    world.drift_anchor = Some(world.config);
    Ok(())
}

pub fn load_android_substrate(path: &Path, world: &mut World) -> Result<(), String> {
    world.reset_gpu_state();
    let raw = fs::read(path).map_err(|e| format!("Failed to read substrate file: {}", e))?;
    if raw.is_empty() {
        return Err("Substrate file is empty".to_string());
    }

    let decompressed_owned;
    let data: &[u8] = if raw.len() >= 2 && raw[..2] == GZIP_MAGIC {
        decompressed_owned = decompress_gzip_lenient(&raw)?;
        &decompressed_owned
    } else {
        &raw
    };

    let (hdr_payload, tail_pos) = unwrap_java_blocks_with_tail(data)?;
    if hdr_payload.len() < 4 {
        return Err("Substrate file too short".to_string());
    }

    let version = i32::from_be_bytes([
        hdr_payload[0],
        hdr_payload[1],
        hdr_payload[2],
        hdr_payload[3],
    ]);
    if !(1..=100).contains(&version) {
        return Err(format!("Unsupported substrate version: {}", version));
    }

    // Lossless CLRS-tagged v3 substrate plates saved by this app
    if hdr_payload.len() >= SUBSTRATE_HEADER_LEN
        && &hdr_payload[105..109] == CLRS_SUBSTRATE_TAG
    {
        return load_clrs_substrate(&hdr_payload, world);
    }

    // Optional embedded GZIP inner ObjectOutputStream (verified in `balans2` v13, `dig3`/`nervous2` v23, `balansnolip` v24)
    let inner_payload =
        if tail_pos + 2 <= data.len() && data[tail_pos..tail_pos + 2] == GZIP_MAGIC {
            let dec = decompress_gzip_lenient(&data[tail_pos..])?;
            let (inner, _inner_tail) = unwrap_java_blocks_with_tail_ex(&dec, true)?;
            Some(inner)
        } else {
            None
        };

    load_external_android_substrate(&hdr_payload, inner_payload.as_deref(), version, world)
}
