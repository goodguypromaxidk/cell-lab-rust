use std::collections::HashMap;
use std::fs;
use std::future::Future;
use std::io::{Cursor, ErrorKind};
use std::panic::{self, AssertUnwindSafe};
use std::path::Path;
use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

use macroquad::audio::{
    load_sound_from_bytes, play_sound, set_sound_volume, stop_sound, PlaySoundParams, Sound,
};
use symphonia::core::audio::{SampleBuffer, SignalSpec};
use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use crate::mods::ModManager;

pub const BASE_AUDIO_DIR: &str = "assets/audio";
pub const AUDIO_EXTS: [&str; 4] = ["ogg", "wav", "flac", "mp3"];
pub const SPLIT_COOLDOWN_SECS: f32 = 0.05;
pub const MUSIC_CROSSFADE_SECS: f32 = 1.25;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AudioSlot {
    Button,
    Button2,
    PlaceCell,
    SelectCell,
    DeselectCell,
    Split2,
    Sterilize,
    Save,
    Invalid,
    TutGood,
    Win,
    Menu,
    ExperimentSong,
    ChallengeSong,
}

impl AudioSlot {
    pub const ALL: [AudioSlot; 14] = [
        AudioSlot::Button,
        AudioSlot::Button2,
        AudioSlot::PlaceCell,
        AudioSlot::SelectCell,
        AudioSlot::DeselectCell,
        AudioSlot::Split2,
        AudioSlot::Sterilize,
        AudioSlot::Save,
        AudioSlot::Invalid,
        AudioSlot::TutGood,
        AudioSlot::Win,
        AudioSlot::Menu,
        AudioSlot::ExperimentSong,
        AudioSlot::ChallengeSong,
    ];

    pub fn key(self) -> &'static str {
        match self {
            AudioSlot::Button => "button",
            AudioSlot::Button2 => "button2",
            AudioSlot::PlaceCell => "place_cell",
            AudioSlot::SelectCell => "select_cell",
            AudioSlot::DeselectCell => "deselect_cell",
            AudioSlot::Split2 => "split2",
            AudioSlot::Sterilize => "sterilize",
            AudioSlot::Save => "save",
            AudioSlot::Invalid => "invalid",
            AudioSlot::TutGood => "tut_good",
            AudioSlot::Win => "win",
            AudioSlot::Menu => "menu",
            AudioSlot::ExperimentSong => "experiment_song",
            AudioSlot::ChallengeSong => "challenge_song",
        }
    }

    #[inline]
    pub fn idx(self) -> usize {
        self as usize
    }

    #[inline]
    pub fn is_semantic_sfx(self) -> bool {
        !matches!(self, AudioSlot::Button | AudioSlot::Button2)
    }

    #[inline]
    pub fn is_music(self) -> bool {
        matches!(
            self,
            AudioSlot::Menu | AudioSlot::ExperimentSong | AudioSlot::ChallengeSong
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MusicTrack {
    None,
    Menu,
    Experiment,
    Challenge,
}

impl MusicTrack {
    const TRACK_SLOTS: [AudioSlot; 3] = [
        AudioSlot::Menu,
        AudioSlot::ExperimentSong,
        AudioSlot::ChallengeSong,
    ];

    pub fn slot(self) -> Option<AudioSlot> {
        match self {
            MusicTrack::None => None,
            MusicTrack::Menu => Some(AudioSlot::Menu),
            MusicTrack::Experiment => Some(AudioSlot::ExperimentSong),
            MusicTrack::Challenge => Some(AudioSlot::ChallengeSong),
        }
    }

    #[inline]
    fn music_idx(self) -> Option<usize> {
        match self {
            MusicTrack::None => None,
            MusicTrack::Menu => Some(0),
            MusicTrack::Experiment => Some(1),
            MusicTrack::Challenge => Some(2),
        }
    }
}

pub struct AudioEngine {
    base_slots: [Option<Sound>; 14],
    active_slots: [Option<Sound>; 14],
    synced_audio_rev: u64,
    music_gains: [f32; 3],
    music_active: [bool; 3],
    music_last_vol: [f32; 3],
    master_volume: f32,
    sfx_volume: f32,
    music_volume: f32,
    split_cooldown: f32,
}

impl AudioEngine {
    pub fn new(mods: &ModManager) -> Self {
        let mut base_slots: [Option<Sound>; 14] = std::array::from_fn(|_| None);
        let base_dir = Path::new(BASE_AUDIO_DIR);
        let mut decoded_cnt = 0usize;
        let mut unsupported_cnt = 0usize;

        if base_dir.is_dir() {
            for slot in AudioSlot::ALL {
                let trim_silence = !slot.is_music();
                let (snd_opt, saw_file) = load_slot_from_dir(base_dir, slot.key(), trim_silence);
                if snd_opt.is_some() {
                    decoded_cnt += 1;
                } else if saw_file {
                    unsupported_cnt += 1;
                }
                base_slots[slot.idx()] = snd_opt;
            }
        }

        if unsupported_cnt > 0 {
            eprintln!(
                "Audio: decoded {}/14 base slots from ./assets/audio/ ({} file(s) skipped by decoder).",
                decoded_cnt, unsupported_cnt
            );
        }

        if base_slots[AudioSlot::PlaceCell.idx()].is_none() {
            let fallback_wav = synthesize_place_cell_wav();
            base_slots[AudioSlot::PlaceCell.idx()] = try_decode_sound_bytes(&fallback_wav);
        }

        let active_slots = base_slots.clone();
        let mut engine = Self {
            base_slots,
            active_slots,
            synced_audio_rev: 0,
            music_gains: [0.0; 3],
            music_active: [false; 3],
            music_last_vol: [0.0; 3],
            master_volume: 1.0,
            sfx_volume: 1.0,
            music_volume: 0.65,
            split_cooldown: 0.0,
        };
        engine.sync_mods(mods);
        engine
    }

    pub fn sync_mods(&mut self, mods: &ModManager) {
        if self.synced_audio_rev == mods.audio_rev {
            return;
        }
        self.stop_active_music();
        self.active_slots = self.base_slots.clone();

        for (folder, audio_dir_opt, explicit_map) in mods.active_audio_packs() {
            for slot in AudioSlot::ALL {
                let trim_silence = !slot.is_music();
                if let Some(snd) =
                    load_mod_slot(folder, audio_dir_opt, explicit_map, slot.key(), trim_silence)
                {
                    self.active_slots[slot.idx()] = Some(snd);
                }
            }
        }

        self.synced_audio_rev = mods.audio_rev;
    }

    pub fn play(&mut self, slot: AudioSlot) {
        let vol = (self.master_volume.clamp(0.0, 1.0) * self.sfx_volume.clamp(0.0, 1.0))
            .clamp(0.0, 1.0);
        if vol <= 0.001 {
            return;
        }
        if slot == AudioSlot::Split2 {
            if self.split_cooldown > 0.0 {
                return;
            }
            self.split_cooldown = SPLIT_COOLDOWN_SECS;
        }
        if let Some(ref snd) = self.active_slots[slot.idx()] {
            play_sound(
                snd,
                PlaySoundParams {
                    looped: false,
                    volume: vol,
                },
            );
        }
    }

    pub fn update(
        &mut self,
        frame_dt: f32,
        desired_track: MusicTrack,
        master_vol: f32,
        sfx_vol: f32,
        music_vol: f32,
        mods: &ModManager,
    ) {
        let dt = frame_dt.clamp(0.0, 0.1);
        self.split_cooldown = (self.split_cooldown - dt).max(0.0);
        self.master_volume = master_vol.clamp(0.0, 1.0);
        self.sfx_volume = sfx_vol.clamp(0.0, 1.0);
        self.music_volume = music_vol.clamp(0.0, 1.0);

        if self.synced_audio_rev != mods.audio_rev {
            self.sync_mods(mods);
        }

        let eff_music = (self.master_volume * self.music_volume).clamp(0.0, 1.0);
        if eff_music <= 0.001 {
            self.stop_active_music();
            return;
        }

        let desired_idx = desired_track.music_idx();
        let fade_step = (dt / MUSIC_CROSSFADE_SECS.max(0.05)).clamp(0.0, 1.0);

        for (i, &slot) in MusicTrack::TRACK_SLOTS.iter().enumerate() {
            let target_gain = if desired_idx == Some(i) { 1.0 } else { 0.0 };
            if self.music_gains[i] < target_gain {
                self.music_gains[i] = (self.music_gains[i] + fade_step).min(target_gain);
            } else if self.music_gains[i] > target_gain {
                self.music_gains[i] = (self.music_gains[i] - fade_step).max(target_gain);
            }

            let Some(ref snd) = self.active_slots[slot.idx()] else {
                self.music_active[i] = false;
                self.music_last_vol[i] = 0.0;
                continue;
            };

            let gain = self.music_gains[i];
            if gain > 0.001 {
                let vol = (gain * eff_music).clamp(0.0, 1.0);
                if !self.music_active[i] {
                    play_sound(
                        snd,
                        PlaySoundParams {
                            looped: true,
                            volume: vol,
                        },
                    );
                    self.music_active[i] = true;
                    self.music_last_vol[i] = vol;
                } else if (vol - self.music_last_vol[i]).abs() > 0.003 {
                    set_sound_volume(snd, vol);
                    self.music_last_vol[i] = vol;
                }
            } else if self.music_active[i] {
                stop_sound(snd);
                self.music_active[i] = false;
                self.music_last_vol[i] = 0.0;
            }
        }
    }

    fn stop_active_music(&mut self) {
        for (i, &slot) in MusicTrack::TRACK_SLOTS.iter().enumerate() {
            if self.music_active[i] {
                if let Some(ref snd) = self.active_slots[slot.idx()] {
                    stop_sound(snd);
                }
            }
            self.music_active[i] = false;
            self.music_gains[i] = 0.0;
            self.music_last_vol[i] = 0.0;
        }
    }
}

fn load_mod_slot(
    folder: &Path,
    audio_dir_opt: Option<&str>,
    explicit: &HashMap<String, String>,
    slot_key: &str,
    trim_silence: bool,
) -> Option<Sound> {
    if let Some(rel) = explicit.get(slot_key) {
        let p1 = folder.join(rel);
        if p1.is_file() {
            if let Some(snd) = try_load_sound_file(&p1, trim_silence) {
                return Some(snd);
            }
        }
        if let Some(sub) = audio_dir_opt {
            let p2 = folder.join(sub).join(rel);
            if p2.is_file() {
                if let Some(snd) = try_load_sound_file(&p2, trim_silence) {
                    return Some(snd);
                }
            }
        }
    }

    if let Some(sub) = audio_dir_opt {
        let d = folder.join(sub);
        if d.is_dir() {
            let (snd, _) = load_slot_from_dir(&d, slot_key, trim_silence);
            if snd.is_some() {
                return snd;
            }
        }
    }

    let sub_audio = folder.join("audio");
    if sub_audio.is_dir() {
        let (snd, _) = load_slot_from_dir(&sub_audio, slot_key, trim_silence);
        if snd.is_some() {
            return snd;
        }
    }

    let (snd, _) = load_slot_from_dir(folder, slot_key, trim_silence);
    snd
}

fn load_slot_from_dir(dir: &Path, slot_key: &str, trim_silence: bool) -> (Option<Sound>, bool) {
    let mut saw_file = false;
    for ext in AUDIO_EXTS {
        let candidate = dir.join(format!("{}.{}", slot_key, ext));
        if candidate.is_file() {
            saw_file = true;
            if let Some(snd) = try_load_sound_file(&candidate, trim_silence) {
                return (Some(snd), true);
            }
        }
    }
    (None, saw_file)
}

fn try_load_sound_file(path: &Path, trim_silence: bool) -> Option<Sound> {
    let bytes = fs::read(path).ok()?;
    let is_mp3 = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("mp3"))
        .unwrap_or(false);

    if is_mp3 {
        if let Some(mut wav) = decode_mp3_to_wav(&bytes) {
            if trim_silence {
                if let Some(trimmed) = trim_leading_wav_silence(&wav) {
                    wav = trimmed;
                }
            }
            if let Some(snd) = try_decode_sound_bytes(&wav) {
                return Some(snd);
            }
        }
    }

    if trim_silence {
        if let Some(trimmed) = trim_leading_wav_silence(&bytes) {
            if let Some(snd) = try_decode_sound_bytes(&trimmed) {
                return Some(snd);
            }
        }
    }

    if let Some(snd) = try_decode_sound_bytes(&bytes) {
        return Some(snd);
    }

    if !is_mp3 && looks_like_mp3(&bytes) {
        if let Some(mut wav) = decode_mp3_to_wav(&bytes) {
            if trim_silence {
                if let Some(trimmed) = trim_leading_wav_silence(&wav) {
                    wav = trimmed;
                }
            }
            return try_decode_sound_bytes(&wav);
        }
    }

    None
}

fn looks_like_mp3(bytes: &[u8]) -> bool {
    if bytes.len() >= 3 && &bytes[0..3] == b"ID3" {
        return true;
    }
    let scan_len = bytes.len().min(4096);
    bytes[..scan_len]
        .windows(2)
        .any(|w| w[0] == 0xFF && (w[1] & 0xE0) == 0xE0)
}

fn decode_mp3_to_wav(bytes: &[u8]) -> Option<Vec<u8>> {
    if bytes.is_empty() {
        return None;
    }

    let mss = MediaSourceStream::new(Box::new(Cursor::new(bytes.to_vec())), Default::default());
    let mut hint = Hint::new();
    hint.with_extension("mp3");

    let mut fmt_opts = FormatOptions::default();
    fmt_opts.enable_gapless = true;

    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &fmt_opts, &MetadataOptions::default())
        .ok()?;
    let mut format = probed.format;

    let (track_id, codec_params) = {
        let track = format
            .tracks()
            .iter()
            .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)?;
        (track.id, track.codec_params.clone())
    };

    let mut decoder = symphonia::default::get_codecs()
        .make(&codec_params, &DecoderOptions::default())
        .ok()?;

    let mut out_rate: u32 = 0;
    let mut out_channels: u16 = 0;
    let mut pcm: Vec<i16> = Vec::new();
    let mut sample_buf: Option<(SampleBuffer<i16>, SignalSpec, usize)> = None;
    let mut consecutive_decode_errs = 0usize;

    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(SymphoniaError::IoError(ref err))
                if err.kind() == ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(_) => break,
        };

        if packet.track_id() != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(decoded) => {
                consecutive_decode_errs = 0;
                decoded
            }
            Err(SymphoniaError::DecodeError(_)) => {
                consecutive_decode_errs += 1;
                if consecutive_decode_errs > 64 {
                    break;
                }
                continue;
            }
            Err(SymphoniaError::IoError(ref err))
                if err.kind() == ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(_) => break,
        };

        let spec: SignalSpec = *decoded.spec();
        let frames = decoded.frames();
        if frames == 0 {
            continue;
        }
        let sr = spec.rate;
        let ch = spec.channels.count() as u16;
        if sr == 0 || (ch != 1 && ch != 2) {
            continue;
        }
        if out_rate == 0 {
            out_rate = sr;
            out_channels = ch;
        }
        if sr != out_rate || ch != out_channels {
            continue;
        }

        let needed_samples = frames * (ch as usize);
        let recreate = match sample_buf {
            Some((_, prev_spec, cap)) => prev_spec != spec || cap < needed_samples,
            None => true,
        };
        if recreate {
            let cap_frames = decoded.capacity().max(frames);
            sample_buf = Some((
                SampleBuffer::<i16>::new(cap_frames as u64, spec),
                spec,
                cap_frames * (ch as usize),
            ));
        }
        let (ref mut buf, _, _) = sample_buf.as_mut().unwrap();
        buf.copy_interleaved_ref(decoded);
        pcm.extend_from_slice(buf.samples());
    }

    if pcm.is_empty() || out_rate == 0 || out_channels == 0 {
        return None;
    }

    let data_bytes_len = pcm.len().checked_mul(2)?;
    let data_u32 = u32::try_from(data_bytes_len).ok()?;
    let riff_u32 = 36u32.checked_add(data_u32)?;
    let byte_rate = out_rate.checked_mul(out_channels as u32)?.checked_mul(2)?;
    let block_align = out_channels * 2;

    let mut wav = Vec::with_capacity(44 + data_bytes_len);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_u32.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&out_channels.to_le_bytes());
    wav.extend_from_slice(&out_rate.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&block_align.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_u32.to_le_bytes());
    for s in pcm {
        wav.extend_from_slice(&s.to_le_bytes());
    }
    Some(wav)
}

fn trim_leading_wav_silence(bytes: &[u8]) -> Option<Vec<u8>> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }

    let mut pos = 12usize;
    let mut audio_fmt = 0u16;
    let mut channels = 0u16;
    let mut block_align = 0u16;
    let mut bits_per_sample = 0u16;
    let mut data_chunk: Option<(usize, usize, usize)> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let sz = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        let payload_start = pos + 8;
        let payload_end = payload_start.saturating_add(sz).min(bytes.len());

        if id == b"fmt " && payload_end - payload_start >= 16 {
            audio_fmt = u16::from_le_bytes([bytes[payload_start], bytes[payload_start + 1]]);
            channels = u16::from_le_bytes([bytes[payload_start + 2], bytes[payload_start + 3]]);
            block_align = u16::from_le_bytes([bytes[payload_start + 12], bytes[payload_start + 13]]);
            bits_per_sample =
                u16::from_le_bytes([bytes[payload_start + 14], bytes[payload_start + 15]]);
        } else if id == b"data" {
            data_chunk = Some((pos, payload_start, payload_end));
            break;
        }

        let padded = sz.saturating_add(sz & 1);
        pos = payload_start.saturating_add(padded);
    }

    if audio_fmt != 1 || block_align == 0 {
        return None;
    }
    let (hdr_pos, d_start, d_end) = data_chunk?;
    let frame_sz = block_align as usize;
    let data = &bytes[d_start..d_end];
    let total_frames = data.len() / frame_sz;
    if total_frames <= 1 {
        return None;
    }

    let mut first_active = 0usize;
    while first_active < total_frames {
        let f_off = first_active * frame_sz;
        let frame = &data[f_off..f_off + frame_sz];
        let is_silent = if bits_per_sample == 16 && frame_sz == (channels as usize) * 2 {
            frame
                .chunks_exact(2)
                .all(|c| i16::from_le_bytes([c[0], c[1]]).abs() <= 8)
        } else if bits_per_sample == 8 && frame_sz == channels as usize {
            frame.iter().all(|&b| (b as i16 - 128).abs() <= 1)
        } else {
            frame.iter().all(|&b| b == 0)
        };
        if !is_silent {
            break;
        }
        first_active += 1;
    }

    if first_active == 0 || first_active >= total_frames / 2 {
        return None;
    }

    let trim_bytes = first_active * frame_sz;
    let new_data_len = (d_end - d_start - trim_bytes) as u32;
    let mut out = Vec::with_capacity(bytes.len() - trim_bytes);
    out.extend_from_slice(&bytes[..d_start]);
    out.extend_from_slice(&bytes[d_start + trim_bytes..d_end]);
    out.extend_from_slice(&bytes[d_end..]);

    let riff_sz = (out.len().saturating_sub(8)) as u32;
    out[4..8].copy_from_slice(&riff_sz.to_le_bytes());
    out[hdr_pos + 4..hdr_pos + 8].copy_from_slice(&new_data_len.to_le_bytes());
    Some(out)
}

fn synthesize_place_cell_wav() -> Vec<u8> {
    const SAMPLE_RATE: u32 = 44_100;
    const NUM_SAMPLES: usize = 2_425;
    let mut pcm = Vec::with_capacity(NUM_SAMPLES);
    let mut phase = 0.0f64;
    let attack_samples = 132.0f64;

    for i in 0..NUM_SAMPLES {
        let t = (i as f64) / (SAMPLE_RATE as f64);
        let freq = 260.0 + 360.0 * (1.0 - (-t * 48.0).exp());
        phase += std::f64::consts::TAU * freq / (SAMPLE_RATE as f64);
        let attack = if (i as f64) < attack_samples {
            0.5 - 0.5 * (std::f64::consts::PI * (i as f64) / attack_samples).cos()
        } else {
            1.0
        };
        let tail_rem = (NUM_SAMPLES - 1 - i) as f64;
        let release = if tail_rem < 180.0 {
            0.5 - 0.5 * (std::f64::consts::PI * tail_rem / 180.0).cos()
        } else {
            1.0
        };
        let decay = (-t * 72.0).exp();
        let wave = phase.sin() + 0.18 * (2.0 * phase).sin();
        let sample = (wave * attack * release * decay * 0.28 * 32767.0)
            .clamp(-32767.0, 32767.0) as i16;
        pcm.push(sample);
    }

    let data_bytes_len = (NUM_SAMPLES * 2) as u32;
    let riff_size = 36u32 + data_bytes_len;
    let byte_rate = SAMPLE_RATE * 2;
    let mut wav = Vec::with_capacity(44 + data_bytes_len as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes_len.to_le_bytes());
    for s in pcm {
        wav.extend_from_slice(&s.to_le_bytes());
    }
    wav
}

fn try_decode_sound_bytes(bytes: &[u8]) -> Option<Sound> {
    if bytes.is_empty() {
        return None;
    }

    unsafe fn clone(_: *const ()) -> RawWaker {
        noop_raw_waker()
    }
    unsafe fn noop(_: *const ()) {}
    fn noop_raw_waker() -> RawWaker {
        static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
        RawWaker::new(std::ptr::null(), &VTABLE)
    }

    let prev_hook = panic::take_hook();
    panic::set_hook(Box::new(|_| {}));
    let res = panic::catch_unwind(AssertUnwindSafe(|| {
        let waker = unsafe { Waker::from_raw(noop_raw_waker()) };
        let mut cx = Context::from_waker(&waker);
        let mut fut = Box::pin(load_sound_from_bytes(bytes));
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(Ok(sound)) => Some(sound),
            Poll::Ready(Err(_)) | Poll::Pending => None,
        }
    }));
    panic::set_hook(prev_hook);
    res.ok().flatten()
}