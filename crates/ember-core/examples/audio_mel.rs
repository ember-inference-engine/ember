//! Host-mel parity driver for the Gemma 4 E2B audio frontend.
//!
//! Reads the exact waveform the b12x reference processor consumed
//! (`artifacts/audio-ref/fixtures/<name>.f32.npy`) — a NumPy `.npy` holding one
//! C-order little-endian `f32` array, or a bare little-endian `f32` file — and
//! stages it through [`ember_core::audio::preprocess_samples`] with the fixed
//! E2B [`AudioCapacity`], and writes the padded arena so an external grader can
//! compare it against `artifacts/audio-ref/processor/<name>.npz`.
//!
//! Usage:
//! ```text
//! cargo run --release -p ember-core --example audio_mel -- \
//!     <waveform.npy|waveform.f32> <out-prefix> [fixture-name]
//! ```
//!
//! Writes:
//!   `<prefix>.features.f32`  raw little-endian f32 `[mel_frames * mel_bins]`
//!   `<prefix>.mask.i32`      raw little-endian i32 `[mel_frames]`
//!   `<prefix>.meta.json`     capacity, extents, digests, status
//!
//! Exit codes: `0` staged, `2` the frontend rejected the waveform (metadata
//! still written, with the rejection text), `1` usage or I/O failure.

use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use ember_core::audio::preprocess_samples_with_floor;
use ember_core::contract::AudioCapacity;
use sha2::{Digest, Sha256};

/// The E2B package contract this branch stages (`AudioCapacity` version 1).
fn e2b_capacity() -> AudioCapacity {
    AudioCapacity {
        version: 1,
        feature_slots: 4,
        soft_tokens_per_request: 750,
        mel_frames_per_request: 2_999,
        mel_bins: 128,
        samples_per_request: 480_000,
        sample_rate: 16_000,
        soft_token_buckets: vec![64, 128, 256, 512, 750],
        audio_token: 258_881,
        boa_token: 256_000,
        eoa_token: 258_883,
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

const NPY_MAGIC: &[u8] = b"\x93NUMPY";

/// The data block of a one-dimensional, C-order, little-endian `f32` `.npy`
/// file. The b12x fixtures are written by `numpy.save`, so the exact waveform
/// sits behind a versioned header; anything else is refused rather than read as
/// samples.
fn npy_f32_payload<'a>(path: &Path, bytes: &'a [u8]) -> Result<&'a [u8], String> {
    let bad = |why: &str| format!("{} is not a valid f32 .npy file: {why}", path.display());
    let (&major, &minor) = bytes
        .get(6)
        .zip(bytes.get(7))
        .ok_or_else(|| bad("truncated magic"))?;
    let (header_len, at) = match (major, minor) {
        (1, _) => {
            let n = bytes
                .get(8..10)
                .ok_or_else(|| bad("truncated header length"))?;
            (u16::from_le_bytes([n[0], n[1]]) as usize, 10)
        }
        (2 | 3, _) => {
            let n: [u8; 4] = bytes
                .get(8..12)
                .ok_or_else(|| bad("truncated header length"))?
                .try_into()
                .expect("four bytes");
            (u32::from_le_bytes(n) as usize, 12)
        }
        _ => return Err(bad("unsupported .npy version")),
    };
    let header = bytes
        .get(at..at + header_len)
        .ok_or_else(|| bad("truncated header"))?;
    let text = std::str::from_utf8(header).map_err(|_| bad("non-UTF-8 header"))?;
    if !text.contains("'descr': '<f4'") || !text.contains("'fortran_order': False") {
        return Err(bad("only little-endian f32, C order is accepted"));
    }
    let shape = text
        .split_once("'shape': (")
        .map(|(_, rest)| rest)
        .ok_or_else(|| bad("no shape"))?;
    let end = shape
        .find(|c: char| !c.is_ascii_digit())
        .ok_or_else(|| bad("unterminated shape"))?;
    let samples: usize = shape[..end].parse().map_err(|_| bad("bad shape length"))?;
    if !shape[end..].starts_with(",)") {
        return Err(bad("only a single sample dimension is accepted"));
    }
    let want = samples
        .checked_mul(4)
        .ok_or_else(|| bad("shape overflows"))?;
    let data = bytes
        .get(at + header_len..)
        .ok_or_else(|| bad("missing data block"))?;
    if samples == 0 || data.len() != want {
        return Err(bad("data length does not match the shape"));
    }
    Ok(data)
}

fn read_wave(path: &Path) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WAVE") {
        return Err(format!(
            "{} is a WAV container; pass the fixture's .f32.npy (the exact f32 array \
             the reference processor consumed), not the PCM16 WAV",
            path.display()
        ));
    }
    let raw = if bytes.starts_with(NPY_MAGIC) {
        npy_f32_payload(path, &bytes)?
    } else {
        &bytes
    };
    if raw.is_empty() || raw.len() % 4 != 0 {
        return Err(format!(
            "{} carries {} bytes, not a whole number of little-endian f32 samples",
            path.display(),
            raw.len()
        ));
    }
    Ok(raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn write_meta(path: &Path, value: &serde_json::Value) -> Result<(), String> {
    let text =
        serde_json::to_string_pretty(value).map_err(|e| format!("serialize metadata: {e}"))?;
    fs::write(path, text + "\n").map_err(|e| format!("write {}: {e}", path.display()))
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 2 || args.len() > 3 {
        eprintln!(
            "usage: audio_mel <waveform.npy|waveform.f32> <out-prefix> [fixture-name]\n\
             reads a 16 kHz little-endian f32 waveform (NumPy .npy or bare samples), \
             stages the E2B host mel, and writes \
             <prefix>.features.f32 / <prefix>.mask.i32 / <prefix>.meta.json"
        );
        return ExitCode::from(1);
    }
    let input_path = Path::new(&args[0]);
    let prefix = Path::new(&args[1]);
    let fixture = args.get(2).cloned();

    let capacity = e2b_capacity();
    let capacity_json = serde_json::json!({
        "version": capacity.version,
        "feature_slots": capacity.feature_slots,
        "soft_tokens_per_request": capacity.soft_tokens_per_request,
        "mel_frames_per_request": capacity.mel_frames_per_request,
        "mel_bins": capacity.mel_bins,
        "samples_per_request": capacity.samples_per_request,
        "sample_rate": capacity.sample_rate,
        "soft_token_buckets": capacity.soft_token_buckets,
        "audio_token": capacity.audio_token,
        "boa_token": capacity.boa_token,
        "eoa_token": capacity.eoa_token,
    });

    let wave = match read_wave(input_path) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("audio_mel: {e}");
            return ExitCode::from(1);
        }
    };
    let input_bytes: Vec<u8> = wave.iter().flat_map(|v| v.to_le_bytes()).collect();
    let input_sha = sha256_hex(&input_bytes);
    drop(input_bytes);
    let (input_min, input_max) = if wave.is_empty() {
        (None, None)
    } else {
        (
            Some(wave.iter().copied().fold(f32::INFINITY, f32::min)),
            Some(wave.iter().copied().fold(f32::NEG_INFINITY, f32::max)),
        )
    };
    let usable_samples = wave.len().min(capacity.samples_per_request as usize);

    let meta_path_string = format!("{}.meta.json", prefix.display());
    let meta_path = Path::new(&meta_path_string);
    // The parity kit grades the mel algorithm, not admission, and its fixture
    // set includes digital silence. Pass the explicit diagnostic floor so the
    // reference's silence row can still be reproduced.
    match preprocess_samples_with_floor(&wave, capacity.sample_rate as u32, &capacity, 0.0) {
        Ok(got) => {
            let feature_bytes: Vec<u8> =
                got.features.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mask_bytes: Vec<u8> = got
                .feature_mask
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let features_path = format!("{}.features.f32", prefix.display());
            let mask_path = format!("{}.mask.i32", prefix.display());
            if let Err(e) = fs::write(&features_path, &feature_bytes) {
                eprintln!("audio_mel: write {features_path}: {e}");
                return ExitCode::from(1);
            }
            if let Err(e) = fs::write(&mask_path, &mask_bytes) {
                eprintln!("audio_mel: write {mask_path}: {e}");
                return ExitCode::from(1);
            }
            let valid_frames = got.feature_mask.iter().filter(|v| **v != 0).count();
            let meta = serde_json::json!({
                "tool": "ember-core/examples/audio_mel.rs",
                "status": "ok",
                "fixture": fixture,
                "capacity": capacity_json,
                "input": {
                    "path": input_path.display().to_string(),
                    "samples": wave.len(),
                    "sample_rate": capacity.sample_rate,
                    "used_samples": usable_samples,
                    "truncated_samples": wave.len() - usable_samples,
                    "min": input_min,
                    "max": input_max,
                    "sha256": input_sha,
                },
                "output": {
                    "arena_frames": got.feature_mask.len(),
                    "mel_bins": capacity.mel_bins,
                    "num_frames": got.num_frames,
                    "num_tokens": got.num_tokens,
                    "valid_frames": valid_frames,
                    "features_file": features_path,
                    "features_len": got.features.len(),
                    "features_sha256": sha256_hex(&feature_bytes),
                    "mask_file": mask_path,
                    "mask_len": got.feature_mask.len(),
                    "mask_sha256": sha256_hex(&mask_bytes),
                },
            });
            if let Err(e) = write_meta(meta_path, &meta) {
                eprintln!("audio_mel: {e}");
                return ExitCode::from(1);
            }
            println!(
                "AUDIO_MEL {{\"status\":\"ok\",\"fixture\":{},\"samples\":{},\"used_samples\":{},\"num_frames\":{},\"num_tokens\":{},\"arena_frames\":{}}}",
                fixture.as_deref().map_or("null".to_string(), |f| serde_json::to_string(f).unwrap()),
                wave.len(),
                usable_samples,
                got.num_frames,
                got.num_tokens,
                got.feature_mask.len(),
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            let message = e.to_string();
            let meta = serde_json::json!({
                "tool": "ember-core/examples/audio_mel.rs",
                "status": "error",
                "error": message,
                "fixture": fixture,
                "capacity": capacity_json,
                "input": {
                    "path": input_path.display().to_string(),
                    "samples": wave.len(),
                    "sample_rate": capacity.sample_rate,
                    "used_samples": usable_samples,
                    "truncated_samples": wave.len() - usable_samples,
                    "min": input_min,
                    "max": input_max,
                    "sha256": input_sha,
                },
            });
            if let Err(meta_err) = write_meta(meta_path, &meta) {
                eprintln!("audio_mel: {meta_err}");
                return ExitCode::from(1);
            }
            println!(
                "AUDIO_MEL {{\"status\":\"error\",\"fixture\":{},\"samples\":{},\"error\":{}}}",
                fixture
                    .as_deref()
                    .map_or("null".to_string(), |f| serde_json::to_string(f).unwrap()),
                wave.len(),
                serde_json::to_string(&message).unwrap(),
            );
            ExitCode::from(2)
        }
    }
}
