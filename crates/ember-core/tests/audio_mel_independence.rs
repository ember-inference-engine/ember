//! Recorded-input and independent-oracle tests for the Gemma 4 host mel.
//!
//! `docs/receipts/audio-mel/receipt.csv` grades the staged arena against the
//! processor's arrays at 2e-6. These tests pin Ember's arena byte for byte on
//! the same seven fixture waveforms (the digests were recorded from the
//! pre-rewrite frontend) and check the arithmetic a second time with a direct
//! DFT and a dense triangular filterbank written from the definitions in this
//! file. A rewrite that moves a window tap, an FFT twiddle, a band edge or the
//! token recurrence fails one or the other.

use std::path::Path;

use ember_core::audio::{preprocess_samples_with_floor, preprocess_wav_with_floor};
use ember_core::contract::AudioCapacity;
use sha2::{Digest, Sha256};

const FRAME_LENGTH: usize = 320;
const HOP: usize = 160;
const FFT: usize = 512;
const FREQ_BINS: usize = FFT / 2 + 1;
const MEL_BINS: usize = 128;
const MAX_FREQ: f64 = 8_000.0;
const MEL_FLOOR: f64 = 1e-3;

/// The Gemma 4 E2B contract the fixtures were staged under.
fn capacity(samples: u64) -> AudioCapacity {
    let padded = samples.div_ceil(128) * 128;
    let frames = (padded + 160 - 321) / 160 + 1;
    AudioCapacity {
        version: 1,
        feature_slots: 4,
        soft_tokens_per_request: 750,
        mel_frames_per_request: frames,
        mel_bins: 128,
        samples_per_request: samples,
        sample_rate: 16_000,
        soft_token_buckets: vec![64, 128, 256, 512, 750],
        audio_token: 258_881,
        boa_token: 256_000,
        eoa_token: 258_883,
    }
}

fn fixture(name: &str) -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/history/receipts/acceptance-2026-10-29/fixtures/audio")
        .join(format!("{name}.wav"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn sha256(bytes: &[u8]) -> String {
    let mut digest = Sha256::new();
    digest.update(bytes);
    hex::encode(digest.finalize())
}

/// `(fixture, frames, tokens, features sha256, mask sha256)`. The digests are
/// the pre-rewrite frontend's output for the decoded WAV, recorded on the base
/// tree before the arithmetic was replaced.
const RECORDED: [(&str, u32, u32, &str, &str); 7] = [
    (
        "beeps3",
        87,
        22,
        "f3204eb823b9c193515d2c622b79bc87296bb64a23a51a59719ab254da7064ba",
        "d924176f78a6c327913e2390f8f961552f525d7ce9a891918cefeac03cb87374",
    ),
    (
        "beeps5",
        122,
        31,
        "627f391d254b8937200d6148e367ac3e75f5c989e7054a1120c4612b1eeb46b4",
        "049a235b99b4826f67d903963bf41932c0a0a457b02aa9438b90bd1c7fdd256e",
    ),
    (
        "cap30-30.1s",
        2999,
        750,
        "faeee04f18dda6b36dd3324a95c56bb6251a251bf888b7bfc14460f2f4c9053e",
        "b33e2ad7a70892c7a91d6958e39ff22ad7497f64ecd58278e965df2183b20229",
    ),
    (
        "noisewords4",
        102,
        26,
        "d72f4df6cf3307a781bc93cf70bb7b23afaf8ed0827233395865d5ecb8e04646",
        "8955cfe613621f4bb916417d3c671c075b442f03fd07e35ed61124ff4dbe9beb",
    ),
    (
        "silence",
        87,
        22,
        "a8de60ec52fd459916be2d2f766ef6ce92fa14b923417002a7f7caeb1934b604",
        "d924176f78a6c327913e2390f8f961552f525d7ce9a891918cefeac03cb87374",
    ),
    (
        "speechdigits5",
        190,
        48,
        "f99a69a367a4c98c9c1ef62182f33171711767db031f788e05959f1af5d784b0",
        "9680bebabfa4067acfd8972667f6e49a3706fb463d58f436bbc92398b5ab87a0",
    ),
    (
        "tonepair",
        75,
        19,
        "e5c541886e6a19695e5d5a40a6611d209ef69d846b003251eb80dad32325cdcc",
        "63358248de0315cb912eeb025d69bbab04a04371e7a58e0751616206144dbe16",
    ),
];

#[test]
fn the_recorded_fixtures_reproduce_the_staged_arena_byte_for_byte() {
    // 750 tokens over 2,999 frames is the cap; the fixtures include 30.1 s.
    let cap = capacity(480_000);
    for (name, frames, tokens, features_sha, mask_sha) in RECORDED {
        let wav = fixture(name);
        // The parity fixtures include digital silence; the replay floor is 0.0.
        let got =
            preprocess_wav_with_floor(&wav, &cap, 0.0).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(got.num_frames, frames, "{name} frames");
        assert_eq!(got.num_tokens, tokens, "{name} tokens");
        assert_eq!(
            got.features.len(),
            cap.mel_frames_per_request as usize * MEL_BINS,
            "{name} arena"
        );
        assert_eq!(
            got.feature_mask.len(),
            cap.mel_frames_per_request as usize,
            "{name} mask arena"
        );
        let features: Vec<u8> = got.features.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mask: Vec<u8> = got
            .feature_mask
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(sha256(&features), features_sha, "{name} features");
        assert_eq!(sha256(&mask), mask_sha, "{name} mask");
    }
}

/// The periodic Hann window, quantised to f32 as the staged arena requires.
fn hann() -> Vec<f64> {
    (0..FRAME_LENGTH)
        .map(|i| {
            let phase = 2.0 * std::f64::consts::PI * i as f64 / FRAME_LENGTH as f64;
            f64::from((0.5 - 0.5 * phase.cos()) as f32)
        })
        .collect()
}

/// Magnitudes of the 257 non-negative bins by the DFT definition, each
/// quantised to f32 exactly as the staged arena's numeric contract states.
fn direct_magnitudes(frame: &[f64; FFT]) -> Vec<f64> {
    (0..FREQ_BINS)
        .map(|k| {
            let mut re = 0.0;
            let mut im = 0.0;
            for (n, sample) in frame.iter().enumerate() {
                let angle = -2.0 * std::f64::consts::PI * (k * n) as f64 / FFT as f64;
                re += sample * angle.cos();
                im += sample * angle.sin();
            }
            f64::from((re * re + im * im).sqrt() as f32)
        })
        .collect()
}

fn hz_to_mel(hz: f64) -> f64 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f64) -> f64 {
    700.0 * (10.0f64.powf(mel / 2595.0) - 1.0)
}

/// The dense triangular HTK filterbank over linearly spaced bin frequencies.
fn dense_bands() -> Vec<Vec<f64>> {
    let low = hz_to_mel(0.0);
    let high = hz_to_mel(MAX_FREQ);
    let step = (high - low) / (MEL_BINS + 1) as f64;
    let edges: Vec<f64> = (0..MEL_BINS + 2)
        .map(|j| {
            mel_to_hz(if j == MEL_BINS + 1 {
                high
            } else {
                low + j as f64 * step
            })
        })
        .collect();
    (0..MEL_BINS)
        .map(|k| {
            (0..FREQ_BINS)
                .map(|bin| {
                    let hz = if bin == FREQ_BINS - 1 {
                        MAX_FREQ
                    } else {
                        bin as f64 * (MAX_FREQ / (FREQ_BINS - 1) as f64)
                    };
                    let down = (hz - edges[k]) / (edges[k + 1] - edges[k]);
                    let up = (edges[k + 2] - hz) / (edges[k + 2] - edges[k + 1]);
                    down.min(up).max(0.0)
                })
                .collect()
        })
        .collect()
}

#[test]
fn a_direct_dft_and_dense_filterbank_agree_with_the_staged_features() {
    // A deterministic, non-symmetric waveform: two tones and a slow ramp.
    let samples: Vec<f32> = (0..3_200)
        .map(|i| {
            let t = i as f64 / 16_000.0;
            let ramp = i as f64 / 3_200.0 - 0.5;
            (0.4 * (2.0 * std::f64::consts::PI * 437.0 * t).sin()
                + 0.3 * (2.0 * std::f64::consts::PI * 1_911.0 * t).cos()
                + 0.1 * ramp) as f32
        })
        .collect();
    let cap = capacity(3_200);
    let got = preprocess_samples_with_floor(&samples, 16_000, &cap, 0.0).unwrap();

    let window = hann();
    let bands = dense_bands();
    for frame in 0..3 {
        let mut windowed = [0.0f64; FFT];
        let first = (frame * HOP) as isize - (FRAME_LENGTH / 2) as isize;
        for (j, weight) in window.iter().enumerate() {
            let index = first + j as isize;
            let sample = if index >= 0 {
                samples.get(index as usize).copied().unwrap_or(0.0)
            } else {
                0.0
            };
            windowed[j] = f64::from((f64::from(sample) * weight) as f32);
        }
        let mag = direct_magnitudes(&windowed);
        for (band, weights) in bands.iter().enumerate() {
            let energy: f64 = mag
                .iter()
                .zip(weights)
                .map(|(magnitude, weight)| magnitude * weight)
                .sum();
            let expected = (energy + MEL_FLOOR).ln();
            let actual = f64::from(got.features[frame * MEL_BINS + band]);
            assert!(
                (actual - expected).abs() <= 1e-6,
                "frame {frame} band {band}: staged {actual}, direct {expected}"
            );
        }
    }
}

#[test]
fn a_constant_field_stages_flat_log_energy_and_decays_to_the_floor() {
    // A pure DC clip is removed by the no-speech gate; pass the replay floor.
    let cap = capacity(1_600);
    let got = preprocess_samples_with_floor(&vec![0.25; 1_600], 16_000, &cap, 0.0).unwrap();
    assert_eq!(got.num_frames, 10);
    assert_eq!(got.num_tokens, 3);
    // Frame 0 carries the semicausal zero prefix; frames 1..8 see the whole
    // window over the constant, so their bands must be identical.
    let settled = &got.features[MEL_BINS..2 * MEL_BINS];
    for frame in 2..9 {
        assert_eq!(
            &got.features[frame * MEL_BINS..(frame + 1) * MEL_BINS],
            settled,
            "frame {frame} differs from frame 1"
        );
    }
    assert!(got.features[..MEL_BINS]
        .iter()
        .zip(settled)
        .any(|(first, later)| first != later));
    // The row past the nine valid frames is zero: frame 9's probe sample,
    // 9*160 + 160 = 1600, is not inside the 1,600-sample input, so the mask
    // row is zero even though the window itself would cover staged samples.
    assert!(got.features[9 * MEL_BINS..].iter().all(|v| *v == 0.0));
    assert_eq!(got.feature_mask[9], 0);
}
