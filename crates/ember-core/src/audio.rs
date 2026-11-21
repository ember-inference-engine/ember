//! Gemma 4's host log-mel frontend and the strict WAV request decoder.
//!
//! The algorithm is pinned to b12x's `harness/gemma4/audio/host_mel.cpp`,
//! itself graded against the reference processor's arrays: 480,000-sample
//! truncation, pad to a multiple of 128, a 160-sample semicausal prepend, periodic
//! float32 Hann window, float64 512-point rFFT, 128 HTK mel filters, `log(mel +
//! 1e-3)`, then the frame mask and the two stride-2 token recurrences. Internal
//! precision follows the oracle; only the window and final features are f32.

use crate::contract::AudioCapacity;
use crate::{Error, Result};

const FRAME_LENGTH: usize = 320;
const HOP: usize = 160;
const FFT: usize = 512;
const FREQ_BINS: usize = FFT / 2 + 1;
const MEL_BINS: usize = 128;
const MAX_FREQ: f64 = 8_000.0;
const MEL_FLOOR: f64 = 1e-3;
const PAD_MULTIPLE: usize = 128;
const MAX_SOFT_TOKENS: u64 = 750;

/// AC-coupled RMS floor for the no-speech gate, in full-scale sample units.
///
/// Measured on the b12x fixture set at 16 kHz: digital silence and a constant
/// DC offset have exactly zero AC RMS; a deterministic ±16-LSB dither clip has
/// 2.9e-4; the quietest speech fixture (`speechdigits5`) has 0.113; `beeps3`,
/// `beeps5` and `tonepair` measure 0.220, 0.219 and 0.313. `1e-3` (−60 dBFS)
/// is above the dither and about 100x below the quietest speech, so the gate
/// refuses clips with no measurable AC energy without clipping a real
/// recording. This is an energy floor, not a VAD: quiet but voiced audio above
/// the floor is staged unchanged. A caller that needs a different boundary (a
/// diagnostic host-mel replay of the silence fixture, or a quieter deployment)
/// can pass an explicit floor; `0.0` disables the gate.
pub const NO_SPEECH_RMS_FLOOR: f32 = 1e-3;

/// AC-coupled energy of a decoded clip, measured before the mel arena is built.
///
/// The DC term is removed before the peak and RMS, so a constant offset (which
/// has a large raw peak but no speech) reads as zero activity. This is what
/// keeps a DC-offset upload from passing a naive `max |sample|` gate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioActivity {
    pub dc_offset: f32,
    pub ac_rms: f32,
    pub ac_peak: f32,
}

impl AudioActivity {
    /// Measure one clip. The sample slice is the part that will be staged
    /// (after the package cap), so a silent tail on a long clip does not hide
    /// speech that is present.
    #[must_use]
    pub fn measure(samples: &[f32]) -> Self {
        if samples.is_empty() {
            return Self {
                dc_offset: 0.0,
                ac_rms: 0.0,
                ac_peak: 0.0,
            };
        }
        let mean = samples.iter().map(|v| f64::from(*v)).sum::<f64>() / samples.len() as f64;
        let mut sum_sq = 0.0f64;
        let mut peak = 0.0f64;
        for sample in samples {
            let ac = f64::from(*sample) - mean;
            sum_sq += ac * ac;
            peak = peak.max(ac.abs());
        }
        Self {
            dc_offset: mean as f32,
            ac_rms: (sum_sq / samples.len() as f64).sqrt() as f32,
            ac_peak: peak as f32,
        }
    }

    /// Whether this clip has less AC energy than `rms_floor`. A floor of `0.0`
    /// disables the gate; negative or non-finite floors are rejected by the
    /// preprocessors before this is called.
    #[must_use]
    pub fn is_no_speech(&self, rms_floor: f32) -> bool {
        self.ac_rms < rms_floor
    }

    #[must_use]
    pub fn no_speech(&self, rms_floor: f32) -> NoSpeech {
        NoSpeech {
            dc_offset: self.dc_offset,
            ac_rms: self.ac_rms,
            ac_peak: self.ac_peak,
            floor: rms_floor,
        }
    }
}

/// A typed refusal for an upload with no measurable speech energy. The metric
/// and the floor are kept as fields so the HTTP seam can expose them without
/// parsing a message.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoSpeech {
    pub dc_offset: f32,
    pub ac_rms: f32,
    pub ac_peak: f32,
    pub floor: f32,
}

impl std::fmt::Display for NoSpeech {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "no_speech: audio RMS {:.6} (peak {:.6}, DC {:+.6}) is below the {:.6} floor; \
             nothing to transcribe",
            self.ac_rms, self.ac_peak, self.dc_offset, self.floor
        )
    }
}

impl std::error::Error for NoSpeech {}

fn check_no_speech_floor(rms_floor: f32) -> Result<()> {
    if !rms_floor.is_finite() || rms_floor < 0.0 {
        return Err(invalid(
            "audio no-speech RMS floor must be finite and nonnegative",
        ));
    }
    Ok(())
}

/// One request's staged mel. `features` and `feature_mask` cover the package's
/// full padded arena so a shorter request cannot expose a predecessor's rows;
/// `num_frames` and `num_tokens` are the exact valid extents.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioInputs {
    pub features: Vec<f32>,
    pub feature_mask: Vec<i32>,
    pub num_frames: u32,
    pub num_tokens: u32,
}

fn invalid(msg: impl Into<String>) -> Error {
    Error::Container(msg.into())
}

fn capacity_ints(capacity: &AudioCapacity) -> Result<(usize, usize, usize)> {
    if capacity.version != 1 {
        return Err(invalid(format!(
            "unknown AudioCapacity version {} (supported: 1)",
            capacity.version
        )));
    }
    if capacity.sample_rate != 16_000 {
        return Err(invalid(format!(
            "unsupported audio sample rate {} Hz (only 16000 Hz is accepted)",
            capacity.sample_rate
        )));
    }
    if capacity.mel_bins != MEL_BINS as u64 {
        return Err(invalid(format!(
            "unsupported mel bin count {} (only 128 is accepted)",
            capacity.mel_bins
        )));
    }
    if capacity.soft_tokens_per_request == 0 || capacity.soft_tokens_per_request > MAX_SOFT_TOKENS {
        return Err(invalid(format!(
            "audio soft-token cap {} is outside 1..=750",
            capacity.soft_tokens_per_request
        )));
    }
    if capacity.samples_per_request == 0 {
        return Err(invalid("audio sample capacity is zero"));
    }
    let samples = usize::try_from(capacity.samples_per_request)
        .map_err(|_| invalid("audio sample capacity does not fit this host"))?;
    let frames = usize::try_from(capacity.mel_frames_per_request)
        .map_err(|_| invalid("audio frame capacity does not fit this host"))?;
    let padded = samples
        .checked_add(PAD_MULTIPLE - 1)
        .ok_or_else(|| invalid("audio sample capacity overflow"))?
        / PAD_MULTIPLE
        * PAD_MULTIPLE;
    let expected_frames = if padded + FRAME_LENGTH / 2 >= FRAME_LENGTH + 1 {
        (padded + FRAME_LENGTH / 2 - (FRAME_LENGTH + 1)) / HOP + 1
    } else {
        0
    };
    if frames != expected_frames {
        return Err(invalid(format!(
            "audio declares {frames} mel frames but {} samples produce {expected_frames}",
            capacity.samples_per_request
        )));
    }
    if frames == 0 || frames.checked_mul(MEL_BINS).is_none() {
        return Err(invalid("audio mel geometry is empty or overflows"));
    }
    Ok((samples, frames, MEL_BINS))
}

/// Stage float32 waveforms already decoded at the package's rate. The oracle's
/// fixture set includes finite samples slightly outside [-1, 1] (a synthesizer
/// overshoot), so only finiteness is enforced; WAV decoding supplies its own
/// PCM16 domain.
pub fn preprocess_samples(
    samples_in: &[f32],
    sample_rate: u32,
    capacity: &AudioCapacity,
) -> Result<AudioInputs> {
    preprocess_samples_with_floor(samples_in, sample_rate, capacity, NO_SPEECH_RMS_FLOOR)
}

/// Stage samples with an explicit no-speech floor. See
/// [`preprocess_samples`] for the default. The activity check runs on the
/// truncated PCM before the mel loop, so a silent clip costs O(samples) rather
/// than O(padded frames × 128) and never reaches a graph.
pub fn preprocess_samples_with_floor(
    samples_in: &[f32],
    sample_rate: u32,
    capacity: &AudioCapacity,
    rms_floor: f32,
) -> Result<AudioInputs> {
    check_no_speech_floor(rms_floor)?;
    let (max_samples, frames, bins) = capacity_ints(capacity)?;
    if sample_rate != capacity.sample_rate as u32 {
        return Err(invalid(format!(
            "audio is {} Hz; this package requires {} Hz",
            sample_rate, capacity.sample_rate
        )));
    }
    if samples_in.is_empty() {
        return Err(invalid("audio segment is empty"));
    }
    if samples_in.iter().any(|v| !v.is_finite()) {
        return Err(invalid("audio samples must be finite floats"));
    }
    let n_raw = samples_in.len();
    let n = n_raw.min(max_samples);
    let activity = AudioActivity::measure(&samples_in[..n]);
    if activity.is_no_speech(rms_floor) {
        return Err(Error::NoSpeech(activity.no_speech(rms_floor)));
    }
    let padded = n
        .checked_add(PAD_MULTIPLE - 1)
        .ok_or_else(|| invalid("audio sample count overflow"))?
        / PAD_MULTIPLE
        * PAD_MULTIPLE;
    let wave: Vec<f64> = samples_in[..n].iter().map(|v| f64::from(*v)).collect();

    let mut win = [0.0f64; FRAME_LENGTH];
    for (i, w) in win.iter_mut().enumerate() {
        let v = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / FRAME_LENGTH as f64).cos();
        *w = f64::from(v as f32);
    }
    let filters = mel_filters();

    let actual = if padded + FRAME_LENGTH / 2 >= FRAME_LENGTH + 1 {
        (padded + FRAME_LENGTH / 2 - (FRAME_LENGTH + 1)) / HOP + 1
    } else {
        0
    };
    if actual > frames {
        return Err(invalid(format!(
            "audio produced {actual} mel frames, exceeding the declared {frames}"
        )));
    }
    let mut features = vec![0.0f32; frames * bins];
    let mut feature_mask = vec![0i32; frames];
    let mut re = vec![0.0f64; FFT];
    let mut im = vec![0.0f64; FFT];
    let mut mag = vec![0.0f64; FREQ_BINS];
    for frame in 0..actual {
        re.fill(0.0);
        im.fill(0.0);
        let base = frame * HOP;
        for j in 0..FRAME_LENGTH {
            let idx = base as isize + j as isize - (FRAME_LENGTH / 2) as isize;
            let sample = if idx >= 0 {
                wave.get(idx as usize).copied().unwrap_or(0.0)
            } else {
                0.0
            };
            re[j] = f64::from((sample * win[j]) as f32);
        }
        fft_radix2(&mut re, &mut im);
        for f in 0..FREQ_BINS {
            mag[f] = f64::from((re[f] * re[f] + im[f] * im[f]).sqrt() as f32);
        }
        let probe = frame * HOP + FRAME_LENGTH / 2;
        let valid = probe < n;
        feature_mask[frame] = i32::from(valid);
        if valid {
            for k in 0..bins {
                let mut value = 0.0;
                for f in 0..FREQ_BINS {
                    value += mag[f] * filters[f * bins + k];
                }
                features[frame * bins + k] = (value + MEL_FLOOR).ln() as f32;
            }
        }
    }

    let from_mask = token_count(&feature_mask[..actual]);
    let from_length = length_tokens(n);
    if from_mask as i64 != from_length {
        return Err(invalid(format!(
            "audio token recurrences disagree: mask {from_mask}, length {from_length}"
        )));
    }
    if from_mask as u64 > capacity.soft_tokens_per_request {
        return Err(invalid(format!(
            "audio produced {from_mask} soft tokens, exceeding the {}-token cap",
            capacity.soft_tokens_per_request
        )));
    }
    Ok(AudioInputs {
        features,
        feature_mask,
        num_frames: u32::try_from(actual)
            .map_err(|_| invalid("audio frame count does not fit the ABI"))?,
        num_tokens: u32::try_from(from_mask)
            .map_err(|_| invalid("audio token count does not fit the ABI"))?,
    })
}

/// Strict RIFF/WAVE PCM16 mono decoder. Only the package's declared sample
/// rate is accepted; resampling, float WAV, compression, extra channels,
/// truncated chunks and trailing bytes all fail closed.
pub fn preprocess_wav(wav: &[u8], capacity: &AudioCapacity) -> Result<AudioInputs> {
    preprocess_wav_with_floor(wav, capacity, NO_SPEECH_RMS_FLOOR)
}

/// Decode a WAV with an explicit no-speech floor. The gate runs after the
/// container and PCM domain checks (so an unsupported format still names its
/// own defect) and before the mel arena. `0.0` disables it for diagnostic
/// replays.
pub fn preprocess_wav_with_floor(
    wav: &[u8],
    capacity: &AudioCapacity,
    rms_floor: f32,
) -> Result<AudioInputs> {
    check_no_speech_floor(rms_floor)?;
    let (max_samples, _, _) = capacity_ints(capacity)?;
    if wav.len() < 12 || &wav[..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        return Err(invalid("audio is not a RIFF/WAVE file"));
    }
    let riff_size = u32::from_le_bytes(wav[4..8].try_into().expect("four bytes")) as usize;
    if riff_size
        .checked_add(8)
        .filter(|n| *n == wav.len())
        .is_none()
    {
        return Err(invalid("WAV RIFF size does not match the upload length"));
    }
    let mut at = 12usize;
    let mut fmt: Option<(u16, u16, u32, u16)> = None;
    let mut data: Option<&[u8]> = None;
    while at < wav.len() {
        if wav.len() - at < 8 {
            return Err(invalid("truncated WAV chunk header"));
        }
        let id = &wav[at..at + 4];
        let size = u32::from_le_bytes(wav[at + 4..at + 8].try_into().expect("four bytes")) as usize;
        let body = at + 8;
        let end = body
            .checked_add(size)
            .filter(|end| *end <= wav.len())
            .ok_or_else(|| invalid("truncated WAV chunk body"))?;
        if id == b"fmt " {
            if fmt.is_some() || size < 16 {
                return Err(invalid("WAV must contain one valid fmt chunk"));
            }
            let format = u16::from_le_bytes(wav[body..body + 2].try_into().expect("two bytes"));
            let channels =
                u16::from_le_bytes(wav[body + 2..body + 4].try_into().expect("two bytes"));
            let rate = u32::from_le_bytes(wav[body + 4..body + 8].try_into().expect("four bytes"));
            let byte_rate =
                u32::from_le_bytes(wav[body + 8..body + 12].try_into().expect("four bytes"));
            let align =
                u16::from_le_bytes(wav[body + 12..body + 14].try_into().expect("two bytes"));
            let bits = u16::from_le_bytes(wav[body + 14..body + 16].try_into().expect("two bytes"));
            if size != 16 {
                return Err(invalid("WAV fmt chunk must be 16-byte PCM"));
            }
            if format != 1 || bits != 16 {
                return Err(invalid("unsupported WAV encoding; expected PCM16"));
            }
            if channels != 1 {
                return Err(invalid("unsupported audio channel count; expected mono"));
            }
            if rate != capacity.sample_rate as u32 {
                return Err(invalid(format!(
                    "audio sample rate {rate} Hz does not match the package's {} Hz",
                    capacity.sample_rate
                )));
            }
            if align != 2 || byte_rate != rate.saturating_mul(2) {
                return Err(invalid("WAV byte rate/alignment is inconsistent"));
            }
            fmt = Some((format, channels, rate, bits));
        } else if id == b"data" {
            if data.is_some() {
                return Err(invalid("WAV contains more than one data chunk"));
            }
            if size == 0 || !size.is_multiple_of(2) {
                return Err(invalid(
                    "WAV PCM data must be a nonempty whole sample count",
                ));
            }
            data = Some(&wav[body..end]);
        }
        at = end + (size & 1);
    }
    if fmt.is_none() {
        return Err(invalid("WAV has no fmt chunk"));
    }
    let data = data.ok_or_else(|| invalid("WAV has no data chunk"))?;
    let count = data.len() / 2;
    // The reference truncates at the 30 s cap (the cap30 fixture is 30.1 s).
    // Keep that behavior, but bound the upload to one extra second so a client
    // cannot force an arbitrarily large decode.
    let upload_limit = max_samples
        .checked_add(capacity.sample_rate as usize)
        .ok_or_else(|| invalid("audio upload limit overflow"))?;
    if count > upload_limit {
        return Err(invalid(format!(
            "audio has {count} samples, exceeding the {upload_limit}-sample upload limit"
        )));
    }
    let samples: Vec<f32> = data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| f32::from(i16::from_le_bytes(*b)) / 32768.0)
        .collect();
    preprocess_samples_with_floor(&samples, capacity.sample_rate as u32, capacity, rms_floor)
}

/// The SSCP soft-token count for a padded mask arena. Admission re-runs this
/// over the staged mask instead of trusting the producer's `num_tokens`.
#[must_use]
pub fn token_count_for_mask(mask: &[i32]) -> u32 {
    token_count(mask) as u32
}

fn token_count(mask: &[i32]) -> usize {
    let mut current = mask.to_vec();
    for _ in 0..2 {
        if current.is_empty() {
            break;
        }
        let out_len = (current.len() - 1) / 2 + 1;
        current = current.iter().step_by(2).take(out_len).copied().collect();
    }
    current.iter().map(|v| usize::from(*v != 0)).sum()
}

fn length_tokens(samples: usize) -> i64 {
    let mut t = if samples + FRAME_LENGTH / 2 >= FRAME_LENGTH + 1 {
        ((samples + FRAME_LENGTH / 2 - (FRAME_LENGTH + 1)) / HOP + 1) as i64
    } else {
        0
    };
    for _ in 0..2 {
        if t == 0 {
            break;
        }
        t = (t - 1) / 2 + 1;
    }
    t.min(MAX_SOFT_TOKENS as i64)
}

fn hertz_to_mel_htk(f: f64) -> f64 {
    2595.0 * (1.0 + f / 700.0).log10()
}

fn mel_to_hertz_htk(m: f64) -> f64 {
    700.0 * (10.0f64.powf(m / 2595.0) - 1.0)
}

fn linspace(start: f64, stop: f64, n: usize) -> Vec<f64> {
    if n == 1 {
        return vec![start];
    }
    let step = (stop - start) / (n - 1) as f64;
    (0..n)
        .map(|i| {
            if i + 1 == n {
                stop
            } else {
                start + i as f64 * step
            }
        })
        .collect()
}

fn mel_filters() -> Vec<f64> {
    let mel = linspace(
        hertz_to_mel_htk(0.0),
        hertz_to_mel_htk(MAX_FREQ),
        MEL_BINS + 2,
    );
    let hz: Vec<f64> = mel.into_iter().map(mel_to_hertz_htk).collect();
    let fft_hz = linspace(0.0, MAX_FREQ, FREQ_BINS);
    let mut filters = vec![0.0; FREQ_BINS * MEL_BINS];
    for k in 0..MEL_BINS {
        let down_den = hz[k + 1] - hz[k];
        let up_den = hz[k + 2] - hz[k + 1];
        for f in 0..FREQ_BINS {
            let down = (fft_hz[f] - hz[k]) / down_den;
            let up = (hz[k + 2] - fft_hz[f]) / up_den;
            filters[f * MEL_BINS + k] = down.min(up).max(0.0);
        }
    }
    filters
}

fn fft_radix2(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let angle = -2.0 * std::f64::consts::PI / len as f64;
        let (wr, wi) = (angle.cos(), angle.sin());
        for start in (0..n).step_by(len) {
            let (mut cr, mut ci) = (1.0, 0.0);
            for k in 0..len / 2 {
                let (ur, ui) = (re[start + k], im[start + k]);
                let (xr, xi) = (re[start + k + len / 2], im[start + k + len / 2]);
                let vr = xr * cr - xi * ci;
                let vi = xr * ci + xi * cr;
                re[start + k] = ur + vr;
                im[start + k] = ui + vi;
                re[start + k + len / 2] = ur - vr;
                im[start + k + len / 2] = ui - vi;
                let next = cr * wr - ci * wi;
                ci = cr * wi + ci * wr;
                cr = next;
            }
        }
        len <<= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn capacity(samples: u64) -> AudioCapacity {
        let padded = samples.div_ceil(128) * 128;
        let frames = (padded + 160 - 321) / 160 + 1;
        AudioCapacity {
            version: 1,
            feature_slots: 1,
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

    fn wav(samples: &[i16], rate: u32, channels: u16) -> Vec<u8> {
        let bits = 16u16;
        let align = channels * bits / 8;
        let data_len = samples.len() as u32 * 2;
        let mut out = Vec::with_capacity(44 + data_len as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_len).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&(rate * u32::from(align)).to_le_bytes());
        out.extend_from_slice(&align.to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_len.to_le_bytes());
        for s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    /// A deterministic 220 Hz tone at 0.25 full scale: comfortably above the
    /// no-speech floor, so a test that is not about the gate can stage it.
    fn tone_pcm(samples: usize) -> Vec<i16> {
        (0..samples)
            .map(|i| {
                (8_192.0 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16_000.0).sin()) as i16
            })
            .collect()
    }

    #[test]
    fn silence_has_the_pinned_mask_tokens_and_log_floor() {
        let cap = capacity(1_600);
        // This test pins the mel algorithm on digital silence, which is now
        // refused by the production default; pass the diagnostic 0.0 floor.
        let got = preprocess_samples_with_floor(&vec![0.0; 1_600], 16_000, &cap, 0.0).unwrap();
        assert_eq!(got.num_frames, 10);
        assert_eq!(got.num_tokens, 3);
        assert_eq!(got.feature_mask.len(), cap.mel_frames_per_request as usize);
        assert_eq!(
            got.features.len(),
            cap.mel_frames_per_request as usize * 128
        );
        assert_eq!(&got.feature_mask[..9], &[1; 9]);
        assert_eq!(got.feature_mask[9..], vec![0; got.feature_mask.len() - 9]);
        let floor = (MEL_FLOOR).ln() as f32;
        assert!(got.features[..9 * 128].iter().all(|v| *v == floor));
        assert!(got.features[9 * 128..].iter().all(|v| *v == 0.0));
    }

    #[test]
    fn samples_past_the_package_cap_are_truncated() {
        let cap = capacity(1_600);
        let got = preprocess_samples_with_floor(&vec![0.0; 2_000], 16_000, &cap, 0.0).unwrap();
        assert_eq!(got.num_frames, 10);
        assert_eq!(got.num_tokens, 3);
        let decoded =
            preprocess_wav_with_floor(&wav(&vec![0; 2_000], 16_000, 1), &cap, 0.0).unwrap();
        assert_eq!(
            decoded.num_frames, 10,
            "a bounded tail truncates at the cap"
        );
        assert!(
            preprocess_wav(&wav(&vec![0; 20_000], 16_000, 1), &cap).is_err(),
            "more than one second over the cap is refused"
        );
    }

    #[test]
    fn wav_pcm16_mono_at_the_package_rate_is_accepted() {
        let cap = capacity(1_600);
        let got = preprocess_wav(&wav(&tone_pcm(1_600), 16_000, 1), &cap).unwrap();
        assert_eq!(got.num_tokens, 3);
    }

    #[test]
    fn the_no_speech_floor_is_configurable_and_zero_disables_it() {
        let cap = capacity(1_600);
        let silence = vec![0.0; 1_600];
        assert!(
            preprocess_samples(&silence, 16_000, &cap).is_err(),
            "the production default refuses digital silence"
        );
        assert!(
            preprocess_samples_with_floor(&silence, 16_000, &cap, 0.0).is_ok(),
            "0.0 is the explicit diagnostic bypass"
        );
        assert!(
            preprocess_samples(&vec![0.01; 1_600], 16_000, &cap).is_err(),
            "a DC offset is no speech even at a larger amplitude"
        );
        assert!(
            preprocess_samples_with_floor(&vec![0.01; 1_600], 16_000, &cap, 0.0).is_ok(),
            "the bypass is about the gate, not the staging algorithm"
        );
        let err = preprocess_samples_with_floor(&silence, 16_000, &cap, f32::NAN)
            .expect_err("a non-finite floor must not disable the gate silently");
        assert!(err.to_string().contains("no-speech"), "{err}");
    }

    #[test]
    fn wav_negatives_fail_closed() {
        let cap = capacity(1_600);
        let good = wav(&[0; 100], 16_000, 1);
        assert!(preprocess_wav(&good[..20], &cap).is_err(), "truncated");
        assert!(
            preprocess_wav(&wav(&[0; 100], 8_000, 1), &cap)
                .unwrap_err()
                .to_string()
                .contains("8000"),
            "wrong rate"
        );
        assert!(
            preprocess_wav(&wav(&[0; 100], 16_000, 2), &cap)
                .unwrap_err()
                .to_string()
                .contains("mono"),
            "stereo"
        );
        let mut trailing = good.clone();
        trailing.push(0);
        assert!(preprocess_wav(&trailing, &cap).is_err(), "trailing bytes");
        assert!(preprocess_wav(&wav(&[], 16_000, 1), &cap).is_err(), "empty");
        let mut pcm8 = good;
        pcm8[34] = 8;
        assert!(preprocess_wav(&pcm8, &cap).is_err(), "bits");
    }

    #[test]
    fn invalid_float_samples_and_capacity_versions_fail_closed() {
        let cap = capacity(1_600);
        assert!(preprocess_samples(&[f32::NAN], 16_000, &cap).is_err());
        let overshoot = (0..1_600)
            .map(|i| if i % 2 == 0 { 1.5 } else { -1.5 })
            .collect::<Vec<_>>();
        assert!(
            preprocess_samples(&overshoot, 16_000, &cap).is_ok(),
            "the pinned oracle has finite overshoot samples"
        );
        let mut unknown = cap.clone();
        unknown.version = 2;
        assert!(preprocess_samples(&[0.0], 16_000, &unknown).is_err());
        assert!(preprocess_samples(&[], 16_000, &cap).is_err());
    }

    #[test]
    fn the_full_750_frame_recurrence_is_pinned() {
        assert_eq!(length_tokens(480_000), 750);
        assert_eq!(length_tokens(480_100), 750);
        assert_eq!(capacity(480_000).mel_frames_per_request, 2_999);
    }

    /// A deterministic speech-like signal: a voiced 220 Hz tone under a
    /// syllable envelope. It is not a recording, but it has the one property
    /// the gate keys on that silence, DC and dither do not: sustained AC energy.
    fn speech_like(samples: usize) -> Vec<f32> {
        (0..samples)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                let envelope = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * 3.0 * t).cos();
                0.2 * envelope * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
            })
            .collect()
    }

    /// The gate statistic separates the three non-speech shapes from speech:
    /// digital zeros, a constant DC offset (large peak, zero AC energy), and
    /// low-amplitude dither around zero. The non-speech clips must be refused
    /// before the mel arena is built; the speech-like clip must still stage.
    #[test]
    fn no_speech_gate_refuses_silence_dc_and_quiet_noise_but_keeps_speech() {
        let cap = capacity(16_000);
        let mut state = 0x9e37_79b9u32;
        let quiet = (0..16_000)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (((state >> 16) as i32 % 33) - 16) as f32 / 32_768.0
            })
            .collect::<Vec<_>>();
        for (name, samples) in [
            ("digital silence", vec![0.0; 16_000]),
            ("DC offset", vec![0.1; 16_000]),
            ("quiet dither", quiet),
        ] {
            let err = preprocess_samples(&samples, 16_000, &cap)
                .expect_err(&format!("{name} must be refused"))
                .to_string();
            assert!(err.contains("no_speech"), "{name}: {err}");
        }
        let speech = preprocess_samples(&speech_like(16_000), 16_000, &cap)
            .expect("speech-like AC energy must stage");
        assert!(speech.num_tokens > 1, "{}", speech.num_tokens);

        let dc = AudioActivity::measure(&vec![0.1; 16_000]);
        assert!((dc.dc_offset - 0.1).abs() < 1e-6, "{dc:?}");
        assert_eq!(dc.ac_rms, 0.0, "DC is removed before the statistic");
        assert_eq!(dc.ac_peak, 0.0, "a large raw peak is not activity");
        assert!(dc.is_no_speech(NO_SPEECH_RMS_FLOOR));
        assert!(!AudioActivity::measure(&speech_like(16_000)).is_no_speech(NO_SPEECH_RMS_FLOOR));
    }
}
