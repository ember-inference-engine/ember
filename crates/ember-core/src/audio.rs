//! Gemma 4's host log-mel frontend and the strict WAV request decoder.
//!
//! The frontend is the package contract's own arithmetic: 480,000-sample
//! truncation, pad to a multiple of 128, a 160-sample semicausal prepend,
//! periodic Hann window quantised to f32, 512-point forward FFT in f64, 128
//! triangular HTK mel bands over 0-8,000 Hz, `log(mel + 1e-3)`, then the frame
//! mask and the two stride-2 token recurrences. The FFT is a radix-2
//! Cooley-Tukey transform with one precomputed twiddle table; the bands are
//! stored sparsely, one ascending tap list per band. Only the window and the
//! final features are f32, as the staged bytes require.
//!
//! The b12x `harness/gemma4/audio/host_mel.cpp` processor arrays are recorded
//! external evidence for this arithmetic (`docs/receipts/audio-mel/`), not a
//! source for it.

use std::mem::MaybeUninit;
use std::ptr;
use std::sync::LazyLock;

use crate::contract::AudioCapacity;
use crate::{Error, Result};

mod simd;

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
        simd::activity_measure(samples)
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
    let expected_frames = frame_count(padded);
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
    let n = samples_in.len().min(max_samples);
    let Some(sum) = simd::check_finite_and_sum_f32(&samples_in[..n]) else {
        return Err(invalid("audio samples must be finite floats"));
    };
    if samples_in.len() > n && !simd::all_finite_f32(&samples_in[n..]) {
        return Err(invalid("audio samples must be finite floats"));
    }
    let activity = simd::activity_measure_from_sum(&samples_in[..n], sum);
    preprocess_checked(
        WaveSource::F32(&samples_in[..n]),
        activity,
        frames,
        bins,
        capacity,
        rms_floor,
    )
}

#[derive(Clone, Copy)]
enum WaveSource<'a> {
    F32(&'a [f32]),
    /// Little-endian PCM16 mono slice (`bytes.len() == count * 2`), decoded
    /// directly into L1D-hot stack windows inside worker bands with zero
    /// intermediate `Vec<f32>` heap allocation.
    Pcm16Le(&'a [u8], usize),
}

impl WaveSource<'_> {
    #[inline]
    fn len(&self) -> usize {
        match *self {
            Self::F32(s) => s.len(),
            Self::Pcm16Le(_, n) => n,
        }
    }
}

fn preprocess_checked(
    wave: WaveSource<'_>,
    activity: AudioActivity,
    frames: usize,
    bins: usize,
    capacity: &AudioCapacity,
    rms_floor: f32,
) -> Result<AudioInputs> {
    if activity.is_no_speech(rms_floor) {
        return Err(Error::NoSpeech(activity.no_speech(rms_floor)));
    }
    let n = wave.len();
    let padded = n
        .checked_add(PAD_MULTIPLE - 1)
        .ok_or_else(|| invalid("audio sample count overflow"))?
        / PAD_MULTIPLE
        * PAD_MULTIPLE;

    let front = FrontEnd::shared();
    let actual = frame_count(padded);
    if actual > frames {
        return Err(invalid(format!(
            "audio produced {actual} mel frames, exceeding the declared {frames}"
        )));
    }
    let total_feats = frames * bins;
    let mut features: Vec<f32> = Vec::with_capacity(total_feats);
    let mut feature_mask: Vec<i32> = Vec::with_capacity(frames);
    let avail = simd::audio_host_parallelism().clamp(1, 8);

    let run_frames = |start_frame: usize,
                      mask_band: &mut [MaybeUninit<i32>],
                      feat_band: &mut [MaybeUninit<f32>]| {
        const WIN4_LEN: usize = 3 * HOP + FRAME_LENGTH;
        let mut mag = [0.0f64; FREQ_BINS];
        let mut re4 = simd::AlignedFftBuf::<FFT>::zeroed();
        let mut im4 = simd::AlignedFftBuf::<FFT>::zeroed();
        let mut mag4 = simd::AlignedFftBuf::<FREQ_BINS>::zeroed();
        let mut pcm_win4 = [MaybeUninit::<f32>::uninit(); WIN4_LEN];
        let mut pcm_win1 = [MaybeUninit::<f32>::uninit(); FRAME_LENGTH];

        let run_single =
            |frame: usize,
             mask_slot: &mut MaybeUninit<i32>,
             row: &mut [MaybeUninit<f32>],
             mag: &mut [f64; FREQ_BINS],
             pcm_win1: &mut [MaybeUninit<f32>; FRAME_LENGTH]| {
                let valid = frame * HOP + FRAME_LENGTH / 2 < n;
                mask_slot.write(i32::from(valid));
                if !valid {
                    // SAFETY: `row` has `bins` writable `MaybeUninit<f32>` elements.
                    unsafe {
                        ptr::write_bytes(row.as_mut_ptr(), 0, bins);
                    }
                    return;
                }
                match wave {
                    WaveSource::F32(s) => front.magnitudes(s, frame, mag),
                    WaveSource::Pcm16Le(bytes, len) => {
                        // SAFETY: All `FRAME_LENGTH` slots of `pcm_win1` are zeroed first,
                        // then the in-bounds sample sub-range is decoded into place.
                        unsafe {
                            ptr::write_bytes(pcm_win1.as_mut_ptr(), 0, FRAME_LENGTH);
                        }
                        let first = (frame * HOP) as isize - (FRAME_LENGTH / 2) as isize;
                        let end = first + FRAME_LENGTH as isize;
                        if first < len as isize && end > 0 {
                            let src_lo = first.max(0) as usize;
                            let src_hi = end.min(len as isize) as usize;
                            let dst_lo = (src_lo as isize - first) as usize;
                            let copy_len = src_hi - src_lo;
                            simd::decode_pcm16_slice(
                                &bytes[src_lo * 2..src_hi * 2],
                                &mut pcm_win1[dst_lo..dst_lo + copy_len],
                            );
                        }
                        // SAFETY: Every slot of `pcm_win1` was zero-initialized or decoded above.
                        let slice = unsafe {
                            std::slice::from_raw_parts(
                                pcm_win1.as_ptr().cast::<f32>(),
                                FRAME_LENGTH,
                            )
                        };
                        // Frame index `1` maps `first = 1 * HOP - FRAME_LENGTH / 2 = 0`.
                        front.magnitudes(slice, 1, mag);
                    }
                }
                front.apply_mel_bands_uninit(mag, row);
            };

        let count = mask_band.len();
        let mut offset = 0usize;

        // Frame 0 always has `first = -160 < 0`, so handle it singly first so
        // frame 1..=4 immediately land on the 4-frame AVX2 fast path.
        if start_frame == 0 && count > 0 {
            run_single(
                0,
                &mut mask_band[0],
                &mut feat_band[..bins],
                &mut mag,
                &mut pcm_win1,
            );
            offset = 1;
        }

        while offset + 4 <= count {
            let f0 = start_frame + offset;
            let f3 = f0 + 3;
            let first0 = (f0 * HOP) as isize - (FRAME_LENGTH / 2) as isize;
            let last_end =
                (f3 * HOP) as isize - (FRAME_LENGTH / 2) as isize + FRAME_LENGTH as isize;
            let valid3 = f3 * HOP + FRAME_LENGTH / 2 < n;
            if valid3 && first0 >= 0 && (last_end as usize) <= n {
                for m in &mut mask_band[offset..offset + 4] {
                    m.write(1);
                }
                match wave {
                    WaveSource::F32(s) => {
                        front.magnitudes_x4(s, f0, &mut re4, &mut im4, &mut mag4);
                    }
                    WaveSource::Pcm16Le(bytes, _) => {
                        let start0 = first0 as usize;
                        simd::decode_pcm16_slice(
                            &bytes[start0 * 2..(start0 + WIN4_LEN) * 2],
                            &mut pcm_win4,
                        );
                        // SAFETY: `decode_pcm16_slice` initialized all `WIN4_LEN` slots.
                        let slice = unsafe {
                            std::slice::from_raw_parts(pcm_win4.as_ptr().cast::<f32>(), WIN4_LEN)
                        };
                        // Frame `1` maps `start0 = 1 * HOP - FRAME_LENGTH / 2 = 0`.
                        front.magnitudes_x4(slice, 1, &mut re4, &mut im4, &mut mag4);
                    }
                }
                simd::apply_mel_bands_x4_uninit(
                    &mag4,
                    &front.band_gains,
                    &front.band_meta,
                    &mut feat_band[offset * bins..(offset + 4) * bins],
                );
                offset += 4;
                continue;
            }
            for step in 0..4 {
                let idx = offset + step;
                run_single(
                    start_frame + idx,
                    &mut mask_band[idx],
                    &mut feat_band[idx * bins..(idx + 1) * bins],
                    &mut mag,
                    &mut pcm_win1,
                );
            }
            offset += 4;
        }
        while offset < count {
            run_single(
                start_frame + offset,
                &mut mask_band[offset],
                &mut feat_band[offset * bins..(offset + 1) * bins],
                &mut mag,
                &mut pcm_win1,
            );
            offset += 1;
        }
    };

    let feat_uninit = &mut features.spare_capacity_mut()[..total_feats];
    let mask_uninit = &mut feature_mask.spare_capacity_mut()[..frames];

    let threads = if actual < 48 {
        1
    } else {
        (actual / 24).clamp(1, avail).min(actual)
    };
    if threads <= 1 {
        run_frames(
            0,
            &mut mask_uninit[..actual],
            &mut feat_uninit[..actual * bins],
        );
    } else {
        // Align interior bands on `(1 + 4*k)` boundaries and oversubscribe into
        // finer work-stealing bands (`~3*threads`) to eliminate straggler tail.
        let interior = actual.saturating_sub(1);
        let groups4 = interior / 4;
        let target_bands = (threads * 3).min(groups4 / 4).max(threads);
        let groups_per_band = groups4.div_ceil(target_bands).max(1);
        let band_count = groups4.div_ceil(groups_per_band).max(1);
        let mask_ptr = simd::SyncMutPtr::new(mask_uninit.as_mut_ptr());
        let feat_ptr = simd::SyncMutPtr::new(feat_uninit.as_mut_ptr());
        simd::run_audio_bands_parallel(band_count, threads, |band_idx| {
            let start_frame = if band_idx == 0 {
                0
            } else {
                1 + band_idx * groups_per_band * 4
            };
            let end_frame = if band_idx + 1 == band_count {
                actual
            } else {
                (1 + (band_idx + 1) * groups_per_band * 4).min(actual)
            };
            if start_frame >= end_frame {
                return;
            }
            let len = end_frame - start_frame;
            // SAFETY: `[start_frame..end_frame]` partitions `0..actual` into
            // strictly disjoint ranges across `0..band_count`.
            let (m_band, f_band) = unsafe {
                (
                    mask_ptr.slice_mut(start_frame, len),
                    feat_ptr.slice_mut(start_frame * bins, len * bins),
                )
            };
            run_frames(start_frame, m_band, f_band);
        });
    }

    if actual < frames {
        // SAFETY: `mask_uninit[actual..frames]` is valid writable uninit memory.
        unsafe {
            ptr::write_bytes(mask_uninit.as_mut_ptr().add(actual), 0, frames - actual);
        }
        simd::zero_uninit_f32(&mut feat_uninit[actual * bins..total_feats], avail);
    }

    // SAFETY: Every element of `features[..total_feats]` and
    // `feature_mask[..frames]` has been initialized above (either by
    // `run_frames` over `0..actual` or by zero-filling `actual..frames`).
    unsafe {
        features.set_len(total_feats);
        feature_mask.set_len(frames);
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
    let (max_samples, frames, bins) = capacity_ints(capacity)?;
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
        if size & 1 != 0 && end == wav.len() {
            return Err(invalid("missing WAV chunk padding byte"));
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
    let take = count.min(max_samples);
    let pcm_bytes = &data[..take * 2];
    // PCM16 samples multiplied by `1 / 32768` are finite by construction;
    // measure activity and stream FFT windows directly from `pcm_bytes` without
    // allocating a temporary `Vec<f32>`.
    let activity = simd::activity_measure_pcm16(pcm_bytes, take);
    preprocess_checked(
        WaveSource::Pcm16Le(pcm_bytes, take),
        activity,
        frames,
        bins,
        capacity,
        rms_floor,
    )
}

/// The number of mel frames a padded sample count produces: one per hop
/// position whose 321st sample (the 320-sample window plus the validity
/// probe) lies inside the padded input.
fn frame_count(padded_samples: usize) -> usize {
    if padded_samples + FRAME_LENGTH / 2 < FRAME_LENGTH + 1 {
        0
    } else {
        (padded_samples + FRAME_LENGTH / 2 - (FRAME_LENGTH + 1)) / HOP + 1
    }
}

/// One stride-2 pooling pass over `len` rows.
fn pooled_len(len: usize) -> usize {
    if len == 0 {
        0
    } else {
        (len - 1) / 2 + 1
    }
}

/// The SSCP soft-token count for a padded mask arena. Admission re-runs this
/// over the staged mask instead of trusting the producer's `num_tokens`.
#[must_use]
pub fn token_count_for_mask(mask: &[i32]) -> u32 {
    token_count(mask) as u32
}

fn token_count(mask: &[i32]) -> usize {
    // Two stride-2 folds keep rows 0, 4, 8, ... of the original mask.
    let rows = pooled_len(pooled_len(mask.len()));
    (0..rows)
        .filter(|&row| mask.get(4 * row).is_some_and(|v| *v != 0))
        .count()
}

fn length_tokens(samples: usize) -> i64 {
    let mut tokens = frame_count(samples) as i64;
    for _ in 0..2 {
        tokens = if tokens == 0 { 0 } else { (tokens - 1) / 2 + 1 };
    }
    tokens.min(MAX_SOFT_TOKENS as i64)
}

fn hz_to_mel(hz: f64) -> f64 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f64) -> f64 {
    700.0 * (10.0f64.powf(mel / 2595.0) - 1.0)
}

/// The bit-reversed position of an input sample for an in-place decimation-in-
/// time transform of length `FFT`.
fn bit_reverse(mut index: usize) -> usize {
    let mut reversed = 0usize;
    let mut bits = FFT;
    while bits > 1 {
        reversed = (reversed << 1) | (index & 1);
        index >>= 1;
        bits >>= 1;
    }
    reversed
}

/// One non-zero term of a mel band: the FFT bin and its triangular gain.
struct Tap {
    bin: u16,
    gain: f64,
}

/// The fixed parts of the frontend, built once per process: the periodic Hann
/// window, the FFT twiddle table and input order, and the sparse HTK bands.
struct FrontEnd {
    window: [f64; FRAME_LENGTH],
    #[cfg(test)]
    twiddle: [(f64, f64); FFT / 2],
    /// Stage-packed split twiddle tables (`len = 2, 4, ..., FFT`) so butterfly
    /// loops load real and imaginary twiddles directly into SIMD registers.
    stage_wr: [f64; FFT - 1],
    stage_wi: [f64; FFT - 1],
    order: [u16; FFT],
    #[cfg(test)]
    bands: Vec<Vec<Tap>>,
    /// Contiguous mel-band gains packed in ascending bin order (each HTK
    /// triangle covers a contiguous bin range `[first_bin..first_bin + len)`).
    band_gains: Vec<f64>,
    band_meta: [(u16, u16, u16); MEL_BINS],
}

impl FrontEnd {
    fn shared() -> &'static Self {
        static PLAN: LazyLock<FrontEnd> = LazyLock::new(FrontEnd::build);
        &PLAN
    }

    fn build() -> Self {
        let mut window = [0.0f64; FRAME_LENGTH];
        for (i, weight) in window.iter_mut().enumerate() {
            let phase = 2.0 * std::f64::consts::PI * i as f64 / FRAME_LENGTH as f64;
            let hann = 0.5 - 0.5 * phase.cos();
            *weight = f64::from(hann as f32);
        }
        let mut twiddle = [(1.0f64, 0.0f64); FFT / 2];
        for (k, tw) in twiddle.iter_mut().enumerate() {
            let angle = -2.0 * std::f64::consts::PI * k as f64 / FFT as f64;
            *tw = (angle.cos(), angle.sin());
        }
        let mut stage_wr = [1.0f64; FFT - 1];
        let mut stage_wi = [0.0f64; FFT - 1];
        let mut offset = 0usize;
        let mut len = 2usize;
        while len <= FFT {
            let half = len / 2;
            let stride = FFT / len;
            for k in 0..half {
                let (wr, wi) = twiddle[k * stride];
                stage_wr[offset + k] = wr;
                stage_wi[offset + k] = wi;
            }
            offset += half;
            len <<= 1;
        }
        let mut order = [0u16; FFT];
        for (i, slot) in order.iter_mut().enumerate() {
            *slot = bit_reverse(i) as u16;
        }
        let bands = htk_bands();
        let mut band_gains = Vec::new();
        let mut band_meta = [(0u16, 0u16, 0u16); MEL_BINS];
        for (k, taps) in bands.iter().enumerate() {
            let start = band_gains.len() as u16;
            let first_bin = taps.first().map_or(0, |t| t.bin);
            debug_assert!(taps
                .iter()
                .enumerate()
                .all(|(i, t)| t.bin as usize == first_bin as usize + i));
            for tap in taps {
                band_gains.push(tap.gain);
            }
            band_meta[k] = (start, first_bin, taps.len() as u16);
        }
        Self {
            window,
            #[cfg(test)]
            twiddle,
            stage_wr,
            stage_wi,
            order,
            #[cfg(test)]
            bands,
            band_gains,
            band_meta,
        }
    }

    #[cfg(test)]
    #[inline]
    fn apply_mel_bands(&self, mag: &[f64; FREQ_BINS], feat_row: &mut [f32]) {
        for (out, &(g_start, first_bin, len)) in feat_row.iter_mut().zip(&self.band_meta) {
            let gains = &self.band_gains[g_start as usize..(g_start + len) as usize];
            let mags = &mag[first_bin as usize..(first_bin + len) as usize];
            let mut energy = 0.0f64;
            for (&mv, &gv) in mags.iter().zip(gains) {
                energy += mv * gv;
            }
            *out = (energy + MEL_FLOOR).ln() as f32;
        }
    }

    #[inline]
    fn apply_mel_bands_uninit(&self, mag: &[f64; FREQ_BINS], feat_row: &mut [MaybeUninit<f32>]) {
        for (out, &(g_start, first_bin, len)) in feat_row.iter_mut().zip(&self.band_meta) {
            let gains = &self.band_gains[g_start as usize..(g_start + len) as usize];
            let mags = &mag[first_bin as usize..(first_bin + len) as usize];
            let mut energy = 0.0f64;
            for (&mv, &gv) in mags.iter().zip(gains) {
                energy += mv * gv;
            }
            out.write((energy + MEL_FLOOR).ln() as f32);
        }
    }

    /// Compute the 257 non-negative magnitudes for four consecutive interior
    /// frames simultaneously using a 4-lane SoA radix-2 FFT (dispatched to the
    /// L1D-tiled AVX2 kernel when supported, or portable scalar fallback).
    /// Each lane executes the exact same IEEE-754 operations in the exact same
    /// order as [`Self::magnitudes`] (`0.0 ULP` bit-exact).
    #[inline]
    fn magnitudes_x4(
        &self,
        wave: &[f32],
        frame0: usize,
        re: &mut simd::AlignedFftBuf<FFT>,
        im: &mut simd::AlignedFftBuf<FFT>,
        mag: &mut simd::AlignedFftBuf<FREQ_BINS>,
    ) {
        if simd::try_magnitudes_x4(
            wave,
            frame0,
            &self.window,
            &self.stage_wr,
            &self.stage_wi,
            re,
            im,
            mag,
        ) {
            return;
        }
        self.magnitudes_x4_scalar(wave, frame0, &mut re.0, &mut im.0, &mut mag.0);
    }

    /// Portable scalar fallback for 4-frame SoA radix-2 FFT (`0.0 ULP` bit-exact).
    fn magnitudes_x4_scalar(
        &self,
        wave: &[f32],
        frame0: usize,
        re: &mut [[f64; 4]; FFT],
        im: &mut [[f64; 4]; FFT],
        mag: &mut [[f64; 4]; FREQ_BINS],
    ) {
        // Zero only the 192 FFT padding indices (`FRAME_LENGTH..FFT`); the
        // first 320 indices are overwritten immediately below.
        for &pos in &self.order[FRAME_LENGTH..FFT] {
            re[pos as usize] = [0.0; 4];
        }
        let start0 = frame0 * HOP - FRAME_LENGTH / 2;
        let s0 = &wave[start0..start0 + FRAME_LENGTH];
        let s1 = &wave[start0 + HOP..start0 + HOP + FRAME_LENGTH];
        let s2 = &wave[start0 + 2 * HOP..start0 + 2 * HOP + FRAME_LENGTH];
        let s3 = &wave[start0 + 3 * HOP..start0 + 3 * HOP + FRAME_LENGTH];
        for j in 0..FRAME_LENGTH {
            let pos = self.order[j] as usize;
            let w = self.window[j];
            re[pos] = [
                f64::from((f64::from(s0[j]) * w) as f32),
                f64::from((f64::from(s1[j]) * w) as f32),
                f64::from((f64::from(s2[j]) * w) as f32),
                f64::from((f64::from(s3[j]) * w) as f32),
            ];
        }
        // Fused stages 1 (len=2) + 2 (len=4) on purely real input: writes every
        // `im[0..FFT]` slot directly without a separate zero-init pass.
        let wr1 = self.stage_wr[2];
        let wi1 = self.stage_wi[2];
        for (rb, ib) in re.chunks_exact_mut(4).zip(im.chunks_exact_mut(4)) {
            let (a0, a1, a2, a3) = (rb[0], rb[1], rb[2], rb[3]);
            for lane in 0..4 {
                let u0 = a0[lane] + a1[lane];
                let u1 = a0[lane] - a1[lane];
                let x0 = a2[lane] + a3[lane];
                let x1 = a2[lane] - a3[lane];
                rb[0][lane] = u0 + x0;
                rb[2][lane] = u0 - x0;
                ib[0][lane] = 0.0;
                ib[2][lane] = 0.0;
                let vr = x1 * wr1;
                let vi = x1 * wi1;
                rb[1][lane] = u1 + vr;
                ib[1][lane] = vi;
                rb[3][lane] = u1 - vr;
                ib[3][lane] = -vi;
            }
        }
        // Stages 3..=8 (len = 8..=256).
        let mut offset = 3usize;
        let mut len = 8usize;
        while len < FFT {
            let half = len / 2;
            let tw_r = &self.stage_wr[offset..offset + half];
            let tw_i = &self.stage_wi[offset..offset + half];
            for (re_blk, im_blk) in re.chunks_exact_mut(len).zip(im.chunks_exact_mut(len)) {
                let (re_even, re_odd) = re_blk.split_at_mut(half);
                let (im_even, im_odd) = im_blk.split_at_mut(half);
                for k in 0..half {
                    let wr = tw_r[k];
                    let wi = tw_i[k];
                    for lane in 0..4 {
                        let ur = re_even[k][lane];
                        let ui = im_even[k][lane];
                        let xr = re_odd[k][lane];
                        let xi = im_odd[k][lane];
                        let vr = xr * wr - xi * wi;
                        let vi = xr * wi + xi * wr;
                        re_even[k][lane] = ur + vr;
                        im_even[k][lane] = ui + vi;
                        re_odd[k][lane] = ur - vr;
                        im_odd[k][lane] = ui - vi;
                    }
                }
            }
            offset += half;
            len <<= 1;
        }
        // Final stage 9 (len = 512, half = 256): fuse half-spectrum butterfly
        // directly into magnitudes, skipping the unused bins 257..511.
        let half = FFT / 2;
        let tw_r = &self.stage_wr[offset..offset + half];
        let tw_i = &self.stage_wi[offset..offset + half];
        let (re_even, re_odd) = re.split_at(half);
        let (im_even, im_odd) = im.split_at(half);
        {
            let wr = tw_r[0];
            let wi = tw_i[0];
            for lane in 0..4 {
                let ur = re_even[0][lane];
                let ui = im_even[0][lane];
                let xr = re_odd[0][lane];
                let xi = im_odd[0][lane];
                let vr = xr * wr - xi * wi;
                let vi = xr * wi + xi * wr;
                let r0 = ur + vr;
                let i0 = ui + vi;
                mag[0][lane] = f64::from((r0 * r0 + i0 * i0).sqrt() as f32);
                let r_nyq = ur - vr;
                let i_nyq = ui - vi;
                mag[half][lane] = f64::from((r_nyq * r_nyq + i_nyq * i_nyq).sqrt() as f32);
            }
        }
        for k in 1..half {
            let wr = tw_r[k];
            let wi = tw_i[k];
            for lane in 0..4 {
                let ur = re_even[k][lane];
                let ui = im_even[k][lane];
                let xr = re_odd[k][lane];
                let xi = im_odd[k][lane];
                let vr = xr * wr - xi * wi;
                let vi = xr * wi + xi * wr;
                let rk = ur + vr;
                let ik = ui + vi;
                mag[k][lane] = f64::from((rk * rk + ik * ik).sqrt() as f32);
            }
        }
    }

    /// The magnitudes of the 257 non-negative frequencies of one windowed
    /// frame, each magnitude quantised to f32 as the staged bytes require.
    fn magnitudes(&self, wave: &[f32], frame: usize, mag: &mut [f64; FREQ_BINS]) {
        let mut re = [0.0f64; FFT];
        let mut im = [0.0f64; FFT];
        let first = (frame * HOP) as isize - (FRAME_LENGTH / 2) as isize;
        if first >= 0 && (first as usize) + FRAME_LENGTH <= wave.len() {
            let slice = &wave[first as usize..first as usize + FRAME_LENGTH];
            for ((&position, &sample), &weight) in self.order[..FRAME_LENGTH]
                .iter()
                .zip(slice)
                .zip(&self.window)
            {
                re[position as usize] = f64::from((f64::from(sample) * weight) as f32);
            }
        } else {
            for (j, &position) in self.order[..FRAME_LENGTH].iter().enumerate() {
                let index = first + j as isize;
                let sample = if index >= 0 {
                    wave.get(index as usize).copied().map_or(0.0, f64::from)
                } else {
                    0.0
                };
                re[position as usize] = f64::from((sample * self.window[j]) as f32);
            }
        }
        fft_real_to_magnitudes(&mut re, &mut im, &self.stage_wr, &self.stage_wi, mag);
    }
}

/// The 128 triangular HTK bands from 0 Hz to 8,000 Hz over the 257
/// non-negative FFT bins, each as its ascending non-zero taps.
fn htk_bands() -> Vec<Vec<Tap>> {
    let low_mel = hz_to_mel(0.0);
    let high_mel = hz_to_mel(MAX_FREQ);
    let step = (high_mel - low_mel) / (MEL_BINS + 1) as f64;
    let mut edges = [0.0f64; MEL_BINS + 2];
    for (j, edge) in edges.iter_mut().enumerate() {
        let mel = if j == MEL_BINS + 1 {
            high_mel
        } else {
            low_mel + j as f64 * step
        };
        *edge = mel_to_hz(mel);
    }
    let bin_step = MAX_FREQ / (FREQ_BINS - 1) as f64;
    let mut bands = Vec::with_capacity(MEL_BINS);
    for k in 0..MEL_BINS {
        let (low, centre, high) = (edges[k], edges[k + 1], edges[k + 2]);
        let mut taps = Vec::new();
        for bin in 0..FREQ_BINS {
            let hz = if bin == FREQ_BINS - 1 {
                MAX_FREQ
            } else {
                bin as f64 * bin_step
            };
            let gain = ((hz - low) / (centre - low)).min((high - hz) / (high - centre));
            if gain > 0.0 {
                taps.push(Tap {
                    bin: bin as u16,
                    gain,
                });
            }
        }
        bands.push(taps);
    }
    bands
}

/// Single-frame radix-2 decimation-in-time forward transform on purely real
/// inputs (`im` overwritten directly in fused stages 1-2), split SoA twiddles
/// for stages 3-8, and half-spectrum final stage 9 fused directly into `mag`.
/// Exact IEEE-754 bit parity with `fft_forward`.
fn fft_real_to_magnitudes(
    re: &mut [f64; FFT],
    im: &mut [f64; FFT],
    stage_wr: &[f64; FFT - 1],
    stage_wi: &[f64; FFT - 1],
    mag: &mut [f64; FREQ_BINS],
) {
    // Fused stages 1 (len=2) + 2 (len=4) on purely real inputs.
    let wr1 = stage_wr[2];
    let wi1 = stage_wi[2];
    for (rb, ib) in re.chunks_exact_mut(4).zip(im.chunks_exact_mut(4)) {
        let u0 = rb[0] + rb[1];
        let u1 = rb[0] - rb[1];
        let x0 = rb[2] + rb[3];
        let x1 = rb[2] - rb[3];
        rb[0] = u0 + x0;
        rb[2] = u0 - x0;
        ib[0] = 0.0;
        ib[2] = 0.0;
        let vr = x1 * wr1;
        let vi = x1 * wi1;
        rb[1] = u1 + vr;
        ib[1] = vi;
        rb[3] = u1 - vr;
        ib[3] = -vi;
    }
    let mut offset = 3usize;
    let mut len = 8usize;
    while len < FFT {
        let half = len / 2;
        let tw_r = &stage_wr[offset..offset + half];
        let tw_i = &stage_wi[offset..offset + half];
        for (re_blk, im_blk) in re.chunks_exact_mut(len).zip(im.chunks_exact_mut(len)) {
            let (re_even, re_odd) = re_blk.split_at_mut(half);
            let (im_even, im_odd) = im_blk.split_at_mut(half);
            for k in 0..half {
                let wr = tw_r[k];
                let wi = tw_i[k];
                let (ur, ui) = (re_even[k], im_even[k]);
                let (xr, xi) = (re_odd[k], im_odd[k]);
                let vr = xr * wr - xi * wi;
                let vi = xr * wi + xi * wr;
                re_even[k] = ur + vr;
                im_even[k] = ui + vi;
                re_odd[k] = ur - vr;
                im_odd[k] = ui - vi;
            }
        }
        offset += half;
        len <<= 1;
    }
    let half = FFT / 2;
    let tw_r = &stage_wr[offset..offset + half];
    let tw_i = &stage_wi[offset..offset + half];
    let (re_even, re_odd) = re.split_at(half);
    let (im_even, im_odd) = im.split_at(half);
    {
        let (wr, wi) = (tw_r[0], tw_i[0]);
        let (ur, ui) = (re_even[0], im_even[0]);
        let (xr, xi) = (re_odd[0], im_odd[0]);
        let vr = xr * wr - xi * wi;
        let vi = xr * wi + xi * wr;
        let r0 = ur + vr;
        let i0 = ui + vi;
        mag[0] = f64::from((r0 * r0 + i0 * i0).sqrt() as f32);
        let r_nyq = ur - vr;
        let i_nyq = ui - vi;
        mag[half] = f64::from((r_nyq * r_nyq + i_nyq * i_nyq).sqrt() as f32);
    }
    for k in 1..half {
        let (wr, wi) = (tw_r[k], tw_i[k]);
        let (ur, ui) = (re_even[k], im_even[k]);
        let (xr, xi) = (re_odd[k], im_odd[k]);
        let vr = xr * wr - xi * wi;
        let vi = xr * wi + xi * wr;
        let rk = ur + vr;
        let ik = ui + vi;
        mag[k] = f64::from((rk * rk + ik * ik).sqrt() as f32);
    }
}

/// In-place radix-2 decimation-in-time forward transform. `re` and `im` are
/// already in bit-reversed input order; `twiddle[k]` is exp(-2*pi*i*k/FFT).
#[cfg(test)]
fn fft_forward(re: &mut [f64; FFT], im: &mut [f64; FFT], twiddle: &[(f64, f64); FFT / 2]) {
    let mut len = 2;
    while len <= FFT {
        let half = len / 2;
        let stride = FFT / len;
        for start in (0..FFT).step_by(len) {
            for k in 0..half {
                let (wr, wi) = twiddle[k * stride];
                let (even, odd) = (start + k, start + k + half);
                let (ur, ui) = (re[even], im[even]);
                let (xr, xi) = (re[odd], im[odd]);
                let vr = xr * wr - xi * wi;
                let vi = xr * wi + xi * wr;
                re[even] = ur + vr;
                im[even] = ui + vi;
                re[odd] = ur - vr;
                im[odd] = ui - vi;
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
    }

    #[test]
    fn wav_upload_limit_counts_pcm_that_is_not_staged() {
        let cap = capacity(1_600);
        let mut pcm = tone_pcm(1_600);
        let prefix = preprocess_wav(&wav(&pcm, 16_000, 1), &cap).unwrap();
        assert_eq!((prefix.num_frames, prefix.num_tokens), (10, 3));

        pcm.resize(17_600, i16::MAX);
        let bounded = preprocess_wav(&wav(&pcm, 16_000, 1), &cap).unwrap();
        assert_eq!(bounded, prefix, "an allowed tail must not change staging");

        pcm.push(i16::MIN);
        let err = preprocess_wav(&wav(&pcm, 16_000, 1), &cap).unwrap_err();
        assert!(err.to_string().contains("upload limit"), "{err}");

        // A loud discarded tail cannot turn a silent staged prefix into speech.
        pcm.pop();
        pcm[..1_600].fill(0);
        assert!(matches!(
            preprocess_wav(&wav(&pcm, 16_000, 1), &cap),
            Err(Error::NoSpeech(refusal)) if refusal.ac_rms == 0.0
        ));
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
    fn odd_wav_metadata_requires_a_pad_byte_inside_the_riff_extent() {
        let cap = capacity(1_600);
        let mut upload = wav(&tone_pcm(1_600), 16_000, 1);
        let pcm_only = preprocess_wav(&upload, &cap).unwrap();

        upload.extend_from_slice(b"JUNK\x03\x00\x00\x00abc\x00");
        let riff_size = (upload.len() - 8) as u32;
        upload[4..8].copy_from_slice(&riff_size.to_le_bytes());
        assert_eq!(preprocess_wav(&upload, &cap).unwrap(), pcm_only);

        // Keep both the RIFF length and the JUNK payload length exact. Only
        // the mandatory alignment byte is absent, after otherwise valid PCM.
        upload.pop();
        upload[4..8].copy_from_slice(&(riff_size - 1).to_le_bytes());
        let err = preprocess_wav(&upload, &cap).unwrap_err();
        assert!(err.to_string().contains("padding byte"), "{err}");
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

    /// The staged count is the definition: two stride-2 folds, then count the
    /// surviving non-zero rows. The test folds an owned copy independently.
    #[test]
    fn the_token_count_is_the_two_fold_mask_recurrence() {
        let mut state = 0x9e37_79b9u32;
        for len in 0..96 {
            let mask: Vec<i32> = (0..len)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (state >> 31) as i32
                })
                .collect();
            let mut fold = mask.clone();
            for _ in 0..2 {
                if fold.is_empty() {
                    break;
                }
                let rows = (fold.len() - 1) / 2 + 1;
                fold = fold.iter().step_by(2).take(rows).copied().collect();
            }
            let expected = fold.iter().filter(|v| **v != 0).count();
            assert_eq!(token_count(&mask), expected, "len {len}");
            assert_eq!(token_count_for_mask(&mask), expected as u32, "len {len}");
        }
        assert_eq!(token_count(&[]), 0);
    }

    /// The transform itself: a unit impulse has unit magnitude at every bin,
    /// and a cosine on an exact bin lands entirely in that bin. A wrong
    /// bit-reversal order, stage-twiddle index or butterfly pairing fails both.
    #[test]
    fn the_transform_is_flat_for_an_impulse_and_sharp_for_a_bin_tone() {
        let front = FrontEnd::shared();
        let mut re = [0.0f64; FFT];
        let mut im = [0.0f64; FFT];
        re[front.order[0] as usize] = 1.0;
        fft_forward(&mut re, &mut im, &front.twiddle);
        for bin in 0..FREQ_BINS {
            let magnitude = (re[bin] * re[bin] + im[bin] * im[bin]).sqrt();
            assert!((magnitude - 1.0).abs() < 1e-12, "bin {bin}: {magnitude}");
        }

        let mut re = [0.0f64; FFT];
        let mut im = [0.0f64; FFT];
        let tone = 37usize;
        for n in 0..FFT {
            let angle = 2.0 * std::f64::consts::PI * (tone * n) as f64 / FFT as f64;
            re[front.order[n] as usize] = angle.cos();
        }
        fft_forward(&mut re, &mut im, &front.twiddle);
        let peak = (re[tone] * re[tone] + im[tone] * im[tone]).sqrt();
        assert!((peak - FFT as f64 / 2.0).abs() < 1e-6, "peak {peak}");
        let neighbour = (re[tone - 1] * re[tone - 1] + im[tone - 1] * im[tone - 1]).sqrt();
        assert!(neighbour < 1e-6, "leakage {neighbour}");
    }

    /// The band plan is monotone: contiguous ascending bins, finite gains in
    /// (0, 1], and enough taps to cover the spectrum. A wrong mel scale, edge
    /// count or triangle formula breaks this.
    #[test]
    fn the_mel_bands_are_ascending_triangles() {
        let front = FrontEnd::shared();
        assert_eq!(front.bands.len(), MEL_BINS);
        let mut taps_total = 0usize;
        for (k, taps) in front.bands.iter().enumerate() {
            assert!(
                taps.windows(2).all(|pair| pair[0].bin < pair[1].bin),
                "band {k} taps are not ascending"
            );
            assert!(
                taps.windows(2).all(|pair| pair[1].bin == pair[0].bin + 1),
                "band {k} taps are not contiguous"
            );
            for tap in taps {
                assert!(tap.gain.is_finite() && tap.gain > 0.0 && tap.gain <= 1.0);
                assert!((tap.bin as usize) < FREQ_BINS);
            }
            taps_total += taps.len();
        }
        assert!(
            taps_total > FREQ_BINS,
            "the bands cover less than one bin each"
        );
        // The window is periodic Hann, quantised to f32.
        let window = front.window;
        assert_eq!(window[0], 0.0);
        for (i, weight) in window.iter().enumerate() {
            let phase = 2.0 * std::f64::consts::PI * i as f64 / FRAME_LENGTH as f64;
            let exact = f64::from((0.5 - 0.5 * phase.cos()) as f32);
            assert_eq!(*weight, exact, "window[{i}]");
        }
        for i in 0..FRAME_LENGTH / 2 {
            assert!((window[i] + window[i + FRAME_LENGTH / 2] - 1.0).abs() < 1e-7);
        }
    }

    #[test]
    fn magnitudes_x4_and_real_fft_match_reference_fft_forward_bit_for_bit() {
        let front = FrontEnd::shared();
        // Mix of tones and pseudo-random speech-like samples covering interior
        // 4-frame batches, boundary frames, and threaded (>64 frame) runs.
        let mut state = 0x51a7_3c29u32;
        let wave: Vec<f32> = (0..16_384)
            .map(|i| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = (((state >> 16) as i32) - 32_768) as f32 / 65_536.0;
                let t = i as f32 / 16_000.0;
                0.35 * (2.0 * std::f32::consts::PI * 330.0 * t).sin() + 0.25 * noise
            })
            .collect();

        // Direct reference using `fft_forward` + sparse `front.bands`.
        let ref_frame = |frame: usize| -> ([f64; FREQ_BINS], [f32; MEL_BINS]) {
            let mut re = [0.0f64; FFT];
            let mut im = [0.0f64; FFT];
            let first = (frame * HOP) as isize - (FRAME_LENGTH / 2) as isize;
            for j in 0..FRAME_LENGTH {
                let idx = first + j as isize;
                let sample = if idx >= 0 {
                    wave.get(idx as usize).copied().map_or(0.0, f64::from)
                } else {
                    0.0
                };
                re[front.order[j] as usize] = f64::from((sample * front.window[j]) as f32);
            }
            fft_forward(&mut re, &mut im, &front.twiddle);
            let mut mag = [0.0f64; FREQ_BINS];
            for (bin, m) in mag.iter_mut().enumerate() {
                let power = re[bin] * re[bin] + im[bin] * im[bin];
                *m = f64::from(power.sqrt() as f32);
            }
            let mut feat = [0.0f32; MEL_BINS];
            for (out, taps) in feat.iter_mut().zip(&front.bands) {
                let mut energy = 0.0f64;
                for tap in taps {
                    energy += mag[tap.bin as usize] * tap.gain;
                }
                *out = (energy + MEL_FLOOR).ln() as f32;
            }
            (mag, feat)
        };

        // Check `magnitudes_x4` across interior 4-frame groups.
        let mut re4 = simd::AlignedFftBuf::<FFT>::zeroed();
        let mut im4 = simd::AlignedFftBuf::<FFT>::zeroed();
        let mut mag4 = simd::AlignedFftBuf::<FREQ_BINS>::zeroed();
        for frame0 in [1usize, 5, 17, 60] {
            front.magnitudes_x4(&wave, frame0, &mut re4, &mut im4, &mut mag4);
            for lane in 0..4 {
                let (ref_mag, _) = ref_frame(frame0 + lane);
                for (bin, (got_bins, &want_bin)) in mag4.0.iter().zip(&ref_mag).enumerate() {
                    assert_eq!(
                        got_bins[lane].to_bits(),
                        want_bin.to_bits(),
                        "magnitudes_x4 frame={} bin={bin}",
                        frame0 + lane
                    );
                }
            }
        }

        // Check full `preprocess_samples` (exercises both `magnitudes_x4` and
        // boundary `magnitudes` across threaded bands) bit-for-bit vs reference.
        let cap = capacity(wave.len() as u64);
        let got = preprocess_samples(&wave, 16_000, &cap).unwrap();
        for frame in 0..got.num_frames as usize {
            let valid = frame * HOP + FRAME_LENGTH / 2 < wave.len();
            assert_eq!(got.feature_mask[frame], i32::from(valid));
            if valid {
                let (_, ref_feat) = ref_frame(frame);
                let got_row = &got.features[frame * MEL_BINS..(frame + 1) * MEL_BINS];
                for b in 0..MEL_BINS {
                    assert_eq!(
                        got_row[b].to_bits(),
                        ref_feat[b].to_bits(),
                        "feature frame={frame} mel={b}"
                    );
                }
            }
        }

        // Check 4-way unrolled `AudioActivity::measure` on odd lengths and DC.
        for len in [0usize, 1, 2, 3, 4, 5, 7, 1023] {
            let slice = &wave[..len];
            let got_act = AudioActivity::measure(slice);
            if len == 0 {
                assert_eq!(got_act.ac_rms, 0.0);
                assert_eq!(got_act.ac_peak, 0.0);
                continue;
            }
            let mean = slice.iter().map(|v| f64::from(*v)).sum::<f64>() / len as f64;
            let mut sum_sq = 0.0f64;
            let mut peak = 0.0f64;
            for &s in slice {
                let ac = f64::from(s) - mean;
                sum_sq += ac * ac;
                peak = peak.max(ac.abs());
            }
            assert!((got_act.dc_offset - mean as f32).abs() <= 1e-6);
            assert!((got_act.ac_rms - (sum_sq / len as f64).sqrt() as f32).abs() <= 1e-6);
            assert!((got_act.ac_peak - peak as f32).abs() <= 1e-6);
        }
    }

    #[test]
    #[ignore = "CPU release A/B benchmark for Gemma 4 audio preprocessing across 1s..30s"]
    fn bench_audio_hot_paths() {
        use std::hint::black_box;
        use std::time::Instant;

        fn hash_audio(inp: &AudioInputs) -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            let mix = |h: &mut u64, v: u64| {
                *h ^= v;
                *h = h.wrapping_mul(0x0000_0100_0000_01b3);
            };
            mix(&mut h, u64::from(inp.num_frames));
            mix(&mut h, u64::from(inp.num_tokens));
            for &m in &inp.feature_mask {
                mix(&mut h, m as u64);
            }
            for &f in &inp.features {
                mix(&mut h, u64::from(f.to_bits()));
            }
            h
        }

        let cap30 = capacity(480_000);
        let make_speech_i16 = |n: usize| -> Vec<i16> {
            let mut state = 0x51a7_3c29u32;
            (0..n)
                .map(|i| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let noise = (((state >> 16) as i32) - 32_768) as f32 / 65_536.0;
                    let t = i as f32 / 16_000.0;
                    let env = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * 3.0 * t).cos();
                    let s = (0.30 * env * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                        + 0.15 * (2.0 * std::f32::consts::PI * 880.0 * t).sin()
                        + 0.08 * noise)
                        .clamp(-0.99, 0.99);
                    (s * 32_767.0) as i16
                })
                .collect()
        };
        let make_speech_f32 = |n: usize| -> Vec<f32> {
            make_speech_i16(n)
                .into_iter()
                .map(|s| f32::from(s) * (1.0 / 32_768.0))
                .collect()
        };

        let wav1 = wav(&make_speech_i16(16_000), 16_000, 1);
        let wav5 = wav(&make_speech_i16(80_000), 16_000, 1);
        let wav15 = wav(&make_speech_i16(240_000), 16_000, 1);
        let wav30 = wav(&make_speech_i16(480_000), 16_000, 1);
        let pcm5 = make_speech_f32(80_000);
        let pcm30 = make_speech_f32(480_000);
        let wav30_dc = wav(&vec![1200i16; 480_000], 16_000, 1);

        let mut total_chk = 0u64;
        for (label, bytes, iters) in [
            ("wav_1s ", &wav1, 120usize),
            ("wav_5s ", &wav5, 80),
            ("wav_15s", &wav15, 48),
            ("wav_30s", &wav30, 32),
        ] {
            let warm = preprocess_wav(black_box(bytes), &cap30).unwrap();
            let chk = hash_audio(&warm);
            total_chk ^= chk.rotate_left(7);
            let t0 = Instant::now();
            for _ in 0..iters {
                let out = preprocess_wav(black_box(bytes), &cap30).unwrap();
                black_box(&out);
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            println!("AUDIO_BENCH {label}: {us:8.1} us | chk={chk:016x}");
        }
        for (label, pcm, iters) in [("pcm_5s ", &pcm5, 80usize), ("pcm_30s", &pcm30, 32)] {
            let warm = preprocess_samples(black_box(pcm), 16_000, &cap30).unwrap();
            let chk = hash_audio(&warm);
            total_chk ^= chk.rotate_left(13);
            let t0 = Instant::now();
            for _ in 0..iters {
                let out = preprocess_samples(black_box(pcm), 16_000, &cap30).unwrap();
                black_box(&out);
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            println!("AUDIO_BENCH {label}: {us:8.1} us | chk={chk:016x}");
        }
        {
            let err = preprocess_wav(black_box(&wav30_dc), &cap30).unwrap_err();
            assert!(matches!(err, Error::NoSpeech(_)));
            let iters = 160usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                let r = preprocess_wav(black_box(&wav30_dc), &cap30);
                let _ = black_box(r);
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            println!("AUDIO_BENCH wav_30s_dc_reject: {us:8.1} us | chk={total_chk:016x}");
        }
    }
}
