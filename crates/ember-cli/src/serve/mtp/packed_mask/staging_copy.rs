//! Non-temporal host copy for the packed DSML mask staging mirror.
//!
//! A single upload and a batch of disjoint physical rows each own one
//! `Writes`. Fence before submitting DMA, or on scope exit if staging fails.

use anyhow::{Context, Result};

#[cfg(target_arch = "x86_64")]
const STREAM_COPY_MIN_BYTES: usize = 256;

#[derive(Default)]
pub(super) struct Writes {
    pending_wc: bool,
    // SFENCE must execute on the CPU thread that issued the streaming stores.
    _thread_bound: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl Writes {
    /// # Safety
    /// Keep the plane alive and each written span inaccessible to readers,
    /// DMA and subsequent writes until `finish` or Drop on this thread.
    /// Only disjoint spans may be staged together. Never forget the guard.
    pub(super) unsafe fn copy(
        &mut self,
        plane: &mut [u8],
        offset: usize,
        src: &[u8],
        writecombined: bool,
    ) -> Result<()> {
        let end = offset
            .checked_add(src.len())
            .context("packed mask staging offset overflow")?;
        anyhow::ensure!(
            end <= plane.len(),
            "packed mask staging slice {offset}..{end} exceeds {}",
            plane.len()
        );
        let dst = &mut plane[offset..end];
        self.pending_wc |= writecombined;
        #[cfg(target_arch = "x86_64")]
        if writecombined
            && src.len() >= STREAM_COPY_MIN_BYTES
            && std::is_x86_feature_detected!("avx2")
        {
            // SAFETY: AVX2 is available; the checked destination and disjoint
            // source each cover src.len() bytes. Rows occupy disjoint ranges;
            // finish or Drop fences the writes before DMA or mirror reuse.
            unsafe { copy_avx2_streaming(src.as_ptr(), dst.as_mut_ptr(), src.len()) };
            return Ok(());
        }
        dst.copy_from_slice(src);
        Ok(())
    }

    pub(super) fn finish(&mut self) {
        if std::mem::take(&mut self.pending_wc) {
            fence_writecombined();
        }
    }
}

impl Drop for Writes {
    fn drop(&mut self) {
        self.finish();
    }
}

#[cfg(test)]
thread_local! {
    static FENCES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[inline]
fn fence_writecombined() {
    #[cfg(test)]
    FENCES.with(|n| n.set(n.get() + 1));
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `_mm_sfence` is baseline SSE2 on x86_64 and orders preceding
    // stores (including non-temporal stores) before the subsequent HtoD read.
    unsafe {
        std::arch::x86_64::_mm_sfence();
    }
    #[cfg(not(target_arch = "x86_64"))]
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
/// # Safety
/// `src` and `dst` must be valid for `len` bytes and non-overlapping.
unsafe fn copy_avx2_streaming(src: *const u8, dst: *mut u8, len: usize) {
    use std::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_stream_si256};

    let head = ((32usize - (dst as usize & 31)) & 31).min(len);
    let mut off = 0usize;
    if head > 0 {
        // SAFETY: `head <= len`, both ranges are valid for `len` bytes and do
        // not overlap.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, head) };
        off = head;
    }
    while off + 32 <= len {
        // SAFETY: `off + 32 <= len` and `dst + off` is 32-byte aligned after
        // the scalar head; both ranges are valid for `len` bytes and do not
        // overlap. The streaming store writes the 32 loaded source bytes.
        unsafe {
            let value = _mm256_loadu_si256(src.add(off).cast::<__m256i>());
            _mm256_stream_si256(dst.add(off).cast::<__m256i>(), value);
        }
        off += 32;
    }
    if off < len {
        // SAFETY: `off < len`, both ranges are valid for `len` bytes and do
        // not overlap.
        unsafe { std::ptr::copy_nonoverlapping(src.add(off), dst.add(off), len - off) };
    }
}

#[cfg(test)]
mod tests {
    use super::super::words_as_bytes;
    use super::{Writes, FENCES};

    #[test]
    fn batch_fences_once_before_submit_or_on_later_staging_error() {
        let mut plane = [0xa5; 1024];
        let row = [0x33; 257];
        for wc in [false, true] {
            for fail_at in [None, Some(900), Some(usize::MAX)] {
                let before = FENCES.with(std::cell::Cell::get);
                {
                    let mut writes = Writes::default();
                    // SAFETY: disjoint spans; plane outlives the guard and is
                    // inspected only after the guard leaves this scope.
                    unsafe {
                        writes.copy(&mut plane, 1, &row, wc).unwrap();
                        writes.copy(&mut plane, 513, &row, wc).unwrap();
                    }
                    assert_eq!(FENCES.with(std::cell::Cell::get), before);
                    if let Some(offset) = fail_at {
                        // SAFETY: both offsets are beyond the staged spans;
                        // the same guard drops before inspecting the plane.
                        assert!(unsafe { writes.copy(&mut plane, offset, &row, wc) }.is_err());
                    } else {
                        writes.finish();
                        assert_eq!(FENCES.with(std::cell::Cell::get), before + usize::from(wc));
                    }
                }
                assert_eq!(FENCES.with(std::cell::Cell::get), before + usize::from(wc));
                assert_eq!(&plane[1..258], &row);
                assert_eq!(&plane[513..770], &row);
                assert!(plane[258..513].iter().all(|&b| b == 0xa5));
                plane.fill(0xa5);
            }
        }
    }

    #[repr(align(64))]
    struct Buf([u8; 4096]);

    #[repr(align(64))]
    struct ProductionBuf([u8; 32768]);

    fn check_case(words: &[u32], dst_off: usize, backing: &mut [u8], writecombined: bool) {
        let len = std::mem::size_of_val(words);
        backing.fill(0xA5);
        let mut writes = Writes::default();
        // SAFETY: finish before any access to the one written span.
        unsafe { writes.copy(backing, dst_off, words_as_bytes(words), writecombined) }.unwrap();
        writes.finish();
        assert!(
            backing[..dst_off].iter().all(|&b| b == 0xA5),
            "wrote before destination: words={} dst_off={dst_off}",
            words.len()
        );
        assert!(
            backing[dst_off + len..].iter().all(|&b| b == 0xA5),
            "wrote after destination: words={} dst_off={dst_off}",
            words.len()
        );
        for (i, word) in words.iter().enumerate() {
            let start = dst_off + i * 4;
            let got = u32::from_le_bytes(backing[start..start + 4].try_into().unwrap());
            assert_eq!(
                got,
                *word,
                "word={i} of {} at dst_off={dst_off}",
                words.len()
            );
        }
    }

    #[test]
    fn staging_copy_matches_words_for_all_word_counts_and_destination_offsets() {
        let words: Vec<u32> = (0..4096u32)
            .map(|i| i.wrapping_mul(0x9e37_79b1).wrapping_add(11))
            .collect();
        let mut backing = Buf([0xA5u8; 4096]);
        for word_count in 0..=512usize {
            let slice = &words[..word_count];
            for dst_off in 0..32usize {
                check_case(slice, dst_off, &mut backing.0, word_count % 2 == 0);
            }
        }
    }

    #[test]
    fn staging_copy_covers_production_width_both_paths() {
        let words: Vec<u32> = (0..4096u32)
            .map(|i| i.wrapping_mul(0x85eb_ca6b).wrapping_add(7))
            .collect();
        let mut backing = ProductionBuf([0xA5u8; 32768]);
        for writecombined in [false, true] {
            for dst_off in [0usize, 1, 16, 31] {
                check_case(&words, dst_off, &mut backing.0, writecombined);
            }
        }
    }
}
