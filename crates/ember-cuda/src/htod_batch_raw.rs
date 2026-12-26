//! Validation and run-splitting for raw-pointer asynchronous HtoD batches
//! (`Cuda::copy_htod_batch_async_raw`).
//!
//! Mirrors [`crate::htod_batch::submit_runs`] for worker-written staging
//! planes (such as Engram mailbox frames queued behind `cuStreamWaitValue32`)
//! where forming `&[u8]` would misdeclare immutability.

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(super) const MAX_ENTRIES: usize = crate::BATCH_COPY_MAX_ENTRIES;
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const MAX_BYTES: usize = 16 << 20;
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(super) type RawCopySpec = (u64, *const u8, usize);

/// Validate the entire raw HtoD request before submitting any of it. Each
/// nonempty run is a contiguous input slice with ascending, disjoint device
/// destinations; a write larger than the native byte budget goes through alone
/// (scalar raw HtoD). Never retries on a submit error.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(super) fn submit_raw_runs(
    copies: &[RawCopySpec],
    native: bool,
    mut submit: impl FnMut(&[RawCopySpec]) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    for &(dst, src, len) in copies {
        if len > 0 {
            anyhow::ensure!(
                !src.is_null(),
                "HtoD raw source pointer is null for length {len}"
            );
        }
        anyhow::ensure!(
            (src as usize).checked_add(len).is_some(),
            "HtoD raw source range overflows at {:p}, length {len}",
            src
        );
        anyhow::ensure!(
            dst.checked_add(len as u64).is_some(),
            "HtoD destination range overflows at {dst:#x}, length {len}"
        );
    }

    let entry_limit = if native { MAX_ENTRIES } else { 1 };
    let mut first = 0;
    let mut end = 0u64;
    let mut bytes: usize = 0;
    for (i, &(dst, _, len)) in copies.iter().enumerate() {
        if first < i
            && (len == 0
                || dst < end
                || i - first == entry_limit
                || len > MAX_BYTES.saturating_sub(bytes))
        {
            submit(&copies[first..i])?;
            first = i;
            bytes = 0;
        }
        if len == 0 {
            first = i + 1;
        } else {
            end = dst + len as u64;
            bytes += len;
        }
    }
    if first < copies.len() {
        submit(&copies[first..])?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_batch_coalesces_ascending_disjoint_and_splits_descending_or_overlapping() {
        let src = b"ABCDEFG";
        let base = src.as_ptr();
        let copies = [
            (0, base, 2),
            (3, base.wrapping_add(1), 2),
            (1, base.wrapping_add(4), 3),
            (4, base.wrapping_add(3), 2),
            (0, base.wrapping_add(6), 1),
        ];
        let mut dst = [0u8; 6];
        let mut lengths = Vec::new();
        submit_raw_runs(&copies, true, |run| {
            lengths.push(run.len());
            for &(pos, ptr, len) in run.iter().rev() {
                // SAFETY: `ptr..ptr+len` is within the stack slice `src`.
                let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
                dst[pos as usize..pos as usize + len].copy_from_slice(slice);
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(lengths, [2, 2, 1]);
        assert_eq!(&dst, b"GEFGDE");
    }

    #[test]
    fn raw_batch_validates_all_entries_before_submitting_any() {
        let buf = [1u8; 8];
        let mut submitted = 0usize;

        assert!(submit_raw_runs(
            &[(0x1000, buf.as_ptr(), 4), (0x2000, std::ptr::null(), 4)],
            true,
            |_| {
                submitted += 1;
                Ok(())
            },
        )
        .is_err());
        assert_eq!(submitted, 0, "null raw source must fail before submission");

        assert!(submit_raw_runs(
            &[(0x1000, buf.as_ptr(), 4), (u64::MAX - 2, buf.as_ptr(), 4)],
            true,
            |_| {
                submitted += 1;
                Ok(())
            },
        )
        .is_err());
        assert_eq!(submitted, 0, "dst overflow must fail before submission");

        let near_max = (usize::MAX - 2) as *const u8;
        assert!(submit_raw_runs(
            &[(0x1000, buf.as_ptr(), 4), (0x2000, near_max, 4)],
            true,
            |_| {
                submitted += 1;
                Ok(())
            },
        )
        .is_err());
        assert_eq!(submitted, 0, "src overflow must fail before submission");

        // Zero-length entries with null pointer are no-ops and submit nothing.
        submit_raw_runs(&[(0x1000, std::ptr::null(), 0)], true, |_| {
            submitted += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(submitted, 0);
    }

    #[test]
    fn raw_batch_scalar_fallback_and_no_retry_on_error() {
        let buf = [0xAAu8; 16];
        let p = buf.as_ptr();
        let copies = [
            (0x2000, p, 4),
            (0x1000, p.wrapping_add(4), 4),
            (0x3000, p, 0),
        ];
        let mut seen = Vec::new();
        submit_raw_runs(&copies, false, |run| {
            assert_eq!(run.len(), 1);
            seen.push((run[0].0, run[0].2));
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, [(0x2000, 4), (0x1000, 4)]);

        // Error on first run stops immediately without retrying or submitting later runs.
        let mut calls = 0usize;
        let err = submit_raw_runs(
            &[(0x2000, p, 4), (0x1000, p.wrapping_add(4), 4)],
            true,
            |_| {
                calls += 1;
                anyhow::bail!("injected batch fault")
            },
        );
        assert!(err.is_err());
        assert_eq!(calls, 1, "failed submit must never retry or continue");
    }
}
