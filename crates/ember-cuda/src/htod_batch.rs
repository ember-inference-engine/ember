//! A CUDA batch is stream-ordered as a unit, but its individual writes are not.

pub(super) const MAX_ENTRIES: usize = crate::BATCH_COPY_MAX_ENTRIES;
const MAX_BYTES: usize = 16 << 20;
type CopySpec = (u64, usize, usize);
type DtohCopySpec = (usize, u64, usize);

/// Validate the entire HtoD request before submitting any of it. Each nonempty
/// run is a contiguous input slice with ascending, disjoint device
/// destinations; a write larger than the native byte budget goes through alone
/// (scalar).
pub(super) fn submit_runs(
    src_len: usize,
    copies: &[CopySpec],
    native: bool,
    mut submit: impl FnMut(&[CopySpec]) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    for &(dst, offset, len) in copies {
        anyhow::ensure!(
            offset <= src_len && len <= src_len - offset,
            "HtoD source offset {offset}, length {len} exceed buffer length {src_len}"
        );
        anyhow::ensure!(
            dst.checked_add(len as u64).is_some(),
            "HtoD destination range overflows at {dst:#x}, length {len}"
        );
    }

    let entry_limit = if native { MAX_ENTRIES } else { 1 };
    let mut first = 0;
    let mut end = 0;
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

/// Validate the entire DtoH request before submitting any of it. Each nonempty
/// run is a contiguous input slice with ascending, disjoint host destination
/// offsets inside `0..dst_len`; a read larger than the native byte budget goes
/// through alone (scalar).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(super) fn submit_dtoh_runs(
    dst_len: usize,
    copies: &[DtohCopySpec],
    native: bool,
    mut submit: impl FnMut(&[DtohCopySpec]) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    for &(offset, src, len) in copies {
        anyhow::ensure!(
            offset <= dst_len && len <= dst_len - offset,
            "DtoH destination offset {offset}, length {len} exceed buffer length {dst_len}"
        );
        anyhow::ensure!(
            src.checked_add(len as u64).is_some(),
            "DtoH source range overflows at {src:#x}, length {len}"
        );
    }

    let entry_limit = if native { MAX_ENTRIES } else { 1 };
    let mut first = 0;
    let mut end = 0usize;
    let mut bytes: usize = 0;
    for (i, &(offset, _, len)) in copies.iter().enumerate() {
        if first < i
            && (len == 0
                || offset < end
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
            end = offset + len;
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
    fn preserves_last_writer_even_if_each_batch_runs_backwards() {
        let copies = [(0, 0, 2), (3, 1, 2), (1, 4, 3), (4, 3, 2), (0, 6, 1)];
        let src = b"ABCDEFG";
        let mut dst = [0; 6];
        let mut lengths = Vec::new();
        submit_runs(src.len(), &copies, true, |run| {
            lengths.push(run.len());
            for &(pos, offset, len) in run.iter().rev() {
                dst[pos as usize..pos as usize + len].copy_from_slice(&src[offset..offset + len]);
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(lengths, [2, 2, 1]);
        assert_eq!(&dst, b"GEFGDE");
    }

    #[test]
    fn boundaries_cover_every_nonempty_write_once() {
        let mut copies: Vec<_> = (0..MAX_ENTRIES as u64).map(|dst| (dst, 0, 1)).collect();
        let next_dst = MAX_ENTRIES as u64 + 32;
        let far_dst = next_dst + MAX_BYTES as u64 + 16;
        copies.extend([
            (next_dst, 0, 1),
            (next_dst + 1, 0, MAX_BYTES - 1),
            (far_dst, 0, 1),
            (0, 0, 0),
            (0, 0, MAX_BYTES + 1),
            (far_dst, 0, 1),
        ]);
        let mut lengths = Vec::new();
        submit_runs(MAX_BYTES + 1, &copies, true, |run| {
            lengths.push(run.len());
            Ok(())
        })
        .unwrap();
        assert_eq!(lengths, [MAX_ENTRIES, 2, 1, 1, 1]);
        submit_runs(0, &[], true, |_| panic!("submitted empty input")).unwrap();
        submit_runs(0, &[(0, 0, 0)], true, |_| panic!("submitted empty copy")).unwrap();
    }

    #[test]
    fn scalar_fallback_emits_individual_writes_in_input_order() {
        let copies = [(0, 1, 1), (3, 0, 2), (2, 0, 0), (0, 2, 3)];
        let mut seen = Vec::new();
        submit_runs(5, &copies, false, |run| {
            assert_eq!(run.len(), 1);
            seen.push(run[0]);
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, [copies[0], copies[1], copies[3]]);
    }

    #[test]
    fn invalid_ranges_rejected_before_any_submission() {
        for invalid in [(7, 1, 2), (7, usize::MAX, 1), (u64::MAX, 0, 1)] {
            assert!(submit_runs(2, &[(0, 0, 1), (0, 0, 1), invalid], true, |_| {
                panic!("submitted part of an invalid request")
            })
            .is_err());
        }
    }

    #[test]
    fn submission_error_is_not_replayed_or_followed_by_more_work() {
        let copies = [(0, 0, 1), (1, 0, 1), (0, 0, 1), (1, 0, 1), (0, 0, 1)];
        let mut calls = 0;
        let result = submit_runs(1, &copies, true, |run| {
            calls += 1;
            assert_eq!(run.len(), 2);
            anyhow::ensure!(calls == 1, "submit failed");
            Ok(())
        });
        assert_eq!(calls, 2);
        assert_eq!(result.unwrap_err().to_string(), "submit failed");
    }

    #[test]
    fn dtoh_preserves_last_writer_even_if_each_batch_runs_backwards() {
        let copies = [(0, 0, 2), (3, 1, 2), (1, 4, 3), (4, 3, 2), (0, 6, 1)];
        let src = b"ABCDEFG";
        let mut dst = [0u8; 6];
        let mut lengths = Vec::new();
        submit_dtoh_runs(dst.len(), &copies, true, |run| {
            lengths.push(run.len());
            for &(offset, pos, len) in run.iter().rev() {
                dst[offset..offset + len].copy_from_slice(&src[pos as usize..pos as usize + len]);
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(lengths, [2, 2, 1]);
        assert_eq!(&dst, b"GEFGDE");
    }

    #[test]
    fn dtoh_boundaries_cover_every_nonempty_read_once() {
        let mut copies: Vec<_> = (0..MAX_ENTRIES).map(|off| (off, 0, 1)).collect();
        let next_off = MAX_ENTRIES + 32;
        let far_off = next_off + MAX_BYTES + 16;
        copies.extend([
            (next_off, 0, 1),
            (next_off + 1, 0, MAX_BYTES - 1),
            (far_off, 0, 1),
            (0, 0, 0),
            (0, 0, MAX_BYTES + 1),
            (far_off, 0, 1),
        ]);
        let mut lengths = Vec::new();
        submit_dtoh_runs(far_off + 1, &copies, true, |run| {
            lengths.push(run.len());
            Ok(())
        })
        .unwrap();
        assert_eq!(lengths, [MAX_ENTRIES, 2, 1, 1, 1]);
        submit_dtoh_runs(0, &[], true, |_| panic!("submitted empty input")).unwrap();
        submit_dtoh_runs(0, &[(0, 0, 0)], true, |_| panic!("submitted empty copy")).unwrap();
    }

    #[test]
    fn dtoh_scalar_fallback_and_validation_match_htod_contract() {
        let copies = [(0, 1, 1), (3, 0, 2), (2, 0, 0), (0, 2, 3)];
        let mut seen = Vec::new();
        submit_dtoh_runs(5, &copies, false, |run| {
            assert_eq!(run.len(), 1);
            seen.push(run[0]);
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, [copies[0], copies[1], copies[3]]);

        for invalid in [(1, 7, 2), (usize::MAX, 7, 1), (0, u64::MAX, 1)] {
            assert!(
                submit_dtoh_runs(2, &[(0, 0, 1), (1, 0, 1), invalid], true, |_| {
                    panic!("submitted part of an invalid DtoH request")
                })
                .is_err()
            );
        }

        let err_copies = [(0, 0, 1), (1, 0, 1), (0, 0, 1), (1, 0, 1), (0, 0, 1)];
        let mut calls = 0;
        let result = submit_dtoh_runs(2, &err_copies, true, |run| {
            calls += 1;
            assert_eq!(run.len(), 2);
            anyhow::ensure!(calls == 1, "dtoh submit failed");
            Ok(())
        });
        assert_eq!(calls, 2);
        assert_eq!(result.unwrap_err().to_string(), "dtoh submit failed");
    }
}
