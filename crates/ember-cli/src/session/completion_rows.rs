use ember_core::completion::RecordLayout;
use std::ops::Range;

/// The physical rows a completion consumer may inspect. A single interval keeps
/// the copy count constant, including for scattered or reordered live slots.
#[derive(Clone, Copy)]
pub(crate) enum CompletionRows {
    All,
    Slots { first: i64, last: i64 },
}

impl CompletionRows {
    pub(crate) fn one(slot: i64) -> Self {
        Self::Slots {
            first: slot,
            last: slot,
        }
    }

    /// `submitted` is the validated round mask; `slots` is the same
    /// group-indexed physical binding used by the row witness and commit.
    pub(crate) fn submitted(submitted: &[usize], slots: &[usize]) -> Self {
        Self::covering(submitted.iter().map(|&lane| slots[lane] as i64))
    }

    pub(crate) fn covering(mut slots: impl Iterator<Item = i64>) -> Self {
        let Some(slot) = slots.next() else {
            return Self::All;
        };
        let (first, last) = slots.fold((slot, slot), |(lo, hi), s| (lo.min(s), hi.max(s)));
        Self::Slots { first, last }
    }

    /// The same physical slots in `request_pending_token`, one i64 per slot.
    /// Keep the full page on an invalid binding so the gather still returns
    /// -1 for that slot and the other lanes receive their own words.
    pub(crate) fn pending_range(self, page_bytes: usize) -> Range<usize> {
        if let Self::Slots { first, last } = self {
            if let (Ok(lo), Ok(hi)) = (usize::try_from(first), usize::try_from(last)) {
                if lo <= hi && hi < page_bytes / 8 {
                    return lo * 8..(hi + 1) * 8;
                }
            }
        }
        0..page_bytes
    }

    /// Byte offsets in the original table, never rebased to slot zero. An
    /// invalid slot falls back to the frame so commit retains its own refusal.
    pub(crate) fn range(self, layout: RecordLayout, frame: usize) -> Option<Range<usize>> {
        let start = layout.row_offset(frame, 0)?;
        if let Self::Slots { first, last } = self {
            if let (Ok(first), Ok(last)) = (usize::try_from(first), usize::try_from(last)) {
                if let (Some(lo), Some(hi)) = (
                    layout.row_offset(frame, first),
                    layout.row_offset(frame, last),
                ) {
                    return Some(lo..hi + layout.row_bytes());
                }
            }
        }
        Some(start..start + layout.frame_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_window_keeps_the_same_physical_records_in_both_frames() {
        // Official a60e3d8728bf shape, from the signed package inspection.
        let layout = RecordLayout::from_shape(&[2, 32, 24]).unwrap();
        let device: Vec<_> = (0..layout.table_bytes()).map(|i| (i % 251) as u8).collect();
        for frame in 0..2 {
            for (slots, bytes) in [
                (&[31][..], 192),
                (&[7, 4, 6, 5], 768),
                (&[3, 0, 3], 768),
                (&[0, 31], 6144),
            ] {
                let window = CompletionRows::covering(slots.iter().copied())
                    .range(layout, frame)
                    .unwrap();
                assert_eq!(window.len(), bytes);
                let mut table = vec![0xff; layout.table_bytes()];
                table[window.clone()].copy_from_slice(&device[window.clone()]);
                for &slot in slots {
                    let at = layout.row_offset(frame, slot as usize).unwrap();
                    let row = at..at + layout.row_bytes();
                    assert_eq!(table[row.clone()], device[row]);
                }
                assert!(table[..window.start]
                    .iter()
                    .chain(&table[window.end..])
                    .all(|&b| b == 0xff));
            }
            let full = frame * 6144..(frame + 1) * 6144;
            for slots in [&[][..], &[-1, 3], &[0, 32]] {
                assert_eq!(
                    CompletionRows::covering(slots.iter().copied()).range(layout, frame),
                    Some(full.clone())
                );
            }
            assert_eq!(
                CompletionRows::one(0).range(layout, frame).unwrap().len(),
                192
            );
        }
        assert!(CompletionRows::one(0).range(layout, 2).is_none());
    }
}
