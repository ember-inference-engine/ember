//! Re-copy a completion read whose witness names an earlier launch.
//!
//! The host reads a launch's completion rows from a device-to-host copy it
//! waited for. With `NVreg_EnablePCIERelaxedOrderingMode=1` the GPU sets the
//! relaxed-ordering attribute on every outbound memory write
//! (open-gpu-kernel-modules `kernel-open/nvidia/nv-reg.h`), and PCIe lets a
//! posted write with that attribute pass an earlier posted write (PCIe Base
//! Spec, Table 2-42, rule A2b). The write that tells the driver a copy is done
//! may then land before the copy's own data, so the wait can return while part
//! of the destination still holds older bytes. Where the copy goes through a
//! staging buffer the driver reuses, those bytes are the previous copy's: a row
//! that names the previous submission sequence.
//!
//! Every reader that already checks a row's generation and sequence treats a
//! row that fails the check as stale before it refuses the round or falls back:
//! it copies again, up to [`RECOPY_LIMIT`] times, and hands the last copy to
//! its unchanged commit or refusal. A first copy that passes costs nothing
//! more, so a host without relaxed ordering pays only the predicate. The count
//! is a bound, not a deadline, so a CPU replay is deterministic.
//!
//! A copy can also be torn inside one row: the header names this launch while
//! the emitted count and token vector behind it are still the previous copy's.
//! The header check passes, but the row no longer decodes, and the reader turns
//! it into an empty publication. The table predicates here therefore also
//! require the row to decode (`ember_core::completion::inspect_header_and_row`),
//! so such a copy is copied again too.
use super::*;

/// How many more copies a reader takes after a stale one before it hands the
/// last copy to its refusal.
pub(crate) const RECOPY_LIMIT: u32 = 8;

/// Return `first`, or a later copy from `recopy`, settled on `stale`.
///
/// `stale` counts the rows of a copy that name an earlier launch; zero accepts
/// the copy. A stale first copy is copied again until a copy is accepted or
/// [`RECOPY_LIMIT`] copies were taken, and one `[readback]` line names the site,
/// the stale rows, the copies taken and whether the read settled. The caller's
/// own check then decides the last copy exactly as it would have decided the
/// first.
pub(crate) fn settle_read<T>(
    site: &str,
    first: T,
    stale: impl Fn(&T) -> usize,
    mut recopy: impl FnMut() -> Result<T>,
) -> Result<T> {
    let rows = stale(&first);
    if rows == 0 {
        return Ok(first);
    }
    let mut read = first;
    let mut left = rows;
    let mut recopies = 0u32;
    while left > 0 && recopies < RECOPY_LIMIT {
        read = recopy()?;
        recopies += 1;
        left = stale(&read);
    }
    serve_err!(
        "[readback] site={site} stale_rows={rows} recopies={recopies} settled={}",
        if left == 0 { "yes" } else { "no" }
    );
    Ok(read)
}

/// In-place variant of [`settle_read`] that reuses caller-owned buffers across
/// the initial read and any recopies.
pub(crate) fn settle_read_in_place<T>(
    site: &str,
    state: &mut T,
    mut copy: impl FnMut(&mut T) -> Result<()>,
    stale: impl Fn(&T) -> usize,
) -> Result<()> {
    copy(state)?;
    let rows = stale(state);
    if rows == 0 {
        return Ok(());
    }
    let mut left = rows;
    let mut recopies = 0u32;
    while left > 0 && recopies < RECOPY_LIMIT {
        copy(state)?;
        recopies += 1;
        left = stale(state);
    }
    serve_err!(
        "[readback] site={site} stale_rows={rows} recopies={recopies} settled={}",
        if left == 0 { "yes" } else { "no" }
    );
    Ok(())
}

/// Whether a one-row header read failed because the copied header does not
/// decode (`RecordHeader::check`: a non-positive generation, a negative
/// counter, a status outside `0..=3` or a non-zero reserved word).
///
/// A waited copy that still holds older bytes (the zero-filled destination, or
/// the staging buffer's previous copy) fails exactly this check, so a reader
/// that copies a row whose facts it would refuse copies this one again too. A
/// device or layout error (`ReadFault::NoRow`, a failed `cuMemcpyDtoH`) is not
/// a copy hazard and is not copied again.
pub(crate) fn header_does_not_decode(error: &anyhow::Error) -> bool {
    matches!(
        error.downcast_ref::<ember_core::completion::ReadFault>(),
        Some(ember_core::completion::ReadFault::Record(_))
    )
}

/// Whether row `(frame, slot)` of a copied table is a speculative round's
/// publication for request `generation` after `after`, the lane's last
/// committed sequence. This is the complement of `commit_round`'s epoch and
/// sequence refusals; an unreadable header, or a body that does not decode, is
/// stale too.
pub(crate) fn round_row_follows(
    table: &[u8],
    layout: &RecordLayout,
    frame: usize,
    slot: usize,
    generation: i64,
    after: Option<i64>,
) -> bool {
    ember_core::completion::inspect_header_and_row(table, layout, frame, slot, |header| {
        header.generation == generation && after.is_none_or(|last| header.sequence > last)
    }) == ember_core::completion::RowCheck::WholeMatch
}

/// Whether row `(frame, slot)` is the one a dense launch with `sequence` wrote
/// for request `generation`, whole: the check `read_inflight_rows` refuses on,
/// and the decode `bulk_row_tokens` publishes from.
pub(crate) fn step_row_is(
    table: &[u8],
    layout: &RecordLayout,
    frame: usize,
    slot: usize,
    generation: i64,
    sequence: i64,
) -> bool {
    ember_core::completion::inspect_header_and_row(table, layout, frame, slot, |header| {
        header.generation == generation && header.sequence == sequence
    }) == ember_core::completion::RowCheck::WholeMatch
}

/// Whether some frame of `slot` holds request `generation`'s row for the
/// launch with `sequence` (or a row that publishes no sequence), and every such
/// row is whole: the attribution `read_bulk_records` makes before it falls
/// back to the pending page.
pub(crate) fn slot_attributed(
    table: &[u8],
    layout: &RecordLayout,
    slot: usize,
    generation: i64,
    sequence: i64,
) -> bool {
    let mut attributed = false;
    for frame in 0..layout.frames() {
        match ember_core::completion::inspect_header_and_row(table, layout, frame, slot, |header| {
            header.generation == generation && (header.sequence == sequence || header.sequence == 0)
        }) {
            ember_core::completion::RowCheck::NoMatch => {}
            ember_core::completion::RowCheck::TornMatch => return false,
            ember_core::completion::RowCheck::WholeMatch => attributed = true,
        }
    }
    attributed
}

/// Settle a one-launch publication scan ("step-row"): a copy in which no frame
/// holds this launch's row, or whose rows do not decode, is copied again. The
/// scan's own decode refusal decides the last copy.
pub(crate) fn settle_step_row<P>(
    mut scan: impl FnMut() -> Result<(Option<P>, bool)>,
) -> Result<Option<P>> {
    let mut copy = || Ok(scan());
    let stale = |copy: &Result<(Option<P>, bool)>| usize::from(!matches!(copy, Ok((_, true))));
    let (publication, _) = settle_read("step-row", copy()?, stale, copy)??;
    Ok(publication)
}

/// Settle a prefill publication scan ("prefill-row"): a copy in which no frame
/// holds this generation's row, or whose rows do not decode, is copied again.
pub(crate) fn settle_prefill_row<P>(
    mut scan: impl FnMut() -> Result<Option<P>>,
) -> Result<Option<P>> {
    let mut copy = || Ok(scan());
    let stale = |copy: &Result<Option<P>>| usize::from(!matches!(copy, Ok(Some(_))));
    settle_read("prefill-row", copy()?, stale, copy)?
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::VecDeque;

    fn layout() -> RecordLayout {
        RecordLayout::from_shape(&[2, 4, 24]).expect("a layout")
    }

    /// A table whose `(frame, slot, generation, sequence)` rows carry a valid
    /// running record that publishes token 40; every other row is zero.
    fn table(rows: &[(usize, usize, i64, i64)]) -> Vec<u8> {
        let layout = layout();
        let mut raw = vec![0u8; layout.table_bytes()];
        let mut words = [-1i64; 24];
        words[..16].copy_from_slice(&[0, 0, 3, 2, 40, 1, 0, 0, 1, 0, 0, 0, -1, 0, 0, 1]);
        words[16] = 40;
        for &(frame, slot, generation, sequence) in rows {
            words[0] = generation;
            words[1] = sequence;
            let at = layout.row_offset(frame, slot).expect("a row in the table");
            for (word, value) in words.iter().enumerate() {
                raw[at + word * 8..at + word * 8 + 8].copy_from_slice(&value.to_le_bytes());
            }
        }
        raw
    }

    /// Overwrite word `word` of row `(frame, slot)`.
    fn set_word(raw: &mut [u8], frame: usize, slot: usize, word: usize, value: i64) {
        let at = layout()
            .row_offset(frame, slot)
            .expect("a row in the table")
            + word * 8;
        raw[at..at + 8].copy_from_slice(&value.to_le_bytes());
    }

    /// Settle `copies` in order: the first is the read, each recopy pops the
    /// next. Returns the copy handed on and how many were never taken.
    fn settle<T>(copies: Vec<T>, stale: impl Fn(&T) -> usize) -> (T, usize) {
        let queue = RefCell::new(VecDeque::from(copies));
        let first = queue.borrow_mut().pop_front().expect("a first copy");
        let read = settle_read("test", first, stale, || {
            queue
                .borrow_mut()
                .pop_front()
                .ok_or_else(|| anyhow::anyhow!("no copy scripted"))
        })
        .expect("every recopy is scripted");
        let left = queue.borrow().len();
        (read, left)
    }

    /// A clean first copy is handed on without a second copy.
    #[test]
    fn a_clean_first_copy_is_never_copied_again() {
        let fresh = table(&[(1, 2, 5, 7)]);
        let read = settle_read(
            "test",
            fresh.clone(),
            |raw| usize::from(!step_row_is(raw, &layout(), 1, 2, 5, 7)),
            || -> Result<Vec<u8>> { panic!("a clean copy is not copied again") },
        )
        .expect("the copy settles");
        assert_eq!(read, fresh);
    }

    /// A dense step's row that still names the previous step's sequence is
    /// copied again; the copy that names this step is the one handed on.
    #[test]
    fn a_dense_row_that_names_the_previous_step_is_copied_again() {
        let stale_copy = table(&[(1, 2, 5, 6)]);
        let fresh = table(&[(1, 2, 5, 7)]);
        let (read, left) = settle(vec![stale_copy, fresh.clone()], |raw| {
            usize::from(!step_row_is(raw, &layout(), 1, 2, 5, 7))
        });
        assert_eq!(read, fresh);
        assert_eq!(left, 0);
    }

    /// A bulk read settles the table and the pending page together: the
    /// fallback word of a settled copy is that copy's, never the stale one's.
    #[test]
    fn a_bulk_copy_is_settled_with_its_pending_page() {
        let stale_copy = (table(&[(0, 1, 5, 6), (1, 1, 5, 5)]), vec![-1, 41, -1, -1]);
        let fresh = (table(&[(0, 1, 5, 6), (1, 1, 5, 7)]), vec![-1, 42, -1, -1]);
        let ((raw, pending), left) = settle(vec![stale_copy, fresh.clone()], |(raw, _)| {
            usize::from(!slot_attributed(raw, &layout(), 1, 5, 7))
        });
        assert_eq!((raw, pending.clone()), fresh);
        assert_eq!(pending[1], 42);
        assert_eq!(left, 0);
    }

    /// A speculative row follows the lane's last committed sequence; the
    /// previous round's row, or another request's, does not.
    #[test]
    fn a_round_row_follows_only_a_later_sequence_of_its_generation() {
        let raw = table(&[(0, 0, 5, 9)]);
        assert!(round_row_follows(&raw, &layout(), 0, 0, 5, Some(8)));
        assert!(round_row_follows(&raw, &layout(), 0, 0, 5, None));
        assert!(!round_row_follows(&raw, &layout(), 0, 0, 5, Some(9)));
        assert!(!round_row_follows(&raw, &layout(), 0, 0, 4, Some(8)));
        assert!(!round_row_follows(&raw, &layout(), 1, 0, 5, Some(8)));
    }

    /// A copy that never settles is handed on after exactly the bound, so the
    /// caller's refusal decides it as it would have decided the first copy.
    #[test]
    fn a_copy_that_never_settles_is_handed_on_after_the_bound() {
        let limit = usize::try_from(RECOPY_LIMIT).expect("a small bound");
        let copies = vec![table(&[(1, 2, 5, 6)]); limit + 2];
        let (read, left) = settle(copies, |raw| {
            usize::from(!step_row_is(raw, &layout(), 1, 2, 5, 7))
        });
        assert!(!step_row_is(&read, &layout(), 1, 2, 5, 7));
        assert_eq!(left, 1, "one first copy and RECOPY_LIMIT recopies");
    }

    /// A copy torn inside one row: the header names this step, the vector is
    /// still the previous step's token. The header alone attributes it, and
    /// the dense reader would publish nothing for the lane; the row is copied
    /// again, and the settled copy publishes the step's token.
    #[test]
    fn a_row_whose_header_is_fresh_over_a_stale_body_is_copied_again() {
        let fresh = table(&[(1, 2, 5, 7)]);
        let mut torn = fresh.clone();
        set_word(&mut torn, 1, 2, 16, 39);
        assert!(bulk_row_tokens(&torn, &layout(), 1, 2).0.is_empty());
        let (read, left) = settle(vec![torn.clone(), fresh.clone()], |raw| {
            usize::from(!step_row_is(raw, &layout(), 1, 2, 5, 7))
        });
        assert_eq!(read, fresh);
        assert_eq!(left, 0);
        assert_eq!(bulk_row_tokens(&read, &layout(), 1, 2).0, vec![40]);
        assert!(!slot_attributed(&torn, &layout(), 2, 5, 7));
        assert!(slot_attributed(&fresh, &layout(), 2, 5, 7));
        assert!(!round_row_follows(&torn, &layout(), 1, 2, 5, Some(6)));
    }

    /// Rows that legitimately publish no token are whole, so a clean copy of
    /// one is never copied again: the sampler's no-sample row and a finished
    /// row whose terminal id is only in the pending page.
    #[test]
    fn a_row_that_publishes_no_token_by_contract_is_not_stale() {
        let mut raw = table(&[(1, 2, 5, 7), (0, 3, 6, 4)]);
        set_word(&mut raw, 1, 2, 4, -1);
        set_word(&mut raw, 1, 2, 16, -1);
        for (word, value) in [(4, -1), (5, 2), (8, 0), (16, -1)] {
            set_word(&mut raw, 0, 3, word, value);
        }
        assert!(step_row_is(&raw, &layout(), 1, 2, 5, 7));
        assert!(step_row_is(&raw, &layout(), 0, 3, 6, 4));
        assert_eq!(bulk_row_tokens(&raw, &layout(), 1, 2), (Vec::new(), 1));
        assert_eq!(bulk_row_tokens(&raw, &layout(), 0, 3), (Vec::new(), 2));
    }

    /// Frame `frame`'s row of `slot`, as `read_completion_row_at` copies it.
    fn one_row(raw: &[u8], frame: usize, slot: usize) -> Result<(Vec<u8>, RecordLayout)> {
        let layout = layout();
        let at = layout.row_offset(frame, slot).expect("a row in the table");
        let row = raw[at..at + layout.row_bytes()].to_vec();
        Ok((
            row,
            RecordLayout::from_shape(&[24]).expect("a one-row layout"),
        ))
    }

    /// Scan `copies` in order through `scan`, settled by `settle`; returns the
    /// decision and the copies never taken.
    fn scan_copies<T>(
        copies: Vec<Vec<u8>>,
        settle: impl FnOnce(&mut dyn FnMut() -> Result<Vec<u8>>) -> Result<T>,
    ) -> (Result<T>, usize) {
        let mut queue = VecDeque::from(copies);
        let decision = settle(&mut || {
            queue
                .pop_front()
                .ok_or_else(|| anyhow::anyhow!("no copy scripted"))
        });
        (decision, queue.len())
    }

    /// A step row read with its staged frame 1 and settled.
    fn step_row(copies: Vec<Vec<u8>>) -> (Result<Option<Vec<u32>>>, usize) {
        scan_copies(copies, |next| {
            let publication = settle_step_row(|| {
                let raw = next()?;
                scan_record_publication(2, 1, 2, 5, 7, |frame| one_row(&raw, frame, 2))
            })?;
            Ok(publication.map(|(tokens, ..)| tokens))
        })
    }

    /// A prefill row read with its staged frame 1 and settled.
    fn prefill_row(copies: Vec<Vec<u8>>) -> (Result<Option<Vec<u32>>>, usize) {
        scan_copies(copies, |next| {
            let chosen = settle_prefill_row(|| {
                let raw = next()?;
                scan_prefill_publication(2, 1, 5, |frame| one_row(&raw, frame, 2))
            })?;
            Ok(chosen.map(|(_, tokens, _)| tokens))
        })
    }

    /// A step's row whose header is fresh over the previous copy's vector
    /// (field 4 = 40, vector 39) refused the publication read with
    /// `record refused: …` on the first copy. It is copied again, and the
    /// fresh copy publishes the step's token.
    #[test]
    fn a_torn_step_row_is_copied_again_before_its_publication_is_refused() {
        let fresh = table(&[(1, 2, 5, 7)]);
        let mut torn = fresh.clone();
        set_word(&mut torn, 1, 2, 16, 39);
        let (decision, left) = step_row(vec![torn, fresh]);
        assert_eq!(decision.expect("the fresh copy publishes"), Some(vec![40]));
        assert_eq!(left, 0);
    }

    /// A step row that stays torn is refused after the bound, with the message
    /// the single copy gave.
    #[test]
    fn a_step_row_that_stays_torn_is_refused_after_the_bound() {
        let limit = usize::try_from(RECOPY_LIMIT).expect("a small bound");
        let mut torn = table(&[(1, 2, 5, 7)]);
        set_word(&mut torn, 1, 2, 16, 39);
        let (decision, left) = step_row(vec![torn; limit + 2]);
        let error = format!("{:#}", decision.expect_err("the torn row is refused"));
        assert_eq!(
            error,
            "record refused: field 4 must equal the last vector token or -1"
        );
        assert_eq!(left, 1, "one read and RECOPY_LIMIT copies");
    }

    /// The same torn row read as a sampling prefill's publication.
    #[test]
    fn a_torn_prefill_row_is_copied_again_before_its_publication_is_refused() {
        let fresh = table(&[(1, 2, 5, 7)]);
        let mut torn = fresh.clone();
        set_word(&mut torn, 1, 2, 16, 39);
        let (decision, left) = prefill_row(vec![torn.clone(), fresh]);
        assert_eq!(decision.expect("the fresh copy publishes"), Some(vec![40]));
        assert_eq!(left, 0);
        let limit = usize::try_from(RECOPY_LIMIT).expect("a small bound");
        let (decision, left) = prefill_row(vec![torn; limit + 2]);
        let error = format!("{:#}", decision.expect_err("the torn row is refused"));
        assert_eq!(
            error,
            "record refused: field 4 must equal the last vector token or -1"
        );
        assert_eq!(left, 1, "one read and RECOPY_LIMIT copies");
    }
}
