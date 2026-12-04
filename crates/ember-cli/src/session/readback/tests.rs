use super::fault::{install, Kind, Plan};
use super::*;
use crate::session::{settle_read, step_row_is, RecordLayout};

/// Read `device` through the primitive's core at `site`: every copy lands
/// the device's bytes, then the installed plan faults it.
fn read(site: Site, device: &[u8]) -> Result<Vec<u8>> {
    let len = device.len();
    let mut halves = vec![0u8; 2 * len];
    let accepted = settle(site, &mut halves, len, |slot| {
        slot.copy_from_slice(device);
        Ok(())
    })?;
    Ok(halves[accepted..accepted + len].to_vec())
}

fn minimum_copies(site: Site) -> u64 {
    match site.witness() {
        Witness::Landed => 1,
        Witness::Agree => 2,
    }
}

fn plan(site: Site, kind: Kind, first: u64, count: u64) -> Plan {
    Plan {
        sites: Plan::bit(site),
        kind,
        first,
        count,
        every: u64::MAX,
    }
}

fn bytes(seed: u8, len: usize) -> Vec<u8> {
    (0..len).map(|at| seed.wrapping_add(at as u8)).collect()
}

/// Every site, every fault kind, at each of the first copies of a read that
/// follows an earlier read of other bytes: an `Agree` site always hands back
/// the new bytes, and every site recovers from a copy that never landed. A
/// `Landed` site accepts a whole copy as it is; its zeros or stale bytes are
/// the rows its generation/sequence check refuses (the next test).
#[test]
fn every_site_recovers_from_one_faulted_copy() {
    let old = bytes(1, 37);
    let new = bytes(101, 37);
    for &site in Site::ALL {
        for kind in [Kind::Zeros, Kind::Previous, Kind::Unlanded] {
            for at in 1..=minimum_copies(site) {
                let warm = minimum_copies(site);
                let installed = install(plan(site, kind, warm + at, 1));
                assert_eq!(read(site, &old).expect("a clean read"), old);
                let got = read(site, &new);
                assert_eq!(installed.injected(), 1, "{site:?} {kind:?} copy {at}");
                let got = got.unwrap_or_else(|error| panic!("{site:?} {kind:?} {at}: {error}"));
                let expected = match (site.witness(), kind) {
                    (Witness::Landed, Kind::Zeros) if at == 1 => vec![0; new.len()],
                    (Witness::Landed, Kind::Previous) if at == 1 => old.clone(),
                    _ => new.clone(),
                };
                assert_eq!(got, expected, "{site:?} {kind:?} copy {at}");
            }
        }
    }
}

/// A run of unlanded copies longer than the bound fails closed with the site
/// named, and never hands back the sentinel bytes.
#[test]
fn a_copy_that_never_lands_fails_closed() {
    for &site in Site::ALL {
        let _installed = install(plan(site, Kind::Unlanded, 1, u64::MAX));
        let error = read(site, &bytes(7, 16)).expect_err("an unlanded read");
        let unsettled = error.downcast_ref::<Unsettled>().expect("a typed error");
        assert_eq!(unsettled.site, site);
        assert_eq!(unsettled.copies, RECOPY_LIMIT + 1);
    }
}

/// Settle one site's bytes into `dst` through the production copy primitive.
fn settle_into(site: Site, device: &[u8], dst: &mut [u8]) -> Result<()> {
    let len = dst.len();
    let mut halves = vec![0u8; 2 * len];
    let accepted = settle(site, &mut halves, len, |slot| {
        slot.copy_from_slice(&device[..len]);
        Ok(())
    })?;
    dst.copy_from_slice(&halves[accepted..accepted + len]);
    Ok(())
}

/// The C-2 shape: nine copies land nothing and the read errors; one bounded
/// re-read on the rank's own context settles the same row.
#[test]
fn a_completion_header_read_that_lands_nothing_is_reread_once() {
    let device = bytes(0x31, 64);
    let installed = install(plan(
        Site::CompletionHeader,
        Kind::Unlanded,
        1,
        RECOPY_LIMIT as u64 + 1,
    ));
    let mut dst = [0u8; 64];
    read_completion_header(
        &mut dst,
        |slot| settle_into(Site::CompletionHeader, &device, slot),
        |slot| settle_into(Site::CompletionHeader, &device, slot),
    )
    .expect("the re-read settles");
    assert_eq!(dst, device.as_slice());
    assert_eq!(
        installed.injected(),
        RECOPY_LIMIT as u64 + 1,
        "only the first read's copies were faulted"
    );
}

/// A header whose copies never land fails after exactly one re-read, with the
/// sentinel bytes never returned.
#[test]
fn a_completion_header_reread_is_bounded_to_one() {
    let installed = install(plan(Site::CompletionHeader, Kind::Unlanded, 1, u64::MAX));
    let mut dst = [0u8; 64];
    let error = read_completion_header(
        &mut dst,
        |slot| settle_into(Site::CompletionHeader, &bytes(7, 64), slot),
        |slot| settle_into(Site::CompletionHeader, &bytes(7, 64), slot),
    )
    .expect_err("both reads exhaust their copies");
    let unsettled = error.downcast_ref::<Unsettled>().expect("a typed error");
    assert_eq!(unsettled.site, Site::CompletionHeader);
    assert_eq!(unsettled.unlanded, 16 * (RECOPY_LIMIT as usize + 1));
    assert_eq!(installed.injected(), 2 * (RECOPY_LIMIT as u64 + 1));
}

#[test]
fn a_partly_landed_completion_header_is_not_reread() {
    let mut dst = [0u8; 64];
    let error = read_completion_header(
        &mut dst,
        |slot| {
            let len = slot.len();
            let mut halves = [0u8; 128];
            settle(Site::CompletionHeader, &mut halves, len, |copy| {
                copy[..len - 4].fill(0);
                Ok(())
            })
            .map(|_| ())
        },
        |_| panic!("one word missing is not an empty header copy"),
    )
    .expect_err("every copy is missing its last word");
    let unsettled = error.downcast_ref::<Unsettled>().expect("a typed error");
    assert_eq!(unsettled.unlanded, RECOPY_LIMIT as usize + 1);
}

/// mtpW, C32: 114/144 sentinel words remained across nine copies; the
/// independent writer-stream probe subsequently found gen 77 at slot 1.
/// The per-copy distribution and the row's status were not logged.
#[test]
fn mtpw_partial_restore_needs_a_whole_new_header() {
    use ember_core::completion::{read_header, StateTransferFacts};

    let facts = StateTransferFacts {
        generation: 77,
        sequence: 1,
        consumed: 19_464,
        generated: 0,
    };
    let header = |generation: i64| [generation, 1, 19_464, 0, -1, 2, 0, 0].map(i64::to_le_bytes);
    let old = header(76);
    let partial_copies = |_: &mut [u8]| {
        let mut halves = [0; 128];
        let mut attempt = 0;
        let err = settle(Site::CompletionHeader, &mut halves, 64, |copy| {
            // 6 × 13 + 3 × 12 missing words. No single copy landed.
            let landed = if attempt < 6 { 12 } else { 16 };
            copy[..landed].copy_from_slice(&old.as_flattened()[..landed]);
            attempt += 1;
            Ok(())
        })
        .unwrap_err();
        let fault = err.downcast_ref::<Unsettled>().unwrap();
        assert_eq!(
            (fault.copies, fault.unlanded, fault.disagreements),
            (9, 114, 0)
        );
        Err(err)
    };
    // This is the actual reader W used. It retries 144/144, not 114/144.
    let first = read_completion_header(&mut [0; 64], partial_copies, |_| {
        panic!("a partial read is not an all-unlanded read")
    });
    assert!(first.unwrap_err().is::<Unsettled>());
    let layout = RecordLayout::from_shape(&[8]).unwrap();
    for generation in [77, 76] {
        let fresh = header(generation);
        let mut dst = [0; 64];
        read_mtp_restore_header(&mut dst, partial_copies, |dst| {
            copy_landed_restore_header(dst, fresh.as_flattened())
        })
        .expect("the independent copy fully landed");
        let row = read_header(&dst, &layout, 0, 0).unwrap();
        assert_eq!(row.validate_state_transfer(facts).is_ok(), generation == 77);
    }
}

#[test]
fn a_half_landed_writer_stream_word_cannot_validate_a_restore() {
    // Even if the other half of this 64-bit field landed, the 32-bit
    // transport witness must fail. No byte of that copy may escape.
    let mut fresh = [0; 64];
    fresh[36..40].copy_from_slice(&RESTORE_HEADER_SENTINEL.to_le_bytes());
    let mut dst = [0x42; 64];
    let err = copy_landed_restore_header(&mut dst, &fresh).unwrap_err();
    let fault = err.downcast_ref::<Unsettled>().unwrap();
    assert_eq!(fault.site, Site::CompletionHeader);
    assert_eq!(fault.unlanded, 1);
    assert_eq!(dst, [0x42; 64]);
}

/// A completion-header read whose copies disagree is a row changing under
/// the reader, not an empty copy: it is never re-read.
#[test]
fn a_completion_header_disagreement_is_not_reread() {
    let mut reread = false;
    let mut dst = [0u8; 64];
    let error = read_completion_header(
        &mut dst,
        |_| {
            Err(Unsettled {
                site: Site::CompletionHeader,
                copies: 2,
                unlanded: 0,
                disagreements: 1,
            }
            .into())
        },
        |_| {
            reread = true;
            Ok(())
        },
    )
    .expect_err("a disagreement is a semantic refusal");
    assert!(error.downcast_ref::<Unsettled>().is_some());
    assert!(!reread, "a changing row is not re-read");
}

/// A copy that lands another site's bytes unlanded is not a completion-header
/// fault and is never re-read: the retry belongs only to the restore row.
#[test]
fn an_unlanded_copy_at_another_site_is_not_reread() {
    let _installed = install(plan(Site::CompletionRow, Kind::Unlanded, 1, u64::MAX));
    let mut reread = false;
    let mut dst = [0u8; 64];
    let error = read_completion_header(
        &mut dst,
        |slot| settle_into(Site::CompletionRow, &bytes(9, 64), slot),
        |slot| {
            reread = true;
            settle_into(Site::CompletionRow, &bytes(9, 64), slot)
        },
    )
    .expect_err("the row's copies never land");
    assert!(
        error.downcast_ref::<Unsettled>().is_some(),
        "the original typed error is preserved"
    );
    assert!(!reread, "no retry outside the completion header");
}

/// An `Agree` site whose copies keep alternating between stale and fresh
/// bytes never accepts either: it fails closed.
#[test]
fn copies_that_never_agree_fail_closed() {
    let _installed = install(Plan {
        sites: Plan::bit(Site::FrameIndex),
        kind: Kind::Zeros,
        first: 1,
        count: 1,
        every: 2,
    });
    let error = read(Site::FrameIndex, &[1, 0, 0, 0]).expect_err("no two copies agree");
    let unsettled = error.downcast_ref::<Unsettled>().expect("a typed error");
    assert!(unsettled.disagreements > 0);
}

/// Data that happens to hold both sentinels, and a tail shorter than a word,
/// is read in the minimum copies and not mistaken for an unlanded copy.
#[test]
fn data_holding_the_sentinels_is_data() {
    let mut device = Vec::new();
    device.extend_from_slice(&SENTINELS[0].to_le_bytes());
    device.extend_from_slice(&SENTINELS[1].to_le_bytes());
    device.extend_from_slice(&SENTINELS[0].to_le_bytes()[..3]);
    for &site in Site::ALL {
        let mut copies = 0u64;
        let len = device.len();
        let mut halves = vec![0u8; 2 * len];
        let at = settle(site, &mut halves, len, |slot| {
            copies += 1;
            slot.copy_from_slice(&device);
            Ok(())
        })
        .expect("a settled read");
        assert_eq!(&halves[at..at + len], device.as_slice(), "{site:?}");
        // A sentinel word in the first copy costs one extra copy to tell it
        // from an unlanded one; it never fails the read.
        assert!(copies <= minimum_copies(site) + 1, "{site:?} took {copies}");
    }
}

/// A copy that lands only part of its words is copied again.
#[test]
fn a_partly_landed_copy_is_copied_again() {
    let device = bytes(9, 24);
    let mut copies = 0;
    let mut halves = vec![0u8; 48];
    let at = settle(Site::CompletionRow, &mut halves, 24, |slot| {
        copies += 1;
        let landed = if copies == 1 { 13 } else { 24 };
        slot[..landed].copy_from_slice(&device[..landed]);
        Ok(())
    })
    .expect("a settled read");
    assert_eq!(copies, 2);
    assert_eq!(&halves[at..at + 24], device.as_slice());
}

/// Settle `site` from the minimum copies an `enqueue_ahead` already landed:
/// each half pre-filled with its sentinel, then (when `landed`) overwritten
/// with `ahead`'s bytes, as the stream's DMA would. Later copies are the
/// synchronous ones and land `device`. Returns the bytes and how many
/// synchronous copies the read took.
fn read_ahead(site: Site, ahead: &[u8], landed: bool, device: &[u8]) -> Result<(Vec<u8>, u64)> {
    let len = device.len();
    let mut halves = vec![0u8; 2 * len];
    let ready = minimum_copies(site);
    for (half, slot) in halves
        .chunks_exact_mut(len)
        .take(ready as usize)
        .enumerate()
    {
        fill_with(slot, &SENTINELS[half].to_le_bytes());
        if landed {
            slot.copy_from_slice(ahead);
        }
    }
    let mut copies = 0u64;
    let accepted = settle_from(site, &mut halves, len, ready as u32, |slot| {
        copies += 1;
        slot.copy_from_slice(device);
        Ok(())
    })?;
    Ok((halves[accepted..accepted + len].to_vec(), copies))
}

/// Copies that landed ahead of the wait are the read: no synchronous copy.
#[test]
fn landed_ahead_copies_are_the_read() {
    let device = bytes(31, 40);
    for &site in Site::ALL {
        let (got, copies) = read_ahead(site, &device, true, &device).expect("a settled read");
        assert_eq!(got, device, "{site:?}");
        assert_eq!(copies, 0, "{site:?}");
    }
}

/// An ahead copy that never landed, or that the fault double faults, is
/// judged exactly as a synchronous copy would be and taken again: every site
/// hands back the device's bytes (a `Landed` site accepts a whole zeroed copy
/// as it is, the row check's job, as in `every_site_recovers_from_one_faulted_copy`).
#[test]
fn a_faulted_ahead_copy_is_taken_again() {
    let device = bytes(77, 40);
    for &site in Site::ALL {
        let (got, copies) = read_ahead(site, &device, false, &device).expect("a settled read");
        assert_eq!(got, device, "{site:?} unlanded");
        assert!(copies >= 1, "{site:?} unlanded");
        for kind in [Kind::Unlanded, Kind::Zeros] {
            for at in 1..=minimum_copies(site) {
                let installed = install(plan(site, kind, at, 1));
                let got = read_ahead(site, &device, true, &device);
                assert_eq!(installed.injected(), 1, "{site:?} {kind:?} copy {at}");
                let (got, copies) =
                    got.unwrap_or_else(|error| panic!("{site:?} {kind:?} {at}: {error}"));
                if site.witness() == Witness::Landed && kind == Kind::Zeros {
                    assert_eq!(got, vec![0; device.len()], "{site:?}");
                    assert_eq!(copies, 0, "{site:?}");
                } else {
                    assert_eq!(got, device, "{site:?} {kind:?} copy {at}");
                    assert!(copies >= 1, "{site:?} {kind:?} copy {at}");
                }
            }
        }
    }
}

/// A completion row read through the primitive and the dense step-row
/// predicate: a zeroed or previous-launch copy at the copy layer is refused by
/// `step_row_is` and copied again, so the publication is this launch's row.
#[test]
fn a_landed_site_recovers_through_its_row_check() {
    let layout = RecordLayout::from_shape(&[2, 2, 8]).expect("a header-only layout");
    let table = |generation: i64, sequence: i64| {
        let mut raw = vec![0u8; layout.table_bytes()];
        let at = layout.row_offset(1, 0).expect("a row");
        for (word, value) in [generation, sequence, 3, 1, 40, 1, 0, 0].iter().enumerate() {
            raw[at + word * 8..at + word * 8 + 8].copy_from_slice(&value.to_le_bytes());
        }
        raw
    };
    let previous = table(5, 11);
    let current = table(5, 12);
    for kind in [Kind::Zeros, Kind::Previous, Kind::Unlanded] {
        let installed = install(plan(Site::CompletionTable, kind, 2, 1));
        assert_eq!(
            read(Site::CompletionTable, &previous).expect("a read"),
            previous
        );
        let copy = || read(Site::CompletionTable, &current);
        let stale = |raw: &Vec<u8>| usize::from(!step_row_is(raw, &layout, 1, 0, 5, 12));
        let settled =
            settle_read("step-row", copy().expect("a read"), stale, copy).expect("a settled read");
        assert_eq!(installed.injected(), 1);
        assert_eq!(settled, current, "{kind:?}");
    }
}

/// The split-phase copy: a pending word the fault double leaves unlanded
/// shows the caller's own sentinel, which its `spec-round` predicate refuses.
#[test]
fn an_unlanded_async_word_shows_the_callers_sentinel() {
    let unlanded = i64::MIN.to_le_bytes();
    let _installed = install(plan(Site::QueuedPendingWord, Kind::Unlanded, 1, 1));
    let mut word = 42i64.to_le_bytes();
    observe_async(Site::QueuedPendingWord, &mut word, &unlanded);
    assert_eq!(word, unlanded);
    let mut word = 42i64.to_le_bytes();
    observe_async(Site::QueuedPendingWord, &mut word, &unlanded);
    assert_eq!(i64::from_le_bytes(word), 42);
}

#[test]
fn fault_plans_parse_from_the_environment_form() {
    assert_eq!(
        Plan::parse("frame-index:previous:3").expect("a plan"),
        Plan {
            sites: Plan::bit(Site::FrameIndex),
            kind: Kind::Previous,
            first: 3,
            count: 1,
            every: u64::MAX,
        }
    );
    assert_eq!(
        Plan::parse("*:unlanded:1:2:10").expect("a plan"),
        Plan {
            sites: u64::MAX,
            kind: Kind::Unlanded,
            first: 1,
            count: 2,
            every: 10,
        }
    );
    assert_eq!(
        Plan::parse("frame-index,pending-words:zeros:2").expect("a plan"),
        Plan {
            sites: Plan::bit(Site::FrameIndex) | Plan::bit(Site::PendingWords),
            kind: Kind::Zeros,
            first: 2,
            count: 1,
            every: u64::MAX,
        }
    );
    for bad in [
        "frame-index",
        "nowhere:zeros:1",
        "frame-index,nowhere:zeros:1",
        "*:melted:1",
        "*:zeros:0",
        "*:zeros:1:2:3:4",
    ] {
        assert!(Plan::parse(bad).is_err(), "{bad}");
    }
}

#[test]
fn site_names_are_unique() {
    let mut names: Vec<_> = Site::ALL.iter().map(|site| site.name()).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), Site::ALL.len());
}

#[test]
fn vectorized_fill_with_and_unlanded_words_match_scalar_reference() {
    let ref_fill = |len: usize, pat: &[u8]| -> Vec<u8> {
        let mut out = vec![0u8; len];
        if !pat.is_empty() {
            for (b, v) in out.iter_mut().zip(pat.iter().cycle()) {
                *b = *v;
            }
        }
        out
    };
    let ref_unlanded = |cur: &[u8], sentinel: &[u8; 4], prev: Option<&[u8]>| -> usize {
        cur.chunks(4)
            .enumerate()
            .filter(|(index, word)| {
                *word == &sentinel[..word.len()]
                    && prev.is_none_or(|p| p.get(index * 4..index * 4 + word.len()) != Some(*word))
            })
            .count()
    };

    let s0 = SENTINELS[0].to_le_bytes();
    let s1 = SENTINELS[1].to_le_bytes();
    for len in 0..=67 {
        for pat in [s0.as_slice(), s1.as_slice(), &[0x11, 0x22, 0x33], &[]] {
            let mut got = vec![0u8; len];
            fill_with(&mut got, pat);
            assert_eq!(got, ref_fill(len, pat), "fill_with len={len} pat={pat:?}");
        }
        // Build mixed sentinel + data buffers for every length 0..=67.
        let mut cur = ref_fill(len, &s0);
        let mut prev_same = vec![0x77u8; len];
        for i in (0..len).step_by(8) {
            cur[i] = 0x42;
        }
        if len >= 8 {
            prev_same[4..8].copy_from_slice(&s0);
        }
        if !len.is_multiple_of(4) {
            let off = len - (len % 4);
            prev_same[off..len].copy_from_slice(&s0[..len % 4]);
        }
        assert_eq!(
            unlanded_words(&cur, &s0, None),
            ref_unlanded(&cur, &s0, None),
            "unlanded None len={len}"
        );
        assert_eq!(
            unlanded_words(&cur, &s0, Some(&prev_same)),
            ref_unlanded(&cur, &s0, Some(&prev_same)),
            "unlanded same-len prev len={len}"
        );
        let prev_short = &prev_same[..len / 2];
        assert_eq!(
            unlanded_words(&cur, &s0, Some(prev_short)),
            ref_unlanded(&cur, &s0, Some(prev_short)),
            "unlanded short prev len={len}"
        );
    }
}
