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

#[test]
fn ahead_batch_layout_packs_disjoint_aligned_windows_and_skips_invalid_lengths() {
    let specs = [
        Some((Site::CompletionTable, 0x1000, 100, 98_304)),
        Some((Site::PendingWords, 0x2000, 0, 4096)),
        Some((Site::FeedbackFrame, 0x3000, CHUNK + 1, 0)),
        Some((Site::FeedbackFrame, 0x4000, 12, 0)),
    ];
    let (offsets, cap) = ahead_batch_layout(&specs);
    assert_eq!(offsets[0], Some(0));
    assert_eq!(offsets[1], None);
    assert_eq!(offsets[2], None);
    let off3 = offsets[3].expect("fourth span is eligible");
    assert_eq!(off3 % AHEAD_SLAB_ALIGN, 0);
    assert!(off3 >= 2 * 100, "disjoint from span 0 double-half window");
    // Floor comes from 2 * 98_304 + align_up(24, 64) -> next_pow2 = 256 KiB.
    assert_eq!(cap, 256 << 10);

    let (empty_offsets, empty_cap) = ahead_batch_layout(&[None, None]);
    assert_eq!(empty_offsets, [None, None]);
    assert_eq!(empty_cap, 0);
}

#[test]
fn ahead_batch_recopy_isolates_siblings_and_leaks_slab_on_recopy_failure() {
    struct PartialBatchOps {
        batches: Vec<Vec<(usize, u64, usize)>>,
    }
    impl PinnedD2hOps for PartialBatchOps {
        fn copy_dtoh_async(&mut self, _stream: u64, _dst: &mut [u8], _src: u64) -> Result<()> {
            unreachable!()
        }
        fn copy_dtoh_batch_async(
            &mut self,
            _stream: u64,
            dst: &mut [u8],
            copies: &[(usize, u64, usize)],
        ) -> Result<()> {
            let pass = self.batches.len();
            self.batches.push(copies.to_vec());
            for &(offset, src, len) in copies {
                // Verify pre-filled alternating sentinel words before writing.
                let expected_sentinel = SENTINELS[pass].to_le_bytes();
                assert_eq!(&dst[offset..offset + 4], &expected_sentinel);
                // Corrupt Pass 1 of src 0x2000 so it disagrees with Pass 0 and
                // forces a recopy during `settle_ahead_slot_at`.
                let byte = if src == 0x2000 && pass == 1 {
                    0xEE
                } else {
                    (src >> 12) as u8
                };
                dst[offset..offset + len].fill(byte);
            }
            Ok(())
        }
        fn event_record(&mut self, _event: u64, _stream: u64) -> Result<()> {
            unreachable!()
        }
        fn event_sync(&mut self, _event: u64) -> Result<()> {
            unreachable!()
        }
        fn stream_sync(&mut self, _stream: u64) -> Result<()> {
            unreachable!()
        }
    }

    let mut slab = None;
    let mut ops = PartialBatchOps {
        batches: Vec::new(),
    };
    let specs = [
        Some((Site::CompletionTable, 0x1000, 64, 0)),
        Some((Site::PendingWords, 0x2000, 32, 0)),
        Some((Site::FeedbackFrame, 0x3000, 48, 0)),
    ];
    let [a0, a1, a2] = enqueue_ahead_batch_with(&mut ops, 9, &mut slab, &specs).unwrap();
    let (a0, a1, a2) = (a0.unwrap(), a1.unwrap(), a2.unwrap());
    assert_eq!(ops.batches.len(), 2);
    assert_eq!(ops.batches[0].len(), 3);
    assert_eq!(ops.batches[1].len(), 2);

    // Span 1 disagreed between Pass 0 (0x02) and Pass 1 (0xEE), so it recopies
    // synchronously twice into its own window without disturbing span 0 or 2.
    let mut recopies = 0usize;
    let acc1 = settle_ahead_slot_at(a1.site(), &mut slab, a1.offset(), a1.len(), |slot| {
        recopies += 1;
        slot.fill(0x02);
        Ok(())
    })
    .unwrap();
    assert!(recopies >= 1);
    assert!(slab.as_ref().unwrap().as_slice()[acc1..acc1 + a1.len()]
        .iter()
        .all(|&b| b == 0x02));

    // Sibling spans 0 and 2 settle cleanly with zero recopies and intact bytes.
    let acc0 = settle_ahead_slot_at(a0.site(), &mut slab, a0.offset(), a0.len(), |_| {
        anyhow::bail!("span 0 should not recopy")
    })
    .unwrap();
    assert!(slab.as_ref().unwrap().as_slice()[acc0..acc0 + a0.len()]
        .iter()
        .all(|&b| b == 0x01));
    let acc2 = settle_ahead_slot_at(a2.site(), &mut slab, a2.offset(), a2.len(), |_| {
        anyhow::bail!("span 2 should not recopy")
    })
    .unwrap();
    assert!(slab.as_ref().unwrap().as_slice()[acc2..acc2 + a2.len()]
        .iter()
        .all(|&b| b == 0x03));

    // If a recopy fails mid-flight, `settle_ahead_slot_at` detaches & forgets
    // the shared slab (`#563`) so callers fall back cleanly.
    let mut ops2 = PartialBatchOps {
        batches: Vec::new(),
    };
    let [_, b1, _] = enqueue_ahead_batch_with(&mut ops2, 9, &mut slab, &specs).unwrap();
    let b1 = b1.unwrap();
    let err = settle_ahead_slot_at(b1.site(), &mut slab, b1.offset(), b1.len(), |_| {
        anyhow::bail!("simulated recopy transport error")
    })
    .unwrap_err();
    assert!(err.to_string().contains("simulated recopy transport error"));
    assert!(slab.is_none(), "unproven slab must be leaked and detached");
}

/// Dogfood 2026-12-12 (`c118889`): every `[readback]` event occurred on
/// `Site::CompletionHeader` with `16/1`, `17/2`, or `114/8` unlanded words when
/// recopies dropped back to legacy stream 0 (`Via::Sync`). Verify
/// `settle_stream_with` keeps every initial copy and every recopy strictly on
/// the producer stream (`copy_dtoh_async(stream)` + `stream_sync(stream)`) and
/// surfaces the exact typed `Unsettled` error matching
/// `diagnose::completion_unlanded` on exhaustion.
#[test]
fn completion_header_stream_settle_keeps_every_recopy_on_producer_stream() {
    #[cfg(feature = "cuda")]
    let cuda = match ember_cuda::Cuda::new(0) {
        Ok(cuda) => cuda,
        Err(_) => return,
    };

    const PRODUCER_STREAM: u64 = 0xDEAD_BEEF_1234;
    const HEADER_VA: u64 = 0x7000_0040;
    const HEADER_BYTES: usize = 64;

    struct StreamHeaderOps {
        streams: Vec<u64>,
        sync_streams: Vec<u64>,
        landed_bytes_per_attempt: Vec<usize>,
        payload: [u8; HEADER_BYTES],
    }

    impl PinnedD2hOps for StreamHeaderOps {
        fn copy_dtoh_async(&mut self, stream: u64, dst: &mut [u8], src: u64) -> Result<()> {
            assert_eq!(src, HEADER_VA);
            assert_eq!(dst.len(), HEADER_BYTES);
            let attempt = self.streams.len();
            self.streams.push(stream);
            let landed = self
                .landed_bytes_per_attempt
                .get(attempt)
                .copied()
                .unwrap_or(HEADER_BYTES);
            dst[..landed].copy_from_slice(&self.payload[..landed]);
            Ok(())
        }
        fn event_record(&mut self, _event: u64, _stream: u64) -> Result<()> {
            unreachable!()
        }
        fn event_sync(&mut self, _event: u64) -> Result<()> {
            unreachable!()
        }
        fn stream_sync(&mut self, stream: u64) -> Result<()> {
            self.sync_streams.push(stream);
            Ok(())
        }
    }

    let payload: [u8; HEADER_BYTES] = [614i64, 1, 22_000, 0, -1, 2, 0, 0]
        .map(i64::to_le_bytes)
        .as_flattened()
        .try_into()
        .unwrap();

    // Case A (8/15 dogfood events): copy 0 wholly unlanded (16 words), recopy 1 lands.
    let mut arena = Some(ember_cuda::Pinned::new(2 * HEADER_BYTES).unwrap());
    let mut ops = StreamHeaderOps {
        streams: Vec::new(),
        sync_streams: Vec::new(),
        landed_bytes_per_attempt: vec![0, HEADER_BYTES],
        payload,
    };
    let acc = settle_stream_with(
        &mut ops,
        Site::CompletionHeader,
        PRODUCER_STREAM,
        &mut arena,
        HEADER_BYTES,
        HEADER_VA,
    )
    .expect("recopy 1 on producer stream must settle");
    assert_eq!(ops.streams, vec![PRODUCER_STREAM; 2]);
    assert_eq!(ops.sync_streams, vec![PRODUCER_STREAM; 2]);
    assert_eq!(
        &arena.as_ref().unwrap().as_slice()[acc..acc + HEADER_BYTES],
        &payload
    );

    // Case B (2/15 dogfood events): 16 + 1 = 17 unlanded words across 2 copies, copy 2 lands.
    let mut ops = StreamHeaderOps {
        streams: Vec::new(),
        sync_streams: Vec::new(),
        landed_bytes_per_attempt: vec![0, HEADER_BYTES - 4, HEADER_BYTES],
        payload,
    };
    let acc = settle_stream_with(
        &mut ops,
        Site::CompletionHeader,
        PRODUCER_STREAM,
        &mut arena,
        HEADER_BYTES,
        HEADER_VA,
    )
    .expect("recopy 2 on producer stream must settle");
    assert_eq!(ops.streams, vec![PRODUCER_STREAM; 3]);
    assert_eq!(ops.sync_streams, vec![PRODUCER_STREAM; 3]);
    assert_eq!(
        &arena.as_ref().unwrap().as_slice()[acc..acc + HEADER_BYTES],
        &payload
    );

    // Case C (rank 2 wave 614 crash pattern): 6 * 13 + 3 * 12 = 114 unlanded across 9 copies.
    let mut ops = StreamHeaderOps {
        streams: Vec::new(),
        sync_streams: Vec::new(),
        landed_bytes_per_attempt: vec![12, 12, 12, 12, 12, 12, 16, 16, 16],
        payload,
    };
    let err = settle_stream_with(
        &mut ops,
        Site::CompletionHeader,
        PRODUCER_STREAM,
        &mut arena,
        HEADER_BYTES,
        HEADER_VA,
    )
    .expect_err("9 partly unlanded copies must fail closed");
    assert_eq!(ops.streams, vec![PRODUCER_STREAM; 9]);
    assert_eq!(ops.sync_streams, vec![PRODUCER_STREAM; 9]);
    let fault = err.downcast_ref::<Unsettled>().expect("typed Unsettled");
    assert_eq!(
        (
            fault.site,
            fault.copies,
            fault.unlanded,
            fault.disagreements
        ),
        (Site::CompletionHeader, 9, 114, 0)
    );
    assert!(diagnose::completion_unlanded(&err));

    // Live CUDA hardware check: real CU_STREAM_NON_BLOCKING `read_on_or_ahead`
    // and `read_on` (including fault-injected recopies on `stream`).
    #[cfg(feature = "cuda")]
    {
        let stream = cuda.stream_create().expect("non-blocking stream");
        let dev = ember_cuda::DeviceBuffer::new(HEADER_BYTES).expect("device header buffer");
        let mut src_pinned = ember_cuda::Pinned::new(HEADER_BYTES).expect("pinned src");
        src_pinned.as_mut_slice().copy_from_slice(&payload);
        cuda.copy_htod_async(stream, dev.as_ptr(), src_pinned.as_slice())
            .expect("htod header");
        let staging = Staging::default();
        let mut ahead_arena = None;
        let ahead = Device::new(&cuda, &staging)
            .enqueue_ahead(
                Site::CompletionHeader,
                stream,
                &mut ahead_arena,
                dev.as_ptr(),
                HEADER_BYTES,
            )
            .expect("enqueue_ahead")
            .expect("ahead token");
        cuda.stream_sync(stream).expect("stream_sync");

        // Healthy ahead hit + fault-injected 2-recopy stream settlement.
        let mut dst = [0u8; HEADER_BYTES];
        let _fault = install(plan(Site::CompletionHeader, Kind::Unlanded, 1, 2));
        Device::new(&cuda, &staging)
            .read_on_or_ahead(
                Site::CompletionHeader,
                Some(stream),
                Some((ahead, &mut ahead_arena)),
                &mut dst,
                dev.as_ptr(),
            )
            .expect("live CUDA stream-ordered ahead + 2 recopies must settle");
        assert_eq!(dst, payload);

        // No-ahead `read_on` (`settle_stream_with`) directly on the producer stream.
        let mut dst2 = [0u8; HEADER_BYTES];
        Device::new(&cuda, &staging)
            .read_on(
                Site::CompletionHeader,
                Some(stream),
                &mut dst2,
                dev.as_ptr(),
            )
            .expect("live CUDA read_on(Some(stream)) must settle");
        assert_eq!(dst2, payload);

        cuda.stream_destroy(stream).expect("stream_destroy");
    }
}

/// Bounded one-shot writer-stream recovery for both 64 B state-transfer headers
/// and 192 B MTP admission rows: once `allow_recovery` is spent on a
/// `completion_unlanded` exhaustion, a second exhausted read does not re-run
/// recovery, and any single unlanded 32-bit word in the fresh buffer still
/// fails closed without mutating `dst`.
#[test]
fn completion_header_writer_stream_recovery_budget_fires_at_most_once() {
    for row_bytes in [64usize, 192usize] {
        let allow_recovery = std::cell::Cell::new(true);
        let mut recovery_calls = 0usize;
        let fresh_good = vec![0x2Au8; row_bytes];
        let mut fresh_partial = fresh_good.clone();
        fresh_partial[row_bytes - 4..].copy_from_slice(&RESTORE_HEADER_SENTINEL.to_le_bytes());

        let exhausted = || -> Result<()> {
            Err(Unsettled {
                site: Site::CompletionHeader,
                copies: 9,
                unlanded: 114,
                disagreements: 0,
            }
            .into())
        };

        // First attempt: partial writer-stream copy must still fail closed and
        // leave `dst` untouched, while consuming the single-shot budget.
        let mut dst = vec![0x77u8; row_bytes];
        let err = if allow_recovery.get() {
            read_mtp_restore_header(
                &mut dst,
                |_| exhausted(),
                |buf| {
                    allow_recovery.set(false);
                    recovery_calls += 1;
                    copy_landed_restore_header(buf, &fresh_partial)
                },
            )
        } else {
            exhausted()
        }
        .expect_err("a single unlanded 32-bit word must refuse recovery");
        assert!(diagnose::completion_unlanded(&err));
        assert_eq!(recovery_calls, 1);
        assert!(!allow_recovery.get());
        assert!(dst.iter().all(|&b| b == 0x77));

        // Second attempt with the spent `allow_recovery` cell must NOT re-enter recovery.
        let err2 = if allow_recovery.get() {
            read_mtp_restore_header(
                &mut dst,
                |_| exhausted(),
                |buf| {
                    recovery_calls += 1;
                    copy_landed_restore_header(buf, &fresh_good)
                },
            )
        } else {
            exhausted()
        }
        .expect_err("spent recovery budget must stay failed");
        assert!(diagnose::completion_unlanded(&err2));
        assert_eq!(recovery_calls, 1);

        // Fresh budget with a completely landed copy succeeds for both 64 B and 192 B rows.
        allow_recovery.set(true);
        read_mtp_restore_header(
            &mut dst,
            |_| exhausted(),
            |buf| {
                allow_recovery.set(false);
                recovery_calls += 1;
                copy_landed_restore_header(buf, &fresh_good)
            },
        )
        .expect("fully landed fresh copy must recover");
        assert_eq!(recovery_calls, 2);
        assert_eq!(dst, fresh_good);
    }
}

#[test]
fn unlanded_recopy_backoff_is_zero_on_first_retry_bounded_and_skipped_for_ready_or_sentinel_data() {
    use std::time::Duration;

    // 1. Schedule bounds: zero on attempt 0/1, geometric up to 1 ms cap, total 2.575 ms.
    let expected = [
        (0, Duration::ZERO),
        (1, Duration::ZERO),
        (2, Duration::from_micros(25)),
        (3, Duration::from_micros(50)),
        (4, Duration::from_micros(100)),
        (5, Duration::from_micros(200)),
        (6, Duration::from_micros(400)),
        (7, Duration::from_micros(800)),
        (8, Duration::from_micros(1_000)),
        (99, Duration::from_micros(1_000)),
    ];
    for (attempt, delay) in expected {
        assert_eq!(unlanded_recopy_backoff(attempt), delay, "attempt={attempt}");
    }
    let total_budget: Duration = (1..=RECOPY_LIMIT).map(unlanded_recopy_backoff).sum();
    assert_eq!(total_budget, Duration::from_micros(2_575));

    // 2. Healthy Agree read: 0 backoff invocations.
    let clean = bytes(0x21, 32);
    let mut low = vec![0u8; 32];
    let mut high = vec![0u8; 32];
    let mut attempts = Vec::new();
    let accepted = settle_two_slices_with_backoff(
        Site::SchedulerBytes,
        &mut low,
        &mut high,
        0,
        0,
        |slot| {
            slot.copy_from_slice(&clean);
            Ok(())
        },
        |a| attempts.push(a),
    )
    .expect("healthy read settles");
    assert_eq!(if accepted == 0 { &low } else { &high }, &clean);
    assert!(attempts.is_empty());

    // 3. Static payload containing BOTH sentinels settles in 3 copies with only
    //    attempt=1 (zero sleep delay), proving static sentinel collisions never stall
    //    or exhaust RECOPY_LIMIT.
    let mut sentinel_payload = bytes(0x44, 32);
    sentinel_payload[0..4].copy_from_slice(&SENTINELS[0].to_le_bytes());
    sentinel_payload[8..12].copy_from_slice(&SENTINELS[1].to_le_bytes());
    let mut low = vec![0u8; 32];
    let mut high = vec![0u8; 32];
    let mut attempts = Vec::new();
    let accepted = settle_two_slices_with_backoff(
        Site::SchedulerBytes,
        &mut low,
        &mut high,
        0,
        0,
        |slot| {
            slot.copy_from_slice(&sentinel_payload);
            Ok(())
        },
        |a| attempts.push(a),
    )
    .expect("static sentinel payload settles on copy 2");
    assert_eq!(if accepted == 0 { &low } else { &high }, &sentinel_payload);
    assert_eq!(attempts, vec![1]);
    assert_eq!(unlanded_recopy_backoff(attempts[0]), Duration::ZERO);

    // 4. Persistent unlanded copies invoke backoff on retries 1..=RECOPY_LIMIT
    //    and do NOT sleep after the final failed copy (`copies == RECOPY_LIMIT + 1`).
    let mut low = vec![0u8; 32];
    let mut high = vec![0u8; 32];
    let mut attempts = Vec::new();
    let err = settle_two_slices_with_backoff(
        Site::SchedulerBytes,
        &mut low,
        &mut high,
        0,
        0,
        |_| Ok(()), // leaves sentinel untouched -> unlanded every copy
        |a| attempts.push(a),
    )
    .expect_err("persistent unlanded must fail closed");
    let unsettled = err.downcast_ref::<Unsettled>().expect("Unsettled");
    assert_eq!(unsettled.copies, RECOPY_LIMIT + 1);
    assert_eq!(attempts, (1..=RECOPY_LIMIT).collect::<Vec<_>>());

    // 5. Read-ahead (`ready = 2`) skips backoff while inspecting already-copied
    //    halves (`copies == 1 < ready`), then backs off only before live recopies.
    let mut low = vec![0u8; 32];
    let mut high = vec![0u8; 32];
    fill_with(&mut low, &SENTINELS[0].to_le_bytes()); // copy 0 unlanded
    high.copy_from_slice(&clean); // copy 1 already landed in memory
    let mut attempts = Vec::new();
    let accepted = settle_two_slices_with_backoff(
        Site::SchedulerBytes,
        &mut low,
        &mut high,
        2,
        0,
        |slot| {
            slot.copy_from_slice(&clean);
            Ok(())
        },
        |a| attempts.push(a),
    )
    .expect("read-ahead settles after one live recopy");
    assert_eq!(if accepted == 0 { &low } else { &high }, &clean);
    assert!(
        attempts.is_empty(),
        "must not sleep while checking pre-copied ready halves, got {attempts:?}"
    );
}

/// Shadow-probe counter readbacks (`Site::SchedulerBytes`, `Witness::Agree`,
/// `64 B` summary) through `Via::Stream` fuse both initial copies behind a
/// single `stream_sync` on the serving stream, and keep recopies on that same
/// stream when an initial half fails to land.
#[test]
fn settle_stream_scheduler_bytes_fuses_agree_sync_and_recopies_on_serving_stream() {
    const SERVING_STREAM: u64 = 0x5E20_0001;
    const SUMMARY_VA: u64 = 0x7000_2000;
    const SUMMARY_BYTES: usize = 64;

    struct StreamSummaryOps {
        copy_streams: Vec<u64>,
        sync_streams: Vec<u64>,
        landed_bytes_per_attempt: Vec<usize>,
        payload: [u8; SUMMARY_BYTES],
    }

    impl PinnedD2hOps for StreamSummaryOps {
        fn copy_dtoh_async(&mut self, stream: u64, dst: &mut [u8], src: u64) -> Result<()> {
            assert_eq!(src, SUMMARY_VA);
            assert_eq!(dst.len(), SUMMARY_BYTES);
            let attempt = self.copy_streams.len();
            self.copy_streams.push(stream);
            let landed = self
                .landed_bytes_per_attempt
                .get(attempt)
                .copied()
                .unwrap_or(SUMMARY_BYTES);
            dst[..landed].copy_from_slice(&self.payload[..landed]);
            Ok(())
        }
        fn event_record(&mut self, _event: u64, _stream: u64) -> Result<()> {
            unreachable!()
        }
        fn event_sync(&mut self, _event: u64) -> Result<()> {
            unreachable!()
        }
        fn stream_sync(&mut self, stream: u64) -> Result<()> {
            self.sync_streams.push(stream);
            Ok(())
        }
    }

    let payload: [u8; SUMMARY_BYTES] = [10u64, 60, 15, 45, 5, 30, 27, 3]
        .map(u64::to_le_bytes)
        .as_flattened()
        .try_into()
        .unwrap();

    // Healthy path: both Witness::Agree halves enqueue on SERVING_STREAM behind ONE stream_sync.
    let mut arena = Some(ember_cuda::Pinned::new(2 * SUMMARY_BYTES).unwrap());
    let mut ops = StreamSummaryOps {
        copy_streams: Vec::new(),
        sync_streams: Vec::new(),
        landed_bytes_per_attempt: vec![SUMMARY_BYTES, SUMMARY_BYTES],
        payload,
    };
    let acc = settle_stream_with(
        &mut ops,
        Site::SchedulerBytes,
        SERVING_STREAM,
        &mut arena,
        SUMMARY_BYTES,
        SUMMARY_VA,
    )
    .expect("healthy Via::Stream SchedulerBytes read must settle");
    assert_eq!(ops.copy_streams, vec![SERVING_STREAM; 2]);
    assert_eq!(ops.sync_streams, vec![SERVING_STREAM]);
    assert_eq!(
        &arena.as_ref().unwrap().as_slice()[acc..acc + SUMMARY_BYTES],
        &payload
    );

    // Unlanded second half (`high` = 0 bytes landed): recopy stays on SERVING_STREAM and settles.
    let mut ops_retry = StreamSummaryOps {
        copy_streams: Vec::new(),
        sync_streams: Vec::new(),
        landed_bytes_per_attempt: vec![SUMMARY_BYTES, 0, SUMMARY_BYTES, SUMMARY_BYTES],
        payload,
    };
    let acc = settle_stream_with(
        &mut ops_retry,
        Site::SchedulerBytes,
        SERVING_STREAM,
        &mut arena,
        SUMMARY_BYTES,
        SUMMARY_VA,
    )
    .expect("unlanded second half must recopy on SERVING_STREAM and settle");
    assert_eq!(ops_retry.copy_streams, vec![SERVING_STREAM; 4]);
    assert_eq!(ops_retry.sync_streams, vec![SERVING_STREAM; 3]);
    assert_eq!(
        &arena.as_ref().unwrap().as_slice()[acc..acc + SUMMARY_BYTES],
        &payload
    );
}

#[test]
fn narrow_decode_call_site_orders_header_ahead_before_single_sync() {
    let src = include_str!("../../serve/dp_ep_wave/dual_mode_step.rs");

    let launch_start = src
        .find("fn launch_narrow_cohort_graph(")
        .expect("launch_narrow_cohort_graph present");
    let launch_end = src[launch_start..]
        .find("fn apply_mirror_outcomes(")
        .expect("apply_mirror_outcomes follows launch_narrow_cohort_graph");
    let launch_body = &src[launch_start..launch_start + launch_end];
    let launch_idx = launch_body
        .find("self.launch_with_engram(")
        .expect("launch_with_engram call");
    let span_idx = launch_body
        .find("record_header_span_and_mapped(")
        .expect("record_header_span_and_mapped lookup");
    let enq_idx = launch_body
        .find(".enqueue_with(")
        .expect("narrow_header_ahead.enqueue_with call");
    let sync_idx = launch_body
        .find("self.sync_serving_stream()")
        .expect("unconditional graph stream_sync");
    let passed_idx = launch_body
        .find("self.narrow_header_ahead.passed(")
        .expect("narrow_header_ahead.passed call");
    assert!(
        launch_idx < span_idx && span_idx < enq_idx && enq_idx < sync_idx && sync_idx < passed_idx,
        "narrow header ahead must enqueue after launch_with_engram and before the single stream_sync"
    );
    assert!(
        !launch_body.contains("if sync_after"),
        "dead sync_after branch must be removed so graph stream_sync is unconditional"
    );

    let step_start = src
        .find("fn run_narrow_decode_step(")
        .expect("run_narrow_decode_step present");
    let step_end = src[step_start..]
        .find("fn collect_narrow_cohort_stage_data")
        .expect("collect_narrow_cohort_stage_data follows run_narrow_decode_step");
    let step_body = &src[step_start..step_start + step_end];
    assert!(
        step_body.contains("take_for_slot(lane.slot)"),
        "ready loop must consume narrow_header_ahead token for lane.slot"
    );
    assert!(
        step_body.contains("owner header ahead slots must match ready lane order and slots"),
        "ready loop must assert owner_header_slots matches ready lane order"
    );
    let read_start = step_body
        .find("read_record_header_on_stream_or_ahead(")
        .expect("read_record_header_on_stream_or_ahead call");
    let read_end = step_body[read_start..]
        .find(")?;")
        .expect("read_record_header_on_stream_or_ahead call terminator");
    let read_call = &step_body[read_start..read_start + read_end];
    assert!(
        !read_call.contains("None"),
        "narrow decode ready loop must not pass ahead=None: {read_call}"
    );

    let stage_start = step_start + step_end;
    let stage_body = &src[stage_start..launch_start];
    assert!(
        stage_body.contains("narrow header ahead slot must equal the staged narrow_slot"),
        "collect_narrow_cohort_stage_data must guard lane.slot == item.narrow_slot"
    );
}

#[test]
fn narrow_header_ahead_batch_makes_one_copy_and_one_sync_per_round_and_leaks_on_sync_failure() {
    use std::collections::HashMap;

    struct RecordingOps {
        payloads: HashMap<u64, Vec<u8>>,
        batch_calls: usize,
        copies: usize,
        syncs: usize,
        recorded: Vec<(u64, u64, usize)>,
        fail_batch: bool,
    }

    impl PinnedD2hOps for RecordingOps {
        fn copy_dtoh_async(&mut self, stream: u64, dst: &mut [u8], src: u64) -> Result<()> {
            let payload = self
                .payloads
                .get(&src)
                .expect("payload seeded for test src");
            dst.copy_from_slice(&payload[..dst.len()]);
            self.copies += 1;
            self.recorded.push((stream, src, dst.len()));
            Ok(())
        }

        fn copy_dtoh_batch_async(
            &mut self,
            stream: u64,
            dst: &mut [u8],
            copies: &[(usize, u64, usize)],
        ) -> Result<()> {
            self.batch_calls += 1;
            if self.fail_batch {
                anyhow::bail!("injected batch D2H error");
            }
            for &(off, src, len) in copies {
                let payload = self
                    .payloads
                    .get(&src)
                    .expect("payload seeded for batch src");
                dst[off..off + len].copy_from_slice(&payload[..len]);
                self.copies += 1;
                self.recorded.push((stream, src, len));
            }
            Ok(())
        }

        fn event_record(&mut self, _event: u64, _stream: u64) -> Result<()> {
            Ok(())
        }

        fn event_sync(&mut self, _event: u64) -> Result<()> {
            Ok(())
        }

        fn stream_sync(&mut self, _stream: u64) -> Result<()> {
            self.syncs += 1;
            Ok(())
        }
    }

    let encode_header = |h: ember_core::completion::RecordHeader| -> Vec<u8> {
        let mut raw = [0u8; 64];
        for (i, w) in [
            h.generation,
            h.sequence,
            h.consumed,
            h.generated,
            h.sampled,
            h.status,
            h.error,
            h.reserved,
        ]
        .into_iter()
        .enumerate()
        {
            raw[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
        }
        raw.to_vec()
    };

    let expected1 = ember_core::completion::RecordHeader {
        generation: 7,
        sequence: 42,
        consumed: 16,
        generated: 17,
        sampled: 1234,
        status: 1,
        error: 0,
        reserved: 0,
    };
    let expected2 = ember_core::completion::RecordHeader {
        generation: 9,
        sequence: 42,
        consumed: 32,
        generated: 33,
        sampled: 5678,
        status: 2,
        error: 0,
        reserved: 0,
    };
    let layout = ember_core::completion::RecordLayout::from_shape(&[8]).unwrap();
    let mut payloads = HashMap::new();
    payloads.insert(0x8000, encode_header(expected1));
    payloads.insert(0x9000, encode_header(expected2));

    let mut ops = RecordingOps {
        payloads: payloads.clone(),
        batch_calls: 0,
        copies: 0,
        syncs: 0,
        recorded: Vec::new(),
        fail_batch: false,
    };

    // Empty and mapped-host (`None`) rounds allocate zero slabs and enqueue zero copies.
    let mut ahead = NarrowHeaderAhead::default();
    assert_eq!(ahead.enqueue_with(&mut ops, 7, &[]), 0);
    ahead.passed(true);
    assert_eq!(ahead.enqueue_with(&mut ops, 7, &[(7, None)]), 0);
    ahead.passed(true);
    assert!(ahead.take_for_slot(7).is_none());
    assert_eq!(
        (
            ops.batch_calls,
            ops.copies,
            ops.syncs,
            ahead.slab_allocations_for_test()
        ),
        (0, 0, 0, 0)
    );

    if Pinned::new(64).is_err() {
        return;
    }

    // 1. M=2 ready owner lanes: 1 shared slab alloc, 1 batch D2H (2 copies), 0 syncs in enqueue.
    let n = ahead.enqueue_with(
        &mut ops,
        7,
        &[(10, Some((0x8000, 64))), (11, Some((0x9000, 64)))],
    );
    assert_eq!(n, 2);
    assert_eq!(
        (
            ops.batch_calls,
            ops.copies,
            ops.syncs,
            ahead.slab_allocations_for_test()
        ),
        (1, 2, 0, 1)
    );
    assert_eq!(ops.recorded, vec![(7, 0x8000, 64), (7, 0x9000, 64)]);
    // While in flight, tokens must not be handed out.
    assert!(ahead.take_for_slot(10).is_none());

    // Single graph sync settles both lanes with zero recopies.
    ops.stream_sync(7).unwrap();
    ahead.passed(true);
    for (slot, want) in [(10i64, expected1), (11i64, expected2)] {
        let (tok, slab) = ahead.take_for_slot(slot).expect("synced slot token");
        assert_eq!(tok.site, Site::CompletionHeader);
        let offset = settle_ahead_slot_at(Site::CompletionHeader, slab, tok.offset, 64, |_| {
            anyhow::bail!("ahead landed; recopy must not run")
        })
        .unwrap();
        let bytes = &slab.as_ref().unwrap().as_slice()[offset..offset + 64];
        assert_eq!(
            ember_core::completion::read_header(bytes, &layout, 0, 0).unwrap(),
            want
        );
        // Consumed once: a second take returns None.
        assert!(ahead.take_for_slot(slot).is_none());
    }
    assert!(ahead.take_for_slot(99).is_none());
    assert_eq!((ops.batch_calls, ops.copies, ops.syncs), (1, 2, 1));

    // 2. Round 2 with different slots + mapped-host lane (None) reuses the same single slab.
    let n2 = ahead.enqueue_with(&mut ops, 7, &[(20, Some((0x8000, 64))), (21, None)]);
    assert_eq!(n2, 1);
    assert_eq!(ahead.slab_allocations_for_test(), 1);
    ops.stream_sync(7).unwrap();
    ahead.passed(true);
    assert!(ahead.take_for_slot(21).is_none());
    let (tok20, slab20) = ahead.take_for_slot(20).expect("slot 20 token");
    let off20 = settle_ahead_slot_at(Site::CompletionHeader, slab20, tok20.offset, 64, |_| {
        anyhow::bail!("ahead landed")
    })
    .unwrap();
    assert_eq!(
        ember_core::completion::read_header(
            &slab20.as_ref().unwrap().as_slice()[off20..off20 + 64],
            &layout,
            0,
            0
        )
        .unwrap(),
        expected1
    );

    // 3. Base `ahead = None` comparison: graph sync + per-lane settle_stream_with pays 2 syncs.
    let mut base_ops = RecordingOps {
        payloads: payloads.clone(),
        batch_calls: 0,
        copies: 0,
        syncs: 0,
        recorded: Vec::new(),
        fail_batch: false,
    };
    base_ops.stream_sync(7).unwrap();
    let mut base_arena = Some(Pinned::new(4096).unwrap());
    settle_stream_with(
        &mut base_ops,
        Site::CompletionHeader,
        7,
        &mut base_arena,
        64,
        0x8000,
    )
    .unwrap();
    assert_eq!((base_ops.copies, base_ops.syncs), (1, 2));

    // 4. Batch copy failure arms in_flight conservatively, clears tokens, and recovers after sync.
    ops.fail_batch = true;
    assert_eq!(
        ahead.enqueue_with(&mut ops, 7, &[(30, Some((0x8000, 64)))]),
        0
    );
    assert!(ahead.take_for_slot(30).is_none());
    ops.stream_sync(7).unwrap();
    ahead.passed(true);
    assert_eq!(ahead.leaked_arenas_for_test(), 0);
    ops.fail_batch = false;

    // 5. Failed graph sync (`passed(false)`) forgets the single slab (#563), clears tokens,
    //    and leaves the guard clean for a fresh round without double-free on drop.
    assert_eq!(
        ahead.enqueue_with(
            &mut ops,
            7,
            &[(10, Some((0x8000, 64))), (11, Some((0x9000, 64)))]
        ),
        2
    );
    ahead.passed(false);
    assert_eq!(ahead.leaked_arenas_for_test(), 1);
    assert!(ahead.take_for_slot(10).is_none());
    assert!(ahead.take_for_slot(11).is_none());

    // Subsequent round re-allocates a fresh slab and settles normally.
    assert_eq!(
        ahead.enqueue_with(&mut ops, 7, &[(40, Some((0x9000, 64)))]),
        1
    );
    assert_eq!(ahead.slab_allocations_for_test(), 2);
    ops.stream_sync(7).unwrap();
    ahead.passed(true);
    assert!(ahead.take_for_slot(40).is_some());
    drop(ahead);
}
