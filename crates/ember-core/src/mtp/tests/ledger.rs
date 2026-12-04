use super::*;

/// The commit keeps the two facts a later profile row cannot recover: the
/// authoritative cause (EOS vs stop string vs budget vs context vs device)
/// and the raw device-emitted count. Everything else stays in `Publish`
/// or the committed sidecar until the profile gate builds the row.
#[test]
fn commit_keeps_the_cause_and_raw_emitted_count_apart() {
    // B2/W8 with P=4: the packed capacity is a graph fact, not a commit
    // field, and the commit still records its own cause and raw frame.
    let lim = limits(8);
    let packed = SpecGraph::from_name("packed-speculative2x8-drafts7-tokens4").unwrap();
    assert_eq!(
        (packed.batch, packed.drafts, packed.width, packed.packed),
        (2, 7, 8, 4)
    );
    let mut ln = lane(&lim, 900);
    let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
    let rec = dev.round(&packed, &lim, &[10], 1, 11);
    let p = commit_round(&mut ln, &lim, &packed, 4, &rec, rec.sampled).unwrap();
    assert_eq!(p.cause, super::CommitCause::Continuing);
    assert_eq!(p.end, None);
    assert_eq!((p.offered, p.accepted), (1, 1));
    assert_eq!((p.published.len(), p.device_emitted), (2, 2));

    // A terminal inside the accepted prefix: the frame emitted two tokens,
    // but only the content before the EOS is released.
    let lim = limits(8);
    let wide = SpecGraph::from_name("speculative1x4").unwrap();
    let mut ln = lane(&lim, 900);
    let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
    let rec = dev.round(&wide, &lim, &[10, EOS, 12], 2, 99);
    let p = commit_round(&mut ln, &lim, &wide, 4, &rec, rec.sampled).unwrap();
    assert_eq!((p.offered, p.accepted), (3, 2));
    assert_eq!((p.published.len(), p.device_emitted), (1, 2));
    assert_eq!(p.cause, super::CommitCause::Eos);
    assert_eq!(p.end, Some(End::Stop));

    // A host stop string is its own cause, and can release zero tokens.
    let lim = limits(32);
    let g1 = SpecGraph::from_name("speculative1x1").unwrap();
    let mut ln = lane(&lim, 900);
    ln.stop_strings = vec![vec![40, 41]];
    let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
    commit_round(&mut ln, &lim, &g1, 1, &dev.round(&g1, &lim, &[], 0, 40), 40).unwrap();
    let p = commit_round(&mut ln, &lim, &g1, 1, &dev.round(&g1, &lim, &[], 0, 41), 41).unwrap();
    assert_eq!((p.published.len(), p.device_emitted), (0, 1));
    assert_eq!(p.cause, super::CommitCause::StopString);
    assert_eq!(p.end, Some(End::Stop));

    // A pending device terminal in the same round must not relabel the
    // host stop path that actually truncated the publication.
    let mut ln = lane(&lim, 900);
    ln.stop_strings = vec![vec![40, 41]];
    let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
    commit_round(&mut ln, &lim, &g1, 1, &dev.round(&g1, &lim, &[], 0, 40), 40).unwrap();
    let mut rec = dev.round(&g1, &lim, &[], 0, 41);
    rec.status = 2;
    let p = commit_round(&mut ln, &lim, &g1, 1, &rec, i64::from(EOS)).unwrap();
    assert_eq!(p.end, Some(End::Stop));
    assert_eq!(
        p.cause,
        super::CommitCause::StopString,
        "the honored host stop string is the publication path, not the pending EOS"
    );

    // The output budget and the context tail are different causes even
    // though both derive `End::Length`.
    let lim = limits(3);
    let g = SpecGraph::from_name("speculative1x4").unwrap();
    let mut ln = lane(&lim, 900);
    let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
    let rec = dev.round(&g, &lim, &[10], 1, 11);
    let p = commit_round(&mut ln, &lim, &g, 3, &rec, rec.sampled).unwrap();
    assert_eq!(p.cause, super::CommitCause::Budget);
    assert_eq!(p.end, Some(End::Length));

    let mut context = limits(32);
    context.context_tokens = 55;
    let mut ln = lane(&context, 900);
    let mut dev = DeviceLane::new(7, 6, 53, 900, &context);
    let rec = dev.round(&g, &context, &[10], 1, 11);
    let p = commit_round(&mut ln, &context, &g, 3, &rec, rec.sampled).unwrap();
    assert_eq!(p.cause, super::CommitCause::Context);
    assert_eq!(p.end, Some(End::Length));

    // A zero-emission record is refused whole; it yields no commit facts
    // and rolls the lane back rather than inventing a zero-token round.
    let mut ln = lane(&lim, 900);
    let before = ln.clone();
    let mut zero = DeviceLane::new(7, 6, 53, 900, &lim).inactive_record(1);
    zero.sequence = 7;
    zero.status = 1;
    assert_eq!(
        commit_round(&mut ln, &lim, &g1, 1, &zero, -1),
        Err(RoundFault::Suppressed {
            status: 1,
            emitted: 0
        })
    );
    assert_eq!(ln, before, "a zero-emission commit is a rollback");
}
