//! The `lookahead` funding tests; split out of `lookahead.rs` unchanged.
use super::*;

/// A pooled speculative lane is funded for its committed tokens plus the
/// width of its next round, not for its round count.
///
/// `apply_mtp_outcome` advances `steps` once per round while a round commits
/// up to the catalogue width (`docs/442` §4.3). The old horizon
/// (`ids.len() + steps + 1`) therefore funded five pages for 64 prompt +
/// 90 committed tokens and left the round's page-table tail `-1`, which the
/// device reads as page 0 or refuses (#567 review BLOCKER).
#[test]
fn a_pooled_mtp_lane_is_funded_for_its_round_width() {
    let page = 16usize;
    let catalog = mtp_seam_catalog();
    let reserved = catalog.max_width();
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = page;
    serving.kv_pool = Some(PagePool::new(256));
    serving.backed = Some(BackedPages {
        pages: 256,
        page_bytes: 1024,
    });
    serving.mtp_catalog = Some(catalog);
    let lane = |serving: &mut Serving| {
        let (conn, _client) = pair();
        let mut lane = test_live(conn);
        lane.slot = 0;
        lane.ids = vec![1; 64].into();
        lane.budget = 512;
        lane.pending = 0;
        lane.streaming = false;
        lane.steps = 5;
        lane.generated = 90;
        lane.mtp = Some(mtp_test_sidecar());
        let lease = serving
            .kv_pool
            .as_ref()
            .expect("the pooled boot")
            .lease(5)
            .expect("five admission pages");
        lane.pages = lease.pages().iter().map(|id| *id as i32).collect();
        lane.pool_lease = Some(lease);
        lane
    };
    let target = pages_through(page, 64 + 90 + reserved);
    let round_only = pages_through(page, 64 + 5 + 1);
    assert!(
        target > round_only,
        "the fixture must distinguish the two horizons"
    );

    let mut planned = vec![lane(&mut serving)];
    let exhausted = serving.grow_planned_decode_pages(&mut planned);
    assert!(exhausted.is_empty(), "the planned boundary funds the lane");
    assert_eq!(
        planned[0].pages.len(),
        target,
        "the planned arm funds committed tokens plus the round width"
    );

    let mut single = vec![lane(&mut serving)];
    let ended = serving.grow_decode_pages(&mut single);
    assert!(ended.is_empty(), "the single-request arm funds the lane");
    assert_eq!(
        single[0].pages.len(),
        target,
        "the single-request arm uses the same horizon"
    );
}

/// A dense pooled lane keeps the pre-#567 horizon: one page past the token
/// its next step writes, not the `generated` count.
///
/// In production a dense lane carries `generated == steps + 1` (the prefill
/// commits the admission token while `steps` is 0). Funding
/// `max(steps, generated) + 1` therefore grew one extra page per dense lane
/// and stopped `pooled_lane_grows_page` refusing the successor prefetch at a
/// page boundary — a dense-arm behaviour change under a spec-only fix
/// (#567 review NOTE). The fixture sits exactly on a page edge: 64 prompt
/// tokens + 15 steps + 1 is 80 tokens (5 pages), and one more token would
/// lease a sixth.
#[test]
fn a_dense_pooled_lane_keeps_its_step_horizon() {
    let page = 16usize;
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = page;
    serving.kv_pool = Some(PagePool::new(256));
    serving.backed = Some(BackedPages {
        pages: 256,
        page_bytes: 1024,
    });
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.slot = 0;
    lane.ids = vec![1; 64].into();
    lane.budget = 512;
    lane.pending = 0;
    lane.streaming = false;
    lane.steps = 15;
    // The production dense shape: the admission token is already
    // committed, so `generated` runs one ahead of `steps`.
    lane.generated = 16;
    let lease = serving
        .kv_pool
        .as_ref()
        .expect("the pooled boot")
        .lease(5)
        .expect("five admission pages");
    lane.pages = lease.pages().iter().map(|id| *id as i32).collect();
    lane.pool_lease = Some(lease);

    let mut planned = vec![lane];
    let exhausted = serving.grow_planned_decode_pages(&mut planned);
    assert!(exhausted.is_empty(), "the boundary needs no page");
    assert_eq!(
        serving.lane_pages_needed(&planned[0]),
        pages_through(page, 64 + 15 + 1),
        "a dense lane funds its next step, not `generated` plus another token"
    );
    assert_eq!(
        planned[0].pages.len(),
        5,
        "a dense lane that grew a page its next step does not write"
    );
    let mut single = vec![planned.pop().expect("the lane")];
    let ended = serving.grow_decode_pages(&mut single);
    assert!(ended.is_empty(), "the single-request arm agrees");
    assert_eq!(single[0].pages.len(), 5);
}
