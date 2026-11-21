//! Prefill chunk policy: the package's own chunk, or the widest captured rung
//! the remaining prompt can use.
//!
//! The package's ladder is a list of `prefillN` graphs with signed token
//! capacities (`contract_stage::prefill_graph_capacity`). Both the boot's
//! effective chunk and the ladder's bucket rule decide how many of those
//! launches a prompt takes:
//!
//! * [`PrefillPolicy::Package`] keeps the pre-change choice. On the reference
//!   gb202 layout that choice is 128 tokens; on a package that declares its own
//!   `serving.prefill_chunk_size` it is that declared width, bounded by the
//!   widest rung. The name says what it preserves: the package/layout default,
//!   not a literal 128-token cap.
//! * [`PrefillPolicy::Ladder`] raises the boot's chunk cap to the widest signed
//!   prefill rung when the operator did not pass `--prefill-chunk`. The ladder
//!   then takes the largest rung that fits each remaining window instead of
//!   cutting every window at the narrower default.
//!
//! The bucket rule is shared with `contract_stage::{default_ladder,
//! default_ladder_split}` so the tests here exercise the production selector,
//! not a copy. Batching several prefilling lanes into one launch is a separate
//! gate (`prefill_batch::select`): it needs a graph with `batch_capacity > 1`,
//! which no measured package declares.
//!
//! # The final sampling chunk
//!
//! The package's own ladder, including `prefill256`, is the default. The old
//! avoidance came from a misdiagnosis: `prefill256` returned HTTP 500 because
//! the legacy lowerer rebased the genuine recorded rank-0 pointer in node 66
//! arg 8 to each rank's own `device-0 + 0x20`. With `own` (the default) the
//! official runtime's behaviour is reproduced and a four-rank GPU run measured
//! 40 of 40 prompt lengths 129..256 answering, twice, against 2 of 40 under
//! legacy. No policy cuts a final remainder by default.
//!
//! `--prefill-avoid-prefill256` restores the old cut for diagnosis only: it
//! splits a 129..256-token final remainder into 128-token launches when the
//! package declares a rung of at most 128 tokens. See
//! [`set_avoid_prefill256_final`].
//!
//! # Piped rungs
//!
//! A package may carry one prefill rung whose segment immediately after the
//! capacity is `pipe` (for example `prefill8192-pipe`, or
//! `prefill8192-pipe-no-mtp` for the twin). Its captured graph runs two
//! 4,096-row lane groups in one launch: the second group's collectives overlap
//! the first group's compute. It is only a win when the window fills both
//! groups, so the selector takes it for a full 8,192-token window and falls
//! back to the package's serial rungs for a shorter window or a tail. Image and
//! audio requests also select serial rungs only and are capped at 4,096 tokens.
//! The piped graph is not a correctness limit for media — the exporter's vision
//! arm is lane-scoped — so the cap is conservative policy, not a requirement.
//! It applies to every package, including one without the marker whose chunk is
//! 8,192: that package's image ladder uses 4,096-token windows where it used
//! 8,192 before. Text selection on a package without the marker is unchanged.

use std::sync::atomic::{AtomicBool, Ordering};

/// The old avoidance, off by default. The package's own final rung is
/// used unless the operator asks for the diagnostic cut.
static AVOID_PREFILL256_FINAL: AtomicBool = AtomicBool::new(false);

/// Enable (or disable) the diagnostic final-chunk cut. Set once at boot from
/// `--prefill-avoid-prefill256`.
pub(crate) fn set_avoid_prefill256_final(avoid: bool) {
    AVOID_PREFILL256_FINAL.store(avoid, Ordering::Relaxed);
}

#[must_use]
pub(crate) fn avoid_prefill256_final() -> bool {
    #[cfg(test)]
    if let Some(avoid) = AVOID_PREFILL256_FINAL_TEST.with(std::cell::Cell::get) {
        return avoid;
    }
    AVOID_PREFILL256_FINAL.load(Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    /// Per-thread override for tests that need the diagnostic cut without
    /// racing the process-wide boot setting.
    static AVOID_PREFILL256_FINAL_TEST: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Run `f` with the diagnostic final-chunk cut forced on or off in this thread.
#[cfg(test)]
pub(crate) fn with_prefill256_avoidance<R>(avoid: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            AVOID_PREFILL256_FINAL_TEST.with(|slot| slot.set(self.0));
        }
    }
    let previous = AVOID_PREFILL256_FINAL_TEST.with(|slot| slot.replace(Some(avoid)));
    let _restore = Restore(previous);
    f()
}

/// A rung whose final sampling launch is `prefill256`, the graph the
/// diagnostic cut avoids.
///
/// Match the name as well as the capacity: the narrow-capture
/// package exports `prefill256` with a 133-row position buffer, so its
/// captured capacity is 133, not 256. The measured 2026-11-12 DSV41 package
/// signs the rung at 256 rows, so the name check is needed
/// there too.
#[must_use]
pub(crate) fn is_prefill256(capacity: usize, name: &str) -> bool {
    capacity == 256 || name == "prefill256" || name.starts_with("prefill256-")
}

/// Whether a prefill rung's name carries the exporter's piped marker.
///
/// The marker is the `pipe` segment immediately after the capacity:
/// `prefill8192-pipe` and, when the package ships MTP twins,
/// `prefill8192-pipe-no-mtp`. A `pipe` segment later in the name is not the
/// marker. A name without it is an ordinary serial rung, so a package exported
/// today keeps the exact pre-change text selection.
#[must_use]
pub(crate) fn is_piped_prefill(name: &str) -> bool {
    name.strip_prefix("prefill")
        .and_then(|rest| rest.split('-').nth(1))
        .is_some_and(|segment| segment == "pipe")
}

thread_local! {
    /// Whether this thread's ladder may name a piped rung. True everywhere
    /// except the image/audio ladder build, which is serial by construction.
    static PIPED_RUNGS_ALLOWED: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Run `f` with piped rungs allowed or withheld on this thread.
pub(crate) fn with_piped_rungs<R>(allowed: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            PIPED_RUNGS_ALLOWED.with(|slot| slot.set(self.0));
        }
    }
    let previous = PIPED_RUNGS_ALLOWED.with(|slot| slot.replace(allowed));
    let _restore = Restore(previous);
    f()
}

#[must_use]
pub(crate) fn piped_rungs_allowed() -> bool {
    PIPED_RUNGS_ALLOWED.with(std::cell::Cell::get)
}

/// The narrowest launch the guard may use for the final remainder: the widest
/// bucket at or under 128. `None` means the package has no 128-or-smaller rung,
/// so the pre-change selection is left alone.
fn final_guard_bucket(buckets: &[(usize, String)]) -> Option<(usize, String)> {
    buckets
        .iter()
        .filter(|(capacity, _)| *capacity > 0 && *capacity <= 128)
        .max_by_key(|(capacity, _)| *capacity)
        .cloned()
}

/// Operator choice for how a prompt is cut into prefill launches.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrefillPolicy {
    /// Keep the package/layout default: 128 on the reference layout, the
    /// package's declared width otherwise, bounded by the widest rung.
    Package,
    /// Use the widest captured rung that fits the remaining prompt when
    /// `--prefill-chunk` is not explicit.
    Ladder,
}

impl PrefillPolicy {
    #[must_use]
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Package => "package",
            Self::Ladder => "ladder",
        }
    }
}

/// One prefill launch a ladder would make: a captured graph and the prompt
/// window it stages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Chunk {
    pub name: String,
    pub start: usize,
    pub end: usize,
}

/// The boot's effective chunk cap.
///
/// `base` is what the pre-change boot selected (`--prefill-chunk`, else the
/// package/layout default). `widest` is the widest signed prefill rung's
/// capacity. An explicit `--prefill-chunk` always wins: the policy chooses the
/// default, never overrides an operator cap.
#[must_use]
pub(crate) fn effective_chunk(
    policy: PrefillPolicy,
    base: usize,
    widest: usize,
    explicit: bool,
) -> usize {
    let base = base.max(1);
    match policy {
        PrefillPolicy::Package => base,
        PrefillPolicy::Ladder if explicit => base,
        PrefillPolicy::Ladder => base.max(widest).max(1),
    }
}

/// The single bucket rule the dense ladders use.
///
/// * A remaining window wider than the chunk cap takes the widest rung at or
///   under the cap (the chunk is then repeated until the prompt ends).
/// * A remainder at or under the cap takes the narrowest rung that holds it,
///   so a 1-token tail does not instantiate a 4,096-token graph.
/// * A piped rung is used only when the remaining window actually fills it;
///   a shorter window or a tail takes the package's serial rungs.
/// * If no rung fits, the last (widest) bucket is the caller's fallback; a
///   package with no prefill graph has no bucket at all.
#[must_use]
pub(crate) fn bucket_for(
    remaining: usize,
    chunk: usize,
    buckets: &[(usize, String)],
) -> Option<&(usize, String)> {
    if remaining == 0 {
        return None;
    }
    let cap = chunk.max(1);
    let fitting = if remaining > cap {
        buckets
            .iter()
            .filter(|(capacity, _)| *capacity <= cap)
            .max()
            .or_else(|| buckets.iter().find(|(capacity, _)| *capacity >= remaining))
    } else {
        buckets.iter().find(|(capacity, _)| *capacity >= remaining)
    };
    let bucket = fitting.or_else(|| buckets.last())?;
    if !is_piped_prefill(&bucket.1) || remaining >= bucket.0 {
        return Some(bucket);
    }
    // A piped rung stages two full 4,096-row lane groups; a window shorter than
    // its capacity does not fill both, so the pipe buys no overlap and the tail
    // is serial. Prefer the narrowest serial rung that still holds the window,
    // then the widest serial rung under the chunk cap (a window wider than any
    // serial rung is cut into serial launches). If the package has no serial
    // rung at all, keep the piped rung: it can stage the window, and refusing it
    // would leave no legal launch.
    let serial = buckets
        .iter()
        .filter(|(_, name)| !is_piped_prefill(name))
        .filter(|(capacity, _)| *capacity >= remaining && *capacity <= cap)
        .min_by_key(|(capacity, _)| *capacity)
        .or_else(|| {
            buckets
                .iter()
                .filter(|(_, name)| !is_piped_prefill(name))
                .filter(|(capacity, _)| *capacity <= cap)
                .max()
        });
    serial.or(Some(bucket))
}

/// Cut `prompt_len` tokens into the launches `bucket_for` selects.
///
/// `buckets` must be sorted ascending by capacity, as the dense ladders sort
/// them. The returned windows tile `0..prompt_len` exactly once and in order.
#[must_use]
pub(crate) fn chunk_ladder(
    prompt_len: usize,
    chunk: usize,
    buckets: &[(usize, String)],
) -> Vec<Chunk> {
    chunk_ladder_with(prompt_len, chunk, buckets, avoid_prefill256_final())
}

/// [`chunk_ladder`] with the final-chunk guard explicit. `avoid_prefill256`
/// is what the diagnostic switch flips.
fn chunk_ladder_with(
    prompt_len: usize,
    chunk: usize,
    buckets: &[(usize, String)],
    avoid_prefill256: bool,
) -> Vec<Chunk> {
    let mut chunks = Vec::new();
    let mut staged = 0usize;
    while staged < prompt_len {
        let remaining = prompt_len - staged;
        let Some((capacity, name)) = bucket_for(remaining, chunk, buckets) else {
            break;
        };
        let take = (*capacity).max(1).min(remaining);
        if avoid_prefill256
            && take == remaining
            && remaining > 128
            && is_prefill256(*capacity, name)
        {
            // A 129..256-token final remainder would sample from the measured
            // bad graph. Cut the 128-token rung first; the next iteration then
            // ends on a 128-token launch (for 129..=256, exactly two).
            if let Some((guard_capacity, guard_name)) = final_guard_bucket(buckets) {
                let take = guard_capacity.max(1).min(remaining);
                chunks.push(Chunk {
                    name: guard_name,
                    start: staged,
                    end: staged + take,
                });
                staged += take;
                continue;
            }
        }
        chunks.push(Chunk {
            name: name.clone(),
            start: staged,
            end: staged + take,
        });
        staged += take;
        if *capacity == 0 {
            // A `prefill0` name cannot stage a token; the pre-change ladder
            // pushed it once and stopped, so keep that shape.
            break;
        }
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    /// DSV41's dense rung shapes, and the abi5 inspection: the
    /// package declares no 32-token bucket and no rung above 4,096.
    fn dsv41_rungs() -> Vec<(usize, String)> {
        [128usize, 256, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096]
            .into_iter()
            .map(|capacity| (capacity, format!("prefill{capacity}")))
            .collect()
    }

    /// DSV41's serial rungs plus the exporter's piped 8,192 rung.
    fn piped_rungs() -> Vec<(usize, String)> {
        let mut rungs = dsv41_rungs();
        rungs.push((8192, "prefill8192-pipe".to_string()));
        rungs
    }

    fn names(chunks: &[Chunk]) -> Vec<String> {
        chunks.iter().map(|chunk| chunk.name.clone()).collect()
    }

    #[test]
    fn the_piped_marker_is_the_pipe_segment_after_the_capacity() {
        assert!(is_piped_prefill("prefill8192-pipe"));
        assert!(is_piped_prefill("prefill8192-pipe-no-mtp"));
        assert!(!is_piped_prefill("prefill8192"));
        assert!(!is_piped_prefill("prefill8192-no-mtp"));
        assert!(!is_piped_prefill("prefill8192-pipeline"));
        assert!(!is_piped_prefill("prefill8192-no-pipe"));
        assert!(!is_piped_prefill("decode8192-pipe"));
    }

    /// The pipe is a two-group launch: it is selected for a full 8,192-token
    /// window and never for a shorter prompt or a tail. A 5,000-token prompt
    /// therefore cuts into serial 4,096 + 1,024 launches.
    #[test]
    fn only_a_full_window_takes_the_piped_rung() {
        let rungs = piped_rungs();
        assert_eq!(
            names(&chunk_ladder(8_192, 8_192, &rungs)),
            ["prefill8192-pipe"]
        );
        assert_eq!(
            names(&chunk_ladder(5_000, 8_192, &rungs)),
            ["prefill4096", "prefill1024"],
            "a sub-rung prompt is a serial ladder"
        );
        assert_eq!(
            names(&chunk_ladder(10_000, 8_192, &rungs)),
            ["prefill8192-pipe", "prefill2048"],
            "the full window is piped and the tail is serial"
        );
    }

    /// 164k is twenty full 8,192-row windows and a 160-token sampling tail.
    #[test]
    fn a_long_prompt_takes_piped_windows_and_a_serial_tail() {
        let chunks = chunk_ladder(164_000, 8_192, &piped_rungs());
        let names = names(&chunks);
        assert_eq!(
            names
                .iter()
                .filter(|name| *name == "prefill8192-pipe")
                .count(),
            20
        );
        assert_eq!(names.last().map(String::as_str), Some("prefill256"));
        assert_eq!(
            chunks.last().map(|chunk| (chunk.start, chunk.end)),
            Some((163_840, 164_000))
        );
        assert_eq!(chunks[0].start, 0);
        for pair in chunks.windows(2) {
            assert_eq!(pair[0].end, pair[1].start);
        }
    }

    #[test]
    fn a_package_with_no_serial_rung_still_stages_a_short_prompt() {
        let rungs = vec![(8192, "prefill8192-pipe".to_string())];
        assert_eq!(
            names(&chunk_ladder(5_000, 8_192, &rungs)),
            ["prefill8192-pipe"],
            "the only rung remains legal when it is all the package declares"
        );
    }

    #[test]
    fn package_keeps_the_pre_change_cap() {
        assert_eq!(
            effective_chunk(PrefillPolicy::Package, 128, 4096, false),
            128
        );
        assert_eq!(
            effective_chunk(PrefillPolicy::Package, 4096, 4096, false),
            4096,
            "the package-declared chunk was already the effective cap"
        );
    }

    #[test]
    fn ladder_raises_to_the_widest_rung_unless_the_operator_capped_it() {
        assert_eq!(
            effective_chunk(PrefillPolicy::Ladder, 128, 4096, false),
            4096
        );
        assert_eq!(
            effective_chunk(PrefillPolicy::Ladder, 512, 4096, true),
            512,
            "an explicit --prefill-chunk is never overridden by the policy"
        );
        assert_eq!(
            effective_chunk(PrefillPolicy::Ladder, 2048, 0, false),
            2048,
            "a package with no signed prefill rung keeps the base"
        );
    }

    #[test]
    fn chunk_selection_at_the_ticket_lengths() {
        let rungs = dsv41_rungs();
        let plan = |prompt_len, chunk| chunk_ladder(prompt_len, chunk, &rungs);

        assert_eq!(names(&plan(1, 4096)), ["prefill128"]);
        assert_eq!(names(&plan(127, 4096)), ["prefill128"]);
        assert_eq!(names(&plan(128, 4096)), ["prefill128"]);
        assert_eq!(
            names(&plan(129, 4096)),
            ["prefill256"],
            "the package's own final rung is the default"
        );
        assert_eq!(names(&plan(200, 4096)), ["prefill256"]);
        assert_eq!(names(&plan(256, 4096)), ["prefill256"]);
        assert_eq!(
            names(&plan(257, 4096)),
            ["prefill512"],
            "257+ takes the next rung that holds the prompt"
        );
        assert_eq!(names(&plan(4_000, 4096)), ["prefill4096"]);
        assert_eq!(names(&plan(4_096, 4096)), ["prefill4096"]);

        let large = plan(100_000, 4096);
        assert_eq!(large.len(), 25, "24 full rungs and a 1,696-token tail");
        assert_eq!(large[0].name, "prefill4096");
        assert_eq!(large[24].name, "prefill2048");
        assert_eq!(
            (large[24].start, large[24].end),
            (98_304, 100_000),
            "the tail takes only the tokens that remain"
        );
    }

    #[test]
    fn package_cuts_a_long_prompt_into_128_token_launches() {
        let rungs = dsv41_rungs();
        let chunks = chunk_ladder(4_000, 128, &rungs);
        assert_eq!(chunks.len(), 32);
        assert!(chunks.iter().all(|chunk| chunk.end - chunk.start <= 128));
        let last = chunks.last().expect("a prompt has chunks");
        assert_eq!((last.start, last.end), (3_968, 4_000));

        assert_eq!(
            chunk_ladder(100_000, 128, &rungs).len(),
            782,
            "781 full 128-token rungs and a 32-token tail"
        );
    }

    #[test]
    fn every_window_is_tiled_once_in_order() {
        let rungs = dsv41_rungs();
        for prompt_len in [1usize, 127, 128, 129, 4_000, 100_000] {
            for chunk in [128usize, 1024, 4096] {
                let chunks = chunk_ladder(prompt_len, chunk, &rungs);
                assert!(!chunks.is_empty(), "{prompt_len} at {chunk}");
                assert_eq!(chunks[0].start, 0);
                assert_eq!(chunks.last().unwrap().end, prompt_len);
                for pair in chunks.windows(2) {
                    assert_eq!(pair[0].end, pair[1].start);
                }
            }
        }
    }

    #[test]
    fn a_remainder_takes_the_narrowest_rung_that_holds_it() {
        let rungs = dsv41_rungs();
        let chunks = chunk_ladder(4_100, 4096, &rungs);
        assert_eq!(names(&chunks), ["prefill4096", "prefill128"]);
        assert_eq!((chunks[1].start, chunks[1].end), (4_096, 4_100));
    }

    /// The package's own ladder, including `prefill256`, is used for every
    /// 129..256 remainder now that `own` fixes the recorded-pointer rebase.
    #[test]
    fn every_129_to_256_remainder_uses_the_package_rung() {
        let rungs = dsv41_rungs();
        for prompt_len in 129usize..=256 {
            let chunks = chunk_ladder(prompt_len, 4096, &rungs);
            assert_eq!(chunks.len(), 1, "{prompt_len}: {:?}", names(&chunks));
            assert_eq!(chunks[0].start, 0);
            assert_eq!(chunks.last().unwrap().end, prompt_len);
            assert_eq!(
                chunks.last().unwrap().name,
                "prefill256",
                "{prompt_len} must use the package's final rung"
            );
        }
    }

    /// The diagnostic cut still works at every tail length of both the
    /// continuous joiner's chunk (1024) and the boot chunk (4096). A joined
    /// lane samples from the last launch of its stored ladder, so with the
    /// switch on that launch is never `prefill256`. The windows still tile the
    /// prompt exactly once in order.
    #[test]
    fn every_tail_length_avoids_prefill256_when_the_diagnostic_is_on() {
        let rungs = dsv41_rungs();
        for chunk in [1024usize, 4096] {
            for prompt_len in 1usize..=16_384 {
                let chunks = chunk_ladder_with(prompt_len, chunk, &rungs, true);
                let last = chunks
                    .last()
                    .unwrap_or_else(|| panic!("{prompt_len} at {chunk} has no launch"));
                assert_eq!(last.end, prompt_len, "{prompt_len} at {chunk}");
                assert!(
                    last.name != "prefill256" && !last.name.starts_with("prefill256-"),
                    "{prompt_len} at {chunk} samples from the avoided graph: {:?}",
                    names(&chunks)
                );
                assert_eq!(chunks[0].start, 0, "{prompt_len} at {chunk}");
                for pair in chunks.windows(2) {
                    assert_eq!(
                        pair[0].end, pair[1].start,
                        "{prompt_len} at {chunk} leaves a gap"
                    );
                }
            }
        }
        assert_eq!(
            names(&chunk_ladder(200, 1024, &rungs)),
            ["prefill256"],
            "the joiner cap's 200-token tail uses the package's own rung"
        );
        assert_eq!(
            names(&chunk_ladder_with(200, 1024, &rungs, true)),
            ["prefill128", "prefill128"],
            "the diagnostic cuts the joiner cap's 200-token tail"
        );
    }

    #[test]
    fn the_diagnostic_switch_cuts_the_final_rung() {
        let rungs = dsv41_rungs();
        assert!(
            !avoid_prefill256_final(),
            "the package ladder is the default"
        );
        let default = chunk_ladder(129, 4096, &rungs);
        assert_eq!(names(&default), ["prefill256"]);
        let avoided = chunk_ladder_with(129, 4096, &rungs, true);
        assert_eq!(names(&avoided), ["prefill128", "prefill128"]);
        assert_eq!(
            (avoided[1].start, avoided[1].end),
            (128, 129),
            "the diagnostic cuts the 128-token rung first"
        );
    }

    #[test]
    fn eight_prefilling_lanes_fit_one_launch_only_with_a_wide_graph() {
        use crate::prefill_batch::{select, BatchGraph, Plan, Refusal};

        // A synthetic producer capture: eight prompt rows, 8,192 packed tokens.
        let wide = [BatchGraph {
            name: "prefill8192".to_string(),
            batch: 8,
            tokens: 8192,
        }];
        let lanes = 8usize;
        let per_lane = 512usize;
        let chunk = Plan::chunk(&wide[0], lanes, 4096);
        assert_eq!(chunk, 1024, "8,192 packed rows split over eight lanes");
        let plan = select(&wide, lanes, lanes * per_lane).expect("the wide graph holds 8 lanes");
        assert_eq!(plan.name, "prefill8192");
        assert_eq!(
            lanes * per_lane,
            4_096,
            "one launch carries all eight 512-token prompts"
        );

        // DSV41's twenty signed prefill graphs all declare batch_capacity: 1, so
        // the same eight lanes cannot share a launch.
        let narrow: Vec<BatchGraph> = dsv41_rungs()
            .into_iter()
            .map(|(tokens, name)| BatchGraph {
                name,
                batch: 1,
                tokens: tokens as u64,
            })
            .collect();
        assert_eq!(
            select(&narrow, lanes, lanes * per_lane),
            Err(Refusal::TooNarrow {
                lanes,
                tokens: lanes * per_lane
            })
        );
    }

    #[test]
    fn the_measured_launch_costs_bound_the_whole_prompt_estimate() {
        // Issue the measured table (DSV41, one request at a time, 240 W):
        // 128: 36 ms, 512: 64, 1024: 89, 2048: 139, 4096: 265. These are the
        // launch costs the ladder arithmetic may use; there is no 34.35 ms 128
        // row, and no eight-joiner scheduler in this branch.
        fn launch_us(name: &str) -> u64 {
            match name {
                "prefill128" => 36_000,
                "prefill512" => 64_000,
                "prefill1024" => 89_000,
                "prefill2048" => 139_000,
                "prefill4096" => 265_000,
                other => panic!("no measured launch cost for {other}"),
            }
        }
        let rungs = dsv41_rungs();
        for (len, name, us) in [
            (128usize, "prefill128", 36_000u64),
            (512, "prefill512", 64_000),
            (1_024, "prefill1024", 89_000),
            (2_048, "prefill2048", 139_000),
            (4_096, "prefill4096", 265_000),
        ] {
            let chunks = chunk_ladder(len, 4096, &rungs);
            assert_eq!(names(&chunks), [name]);
            assert_eq!(launch_us(&chunks[0].name), us);
        }

        let fixed = chunk_ladder(8_000, 128, &rungs);
        let ladder = chunk_ladder(8_000, 4096, &rungs);
        assert_eq!(fixed.len(), 63, "eight thousand tokens in 128-token cuts");
        assert_eq!(ladder.len(), 2, "two 4,096-token rungs");
        let cost =
            |chunks: &[Chunk]| -> u64 { chunks.iter().map(|chunk| launch_us(&chunk.name)).sum() };
        let fixed_us = cost(&fixed);
        let ladder_us = cost(&ladder);
        assert_eq!(fixed_us, 63 * 36_000);
        assert_eq!(ladder_us, 2 * 265_000);
        assert!(
            ladder_us * 4 <= fixed_us,
            "the measured 8k whole-prompt estimate is at least 4x better"
        );
        assert!(
            ladder_us * 5 > fixed_us,
            "the 5x target needs a wider rung than 4096; do not round 4.3x up"
        );

        // This branch has no per-boundary joiner: it drains the whole ladder at
        // admission, so the whole-prompt estimate above is its cost. If PR
        // the one-launch-per-boundary joiner lands, one boundary stalls for
        // the selected rung's measured cost: 36 ms here, 265 ms under the
        // widest rung. The operator can lower that with --prefill-chunk.
        let worst = |chunks: &[Chunk]| -> u64 {
            chunks
                .iter()
                .map(|chunk| launch_us(&chunk.name))
                .max()
                .expect("a prompt has launches")
        };
        assert_eq!(worst(&fixed), 36_000);
        assert_eq!(worst(&ladder), 265_000);
    }
}
