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
//! legacy. No policy cuts a final remainder.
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

pub(crate) mod stall_slicer;

/// A prefill rung's name after its operation prefix: `prefill8192-pipe` ->
/// `8192-pipe`, `terminal_prefill256-no-mtp` -> `256-no-mtp`. `None` for a
/// name that is not a prefill rung.
#[must_use]
pub(crate) fn prefill_rung_tail(name: &str) -> Option<&str> {
    name.strip_prefix("terminal_prefill")
        .or_else(|| name.strip_prefix("prefill"))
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
    prefill_rung_tail(name)
        .and_then(|rest| rest.split('-').nth(1))
        .is_some_and(|segment| segment == "pipe")
}

/// Whether a prefill graph name denotes a multi-request packed cohort rung
/// (`packed_prefill{B}x{P}`, `terminal_packed_prefill{B}x{P}`,
/// `packed-prefill-b{B}-w{W}-p{P}`, `packed-terminal-prefill-b{B}-w{W}-p{P}`,
/// wide-only `coexec_packed_terminal_prefill-b{B}-w{W}-p{P}`, and `-no-mtp`
/// twins).
///
/// Packed cohort graphs enforce a tighter per-request query ceiling
/// (`packed_prefill_max_query_tokens`, e.g. 1,024 on a `32x4096` graph, or
/// signed `token_capacity` `W` on compact `packed-[terminal-]prefill-b{B}-w{W}-p{P}`)
/// than single-request rungs of the same total token capacity and must never
/// be selected by single-lane ladder or fallback-bucket builders (only
/// [`crate::prefill_batch`] stages served packed graphs).
#[must_use]
pub(crate) fn is_packed_prefill(name: &str) -> bool {
    name.starts_with("packed_prefill")
        || name.starts_with("terminal_packed_prefill")
        || name.starts_with("packed-prefill")
        || name.starts_with("packed-terminal-prefill")
        || is_coexec_packed_terminal_prefill(name)
}

/// Wide-only single-strip packed terminal co-execution capture
/// (`coexec_packed_terminal_prefill-b{B}-w{W}-p{P}[-no-mtp]`, `recipes#92`),
/// overlapping multi-prompt terminal prefill with sibling decode/verify ranks.
#[must_use]
pub(crate) fn is_coexec_packed_terminal_prefill(name: &str) -> bool {
    ember_core::payload2::parse_coexec_packed_terminal_prefill(name).is_some()
}

/// Both wide DP-EP co-execution families are alternate captures, never
/// ordinary ladder candidates. `coexec_prefill` runs encoder rows and
/// zero-live decoder helpers without sampling. `coexec_terminal_prefill`
/// completes and samples the entire final window alongside decoding ranks.
#[must_use]
pub(crate) fn is_coexec_prefill(name: &str) -> bool {
    coexec_prefill_capacity(name).is_some()
}

/// A sampling terminal co-execution capture, never a splittable encoder rung.
#[must_use]
pub(crate) fn is_coexec_terminal_prefill(name: &str) -> bool {
    ember_core::contract::coexec_terminal_prefill_capacity(name).is_some()
}

/// Token capacity of either wide co-execution prefill family, including its
/// `-no-mtp` twin. Neither family has a narrow spelling.
#[must_use]
pub(crate) fn coexec_prefill_capacity(name: &str) -> Option<usize> {
    let Some(rest) = name.strip_prefix("coexec_prefill") else {
        return ember_core::contract::coexec_terminal_prefill_capacity(name);
    };
    let rest = rest.strip_suffix("-no-mtp").unwrap_or(rest);
    if rest.is_empty() || rest.starts_with('0') || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let cap = rest.parse::<usize>().ok()?;
    (cap > 0).then_some(cap)
}

const COEXEC_CP2_PREFILL: &str = "coexec_cp2_prefill";

/// Global token capacity of a signed wide CP4 closing rung. Use the same
/// spelling and capacity limits as package admission, including `-no-mtp`.
#[must_use]
pub(crate) fn cp4_terminal_prefill_capacity(name: &str) -> Option<usize> {
    ember_core::payload2::cp4_terminal_prefill_capacity(name)
}

/// Context-parallel group size and total chunk token capacity `(cp_group, T)`
/// for `cp{2,4}_prefill{T}`, `coexec_cp2_prefill{T}`, `cp4_terminal_prefill{T}`,
/// and their `-no-mtp` twins. All share the same rank-local Zig-Zag Engram
/// sharding layout, though only non-sampling prefixes enter prefix elections.
#[must_use]
pub(crate) fn cp_prefill_spec(name: &str) -> Option<(usize, usize)> {
    cp_encoder_prefill_spec(name)
        .or_else(|| cp4_terminal_prefill_capacity(name).map(|capacity| (4, capacity)))
}

/// Non-sampling CP prefix candidates: `cp4_prefill{T}`, `cp2_prefill{T}`, and
/// `coexec_cp2_prefill{T}` (plus `-no-mtp` twins). A prefix election must leave
/// the closing sample to the terminal selector even when its capacity matches.
#[must_use]
pub(crate) fn cp_encoder_prefill_spec(name: &str) -> Option<(usize, usize)> {
    let (cp_group, rest) = if let Some(r) = name.strip_prefix("cp4_prefill") {
        (4usize, r)
    } else if let Some(r) = name
        .strip_prefix("cp2_prefill")
        .or_else(|| name.strip_prefix(COEXEC_CP2_PREFILL))
    {
        (2usize, r)
    } else {
        return None;
    };
    let rest = rest.strip_suffix("-no-mtp").unwrap_or(rest);
    if rest.is_empty() || rest.starts_with('0') || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let cap = rest.parse::<usize>().ok()?;
    let align = 2 * cp_group;
    (cap > 0 && cap.is_multiple_of(align)).then_some((cp_group, cap))
}

/// Single-strip CP2 prefix for a pair running alongside sibling decode ranks.
#[must_use]
pub(crate) fn is_coexec_cp2_prefill(name: &str) -> bool {
    name.starts_with(COEXEC_CP2_PREFILL) && cp_prefill_spec(name).is_some()
}

/// Whether `name` denotes a wide `CP4-EP4` or `DP2-CP2-EP4` prefill graph.
#[must_use]
pub(crate) fn is_cp_prefill(name: &str) -> bool {
    cp_prefill_spec(name).is_some()
}

/// Context-parallel group size and logical tail `(cp_group, tail)` for a CP
/// sharded-KV decode/speculative graph (`cp{2,4}_{decode,speculative,packed-proposal,packed-verify}*`).
#[must_use]
#[allow(dead_code)]
pub(crate) fn cp_decode_spec(name: &str) -> Option<(usize, &str)> {
    ember_core::strip_cp_decode_graph_prefix(name)
}

/// Whether `name` denotes a CP sharded-KV decode/speculative graph.
#[must_use]
pub(crate) fn is_cp_decode(name: &str) -> bool {
    ember_core::is_cp_decode_graph_name(name)
}

/// Token capacity `T` of a wide `cp4_prefill{T}[-no-mtp]` graph.
#[cfg(test)]
#[must_use]
pub(crate) fn cp4_prefill_capacity(name: &str) -> Option<usize> {
    cp_encoder_prefill_spec(name).and_then(|(g, cap)| (g == 4).then_some(cap))
}

/// Capacity of an ordinary CP2 wave, excluding single-strip co-execution.
#[must_use]
pub(crate) fn cp2_prefill_capacity(name: &str) -> Option<usize> {
    cp_encoder_prefill_spec(name)
        .and_then(|(g, cap)| (g == 2 && !name.starts_with(COEXEC_CP2_PREFILL)).then_some(cap))
}

/// Whether a prefill graph name denotes a terminal (`FullMainOnly`) prefill:
/// ordinary and packed graphs, their `narrow-*` twins, wide-only
/// `coexec_terminal_prefill` / `coexec_packed_terminal_prefill`, or a wide CP4
/// terminal.
#[must_use]
pub(crate) fn is_terminal_prefill(name: &str) -> bool {
    let logical = ember_core::strip_narrow_graph_prefix(name).unwrap_or(name);
    logical.starts_with("terminal_")
        || logical.starts_with("packed-terminal-prefill")
        || is_coexec_terminal_prefill(name)
        || is_coexec_packed_terminal_prefill(name)
        || cp4_terminal_prefill_capacity(name).is_some()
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

/// Operator choice for how a prompt is cut into prefill launches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrefillPolicy {
    /// Keep the package/layout default: 128 on the reference layout, the
    /// package's declared width otherwise, bounded by the widest rung.
    Package,
    /// Use the widest captured rung that fits the remaining prompt when
    /// `--prefill-chunk` is not explicit.
    Ladder,
}

impl PrefillPolicy {
    /// A wide rung takes minutes to instantiate on the reference layout.
    pub(crate) fn for_layout(reference_layout: bool) -> Self {
        if reference_layout {
            Self::Package
        } else {
            Self::Ladder
        }
    }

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
/// * A remainder takes the narrowest rung that holds it within the chunk cap,
///   so a 1-token tail does not instantiate a 4,096-token graph.
/// * A remaining window no rung within the cap holds takes the widest rung at
///   or under the cap (the chunk is then repeated until the prompt ends). A
///   cap between two rungs therefore cuts like the narrower rung: a 2,048 cap
///   on a package with no rung in (1,024, 2,048] cuts exactly as 1,024 does.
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
    let fitting = buckets
        .iter()
        .find(|(capacity, _)| *capacity >= remaining && *capacity <= cap)
        .or_else(|| {
            buckets
                .iter()
                .filter(|(capacity, _)| *capacity <= cap)
                .max()
        })
        .or_else(|| buckets.iter().find(|(capacity, _)| *capacity >= remaining));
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
    let mut chunks = Vec::new();
    let mut staged = 0usize;
    while staged < prompt_len {
        let remaining = prompt_len - staged;
        let Some((capacity, name)) = bucket_for(remaining, chunk, buckets) else {
            break;
        };
        let take = (*capacity).max(1).min(remaining);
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

    /// DSV41's dense rung shapes, from `docs/155` and the abi5 inspection: the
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

    /// The 2048 joiner default on a package that ships no rung in
    /// (1024, 2048] cuts exactly as the old 1024 default did, so such a
    /// package needs no `--admission-prefill-chunk 1024` to keep its ladder.
    #[test]
    fn a_2048_cap_without_a_2048_rung_cuts_like_1024() {
        let rungs: Vec<(usize, String)> = dsv41_rungs()
            .into_iter()
            .filter(|(capacity, _)| *capacity <= 1024 || *capacity > 2048)
            .collect();
        for prompt_len in [1usize, 200, 810, 1_024, 1_025, 1_600, 2_048, 2_100, 5_000] {
            assert_eq!(
                chunk_ladder(prompt_len, 2048, &rungs),
                chunk_ladder(prompt_len, 1024, &rungs),
                "{prompt_len} tokens"
            );
        }
        assert_eq!(
            names(&chunk_ladder(2_100, 2048, &dsv41_rungs())),
            ["prefill2048", "prefill128"],
            "a package with the rung takes it"
        );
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

    #[test]
    fn joiner_tail_uses_the_package_final_rung() {
        let rungs = dsv41_rungs();
        assert_eq!(
            names(&chunk_ladder(200, 1024, &rungs)),
            ["prefill256"],
            "the joiner cap's 200-token tail uses the package's own rung"
        );
        assert_eq!(names(&chunk_ladder(129, 4096, &rungs)), ["prefill256"]);
    }

    #[test]
    fn eight_prefilling_lanes_fit_one_launch_only_with_a_wide_graph() {
        use crate::prefill_batch::{select, BatchGraph, Plan, Refusal};

        // A synthetic producer capture: eight prompt rows, 8,192 packed tokens.
        let wide = [BatchGraph {
            name: "prefill8192".to_string(),
            batch: 8,
            tokens: 8192,
            max_query_tokens: BatchGraph::default_max_query_tokens(8, 8192),
            encoder_twin: None,
            speculation_enabled: None,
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
                max_query_tokens: tokens as u64,
                encoder_twin: None,
                speculation_enabled: None,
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
        // Issue #329's measured table (DSV41, one request at a time, 240 W):
        // 128: 36 ms, 512: 64, 1024: 89, 2048: 139, 4096: 265. These are the
        // launch costs the ladder arithmetic may use; there is no 34.35 ms 128
        // row in `docs/155`, and no eight-joiner scheduler in this branch.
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
        // #327's one-launch-per-boundary joiner lands, one boundary stalls for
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

    #[test]
    fn cp4_terminal_shards_but_never_enters_encoder_or_serial_buckets() {
        for (name, capacity) in [
            ("cp4_terminal_prefill2048", 2048),
            ("cp4_terminal_prefill4096", 4096),
            ("cp4_terminal_prefill2048-no-mtp", 2048),
            ("cp4_terminal_prefill4096-no-mtp", 4096),
        ] {
            assert_eq!(cp_prefill_spec(name), Some((4, capacity)), "{name}");
            assert!(is_terminal_prefill(name), "{name}");
            assert_eq!(cp_encoder_prefill_spec(name), None, "{name}");
            assert_eq!(prefill_rung_tail(name), None, "{name}");
        }
        for name in [
            "cp2_terminal_prefill2048",
            "narrow-cp4_terminal_prefill4096",
            "cp4_terminal_prefill02048",
            "cp4_terminal_prefill8192",
            "cp4_terminal_prefill2048-pipe",
            "cp4_terminal_prefill4096-no-mtp-no-mtp",
        ] {
            assert_eq!(cp_prefill_spec(name), None, "{name}");
            assert!(!is_terminal_prefill(name), "{name}");
        }
    }

    #[test]
    fn coexec_terminal_prefill_is_wide_only_and_matches_exact_capture_names() {
        for width in [256, 512, 1024] {
            for suffix in ["", "-no-mtp"] {
                let name = format!("coexec_terminal_prefill{width}{suffix}");
                assert_eq!(coexec_prefill_capacity(&name), Some(width));
                assert!(is_coexec_prefill(&name));
                assert!(is_coexec_terminal_prefill(&name));
                assert!(is_terminal_prefill(&name));
            }
        }
        for name in [
            "narrow-coexec_terminal_prefill256",
            "coexec_terminal_prefill",
            "coexec_terminal_prefill0",
            "coexec_terminal_prefill0256",
            "coexec_terminal_prefill128",
            "coexec_terminal_prefill2048",
            "coexec_terminal_prefill512-no-mtp-no-mtp",
            "coexec_terminal_prefill1024-pipe",
        ] {
            assert_eq!(coexec_prefill_capacity(name), None, "{name}");
            assert!(!is_coexec_prefill(name), "{name}");
            assert!(!is_coexec_terminal_prefill(name), "{name}");
            assert!(!is_terminal_prefill(name), "{name}");
        }
        assert!(!is_coexec_terminal_prefill("terminal_prefill256"));
        assert!(!is_coexec_terminal_prefill("coexec_prefill512"));
    }

    #[test]
    fn is_terminal_prefill_matches_wide_and_narrow_legacy_and_compact_spellings() {
        for terminal in [
            "terminal_prefill128",
            "narrow-terminal_prefill128",
            "terminal_packed_prefill4x4096",
            "narrow-terminal_packed_prefill4x4096",
            "packed-terminal-prefill-b4-w128-p512",
            "packed-terminal-prefill-b16-w128-p2048",
            "narrow-packed-terminal-prefill-b4-w128-p512",
            "narrow-packed-terminal-prefill-b16-w128-p2048",
        ] {
            assert!(
                is_terminal_prefill(terminal),
                "{terminal} must classify as terminal prefill"
            );
        }
        for non_terminal in [
            "prefill128",
            "narrow-prefill128",
            "packed_prefill4x4096",
            "narrow-packed_prefill4x4096",
            "packed-prefill-b2-w2048-p4096",
            "narrow-packed-prefill-b2-w2048-p4096",
            "decode16",
            "narrow-narrow-terminal_prefill128",
            "narrow-narrow-packed-terminal-prefill-b4-w128-p512",
        ] {
            assert!(
                !is_terminal_prefill(non_terminal),
                "{non_terminal} must not classify as terminal prefill"
            );
        }
        for packed in [
            "packed_prefill4x4096",
            "terminal_packed_prefill4x4096",
            "packed-prefill-b2-w2048-p4096",
            "packed-terminal-prefill-b2-w2048-p4096",
        ] {
            assert!(
                is_packed_prefill(packed),
                "{packed} must classify as packed prefill"
            );
        }
        for (name, cap) in [
            ("coexec_prefill512", Some(512)),
            ("coexec_prefill1024", Some(1024)),
            ("coexec_prefill2048", Some(2048)),
            ("coexec_prefill4096", Some(4096)),
            ("coexec_prefill2048-no-mtp", Some(2048)),
            ("narrow-coexec_prefill2048", None),
            ("coexec_prefill", None),
            ("coexec_prefill0", None),
            ("prefill2048", None),
            ("terminal_prefill2048", None),
        ] {
            assert_eq!(coexec_prefill_capacity(name), cap, "capacity({name})");
            assert_eq!(is_coexec_prefill(name), cap.is_some(), "is_coexec({name})");
            assert!(
                !is_terminal_prefill(name) || name == "terminal_prefill2048",
                "{name} must not classify as terminal_prefill"
            );
        }
        for (name, spec) in [
            ("cp4_prefill4096", Some((4, 4096))),
            ("cp4_prefill8192", Some((4, 8192))),
            ("cp4_prefill16384", Some((4, 16384))),
            ("cp4_prefill16384-no-mtp", Some((4, 16384))),
            ("cp2_prefill4096", Some((2, 4096))),
            ("cp2_prefill8192", Some((2, 8192))),
            ("cp2_prefill8192-no-mtp", Some((2, 8192))),
            ("coexec_cp2_prefill1028", Some((2, 1028))),
            ("coexec_cp2_prefill2048-no-mtp", Some((2, 2048))),
            ("coexec_cp2_prefill2046", None),
            ("coexec_cp2_prefill0", None),
            ("coexec_cp2_prefill02048", None),
            ("coexec_cp2_prefill2048-no-mtp-no-mtp", None),
            ("narrow-coexec_cp2_prefill2048", None),
            ("coexec_cp4_prefill2048", None),
            ("narrow-cp4_prefill16384", None),
            ("narrow-cp2_prefill8192", None),
            ("cp4_prefill", None),
            ("cp4_prefill0", None),
            ("cp4_prefill04096", None),
            ("cp4_prefill4092", None),
            ("cp2_prefill4094", None),
            ("coexec_prefill2048", None),
            ("prefill4096", None),
        ] {
            assert_eq!(cp_prefill_spec(name), spec, "cp_spec({name})");
            assert_eq!(is_cp_prefill(name), spec.is_some(), "is_cp({name})");
            assert_eq!(
                cp4_prefill_capacity(name),
                spec.and_then(|(g, cap)| (g == 4).then_some(cap)),
                "cp4_cap({name})"
            );
            let paired = matches!(
                name,
                "coexec_cp2_prefill1028" | "coexec_cp2_prefill2048-no-mtp"
            );
            assert_eq!(is_coexec_cp2_prefill(name), paired, "paired({name})");
            if paired {
                assert!(!is_coexec_prefill(name));
                assert!(prefill_rung_tail(name).is_none());
            }
            assert_eq!(
                cp2_prefill_capacity(name),
                spec.and_then(|(g, cap)| (g == 2 && !paired).then_some(cap)),
                "cp2_cap({name})"
            );
            assert!(
                !is_terminal_prefill(name),
                "{name} must not classify as terminal_prefill"
            );
        }
    }
}
