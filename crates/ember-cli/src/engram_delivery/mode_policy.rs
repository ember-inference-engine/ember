//! Mode-aware cross-rank Engram coalescing classification.
//!
//! On same-process DP4-EP4 worlds (`is_dp_ep_world == true`), the four ranks
//! alternate dynamically between two regimes on the exact same `MailboxDelivery`
//! instance:
//!
//! * **Lockstep Narrow / CP4 / TP graphs** (`narrow-*`, CP4 encoder and terminal, or any
//!   graph on a non-DP-EP replicated world — including multi-lane
//!   `narrow-packed_prefill*`, `narrow-terminal_packed_prefill*`, and standalone
//!   TP4 `packed-terminal-prefill*` `JobIds::HashWindows` launches and deferred
//!   cohort prefetches): all four ranks execute the identical cohort or
//!   identical full-window CP4 Engram prearm in lockstep and present identical
//!   compact row IDs, so [`super::shared_gather::SharedEngramGather`] coalesces
//!   4→1 scattered DRAM reads via L1-tiled AVX2 streaming fanout.
//! * **Rank-distinct Wide graphs** (`decode*`, `speculative*`,
//!   `packed-speculative*`, `packed-proposal*`, `packed-verify*`,
//!   `packed_prefill*`, `terminal_packed_prefill*`, `packed-prefill*`,
//!   `packed-terminal-prefill*`, `coexec_prefill*`, `resume*`, or Wide DP-EP
//!   multi-lane `JobIds::HashWindows`): every DP rank serves disjoint requests.
//!   Routing those launches through `SharedEngramGather::stage_ids` pays
//!   `validate_and_hash_ids`, 4-rank `table.active` / `ids_pool` mutex
//!   contention, `Arc<CoopGroup>` + `[i64]` copy, and a single-threaded solo
//!   probe before falling back to `DirectGatherPool`. Classifying them as
//!   [`CoalesceHint::RankDistinct`] bypasses `SharedEngramGather` directly with
//!   zero shared cache-line traffic.
//! * **Single-lane Wide prefill / multimodal / deferred window prefetches**
//!   (`prefill*`, `terminal_prefill*`, `scored_prefill*`, `vision*`, `audio*`,
//!   and graph-less deferred `HashWindow` lookaheads): classified as
//!   [`CoalesceHint::Auto`] so simultaneous identical system/repo prompts across
//!   DP ranks still coalesce 4→1 while distinct prompts bypass via
//!   `SharedEngramGather`'s solo-probe / direct fallback.

/// Cross-rank coalescing policy attached to one Engram mailbox [`super::Job`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum CoalesceHint {
    /// Ranks carry disjoint DP batches or CP4 shards; bypass
    /// [`super::shared_gather::SharedEngramGather`] directly.
    RankDistinct,
    /// All ranks execute the identical graph and batch in lockstep.
    Lockstep,
    /// Ranks may present identical single-lane prompts simultaneously; consult
    /// [`super::shared_gather::SharedEngramGather`] opportunistically.
    #[default]
    Auto,
}

/// Rank-independent Wide DP-EP graph name prefixes (never matching `narrow-*`
/// or CP4 prefill graphs, which are checked first as 4-rank lockstep graphs).
const DP_EP_RANK_DISTINCT_PREFIXES: [&str; 13] = [
    "decode",
    "speculative",
    "packed-speculative",
    "packed-proposal",
    "packed-verify",
    "packed_prefill",
    "terminal_packed_prefill",
    "packed-prefill",
    "packed-terminal-prefill",
    "coexec_prefill",
    "coexec_terminal_prefill",
    "coexec_packed_terminal_prefill",
    "resume",
];

/// Classify whether a mailbox launch for `graph` should coalesce across ranks.
///
/// Always automatic (no opt-in flags): unknown future graph names default to
/// [`CoalesceHint::Auto`] so coalescing fails open rather than regressing
/// identical-prompt workloads.
#[inline]
pub(super) fn classify_graph_coalesce(
    is_dp_ep_world: bool,
    graph: &str,
    has_multi_lane_windows: bool,
) -> CoalesceHint {
    if !is_dp_ep_world
        || graph.starts_with("narrow-")
        || ember_core::is_narrow_graph_name(graph)
        || ember_core::is_cp_decode_graph_name(graph)
        || graph.starts_with("cp4_prefill")
        || crate::prefill_policy::cp4_terminal_prefill_capacity(graph).is_some()
    {
        return CoalesceHint::Lockstep;
    }
    if has_multi_lane_windows
        || DP_EP_RANK_DISTINCT_PREFIXES
            .iter()
            .any(|prefix| graph.starts_with(prefix))
    {
        return CoalesceHint::RankDistinct;
    }
    CoalesceHint::Auto
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, AtomicUsize};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use ember_core::engram::{PlaneRef, RowSource};

    use super::super::{
        gather_workers_for_rows, process_job_with_state, shared_gather::SharedEngramGather,
        EngramGatherCounters, ErrorSlots, Job, MailboxGeometry, Stats, WaitPredictor, WorkerSetup,
    };
    use super::*;

    #[test]
    fn classify_dp_ep_wide_narrow_prefill_and_tp_graphs() {
        // Standalone TP / non-DP-EP worlds always run lockstep across ranks.
        for g in [
            "decode1",
            "packed-verify-b256-w6-p512",
            "prefill4096",
            "coexec_prefill512",
        ] {
            assert_eq!(
                classify_graph_coalesce(false, g, false),
                CoalesceHint::Lockstep,
                "non-DP-EP graph {g} must be Lockstep"
            );
        }

        // Lockstep multi-lane packed prefill HashWindows (standalone TP4 and
        // DP-EP `narrow-*`) execute the identical cohort on every rank and
        // coalesce 4->1; Wide DP-EP multi-lane HashWindows stay RankDistinct.
        for g in [
            "packed_prefill512",
            "packed-terminal-prefill-b8-w4-p512",
            "coexec_packed_terminal_prefill-b2-w2048-p4096",
            "terminal_packed_prefill512",
        ] {
            assert_eq!(
                classify_graph_coalesce(false, g, true),
                CoalesceHint::Lockstep,
                "standalone TP4 multi-lane {g} must be Lockstep"
            );
            assert_eq!(
                classify_graph_coalesce(true, g, true),
                CoalesceHint::RankDistinct,
                "Wide DP-EP multi-lane {g} must remain RankDistinct"
            );
        }
        for g in [
            "narrow-packed_prefill512",
            "narrow-packed_prefill2048",
            "narrow-terminal_packed_prefill512",
            "narrow-packed-terminal-prefill-b8-w4-p512",
        ] {
            assert_eq!(
                classify_graph_coalesce(true, g, true),
                CoalesceHint::Lockstep,
                "DP-EP Narrow multi-lane {g} must be Lockstep"
            );
        }
        assert_eq!(
            classify_graph_coalesce(true, "future_unknown_graph", true),
            CoalesceHint::RankDistinct,
            "Wide DP-EP multi-lane unknown graph stays RankDistinct"
        );

        // DP-EP `narrow-*` and CP4 prefill graphs execute in 4-rank lockstep,
        // including future/unlisted `narrow-*` spellings.
        for g in [
            "narrow-decode32",
            "narrow-speculative-b8-w6",
            "narrow-packed-verify-b32-w6-p192",
            "narrow-packed-proposal-b32-w6",
            "narrow-prefill128",
            "narrow-prefill4096",
            "narrow-terminal_prefill4096",
            "narrow-coexec_prefill512",
            "narrow-future-block",
            "cp4_prefill4096",
            "cp4_prefill8192",
            "cp4_prefill16384",
            "cp4_prefill16384-no-mtp",
            "cp4_terminal_prefill2048",
            "cp4_terminal_prefill4096-no-mtp",
        ] {
            assert_eq!(
                classify_graph_coalesce(true, g, false),
                CoalesceHint::Lockstep,
                "DP-EP narrow/CP4 graph {g} must be Lockstep"
            );
        }

        // Wide DP-EP rank-independent decode / packed / coexec graphs bypass directly.
        for g in [
            "decode1",
            "decode32",
            "speculative-b1-w6",
            "packed-speculative-b64-w6",
            "packed-proposal-b256-w6-p512",
            "packed-verify-b64-w6-p96",
            "packed-verify-b128-w6-p256",
            "packed-verify-b256-w6-p512",
            "packed_prefill512",
            "terminal_packed_prefill512",
            "packed-prefill-b8-w4-p512",
            "packed-terminal-prefill-b8-w4-p512",
            "coexec_prefill128",
            "coexec_prefill512-no-mtp",
            "coexec_terminal_prefill1024",
            "resume",
        ] {
            assert_eq!(
                classify_graph_coalesce(true, g, false),
                CoalesceHint::RankDistinct,
                "DP-EP Wide graph {g} must be RankDistinct"
            );
        }

        // Single-lane Wide prefill, CP2, multimodal, and unknown future graphs keep Auto.
        for g in [
            "prefill128",
            "prefill4096",
            "terminal_prefill4096",
            "scored_prefill512",
            "cp2_prefill2048",
            "coexec_cp2_prefill2048",
            "coexec_cp2_prefill2048-no-mtp",
            "vision",
            "audio",
            "future_unknown_graph",
        ] {
            assert_eq!(
                classify_graph_coalesce(true, g, false),
                CoalesceHint::Auto,
                "DP-EP single-lane/future graph {g} must remain Auto"
            );
        }
    }

    fn temp_mapped_source_with_populated(
        dir: &std::path::Path,
        name: &str,
        layer: u32,
        table_rows: usize,
        w_row: usize,
        s_row: usize,
        populated: bool,
    ) -> ember_core::engram::RowSource {
        use std::io::Write;
        let path = dir.join(name);
        let mut f = std::fs::File::create(&path).expect("create table file");
        let w_bytes = table_rows * w_row;
        let s_bytes = table_rows * s_row;
        let mut chunk = vec![0u8; 64 * 1024];
        let mut written = 0usize;
        while written < w_bytes {
            let n = (w_bytes - written).min(chunk.len());
            for (i, b) in chunk[..n].iter_mut().enumerate() {
                let off = written + i;
                *b = ((off >> 8) ^ (off & 0xff) ^ 0x5a) as u8;
            }
            f.write_all(&chunk[..n]).expect("write weights");
            written += n;
        }
        let mut s_written = 0usize;
        while s_written < s_bytes {
            let n = (s_bytes - s_written).min(chunk.len());
            for (i, b) in chunk[..n].iter_mut().enumerate() {
                let off = s_written + i;
                *b = ((off >> 3) ^ 0xa3) as u8;
            }
            f.write_all(&chunk[..n]).expect("write scales");
            s_written += n;
        }
        f.sync_all().expect("sync table file");
        drop(f);
        let file = std::fs::File::open(&path).expect("open table file");
        let src = RowSource::mapped(
            layer,
            table_rows as u64,
            w_row as u64,
            s_row as u64,
            PlaneRef {
                offset: 0,
                bytes: w_bytes as u64,
            },
            PlaneRef {
                offset: w_bytes as u64,
                bytes: s_bytes as u64,
            },
            file,
        )
        .expect("open mapped row source");
        if populated {
            src.mapped_weights()
                .expect("mapped weights")
                .mark_populated();
        }
        src
    }

    fn temp_mapped_source(
        dir: &std::path::Path,
        name: &str,
        layer: u32,
        table_rows: usize,
        w_row: usize,
        s_row: usize,
    ) -> ember_core::engram::RowSource {
        temp_mapped_source_with_populated(dir, name, layer, table_rows, w_row, s_row, true)
    }

    #[test]
    fn rank_distinct_job_bypasses_shared_gather_and_matches_reference_bit_exact() {
        const TABLE_ROWS: usize = 4096;
        const ROWS: usize = 2_304; // b64w6p96v (96 tokens * 24 heads)
        const W_ROW: usize = 256;
        const S_ROW: usize = 8;

        let dir = std::env::temp_dir().join(format!(
            "ember-mode-policy-bypass-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let base = temp_mapped_source(&dir, "l1.bin", 1, TABLE_ROWS, W_ROW, S_ROW);
        let key = base.shared_backing_key().expect("shared key");

        let coord = SharedEngramGather::default();
        let (h0, _r0) = coord.register_table(key, None);
        let (_h1, _r1) = coord.register_table(key, None); // sharers == 2 so SharedEngramGather is eligible

        let ids: Vec<i64> = (0..ROWS)
            .map(|i| {
                if i % 29 == 0 {
                    -1
                } else {
                    ((i * 131 + 17) % TABLE_ROWS) as i64
                }
            })
            .collect();

        let mut ref_src = base.fork_readers().expect("fork ref");
        let mut ref_w = vec![0u8; ROWS * W_ROW];
        let mut ref_s = vec![0u8; ROWS * S_ROW];
        ref_src
            .stage_ids_parallel_into(&ids, &mut ref_w, &mut ref_s, 2, &|| false)
            .expect("reference gather");

        let geometry = MailboxGeometry {
            row_capacity: ROWS,
            weight_row: W_ROW,
            scale_row: S_ROW,
            scale_offset: ROWS * W_ROW,
            staging_bytes: ROWS * (W_ROW + S_ROW),
            weight_va: 0,
            scale_va: 0,
            ring_va: 0,
            ring_words: ROWS + 1,
            heads: 24,
        };
        let mut ring = vec![0i64; ROWS + 1];
        ring[..ROWS].copy_from_slice(&ids);
        ring[ROWS] = 7;
        let flags = [
            std::sync::atomic::AtomicU32::new(0),
            std::sync::atomic::AtomicU32::new(0),
        ];
        let mut staging0 = vec![0xEEu8; geometry.staging_bytes];
        let mut staging1 = vec![0xEEu8; geometry.staging_bytes];
        let mut setup = WorkerSetup {
            layer: 1,
            geometry,
            ring: ring.as_ptr() as usize,
            ring_flag: (&ring[ROWS] as *const i64) as usize,
            staging_flag: [
                (&flags[0] as *const std::sync::atomic::AtomicU32) as usize,
                (&flags[1] as *const std::sync::atomic::AtomicU32) as usize,
            ],
            staging: Arc::new([
                AtomicUsize::new(staging0.as_mut_ptr() as usize),
                AtomicUsize::new(staging1.as_mut_ptr() as usize),
            ]),
            ring_consumed: Arc::new(AtomicU64::new(0)),
            error: Arc::new(ErrorSlots::new()),
            stats: Arc::new([Stats::default(), Stats::default()]),
            prefetch: Vec::new(),
            gather: Arc::new(EngramGatherCounters::default()),
            shared: Some(h0),
            ring_timeout: Duration::from_secs(1),
            expire_ring_generation: None,
        };
        let mut src0 = base.fork_readers().expect("fork src0");
        let cancel = AtomicU64::new(0);
        let mut scratch = Vec::new();
        let mut predictor = WaitPredictor::default();

        // 1. Captured Wide DP-EP launch (`RankDistinct`) bypasses `SharedEngramGather`
        //    completely (zero groups, zero direct_bypasses counter traffic on shared).
        process_job_with_state(
            &mut src0,
            &mut setup,
            &Job {
                sequence: 7,
                rows: ROWS,
                generation: 1,
                frame: 0,
                cancel_generation: 0,
                ids: None,
                prefetch: None,
                coalesce: CoalesceHint::RankDistinct,
            },
            &cancel,
            &mut scratch,
            &mut predictor,
            false,
        )
        .expect("rank-distinct captured gather");

        assert_eq!(&staging0[..ROWS * W_ROW], ref_w.as_slice());
        assert_eq!(
            &staging0[geometry.scale_offset..geometry.scale_offset + ROWS * S_ROW],
            ref_s.as_slice()
        );
        let st = coord.stats();
        assert_eq!(
            st.groups_created, 0,
            "RankDistinct must not create CoopGroup"
        );
        assert_eq!(
            st.direct_bypasses, 0,
            "RankDistinct must bypass SharedEngramGather before touching shared counters: {st:?}"
        );

        // 2. Narrow `Lockstep` on the exact same setup enters `SharedEngramGather`
        //    (and since rank 1 isn't running here, falls through solo-probe direct_bypasses == 1).
        ring[ROWS] = 8;
        process_job_with_state(
            &mut src0,
            &mut setup,
            &Job {
                sequence: 8,
                rows: ROWS,
                generation: 2,
                frame: 1,
                cancel_generation: 0,
                ids: None,
                prefetch: None,
                coalesce: CoalesceHint::Lockstep,
            },
            &cancel,
            &mut scratch,
            &mut predictor,
            false,
        )
        .expect("lockstep captured gather");
        assert_eq!(&staging1[..ROWS * W_ROW], ref_w.as_slice());
        assert_eq!(
            &staging1[geometry.scale_offset..geometry.scale_offset + ROWS * S_ROW],
            ref_s.as_slice()
        );
        assert_eq!(coord.stats().direct_bypasses, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn narrow_lockstep_adaptive_chunks_coalesce_skewed_medium_gathers_bit_exact() {
        const RANKS: usize = 4;
        const TABLE_ROWS: usize = 4096;
        const W_ROW: usize = 256;
        const S_ROW: usize = 8;

        let dir = std::env::temp_dir().join(format!(
            "ember-mode-policy-narrow-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let base = temp_mapped_source(&dir, "l1.bin", 1, TABLE_ROWS, W_ROW, S_ROW);
        let key = base.shared_backing_key().expect("shared key");

        for &rows in &[2_304usize, 3_072, 4_608, 6_144, 12_288] {
            let ids: Vec<i64> = (0..rows)
                .map(|i| {
                    if i % 37 == 0 {
                        -1
                    } else {
                        ((i * 257 + 19) % TABLE_ROWS) as i64
                    }
                })
                .collect();
            let mut ref_src = base.fork_readers().expect("fork ref");
            let mut ref_w = vec![0u8; rows * W_ROW];
            let mut ref_s = vec![0u8; rows * S_ROW];
            ref_src
                .stage_ids_parallel_into(&ids, &mut ref_w, &mut ref_s, 2, &|| false)
                .expect("reference gather");

            let coord = SharedEngramGather::default();
            let mut regs = Vec::new();
            let mut handles = Vec::new();
            for _ in 0..RANKS {
                let (h, r) = coord.register_table(key, None);
                handles.push(h);
                regs.push(r);
            }
            // Force deterministic 4-rank coalescing schedule (independent of
            // OS thread wake jitter under load) so every medium shape proves
            // 4→1 single-pass DRAM reads (`rows_read_once == rows`) and
            // bit-exact output across all adaptive 512/2048-row chunks.
            handles[0].set_test_ids_join_barrier(Arc::new(std::sync::Barrier::new(RANKS)));
            let barrier = Arc::new(std::sync::Barrier::new(RANKS));
            let total_row_reads: u64 = std::thread::scope(|scope| {
                let mut joins = Vec::new();
                for h in handles {
                    let mut src = base.fork_readers().expect("fork rank");
                    let b = Arc::clone(&barrier);
                    let ids_ref = &ids;
                    let rw = &ref_w;
                    let rs = &ref_s;
                    joins.push(scope.spawn(move || {
                        let mut w = vec![0xAAu8; rows * W_ROW];
                        let mut s = vec![0xBBu8; rows * S_ROW];
                        b.wait();
                        h.stage_ids(&mut src, 1, ids_ref, &mut w, &mut s, 2, &|| false)
                            .expect("lockstep stage_ids");
                        assert_eq!(w, *rw, "weight mismatch at rows={rows}");
                        assert_eq!(s, *rs, "scale mismatch at rows={rows}");
                        src.stats.row_reads
                    }));
                }
                joins
                    .into_iter()
                    .map(|j| j.join().expect("rank thread"))
                    .sum()
            });
            let st = coord.stats();
            assert_eq!(
                st.groups_created, 1,
                "expected 1 coalesced group at rows={rows}, got {st:?}"
            );
            assert_eq!(
                st.follower_joins,
                (RANKS - 1) as u64,
                "expected all 3 followers to join at rows={rows}, got {st:?}"
            );
            assert_eq!(
                total_row_reads, rows as u64,
                "expected single-pass 4->1 DRAM read across rank + helper workers at rows={rows}, got {total_row_reads} ({st:?})"
            );
            assert_eq!(
                st.rows_read_once, rows as u64,
                "expected exact single-pass coalesced rows_read_once across rank + helper workers at rows={rows}: {st:?}"
            );
            assert_eq!(
                st.rows_fanned_out,
                rows as u64 * RANKS as u64,
                "every coalesced chunk must fan out to all {RANKS} ranks at rows={rows}: {st:?}"
            );
            drop(regs);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cold_unpopulated_solo_stage_ids_probes_single_256_row_chunk() {
        const TABLE_ROWS: usize = 4096;
        const W_ROW: usize = 256;
        const S_ROW: usize = 8;
        const ROWS: usize = 4_096;

        let dir = std::env::temp_dir().join(format!(
            "ember-mode-policy-cold-probe-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        // Write a fresh backing file without calling `mark_populated()`.
        let base = temp_mapped_source_with_populated(
            &dir,
            "l1_cold.bin",
            1,
            TABLE_ROWS,
            W_ROW,
            S_ROW,
            false,
        );
        assert!(
            !base.is_weights_populated(),
            "fresh mapped source must start unpopulated"
        );
        let key = base.shared_backing_key().expect("shared key");
        let ids: Vec<i64> = (0..ROWS)
            .map(|i| ((i * 257 + 7) % TABLE_ROWS) as i64)
            .collect();
        let mut ref_src = base.fork_readers().expect("fork ref");
        let mut ref_w = vec![0u8; ROWS * W_ROW];
        let mut ref_s = vec![0u8; ROWS * S_ROW];
        ref_src
            .stage_ids_parallel_into(&ids, &mut ref_w, &mut ref_s, 2, &|| false)
            .expect("ref gather");

        // Register 2 ranks so `is_eligible` is true, then run rank 0 solo on
        // the unpopulated mapping: it must probe only 1 cold chunk (256 rows)
        // before closing and handing off the remaining 3,840 rows to
        // `DirectGatherPool`.
        let coord = SharedEngramGather::default();
        let (h0, _r0) = coord.register_table(key, None);
        let (_h1, _r1) = coord.register_table(key, None);
        let mut src0 = base.fork_readers().expect("fork cold rank 0");
        let mut w0 = vec![0u8; ROWS * W_ROW];
        let mut s0 = vec![0u8; ROWS * S_ROW];
        h0.stage_ids(&mut src0, 1, &ids, &mut w0, &mut s0, 2, &|| false)
            .expect("cold solo stage_ids");
        assert_eq!(w0, ref_w);
        assert_eq!(s0, ref_s);
        let st_cold = coord.stats();
        assert_eq!(st_cold.direct_bypasses, 1);
        assert_eq!(
            st_cold.rows_read_once, 256,
            "cold unpopulated solo probe must stop after 1 chunk (256 rows), got {st_cold:?}"
        );

        // Once populated, a solo medium gather probes all 4 × 512 = 2,048 rows
        // (preserving the full join window for skewed siblings).
        base.mapped_weights().unwrap().mark_populated();
        let coord_pop = SharedEngramGather::default();
        let (hp0, _rp0) = coord_pop.register_table(key, None);
        let (_hp1, _rp1) = coord_pop.register_table(key, None);
        let mut src_pop = base.fork_readers().expect("fork pop rank 0");
        let mut wp = vec![0u8; ROWS * W_ROW];
        let mut sp = vec![0u8; ROWS * S_ROW];
        hp0.stage_ids(&mut src_pop, 1, &ids, &mut wp, &mut sp, 2, &|| false)
            .expect("populated solo stage_ids");
        assert_eq!(wp, ref_w);
        assert_eq!(sp, ref_s);
        let st_pop = coord_pop.stats();
        assert_eq!(st_pop.direct_bypasses, 1);
        assert_eq!(
            st_pop.rows_read_once, 2_048,
            "populated solo probe must cover 4 x 512 = 2,048 rows, got {st_pop:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn narrow_lockstep_skewed_arrival_breaks_solo_probe_after_512_row_chunk0() {
        const TABLE_ROWS: usize = 4096;
        const W_ROW: usize = 256;
        const S_ROW: usize = 8;
        const ROWS: usize = 4_096; // 8 × 512-row adaptive chunks

        let dir = std::env::temp_dir().join(format!(
            "ember-mode-policy-skewed-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let base = temp_mapped_source(&dir, "l1.bin", 1, TABLE_ROWS, W_ROW, S_ROW);
        let key = base.shared_backing_key().expect("shared key");
        let ids: Vec<i64> = (0..ROWS)
            .map(|i| {
                if i % 41 == 0 {
                    -1
                } else {
                    ((i * 193 + 11) % TABLE_ROWS) as i64
                }
            })
            .collect();
        let mut ref_src = base.fork_readers().expect("fork ref");
        let mut ref_w = vec![0u8; ROWS * W_ROW];
        let mut ref_s = vec![0u8; ROWS * S_ROW];
        ref_src
            .stage_ids_parallel_into(&ids, &mut ref_w, &mut ref_s, 2, &|| false)
            .expect("ref gather");

        // No pre-gather `test_ids_join_barrier`: rank 0 enters solo, executes
        // chunk 0 (512 rows) alone, then releases skewed rank 1 to join before
        // chunk 1. Rank 0 must break out of its 4-chunk solo probe immediately
        // on `group.has_peers()` after chunk 0 so chunks 1..8 fan out to both
        // ranks (only 512 rows solo, 3,584 rows coalesced).
        let coord = Arc::new(SharedEngramGather::default());
        let (h0, _r0) = coord.register_table(key, None);
        let (h1, _r1) = coord.register_table(key, None);
        let chunk0_gate = Arc::new(std::sync::Barrier::new(2));
        let coord_hook = Arc::clone(&coord);
        let gate_hook = Arc::clone(&chunk0_gate);
        h0.set_test_probe_chunk0_hook(Arc::new(move || {
            gate_hook.wait();
            let deadline = Instant::now() + Duration::from_secs(10);
            while coord_hook.stats().follower_joins < 1 {
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for skewed follower to join"
                );
                std::thread::yield_now();
            }
        }));

        let total_row_reads: u64 = std::thread::scope(|scope| {
            let ids_ref = &ids;
            let rw = &ref_w;
            let rs = &ref_s;
            let mut src0 = base.fork_readers().expect("fork r0");
            let mut src1 = base.fork_readers().expect("fork r1");
            let gate1 = Arc::clone(&chunk0_gate);

            let t0 = scope.spawn(move || {
                let mut w = vec![0xAAu8; ROWS * W_ROW];
                let mut s = vec![0xBBu8; ROWS * S_ROW];
                h0.stage_ids(&mut src0, 1, ids_ref, &mut w, &mut s, 2, &|| false)
                    .expect("leader stage_ids");
                assert_eq!(w, *rw, "leader weights mismatch");
                assert_eq!(s, *rs, "leader scales mismatch");
                src0.stats.row_reads
            });
            let t1 = scope.spawn(move || {
                gate1.wait();
                let mut w = vec![0xCCu8; ROWS * W_ROW];
                let mut s = vec![0xDDu8; ROWS * S_ROW];
                h1.stage_ids(&mut src1, 1, ids_ref, &mut w, &mut s, 2, &|| false)
                    .expect("skewed follower stage_ids");
                assert_eq!(w, *rw, "follower weights mismatch");
                assert_eq!(s, *rs, "follower scales mismatch");
                src1.stats.row_reads
            });
            t0.join().expect("rank 0") + t1.join().expect("rank 1")
        });

        let st = coord.stats();
        assert_eq!(st.groups_created, 1, "expected 1 group: {st:?}");
        assert_eq!(
            st.follower_joins, 1,
            "expected skewed follower join: {st:?}"
        );
        assert_eq!(st.direct_bypasses, 0, "expected 0 direct bypasses: {st:?}");
        // Rank 0 runs chunk 0 (512 rows) solo, breaks out of the 4-chunk solo
        // probe immediately on `group.has_peers()`, and both ranks coalesce
        // chunks 1..8 (3,584 rows) while rank 1 backfills only chunk 0 (512
        // rows): total backing reads = ROWS + 512 (4,608, not 6,144).
        assert_eq!(
            total_row_reads,
            ROWS as u64 + 512,
            "skewed follower must backfill only the 512-row chunk 0: total_row_reads={total_row_reads}, {st:?}"
        );
        // Every coalesced chunk after solo chunk 0 (512) and rank 1's
        // chunk-0 backfill (512) fans out to both ranks across rank + helper
        // workers.
        assert_eq!(
            st.rows_read_once,
            ROWS as u64 + 512,
            "expected exact rows_read_once across rank + helper workers: {st:?}"
        );
        assert_eq!(
            st.rows_fanned_out,
            st.rows_read_once * 2 - 1_024,
            "solo probe must break on has_peers() after 512-row chunk 0 so chunks 1..8 fan to both ranks: {st:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "paired release benchmark for Wide DP4-EP4 RankDistinct bypass and Narrow Lockstep adaptive chunks"]
    fn bench_dp4_ep4_wide_bypass_and_narrow_lockstep_gather() {
        const RANKS: usize = 4;
        const TABLE_ROWS: usize = 1 << 21; // 512 MiB weights + 16 MiB scales (>26x L3)
        const W_ROW: usize = 256;
        const S_ROW: usize = 8;
        const TRIALS: usize = 15;

        let dir = PathBuf::from("/cache/scratch/work")
            .join(format!("ember-bench-mode-policy-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let base = temp_mapped_source(&dir, "l1.bin", 1, TABLE_ROWS, W_ROW, S_ROW);
        let key = base.shared_backing_key().expect("shared key");

        let splitmix = |x: &mut u64| -> u64 {
            *x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = *x;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };

        eprintln!(
            "=== WIDE DP4-EP4 CAPTURED GATHER: baseline stage_ids vs RankDistinct bypass ==="
        );
        for &rows in &[2_304usize, 4_608, 6_144, 12_288, 18_432] {
            let workers = gather_workers_for_rows(rows);
            let mut id_sets = Vec::with_capacity(TRIALS);
            for t in 0..TRIALS {
                let mut per_rank = Vec::with_capacity(RANKS);
                for r in 0..RANKS {
                    let mut seed = 0x1000 + (t as u64) * 31 + r as u64;
                    let ids: Vec<i64> = (0..rows)
                        .map(|_| (splitmix(&mut seed) as usize % TABLE_ROWS) as i64)
                        .collect();
                    per_rank.push(ids);
                }
                id_sets.push(per_rank);
            }

            let coord = SharedEngramGather::default();
            let mut regs = Vec::new();
            let mut handles = Vec::new();
            for _ in 0..RANKS {
                let (h, r) = coord.register_table(key, None);
                handles.push(h);
                regs.push(r);
            }

            let run_mode = |bypass: bool| -> f64 {
                let b0 = Arc::new(std::sync::Barrier::new(RANKS));
                let b1 = Arc::new(std::sync::Barrier::new(RANKS));
                let times_mu = std::sync::Mutex::new(Vec::with_capacity(TRIALS));
                std::thread::scope(|scope| {
                    for (r, h) in handles.iter().enumerate() {
                        let mut src = base.fork_readers().expect("fork");
                        let b0c = Arc::clone(&b0);
                        let b1c = Arc::clone(&b1);
                        let id_sets_ref = &id_sets;
                        let tm = &times_mu;
                        scope.spawn(move || {
                            let mut w = vec![0u8; rows * W_ROW];
                            let mut s = vec![0u8; rows * S_ROW];
                            for ids_t in id_sets_ref {
                                b0c.wait();
                                let t0 = Instant::now();
                                if bypass {
                                    src.stage_ids_parallel_into(
                                        &ids_t[r],
                                        &mut w,
                                        &mut s,
                                        workers,
                                        &|| false,
                                    )
                                    .expect("direct bypass");
                                } else {
                                    h.stage_ids(
                                        &mut src,
                                        1,
                                        &ids_t[r],
                                        &mut w,
                                        &mut s,
                                        workers,
                                        &|| false,
                                    )
                                    .expect("shared stage_ids");
                                }
                                b1c.wait();
                                if r == 0 {
                                    tm.lock().unwrap().push(t0.elapsed().as_secs_f64() * 1e6);
                                }
                            }
                        });
                    }
                });
                let mut times = times_mu.into_inner().unwrap();
                times.sort_by(|a, b| a.total_cmp(b));
                times[times.len() / 2]
            };

            let base_us = run_mode(false);
            let bypass_us = run_mode(true);
            eprintln!(
                "rows={rows:6} workers={workers}: baseline_stage_ids={base_us:8.1} us | rank_distinct_bypass={bypass_us:8.1} us | speedup={:.2}x",
                base_us / bypass_us
            );
            drop(regs);
        }

        eprintln!("\n=== NARROW 4-RANK LOCKSTEP CAPTURED GATHER: direct vs adaptive SharedEngramGather ===");
        for &skew_us in &[0u64, 25u64] {
            eprintln!("--- arrival skew = {skew_us} us ---");
            for &rows in &[2_304usize, 3_072, 4_608, 6_144, 12_288] {
                let workers = gather_workers_for_rows(rows);
                let mut id_sets = Vec::with_capacity(TRIALS);
                for t in 0..TRIALS {
                    let mut seed = 0x5000 + (t as u64) * 53;
                    let ids: Vec<i64> = (0..rows)
                        .map(|_| (splitmix(&mut seed) as usize % TABLE_ROWS) as i64)
                        .collect();
                    id_sets.push(ids);
                }

                let coord = SharedEngramGather::default();
                let mut regs = Vec::new();
                let mut handles = Vec::new();
                for _ in 0..RANKS {
                    let (h, r) = coord.register_table(key, None);
                    handles.push(h);
                    regs.push(r);
                }

                let run_narrow = |use_shared: bool| -> f64 {
                    let b0 = Arc::new(std::sync::Barrier::new(RANKS));
                    let b1 = Arc::new(std::sync::Barrier::new(RANKS));
                    let times_mu = std::sync::Mutex::new(Vec::with_capacity(TRIALS));
                    std::thread::scope(|scope| {
                        for (r, h) in handles.iter().enumerate() {
                            let mut src = base.fork_readers().expect("fork");
                            let b0c = Arc::clone(&b0);
                            let b1c = Arc::clone(&b1);
                            let id_sets_ref = &id_sets;
                            let tm = &times_mu;
                            scope.spawn(move || {
                                let mut w = vec![0u8; rows * W_ROW];
                                let mut s = vec![0u8; rows * S_ROW];
                                for ids_t in id_sets_ref {
                                    b0c.wait();
                                    let t0 = Instant::now();
                                    if skew_us > 0 && r > 0 {
                                        let delay = Duration::from_micros(skew_us * r as u64 / 3);
                                        while t0.elapsed() < delay {
                                            std::hint::spin_loop();
                                        }
                                    }
                                    if use_shared {
                                        h.stage_ids(
                                            &mut src,
                                            1,
                                            ids_t,
                                            &mut w,
                                            &mut s,
                                            workers,
                                            &|| false,
                                        )
                                        .expect("shared narrow stage_ids");
                                    } else {
                                        src.stage_ids_parallel_into(
                                            ids_t,
                                            &mut w,
                                            &mut s,
                                            workers,
                                            &|| false,
                                        )
                                        .expect("direct narrow");
                                    }
                                    b1c.wait();
                                    if r == 0 {
                                        tm.lock().unwrap().push(t0.elapsed().as_secs_f64() * 1e6);
                                    }
                                }
                            });
                        }
                    });
                    let mut times = times_mu.into_inner().unwrap();
                    times.sort_by(|a, b| a.total_cmp(b));
                    times[times.len() / 2]
                };

                let dir_us = run_narrow(false);
                let coop_us = run_narrow(true);
                let st = coord.stats();
                eprintln!(
                    "rows={rows:6}: direct={dir_us:8.1} us | adaptive_coop={coop_us:8.1} us | speedup={:.2}x (groups={}, joins={})",
                    dir_us / coop_us,
                    st.groups_created,
                    st.follower_joins
                );
                drop(regs);
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn narrow_packed_hash_windows_coalesce_four_to_one_while_wide_bypasses() {
        use ember_core::engram::{
            Encoding, EngramCatalog, EngramTable, HashGeometry, HashMethod, SelectedSpan,
            TableBuffers,
        };

        use super::super::packed::{HashWindowsJob, PackedWindowSlice};
        use super::super::{
            process_prefetch_job, JobIds, PrefetchJob, PrefetchSlot, PrefetchWorkerSetup,
        };

        const RANKS: usize = 4;
        const TABLE_ROWS: usize = 4_096;
        const HEADS: usize = 24;
        const TOKENS_PER_LANE: usize = 32;
        const LANES: usize = 4;
        const TOTAL_TOKENS: usize = LANES * TOKENS_PER_LANE; // 128 tokens
        const ROWS: usize = TOTAL_TOKENS * HEADS; // 3,072 >= SHARED_GATHER_MIN_ROWS
        const W_ROW: usize = 256;
        const S_ROW: usize = 8;

        let dir = std::env::temp_dir().join(format!(
            "ember-mode-policy-packed-hw-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let base = temp_mapped_source(&dir, "l1.bin", 1, TABLE_ROWS, W_ROW, S_ROW);
        let key = base.shared_backing_key().expect("shared key");

        let primes: Vec<u64> = vec![
            101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181,
            191, 193, 197, 199, 211, 223, 227,
        ];
        let mut offsets = Vec::with_capacity(HEADS);
        let mut acc = 0u64;
        for &p in &primes {
            offsets.push(acc);
            acc += p;
        }
        assert!(acc as usize <= TABLE_ROWS);
        let table_desc = EngramTable {
            layer: 1,
            rows: TABLE_ROWS as u64,
            width: W_ROW as u32,
            scale_block: (W_ROW / S_ROW) as u32,
            encoding: Encoding::Fp8E4m3E8m0,
            weights: PlaneRef {
                offset: 0,
                bytes: (TABLE_ROWS * W_ROW) as u64,
            },
            scales: PlaneRef {
                offset: (TABLE_ROWS * W_ROW) as u64,
                bytes: (TABLE_ROWS * S_ROW) as u64,
            },
            hash: HashGeometry {
                method: HashMethod::XorModulo,
                orders: vec![
                    2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4,
                ],
                multipliers: vec![1, 3, 7, 11],
                primes,
                offsets,
            },
            buffers: TableBuffers {
                weight_buffer: "engram_1_weights".to_owned(),
                scale_buffer: "engram_1_scales".to_owned(),
                hash_buffer: "engram_1_hashes".to_owned(),
                request_buffer: "engram_1_requests".to_owned(),
                ready_event: "engram_1_ready".to_owned(),
            },
            selected: SelectedSpan {
                rank: 0,
                first_row: 0,
                rows: TABLE_ROWS as u64,
            },
            global_scale: 0.0,
            row_layout: Default::default(),
            staged: None,
        };
        let catalog = Arc::new(EngramCatalog {
            token_map: (0..256).collect(),
            pad_token_id: 2,
            compressed_vocabulary: 256,
            tables: vec![table_desc.clone()],
        });
        let hasher = Arc::new(table_desc.compile_hasher(&catalog).expect("compile hasher"));

        let mut packed_tokens = Vec::with_capacity(TOTAL_TOKENS);
        let mut packed_slices = Vec::with_capacity(LANES);
        let mut ref_ids = Vec::with_capacity(ROWS);
        for lane in 0..LANES {
            let prompt: Vec<u32> = (0..TOKENS_PER_LANE)
                .map(|i| (((lane * 37 + i * 13 + 5) % 250) + 3) as u32)
                .collect();
            let base_idx = packed_tokens.len();
            packed_tokens.extend_from_slice(&prompt);
            packed_slices.push(PackedWindowSlice {
                base: base_idx,
                len: prompt.len(),
                start: 0,
                end: prompt.len(),
            });
            let lane_ids = super::super::host_prefill_rows_compiled(
                &hasher,
                &catalog,
                &table_desc,
                &prompt,
                0,
                prompt.len(),
            )
            .expect("reference hash");
            ref_ids.extend_from_slice(&lane_ids);
        }
        assert_eq!(ref_ids.len(), ROWS);
        let shared_tokens: Arc<[u32]> = Arc::from(packed_tokens);
        let shared_windows: Arc<[PackedWindowSlice]> = Arc::from(packed_slices);

        let mut ref_src = base.fork_readers().expect("fork ref");
        let mut ref_w = vec![0u8; ROWS * W_ROW];
        let mut ref_s = vec![0u8; ROWS * S_ROW];
        ref_src
            .stage_ids_parallel_into(&ref_ids, &mut ref_w, &mut ref_s, 2, &|| false)
            .expect("reference gather");

        let geometry = MailboxGeometry {
            row_capacity: ROWS,
            weight_row: W_ROW,
            scale_row: S_ROW,
            scale_offset: ROWS * W_ROW,
            staging_bytes: ROWS * (W_ROW + S_ROW),
            weight_va: 0,
            scale_va: 0,
            ring_va: 0,
            ring_words: ROWS + 1,
            heads: HEADS,
        };
        let make_hw = || {
            JobIds::HashWindows(HashWindowsJob {
                catalog: Arc::clone(&catalog),
                hasher: Arc::clone(&hasher),
                layer: 1,
                tokens: Arc::clone(&shared_tokens),
                windows: Arc::clone(&shared_windows),
                expected_rows: ROWS,
            })
        };

        // 1. Deferred lookahead (`process_prefetch_job`) for Narrow packed prefill
        //    (`classify_graph_coalesce(true, "narrow-packed_prefill512", true)` == Lockstep)
        //    coalesces 4->1 across all 4 ranks with 1x DRAM reads and bit-exact output.
        let narrow_hint = classify_graph_coalesce(true, "narrow-packed_prefill512", true);
        assert_eq!(narrow_hint, CoalesceHint::Lockstep);
        let coord_prefetch = SharedEngramGather::default();
        let mut regs_p = Vec::new();
        let mut handles_p = Vec::new();
        for _ in 0..RANKS {
            let (h, r) = coord_prefetch.register_table(key, None);
            handles_p.push(h);
            regs_p.push(r);
        }
        handles_p[0].set_test_ids_join_barrier(Arc::new(std::sync::Barrier::new(RANKS)));
        let b_p = Arc::new(std::sync::Barrier::new(RANKS));
        let prefetch_reads: u64 = std::thread::scope(|scope| {
            let mut joins = Vec::new();
            for h in handles_p {
                let mut src = base.fork_readers().expect("fork rank");
                let b = Arc::clone(&b_p);
                let hw = make_hw();
                let rw = &ref_w;
                let rs = &ref_s;
                joins.push(scope.spawn(move || {
                    let mut buf = vec![0xAAu8; geometry.staging_bytes];
                    let cancel = Arc::new(AtomicU64::new(0));
                    let slot =
                        Arc::new(PrefetchSlot::with_cancel(buf.as_mut_ptr() as usize, cancel));
                    assert!(slot.arm(1));
                    let mut setup = PrefetchWorkerSetup {
                        layer: 1,
                        geometry,
                        prefetch: Vec::new(),
                        gather: Arc::new(EngramGatherCounters::default()),
                        shared: Some(h),
                        before_gather: None,
                    };
                    let prefetch = PrefetchJob {
                        slot: Arc::clone(&slot),
                        generation: 1,
                    };
                    let job = Job {
                        sequence: 0,
                        rows: ROWS,
                        generation: 0,
                        frame: 0,
                        cancel_generation: 0,
                        ids: Some(hw),
                        prefetch: Some(PrefetchJob {
                            slot: Arc::clone(&slot),
                            generation: 1,
                        }),
                        coalesce: narrow_hint,
                    };
                    let mut scratch = Vec::new();
                    b.wait();
                    process_prefetch_job(&mut src, &mut setup, &job, &prefetch, &mut scratch)
                        .expect("narrow packed prefetch coalesced gather");
                    assert_eq!(&buf[..ROWS * W_ROW], rw.as_slice());
                    assert_eq!(
                        &buf[geometry.scale_offset..geometry.scale_offset + ROWS * S_ROW],
                        rs.as_slice()
                    );
                    src.stats.row_reads
                }));
            }
            joins
                .into_iter()
                .map(|j| j.join().expect("rank prefetch thread"))
                .sum()
        });
        let st_p = coord_prefetch.stats();
        assert_eq!(
            st_p.groups_created, 1,
            "expected 1 coalesced prefetch group: {st_p:?}"
        );
        assert_eq!(
            st_p.follower_joins,
            (RANKS - 1) as u64,
            "expected 3 follower joins: {st_p:?}"
        );
        assert_eq!(st_p.direct_bypasses, 0, "expected 0 bypasses: {st_p:?}");
        assert_eq!(
            st_p.rows_read_once, ROWS as u64,
            "expected exact cooperative rows_read_once across rank + helper workers: {st_p:?}"
        );
        assert_eq!(
            st_p.rows_fanned_out,
            ROWS as u64 * RANKS as u64,
            "expected exact 4x fanout across rank + helper workers: {st_p:?}"
        );
        assert_eq!(
            prefetch_reads, ROWS as u64,
            "expected single-pass 4->1 DRAM read across rank + helper workers: {st_p:?}"
        );
        drop(regs_p);

        // 2. Synchronous launch (`process_job_with_state`) for standalone TP4
        //    packed prefill (`is_dp_ep_world == false` -> Lockstep) also coalesces 4->1.
        let tp4_hint = classify_graph_coalesce(false, "packed-terminal-prefill-b8-w4-p512", true);
        assert_eq!(tp4_hint, CoalesceHint::Lockstep);
        let coord_sync = SharedEngramGather::default();
        let mut regs_s = Vec::new();
        let mut handles_s = Vec::new();
        for _ in 0..RANKS {
            let (h, r) = coord_sync.register_table(key, None);
            handles_s.push(h);
            regs_s.push(r);
        }
        handles_s[0].set_test_ids_join_barrier(Arc::new(std::sync::Barrier::new(RANKS)));
        let b_s = Arc::new(std::sync::Barrier::new(RANKS));
        let sync_reads: u64 = std::thread::scope(|scope| {
            let mut joins = Vec::new();
            for h in handles_s {
                let mut src = base.fork_readers().expect("fork rank");
                let b = Arc::clone(&b_s);
                let hw = make_hw();
                let rw = &ref_w;
                let rs = &ref_s;
                joins.push(scope.spawn(move || {
                    let ring = vec![0i64; ROWS + 1];
                    let flags = [
                        std::sync::atomic::AtomicU32::new(0),
                        std::sync::atomic::AtomicU32::new(0),
                    ];
                    let mut staging0 = vec![0xEEu8; geometry.staging_bytes];
                    let mut staging1 = vec![0xEEu8; geometry.staging_bytes];
                    let mut setup = WorkerSetup {
                        layer: 1,
                        geometry,
                        ring: ring.as_ptr() as usize,
                        ring_flag: (&ring[ROWS] as *const i64) as usize,
                        staging_flag: [
                            (&flags[0] as *const std::sync::atomic::AtomicU32) as usize,
                            (&flags[1] as *const std::sync::atomic::AtomicU32) as usize,
                        ],
                        staging: Arc::new([
                            AtomicUsize::new(staging0.as_mut_ptr() as usize),
                            AtomicUsize::new(staging1.as_mut_ptr() as usize),
                        ]),
                        ring_consumed: Arc::new(AtomicU64::new(0)),
                        error: Arc::new(ErrorSlots::new()),
                        stats: Arc::new([Stats::default(), Stats::default()]),
                        prefetch: Vec::new(),
                        gather: Arc::new(EngramGatherCounters::default()),
                        shared: Some(h),
                        ring_timeout: Duration::from_secs(1),
                        expire_ring_generation: None,
                    };
                    let cancel = AtomicU64::new(0);
                    let mut scratch = Vec::new();
                    let mut predictor = WaitPredictor::default();
                    let job = Job {
                        sequence: 1,
                        rows: ROWS,
                        generation: 1,
                        frame: 0,
                        cancel_generation: 0,
                        ids: Some(hw),
                        prefetch: None,
                        coalesce: tp4_hint,
                    };
                    b.wait();
                    process_job_with_state(
                        &mut src,
                        &mut setup,
                        &job,
                        &cancel,
                        &mut scratch,
                        &mut predictor,
                        false,
                    )
                    .expect("tp4 packed sync coalesced gather");
                    assert_eq!(&staging0[..ROWS * W_ROW], rw.as_slice());
                    assert_eq!(
                        &staging0[geometry.scale_offset..geometry.scale_offset + ROWS * S_ROW],
                        rs.as_slice()
                    );
                    src.stats.row_reads
                }));
            }
            joins
                .into_iter()
                .map(|j| j.join().expect("rank sync thread"))
                .sum()
        });
        let st_s = coord_sync.stats();
        assert_eq!(
            st_s.groups_created, 1,
            "expected 1 coalesced sync group: {st_s:?}"
        );
        assert_eq!(st_s.follower_joins, (RANKS - 1) as u64);
        assert_eq!(st_s.direct_bypasses, 0);
        assert_eq!(
            st_s.rows_read_once, ROWS as u64,
            "expected exact cooperative sync rows_read_once across rank + helper workers: {st_s:?}"
        );
        assert_eq!(
            st_s.rows_fanned_out,
            ROWS as u64 * RANKS as u64,
            "expected exact 4x sync fanout across rank + helper workers: {st_s:?}"
        );
        assert_eq!(sync_reads, ROWS as u64);
        drop(regs_s);

        // 3. Wide DP-EP multi-lane `packed_prefill512` (`RankDistinct`) still
        //    bypasses `SharedEngramGather` completely on BOTH prefetch and sync paths.
        let wide_hint = classify_graph_coalesce(true, "packed_prefill512", true);
        assert_eq!(wide_hint, CoalesceHint::RankDistinct);
        let coord_wide = SharedEngramGather::default();
        let (h_w0, _r_w0) = coord_wide.register_table(key, None);
        let (_h_w1, _r_w1) = coord_wide.register_table(key, None);
        let mut src_w = base.fork_readers().expect("fork wide");
        let mut buf_w = vec![0xCCu8; geometry.staging_bytes];
        let cancel_w = Arc::new(AtomicU64::new(0));
        let slot_w = Arc::new(PrefetchSlot::with_cancel(
            buf_w.as_mut_ptr() as usize,
            cancel_w,
        ));
        assert!(slot_w.arm(1));
        let mut setup_w = PrefetchWorkerSetup {
            layer: 1,
            geometry,
            prefetch: Vec::new(),
            gather: Arc::new(EngramGatherCounters::default()),
            shared: Some(h_w0),
            before_gather: None,
        };
        let mut scratch_w = Vec::new();
        let prefetch_w = PrefetchJob {
            slot: Arc::clone(&slot_w),
            generation: 1,
        };
        let job_w = Job {
            sequence: 0,
            rows: ROWS,
            generation: 0,
            frame: 0,
            cancel_generation: 0,
            ids: Some(make_hw()),
            prefetch: Some(PrefetchJob {
                slot: Arc::clone(&slot_w),
                generation: 1,
            }),
            coalesce: wide_hint,
        };
        process_prefetch_job(
            &mut src_w,
            &mut setup_w,
            &job_w,
            &prefetch_w,
            &mut scratch_w,
        )
        .expect("wide packed prefetch bypass");
        assert_eq!(&buf_w[..ROWS * W_ROW], ref_w.as_slice());
        assert_eq!(
            &buf_w[geometry.scale_offset..geometry.scale_offset + ROWS * S_ROW],
            ref_s.as_slice()
        );
        let st_w = coord_wide.stats();
        assert_eq!(st_w.groups_created, 0);
        assert_eq!(st_w.follower_joins, 0);
        assert_eq!(st_w.direct_bypasses, 0);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
