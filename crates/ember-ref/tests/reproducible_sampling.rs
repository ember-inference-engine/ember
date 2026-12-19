//! The reproducibility contract the speculative sampler breaks.
//!
//! A request with a fixed seed must sample the same tokens whether it runs
//! alone or beside other lanes, and whether its verification width is one or
//! the widest the package declares. The packaged sampler is inside the
//! package's compiled graph, so this is a CPU simulator: real staging words
//! from [`ember_core::stage_contract`] feed a model of the packaged draw key,
//! and real logits feed [`ember_ref::grammar::sample_seeded`].
//!
//! The model is deliberately "today's package": a per-row stream that consumes
//! the admission-shaped words the stage varies. The generation is documented as
//! part of the key (`docs/history/147-prefill-admission-top-k.md:131-132`); the
//! slot, consumed cursor and verification shape are the other row words the
//! stage hands the captured operation, and the speculative verifier runs a
//! different stream (`docs/history/55-mtp-speculative-decoding-design.md:384-400`).
//! Ember does not mix these itself: it stages `row_slot_ids`, `row_generations`,
//! `query_lengths` and `live_rows` into the captured operation
//! (`crates/ember-cli/src/serve/mtp.rs:1403-1425`, `:2080-2138`), and the
//! package's sampler is the component that keys on them. The exact mix is
//! inside the compiled graph; the model below is the simulator's stand-in for
//! it, and the staged words it reads are the production values.
//!
//! [`a_fixed_seed_draws_the_same_ids_alone_and_beside_other_lanes`] is the
//! regression test. It is `#[ignore]`d because it fails at this base; run it
//! with `--ignored --nocapture` to see the divergence.

use ember_core::contract::{ContractInput, GraphContract};
use ember_core::plan::{Allocation, BufferBinding, LoadPlan};
use ember_core::stage::Sampling;
use ember_core::stage_contract::{indexing, Lane, Planned, StageCtx};
use ember_core::{plan_graph, Memory};
use ember_ref::grammar::{all_ones, sample_seeded, MaskParams};

/// The request's admission seed. The same value for every scenario: the
/// question is whether a fixed seed is enough.
const REQUEST_SEED: u64 = 0xDEAD_BEEF;

/// Output positions every scenario is compared at. A round may emit more ids
/// than remain, because the verification width is the graph's, not the
/// comparison's.
const COMPARED_POSITIONS: usize = 8;

/// The published SplitMix64 increment and finalizer constants
/// (`ember_core::sampling::continuation_seed` uses the same three). The model
/// below adds only these and two distinct odd constants for the round and the
/// verification width.
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_MUL1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_MUL2: u64 = 0x94D0_49BB_1331_11EB;
const ROUND_MIX: u64 = 0xD1B5_4A32_D192_ED03;
const WIDTH_MIX: u64 = 0xA24B_AED4_963E_E407;

/// What the packaged sampler mixes into its draw, as recovered from the
/// speculative stager: the request seed plus the slot's generation, consumed
/// position, the round and the verification width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DrawKey {
    seed: u64,
    slot: i64,
    generation: i64,
    consumed: i64,
    round: u32,
    width: u64,
    position: u64,
}

/// The simulator's model of the package's stream seed. Ember stages the
/// inputs; this XOR is **not** Ember code and is not a wire format. It is the
/// shape the test uses: a per-row stream keyed by the admission words the
/// stage varies (the generation is documented as part of the key,
/// `docs/history/147`), with the verification shape supplying its own domain
/// (`docs/history/55` §8). The published SplitMix64 constants multiply the
/// counters; the round and width get distinct odd constants so a changed
/// verification shape moves the stream even when the seed and position agree.
fn package_stream_seed(k: DrawKey) -> u64 {
    k.seed
        ^ (k.slot as u64).wrapping_mul(SPLITMIX_GAMMA)
        ^ (k.generation as u64).wrapping_mul(SPLITMIX_MUL1)
        ^ (k.consumed as u64).wrapping_mul(SPLITMIX_MUL2)
        ^ u64::from(k.round).wrapping_mul(ROUND_MIX)
        ^ k.width.wrapping_mul(WIDTH_MIX)
}

/// The per-position draw seed: the package stream advanced by the absolute
/// generated position with the published `continuation_seed` composition.
fn draw_seed(k: DrawKey) -> u64 {
    ember_core::sampling::continuation_seed(package_stream_seed(k), k.position as u32)
}

/// A deterministic row per absolute position, vocabulary eight. The logits
/// are not the point of the test; the draw key is.
fn logits(p: u64) -> Vec<f32> {
    (0..8)
        .map(|t| 0.9 - 0.2 * t as f32 + 0.15 * ((p + t as u64) % 3) as f32)
        .collect()
}

/// The simulator's sampler: the reference masked sampler fed the modelled
/// draw seed. One uniform draw per call, exactly as the device sampler does.
fn device_token(p: u64, k: DrawKey) -> u32 {
    let params = MaskParams {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
    };
    sample_seeded(&logits(p), &all_ones(1), 8, &params, draw_seed(k))
        .expect("an all-ones mask and finite logits always sample")
}

/// One scenario: a lane's slot and generation, its per-round verification
/// widths, and how many peers are live beside it in the grouped staging.
struct Scenario {
    name: &'static str,
    slot: i64,
    generation: i64,
    widths: &'static [u32],
    /// Peer lanes other than this one in the grouped staging. The comparator
    /// only reads this lane's compact row 0.
    peers: usize,
}

/// `beside_seven`'s widest verification is the package's `W = 6`; seven peers
/// change the cohort and the recorded width, not the graph's W.
const SCENARIOS: &[Scenario] = &[
    Scenario {
        name: "alone_first",
        slot: 0,
        generation: 1,
        widths: &[1; 8],
        peers: 0,
    },
    Scenario {
        name: "alone_again",
        slot: 0,
        generation: 2,
        widths: &[1; 8],
        peers: 0,
    },
    Scenario {
        name: "after_three_peers",
        slot: 3,
        generation: 1,
        widths: &[1; 8],
        peers: 3,
    },
    Scenario {
        name: "beside_one",
        slot: 0,
        generation: 1,
        widths: &[2; 4],
        peers: 1,
    },
    Scenario {
        name: "beside_three",
        slot: 0,
        generation: 1,
        widths: &[4; 2],
        peers: 3,
    },
    Scenario {
        name: "beside_seven",
        slot: 0,
        generation: 1,
        widths: &[6; 2],
        peers: 7,
    },
    Scenario {
        name: "joiner_mid_reply",
        slot: 0,
        generation: 1,
        widths: &[1, 1, 1, 4, 4, 4, 4, 4],
        peers: 3,
    },
];

fn contract_input(name: &str, source: u64, indexing: u64) -> ContractInput {
    ContractInput {
        name: name.to_string(),
        source,
        indexing,
        value_offset: 0,
        padding: 0,
        tensor: None,
    }
}

fn buffer(name: &str, dtype: &str, capacity: u64, shape: &[u64]) -> BufferBinding {
    BufferBinding {
        name: name.to_string(),
        capacity,
        dtype: dtype.to_string(),
        shape: shape.to_vec(),
        device: Some("device-5".to_string()),
        offset: Some(0),
        arena_selector: None,
    }
}

fn plan() -> LoadPlan {
    LoadPlan {
        reservations: Vec::new(),
        allocations: vec![Allocation {
            name: "device-5".to_string(),
            va: 0x1000_0000,
            size: 1 << 20,
            declared: 1 << 20,
            storage: String::new(),
            extents: 0,
            stored: 0,
            arena: 0,
            memory: Memory::Device,
        }],
        model_bytes: 0,
        stored_bytes: 0,
        modules: 0,
        kernels: 0,
        graphs: 0,
        concurrency: 8,
        state_pool_bytes: 0,
        scheduler_buffers: 0,
        buffers: vec![
            buffer("request_state_rows", "int64", 8 * 8 * 8, &[8, 8]),
            buffer("row_slot_ids", "int32", 8 * 4, &[8]),
            buffer("row_generations", "int64", 8 * 8, &[8]),
            buffer("live_rows", "int32", 4, &[1]),
            buffer("query_lengths", "int32", 8 * 4, &[8]),
            buffer("sample_enabled", "int32", 8 * 4, &[8]),
            buffer("sampling_seed", "int64", 8, &[1]),
        ],
        violations: Vec::new(),
        notes: Vec::new(),
    }
}

/// The speculative verification graph's input set, in the order
/// `docs/history/55-mtp-speculative-decoding-design.md:120-136` lists it. The
/// seed is not one of these inputs: it enters at admission.
fn speculative_contract() -> GraphContract {
    GraphContract {
        pending_token: None,
        name: "speculative-verify".to_string(),
        kind: 8,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: vec![
            contract_input("row_slot_ids", 2, indexing::SUBMISSION_ROW),
            contract_input("row_generations", 3, indexing::SUBMISSION_ROW),
            contract_input("live_rows", 4, indexing::SCALAR),
            contract_input("query_lengths", 5, indexing::SUBMISSION_ROW),
            contract_input("request_state_rows", 15, indexing::REQUEST_ROW),
            contract_input("sample_enabled", 6, indexing::SUBMISSION_ROW),
        ],
    }
}

/// The init-shaped graph that stages the admission seed word. `SamplingSeed`
/// source 22 is written once per active row at admission; the speculative
/// graph itself binds no sampling input.
fn init_contract() -> GraphContract {
    GraphContract {
        pending_token: None,
        name: "init".to_string(),
        kind: 1,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: vec![contract_input("sampling_seed", 22, indexing::ACTIVE_ROW)],
    }
}

fn staging_ctx<'a>(
    tokens: &'a [u32],
    pages: &'a [i32],
    slot: i64,
    generation: i64,
    consumed: i64,
    lanes: &'a [Lane<'a>],
    sampling: &'a Sampling,
) -> StageCtx<'a> {
    StageCtx {
        slot,
        generation,
        seq: consumed + 1,
        tokens,
        prompt: tokens,
        positions_start: consumed as usize,
        consumed,
        snapshot_consumed: consumed,
        pending: -1,
        pages,
        state_slot: 1 + slot,
        execution_rows: 1,
        snapshot_slot: 1 + slot,
        prefix_slot: 1 + slot,
        concurrency: 8,
        lanes,
        compact_request_rows: false,
        padded_submission_rows: false,
        cache: None,
        image: None,
        images: &[],
        feature_slot: -1,
        feature_offset: 0,
        image_token: ember_core::stage::IMAGE_TOKEN,
        audio: None,
        audio_feature_slot: -1,
        audio_feature_offset: 0,
        audio_token: 0,
        sampling,
        max_new_tokens: 8,
        eos_ids: &[8],
        eos_count: 1,
        sample: true,
        grammar: None,
    }
}

fn sampling() -> Sampling {
    Sampling {
        seed: REQUEST_SEED,
        ..Sampling::default()
    }
}

/// Reassemble the bytes staged into one buffer, by the writes' own offsets.
fn staged_bytes(planned: &Planned, name: &str) -> Vec<u8> {
    let mut out = Vec::new();
    for write in planned.writes.iter().filter(|write| write.buffer == name) {
        let at = usize::try_from(write.offset).expect("a staging offset fits usize");
        let data = write
            .data
            .as_deref()
            .expect("a staging write carries its bytes");
        if out.len() < at + data.len() {
            out.resize(at + data.len(), 0);
        }
        out[at..at + data.len()].copy_from_slice(data);
    }
    out
}

fn staged_i32(planned: &Planned, name: &str) -> i32 {
    let bytes = staged_bytes(planned, name);
    i32::from_le_bytes(bytes[..4].try_into().expect("one int32"))
}

fn staged_i64(planned: &Planned, name: &str) -> i64 {
    let bytes = staged_bytes(planned, name);
    i64::from_le_bytes(bytes[..8].try_into().expect("one int64"))
}

fn assert_staging_clean(planned: &Planned, what: &str) {
    assert!(
        planned.skipped.is_empty(),
        "{what}: the contract declared inputs this build cannot stage: {:?}",
        planned.skipped
    );
    assert!(
        planned.capacity_refused.is_none(),
        "{what}: a staged write ran past its buffer: {:?}",
        planned.capacity_refused
    );
}

/// The values this lane's compact row 0 stages through both real paths, plus
/// the grouped path's `live_rows`.
struct StagedRow {
    slot: i32,
    generation: i64,
    query_length: i32,
    /// The single path's `live_rows` (always one lane).
    live_rows: i32,
    /// The grouped path's `live_rows`: the whole cohort, including peers.
    cohort: i32,
}

/// Stage one speculative round's words both ways: the single-request path
/// (`lanes` empty) and the grouped path (this lane at compact row 0, plus the
/// scenario's peers). The row-0 values must agree; `live_rows` counts the
/// cohort, so the one-lane group is the cross-path equality case and the peer
/// group proves the joining lane's row does not move.
fn stage_round(
    contract: &GraphContract,
    plan: &LoadPlan,
    scenario: &Scenario,
    width: u32,
    consumed: i64,
) -> StagedRow {
    let tokens = vec![0u32; width as usize];
    let pages: [i32; 0] = [];
    let sampling = sampling();

    let single = {
        let ctx = staging_ctx(
            &tokens,
            &pages,
            scenario.slot,
            scenario.generation,
            consumed,
            &[],
            &sampling,
        );
        plan_graph(contract, plan, &ctx, 0)
    };
    assert_staging_clean(&single, scenario.name);

    let one = [Lane {
        slot: scenario.slot,
        generation: scenario.generation,
        consumed,
        pending: -1,
        tokens: &tokens,
        pages: &pages,
        state_slot: 1 + scenario.slot,
        seed: REQUEST_SEED,
        top_k: 20,
        sample: true,
        eos_count: 1,
    }];
    let grouped = {
        let ctx = staging_ctx(
            &tokens,
            &pages,
            scenario.slot,
            scenario.generation,
            consumed,
            &one,
            &sampling,
        );
        plan_graph(contract, plan, &ctx, 0)
    };
    assert_staging_clean(&grouped, scenario.name);

    let single_row = StagedRow {
        slot: staged_i32(&single, "row_slot_ids"),
        generation: staged_i64(&single, "row_generations"),
        query_length: staged_i32(&single, "query_lengths"),
        live_rows: staged_i32(&single, "live_rows"),
        // The single path stages one lane; replaced by the grouped count below.
        cohort: 1,
    };
    let grouped_live_rows = staged_i32(&grouped, "live_rows");
    assert_eq!(
        single_row.slot,
        staged_i32(&grouped, "row_slot_ids"),
        "{}: row_slot_ids[0] must not move between the single and grouped paths",
        scenario.name
    );
    assert_eq!(
        single_row.generation,
        staged_i64(&grouped, "row_generations"),
        "{}: row_generations[0] must not move between the single and grouped paths",
        scenario.name
    );
    assert_eq!(
        single_row.query_length,
        staged_i32(&grouped, "query_lengths"),
        "{}: query_lengths[0] must not move between the single and grouped paths",
        scenario.name
    );
    assert_eq!(
        single_row.live_rows, grouped_live_rows,
        "{}: a one-lane group stages the same live_rows as the single path",
        scenario.name
    );
    assert_eq!(single_row.slot, scenario.slot as i32);
    assert_eq!(single_row.generation, scenario.generation);
    assert_eq!(single_row.query_length, width as i32);
    assert_eq!(single_row.live_rows, 1);

    // The joining lane keeps its own row 0 when peers are in the same
    // submission; only `live_rows` grows, by construction.
    let mut peer_slots: Vec<i64> = Vec::with_capacity(scenario.peers);
    let mut candidate = 0i64;
    while peer_slots.len() < scenario.peers {
        if candidate != scenario.slot {
            peer_slots.push(candidate);
        }
        candidate += 1;
    }
    let peer_tokens: Vec<Vec<u32>> = peer_slots
        .iter()
        .map(|_| vec![0u32; width as usize])
        .collect();
    let mut lanes: Vec<Lane> = Vec::with_capacity(1 + peer_slots.len());
    lanes.push(one[0]);
    for (index, peer_slot) in peer_slots.iter().enumerate() {
        lanes.push(Lane {
            slot: *peer_slot,
            generation: 1 + index as i64,
            consumed,
            pending: -1,
            tokens: &peer_tokens[index],
            pages: &pages,
            state_slot: 1 + peer_slot,
            seed: REQUEST_SEED,
            top_k: 20,
            sample: true,
            eos_count: 1,
        });
    }
    let batched = {
        let ctx = staging_ctx(
            &tokens,
            &pages,
            scenario.slot,
            scenario.generation,
            consumed,
            &lanes,
            &sampling,
        );
        plan_graph(contract, plan, &ctx, 0)
    };
    assert_staging_clean(&batched, scenario.name);
    assert_eq!(staged_i32(&batched, "row_slot_ids"), scenario.slot as i32);
    assert_eq!(staged_i64(&batched, "row_generations"), scenario.generation);
    assert_eq!(staged_i32(&batched, "query_lengths"), width as i32);
    let cohort = staged_i32(&batched, "live_rows");
    assert_eq!(
        cohort,
        (1 + scenario.peers) as i32,
        "{}: live_rows counts the whole cohort",
        scenario.name
    );
    StagedRow {
        slot: single_row.slot,
        generation: single_row.generation,
        query_length: single_row.query_length,
        live_rows: single_row.live_rows,
        cohort,
    }
}

/// The admission seed word the init-shaped graph stages for a scenario.
fn admission_seed(scenario: &Scenario) -> u64 {
    let pages: [i32; 0] = [];
    let sampling = sampling();
    let ctx = staging_ctx(
        &[],
        &pages,
        scenario.slot,
        scenario.generation,
        0,
        &[],
        &sampling,
    );
    let planned = plan_graph(&init_contract(), &plan(), &ctx, 0);
    assert_staging_clean(&planned, scenario.name);
    staged_i64(&planned, "sampling_seed") as u64
}

/// One emitted token and the key that produced it.
struct Emitted {
    id: u32,
    key: DrawKey,
}

/// One scenario's staged words and the tokens they produced.
struct Trace {
    emitted: Vec<Emitted>,
    /// The words each completed round staged, in round order.
    rows: Vec<StagedRow>,
}

/// Run a scenario's round loop: stage each round's words, then emit one
/// modelled token per verification position. Verification consumes the whole
/// width, so `consumed` advances by the width even when the comparison stops
/// after [`COMPARED_POSITIONS`].
fn scan(scenario: &Scenario) -> Trace {
    let contract = speculative_contract();
    let plan = plan();
    let mut out = Vec::with_capacity(COMPARED_POSITIONS);
    let mut rows = Vec::new();
    let mut consumed = 0i64;
    'rounds: for (round, &width) in scenario.widths.iter().enumerate() {
        rows.push(stage_round(&contract, &plan, scenario, width, consumed));
        for i in 0..width {
            if out.len() == COMPARED_POSITIONS {
                break 'rounds;
            }
            let position = out.len() as u64;
            let key = DrawKey {
                seed: REQUEST_SEED,
                slot: scenario.slot,
                generation: scenario.generation,
                consumed: consumed + i64::from(i),
                round: round as u32,
                width: u64::from(width),
                position,
            };
            out.push(Emitted {
                id: device_token(position, key),
                key,
            });
        }
        consumed += i64::from(width);
    }
    Trace { emitted: out, rows }
}

fn ids(tokens: &[Emitted]) -> Vec<u32> {
    tokens.iter().map(|token| token.id).collect()
}

/// Name the staged words that differ between two rounds.
fn staged_difference(alone: &StagedRow, other: &StagedRow) -> String {
    let mut fields = Vec::new();
    if alone.slot != other.slot {
        fields.push(format!("row_slot_ids {} vs {}", alone.slot, other.slot));
    }
    if alone.generation != other.generation {
        fields.push(format!(
            "row_generations {} vs {}",
            alone.generation, other.generation
        ));
    }
    if alone.query_length != other.query_length {
        fields.push(format!(
            "query_lengths {} vs {}",
            alone.query_length, other.query_length
        ));
    }
    if alone.cohort != other.cohort {
        fields.push(format!("live_rows {} vs {}", alone.cohort, other.cohort));
    }
    fields.join(", ")
}

fn differing_fields(alone: DrawKey, other: DrawKey) -> String {
    let mut fields = Vec::new();
    if alone.slot != other.slot {
        fields.push("slot");
    }
    if alone.generation != other.generation {
        fields.push("generation");
    }
    if alone.consumed != other.consumed {
        fields.push("consumed");
    }
    if alone.round != other.round {
        fields.push("round");
    }
    if alone.width != other.width {
        fields.push("width");
    }
    if fields.is_empty() {
        "none of slot/generation/consumed/round/width".to_string()
    } else {
        fields.join(", ")
    }
}

/// The simulator itself must be stable and must notice each key field; a test
/// that cannot tell a changed generation from an unchanged one proves nothing.
#[test]
fn the_simulator_is_deterministic_and_discriminating() {
    for scenario in SCENARIOS {
        let first = scan(scenario);
        let again = scan(scenario);
        assert_eq!(
            ids(&first.emitted),
            ids(&again.emitted),
            "{}: the same scenario must draw the same ids twice",
            scenario.name
        );
        assert_eq!(
            first.emitted.len(),
            COMPARED_POSITIONS,
            "{}: every scenario produces a comparison-length stream",
            scenario.name
        );
    }

    let base = DrawKey {
        seed: REQUEST_SEED,
        slot: 0,
        generation: 1,
        consumed: 0,
        round: 0,
        width: 1,
        position: 0,
    };
    let base_id = device_token(base.position, base);
    for (field, changed) in [
        (
            "generation",
            DrawKey {
                generation: 2,
                ..base
            },
        ),
        ("slot", DrawKey { slot: 3, ..base }),
        ("width", DrawKey { width: 2, ..base }),
    ] {
        assert_ne!(
            device_token(changed.position, changed),
            base_id,
            "a changed {field} at position 0 must move the modelled draw"
        );
    }
}

/// The seed is not what differs: the init-shaped graph stages the same
/// admission word for every scenario.
#[test]
fn the_staged_admission_seed_is_the_same_in_every_scenario() {
    let first = admission_seed(&SCENARIOS[0]);
    assert_eq!(
        first, REQUEST_SEED,
        "the init graph stages the request's own seed"
    );
    for scenario in &SCENARIOS[1..] {
        assert_eq!(
            admission_seed(scenario),
            first,
            "{}: the admission seed word moved between scenarios",
            scenario.name
        );
    }
}

/// The regression this ticket exists for. At the base, the packaged sampler's
/// draw key includes the slot, generation, consumed position, round and
/// verification width, so the same prompt and seed diverge as soon as the lane
/// is not alone at width one.
#[test]
#[ignore = "fails at the base: the staged per-row words move the modelled draw, so a fixed seed is not cohort-independent"]
fn a_fixed_seed_draws_the_same_ids_alone_and_beside_other_lanes() {
    let alone = scan(&SCENARIOS[0]);
    let mut divergences = Vec::new();
    for scenario in &SCENARIOS[1..] {
        let other = scan(scenario);
        let staged = alone
            .rows
            .iter()
            .zip(&other.rows)
            .enumerate()
            .find_map(|(round, (a, b))| {
                let difference = staged_difference(a, b);
                (!difference.is_empty()).then(|| format!("round {round}: {difference}"))
            });
        let position = (0..COMPARED_POSITIONS)
            .find(|&position| alone.emitted[position].id != other.emitted[position].id);
        if staged.is_none() && position.is_none() {
            continue;
        }
        divergences.push(format!(
            "scenario `{}`: staged {}; first differing token at position {}: alone_first drew {}, \
             but this scenario drew {}; key fields differing: {}",
            scenario.name,
            staged.unwrap_or_else(|| "words agree".to_string()),
            position.map_or(0, |p| p),
            position.map_or(alone.emitted[0].id, |p| alone.emitted[p].id),
            position.map_or(other.emitted[0].id, |p| other.emitted[p].id),
            position.map_or_else(
                || "none".to_string(),
                |p| differing_fields(alone.emitted[p].key, other.emitted[p].key)
            ),
        ));
    }
    assert!(
        divergences.is_empty(),
        "a fixed seed must draw the same ids alone and beside other lanes:\n{}",
        divergences.join("\n")
    );
}
