use super::*;
use ember_core::plan::{Allocation, BufferBinding, LoadPlan};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
/// `1056 x 65_536`: the packaged `cache.3.main_k_cache` capacity.
const PACKAGED_PLANE_BYTES: u64 = 69_206_016;
const SNAPSHOT_BASE: u64 = ember_core::cache::SNAPSHOT_BASE;
const SNAPSHOT_BYTES: u64 = ember_core::cache::SNAPSHOT_BYTES;

fn alloc(name: &str, va: u64, size: u64, declared: u64) -> Allocation {
    Allocation {
        name: name.to_string(),
        va,
        size,
        declared,
        storage: String::new(),
        extents: 0,
        stored: 0,
        arena: 0,
        memory: ember_core::Memory::Device,
    }
}

fn buf(name: &str, capacity: u64, shape: &[u64]) -> BufferBinding {
    BufferBinding {
        name: name.to_string(),
        capacity,
        dtype: "u8".to_string(),
        shape: shape.to_vec(),
        device: None,
        offset: None,
        arena_selector: None,
    }
}

/// A scheduler `page_tables` row. `capacity` is bytes, so derive it from the
/// int32 shape ([rows, entries-per-row]) instead of copying a byte count into
/// the fixture as if it were an entry count.
fn page_table(shape: &[u64]) -> BufferBinding {
    let entries: u64 = shape.iter().product();
    BufferBinding {
        dtype: "int32".to_string(),
        ..buf("page_tables", entries * 4, shape)
    }
}

fn selector_buf(name: &str, selector: &str, capacity: u64, shape: &[u64]) -> BufferBinding {
    BufferBinding {
        arena_selector: Some(selector.to_string()),
        ..buf(name, capacity, shape)
    }
}

fn plan(
    allocations: Vec<Allocation>,
    buffers: Vec<BufferBinding>,
    state_pool_bytes: u64,
) -> LoadPlan {
    LoadPlan {
        reservations: Vec::new(),
        allocations,
        model_bytes: 0,
        stored_bytes: 0,
        modules: 0,
        kernels: 0,
        graphs: 0,
        concurrency: 1,
        state_pool_bytes,
        scheduler_buffers: buffers.len(),
        buffers,
        violations: Vec::new(),
        notes: Vec::new(),
    }
}

#[test]
fn a_selector_only_packaged_plane_uses_the_selector_capacity() {
    let a = alloc("kv-3-key", SNAPSHOT_BASE, 0, 2 * MIB);
    let p = plan(
        vec![a.clone()],
        vec![
            selector_buf(
                "cache.3.main_k_cache",
                "kv-3-key",
                PACKAGED_PLANE_BYTES,
                &[1056, 65_536],
            ),
            page_table(&[16, 4096]),
        ],
        0,
    );
    assert_eq!(scheduler_plane_bytes(&p, &a), PACKAGED_PLANE_BYTES);

    let layout = declared_plane_layout(&p, 2 * GIB);
    assert_eq!(
        layout.declared.ranges,
        vec![(
            "kv-3-key".to_string(),
            SNAPSHOT_BASE,
            SNAPSHOT_BASE + PACKAGED_PLANE_BYTES
        )]
    );
    assert_eq!(layout.declared.mapped, 1);
    assert_eq!(layout.declared.pages, 1_056);
    assert_eq!(layout.declared.page_bytes, 65_536);

    let mut no_selector = p.clone();
    no_selector.buffers.retain(|b| b.arena_selector.is_none());
    let old = declared_plane_layout(&no_selector, 2 * GIB);
    assert_eq!(old.declared.pages, 32);
    assert_eq!(old.declared.page_bytes, 65_536);
}

/// A selector and a `cache.<alloc>` entry both exist: the selector supplies
/// the capacity. This fixture is deliberately separate from the real
/// selector-only packaged plan (which has no `cache.kv-3-key`).
#[test]
fn the_selector_wins_over_a_cache_name_entry() {
    let a = alloc("kv-3-key", SNAPSHOT_BASE, 0, 2 * MIB);
    let p = plan(
        vec![a.clone()],
        vec![
            selector_buf(
                "cache.3.main_k_cache",
                "kv-3-key",
                PACKAGED_PLANE_BYTES,
                &[1056, 65_536],
            ),
            buf("cache.kv-3-key", 2 * MIB, &[32, 65_536]),
            page_table(&[16, 4096]),
        ],
        0,
    );
    assert_eq!(scheduler_plane_bytes(&p, &a), PACKAGED_PLANE_BYTES);

    let layout = declared_plane_layout(&p, 2 * GIB);
    assert_eq!(layout.declared.bytes, PACKAGED_PLANE_BYTES);
    assert_eq!(layout.declared.pages, 1_056);
}

/// The selector geometry fixes the page width. At 131,072 B the
/// 69,206,016 B plane backs 528 pages; falling back to 65,536 advertises
/// 1,056 pages - more than the mapped range can hold at its real width.
#[test]
fn a_selector_linked_plane_takes_its_page_width_from_the_selector() {
    let a = alloc("kv-3-key", SNAPSHOT_BASE, 0, 2 * MIB);
    let p = plan(
        vec![a.clone()],
        vec![
            selector_buf(
                "cache.3.main_k_cache",
                "kv-3-key",
                PACKAGED_PLANE_BYTES,
                &[528, 131_072],
            ),
            page_table(&[16, 4096]),
        ],
        0,
    );
    assert_eq!(scheduler_page_width(&p, &a), 131_072);

    let layout = declared_plane_layout(&p, 2 * GIB);
    assert_eq!(layout.declared.page_bytes, 131_072);
    assert_eq!(layout.declared.pages, 528);
    assert!(
        layout.declared.pages * 131_072 <= layout.declared.bytes,
        "the advertised pages must fit the mapped bytes at the real width"
    );
}

/// The integrated packaged plan's exact geometry: BF16
/// `[8208, 128, 2, 256]`, capacity 1,075,838,976 B, page table int32
/// `[4, 16384]`. `shape.last()` is 256, a head_dim; `capacity / shape[0]`
/// is 131,072. The plane maps its full capacity and advertises 8,208 pages,
/// not the 4 MiB / 16,384 pages the head-dim rule produced.
#[test]
fn a_multidimensional_bf16_packaged_plane_uses_capacity_over_page_count() {
    let a = alloc("kv-3-key", SNAPSHOT_BASE, 0, 2 * MIB);
    let p = plan(
        vec![a.clone()],
        vec![
            selector_buf(
                "cache.3.main_k_cache",
                "kv-3-key",
                1_075_838_976,
                &[8208, 128, 2, 256],
            ),
            page_table(&[4, 16_384]),
        ],
        0,
    );
    assert_eq!(page_table_reach(&p), 16_384);
    assert_eq!(scheduler_page_width(&p, &a), 131_072);

    let layout = declared_plane_layout(&p, 2 * GIB);
    assert_eq!(layout.declared.bytes, 1_075_838_976);
    assert_eq!(layout.declared.pages, 8_208);
    assert_eq!(layout.declared.page_bytes, 131_072);
}

/// A shape without a usable page-count axis must not fall through to a
/// trailing head dimension. An inexact capacity rounds the width up, which
/// can only reduce the advertised page count.
#[test]
fn the_page_width_falls_back_when_the_scheduler_geometry_is_unusable() {
    let a = alloc("kv-edge", 0x1000, 0, 2 * MIB);

    let no_shape = plan(vec![a.clone()], vec![buf("cache.kv-edge", 4_096, &[])], 0);
    assert_eq!(scheduler_page_width(&no_shape, &a), MIN_PLANE_BYTES);

    let zero_pages = plan(
        vec![a.clone()],
        vec![buf("cache.kv-edge", 4_096, &[0, 256])],
        0,
    );
    assert_eq!(scheduler_page_width(&zero_pages, &a), MIN_PLANE_BYTES);

    let inexact = plan(
        vec![a.clone()],
        vec![buf("cache.kv-edge", 1_000_001, &[100, 256])],
        0,
    );
    assert_eq!(scheduler_page_width(&inexact, &a), 10_001);
}

/// The ignition shape links by buffer name, and the flattened scheduler
/// geometry gives the page width (131,072 B here, not the 65,536 B fallback).
#[test]
fn the_cache_name_fallback_sizes_an_ignition_plane() {
    let a = alloc("layer3.key", 0x1000, 0, 131_072);
    let p = plan(
        vec![a.clone()],
        vec![
            buf("cache.layer3.key", 4 * MIB, &[32, 131_072]),
            page_table(&[1, 2_048]),
        ],
        0,
    );
    assert_eq!(scheduler_plane_bytes(&p, &a), 4 * MIB);

    let layout = declared_plane_layout(&p, 2 * GIB);
    assert_eq!(layout.declared.mapped, 1);
    assert_eq!(layout.declared.bytes, 4 * MIB);
    assert_eq!(layout.declared.pages, 32);
    assert_eq!(layout.declared.page_bytes, 131_072);
}

/// The payload-2 adapter preserves a `kv-*` selector through the backing
/// conversion, so a package with runtime-sized KV allocations and **no**
/// `cache.kv-*` alias rows maps its full declared plane geometry.
///
/// The fixture is the two-rank `abi5-payload2-noalias-kv` package: one
/// `kv-0-key` allocation (`nbytes == 0`, 4 KiB in 32 pages of 128 B) and a
/// `[135, 512]` state pool. Its `cache.0.main_k_cache` row is the only
/// scheduler link. Before the fix the adapter turned the reference into
/// `Backing::Device{device: "kv-0-key", offset: 0}`, so
/// `arena_selector` was `None`, `scheduler_plane_bytes` returned 0 and
/// `declared_plane_layout` mapped only `continuations`.
#[test]
fn a_payload2_no_alias_kv_plane_maps_its_full_declared_geometry() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/packages/abi5-payload2-noalias-kv.safetensors"
    );
    let pkg = ember_core::Package::open(std::path::Path::new(path)).unwrap();
    let meta = pkg.metadata().unwrap();
    let dir = meta.directory().unwrap();
    let scheduler = dir.scheduler.as_ref().unwrap();
    assert!(
        !scheduler
            .buffers
            .iter()
            .any(|b| b.name.starts_with("cache.kv-")),
        "the fixture must not carry producer-side alias rows"
    );

    let plan = ember_core::LoadPlan::build(&dir).unwrap();
    let row = plan
        .buffers
        .iter()
        .find(|b| b.name == "cache.0.main_k_cache")
        .expect("KV scheduler row");
    assert_eq!(row.arena_selector.as_deref(), Some("kv-0-key"));
    assert_eq!(row.capacity, 4_096);
    assert_eq!(row.shape, vec![32, 128]);

    let pool = plan
        .buffers
        .iter()
        .find(|b| b.name == "state_pool")
        .expect("state pool scheduler row");
    assert_eq!(pool.capacity, 135 * 512);
    assert_eq!(pool.shape, vec![135, 512]);
    assert_eq!(plan.state_pool_bytes, 135 * 512);

    let layout = declared_plane_layout(&plan, 2 * GIB);
    assert_eq!(layout.declared.mapped, 2);
    assert_eq!(
        layout.declared.ranges,
        vec![
            ("kv-0-key".to_string(), 0x2000, 0x3000),
            ("continuations".to_string(), 0x3000, 0x3000 + 135 * 512),
        ]
    );
    assert_eq!(layout.declared.bytes, 4_096 + 135 * 512);
    assert_eq!(layout.declared.page_bytes, 128);
    assert_eq!(layout.declared.pages, 32);
}

/// `page_tables.capacity` is bytes; a request's reach is the row's last shape
/// axis. The fallback for an int32 table without a shape is `capacity / 4`,
/// never the raw byte capacity.
#[test]
fn the_page_table_reach_is_entries_not_byte_capacity() {
    let shaped = plan(Vec::new(), vec![page_table(&[16, 4_096])], 0);
    assert_eq!(shaped.buffers[0].capacity, 262_144);
    assert_eq!(page_table_reach(&shaped), 4_096);
    assert_eq!(page_table_total_entries(&shaped), 65_536);

    let mut unshaped = page_table(&[]);
    unshaped.capacity = 262_144;
    let unshaped = plan(Vec::new(), vec![unshaped], 0);
    assert_eq!(page_table_reach(&unshaped), 65_536);
    assert_eq!(page_table_total_entries(&unshaped), 65_536);
}

/// The reach bound must be entries x scheduler page width. This is a
/// selector-linked plane whose allocation `declared` is 2 MiB while the
/// scheduler page is 131,072 B, and the int32 page table is `[1, 8]`
/// (32 B, 8 entries in its one row). Using the byte capacity as a count
/// would map the full 4 MiB; the correct 8 x 131,072 = 1 MiB.
#[test]
fn the_page_table_reach_bounds_a_larger_scheduler_plane() {
    let a = alloc("kv-3-key", 0x1000, 0, 2 * MIB);
    let p = plan(
        vec![a.clone()],
        vec![
            selector_buf("cache.3.main_k_cache", "kv-3-key", 4 * MIB, &[32, 131_072]),
            page_table(&[1, 8]),
        ],
        0,
    );
    assert_eq!(page_table_reach(&p), 8);
    assert_eq!(page_table_total_entries(&p), 8);
    assert_eq!(kv_plane_bytes(&p, &a, 8, 2 * GIB), 8 * 131_072);

    let layout = declared_plane_layout(&p, 2 * GIB);
    assert_eq!(layout.declared.bytes, 8 * 131_072);
    assert_eq!(layout.declared.pages, 8);
    assert_eq!(layout.declared.page_bytes, 131_072);
}

/// The whole table, not one row, bounds a boot's mapped pool. A `[16, 8]`
/// int32 table holds 128 page ids; the scheduler plane declares 32 pages of
/// 131,072 B. The correct map is all 32 declared pages (4 MiB), not the
/// single row's 8 entries (1 MiB) and not the byte capacity as a count.
#[test]
fn the_whole_page_table_bounds_the_mapped_pool() {
    let a = alloc("kv-3-key", 0x1000, 0, 2 * MIB);
    let p = plan(
        vec![a.clone()],
        vec![
            selector_buf("cache.3.main_k_cache", "kv-3-key", 4 * MIB, &[32, 131_072]),
            page_table(&[16, 8]),
        ],
        0,
    );
    assert_eq!(page_table_reach(&p), 8);
    assert_eq!(page_table_total_entries(&p), 128);

    let layout = declared_plane_layout(&p, 2 * GIB);
    assert_eq!(layout.declared.bytes, 32 * 131_072);
    assert_eq!(layout.declared.pages, 32);
}

/// No scheduler entry is the only case that uses `declared`, and the ceiling
/// still caps it. A zero-capacity entry is no usable entry.
#[test]
fn a_plane_without_a_scheduler_entry_falls_back_to_declared_then_the_cap() {
    let a = alloc("kv-bare", 0x1000, 0, 2 * MIB);
    let p = plan(vec![a.clone()], vec![page_table(&[1, 8])], 0);
    assert_eq!(kv_plane_bytes(&p, &a, 8, MIB), MIB);
    assert_eq!(kv_plane_bytes(&p, &a, 8, 4 * MIB), 2 * MIB);

    let zero_entry = plan(vec![a.clone()], vec![buf("cache.kv-bare", 0, &[0])], 0);
    assert_eq!(kv_plane_bytes(&zero_entry, &a, 8, 4 * MIB), 2 * MIB);
}

/// `continuations` is the package's state pool: `state_pool` first, then
/// `state_pool_bytes`, never the KV-plane rule. It is mapped but contributes
/// no KV pages.
#[test]
fn continuations_is_sized_by_the_state_pool_not_the_kv_rule() {
    let a = alloc("continuations", 0x1000, 0, 2 * MIB);
    let p = plan(
        vec![a.clone()],
        vec![
            buf("state_pool", 16_473_128_895, &[135, 122_023_177]),
            buf("cache.continuations", 2 * MIB, &[32, 65_536]),
            page_table(&[16, 4096]),
        ],
        113_770_496,
    );
    assert_eq!(state_pool_bytes(&p), 16_473_128_895);

    let layout = declared_plane_layout(&p, 2 * GIB);
    assert_eq!(
        layout.declared.ranges,
        vec![("continuations".to_string(), 0x1000, 0x1000 + 16_473_128_895)]
    );
    assert_eq!(layout.declared.mapped, 1);
    assert_eq!(layout.declared.bytes, 16_473_128_895);
    assert_eq!(layout.declared.pages, 0);
    assert_eq!(layout.declared.page_bytes, 0);

    // With no `state_pool` buffer the scheduler's own byte count sizes it.
    let q = plan(vec![a.clone()], Vec::new(), 113_770_496);
    assert_eq!(state_pool_bytes(&q), 113_770_496);
}

fn ignition_plane_plan(n: u64) -> LoadPlan {
    const PLANE_BYTES: u64 = 2 * GIB;
    const STRIDE: u64 = 512 * MIB;
    let mut allocations = Vec::new();
    let mut buffers = Vec::new();
    for layer in 0..n {
        let name = format!("layer{layer}.key");
        allocations.push(alloc(&name, SNAPSHOT_BASE + layer * STRIDE, 0, 2 * MIB));
        buffers.push(BufferBinding {
            device: Some(name.clone()),
            ..buf(
                &format!("cache.{name}"),
                PLANE_BYTES,
                &[PLANE_BYTES / 65_536, 65_536],
            )
        });
    }
    allocations.push(alloc(
        "continuations",
        SNAPSHOT_BASE + n * STRIDE,
        0,
        2 * MIB,
    ));
    buffers.push(buf("state_pool", 4 * MIB, &[1, 4 * MIB]));
    buffers.push(page_table(&[1, 4096]));
    plan(allocations, buffers, 4 * MIB)
}

fn budget_plan() -> LoadPlan {
    plan(
        vec![
            alloc("kv-a", 0x1000, 0, 2 * MIB),
            alloc("kv-b", 0x200000, 0, 2 * MIB),
            alloc("continuations", 0x300000, 0, 2 * MIB),
        ],
        vec![
            buf("cache.kv-a", 3 * GIB, &[3 * GIB / 65_536, 65_536]),
            buf("cache.kv-b", 3 * GIB, &[3 * GIB / 65_536, 65_536]),
            buf("state_pool", 100 * MIB, &[1, 100]),
            page_table(&[16, 4096]),
        ],
        0,
    )
}

/// An explicit budget keeps its meaning even when the card looks empty: it is
/// the caller's number, never the free-memory probe's.
#[test]
fn an_explicit_budget_ignores_free_memory_entirely() {
    let p = budget_plan();
    let (cap, clamp) = capped_plane_bytes(&p, 2 * GIB, 600 * MIB, Some(0)).unwrap();
    assert_eq!(cap, 300 * MIB);
    assert_eq!(clamp, None);
}

/// The free-memory clamp must still clear the pools: its number is what is left
/// on the card, and the pools are already mapped there.
#[test]
fn a_clamp_that_only_covers_the_pools_is_refused() {
    let p = budget_plan();
    let reserve = reserved_pool_bytes_with_state(&p, state_pool_bytes(&p));
    // `free` is the clamp's input, and its margin is PLANE_FREE_MARGIN.
    let free = reserve + PLANE_FREE_MARGIN;
    let err = capped_plane_bytes(&p, 2 * GIB, 0, Some(free)).unwrap_err();
    assert!(
        err.to_string().contains("state and snapshot pools"),
        "{err}"
    );
}

#[test]
fn an_explicit_budget_smaller_than_the_pools_still_splits_kv() {
    let p = budget_plan();
    assert_eq!(
        reserved_pool_bytes_with_state(&p, state_pool_bytes(&p)),
        100 * MIB + 234 * MIB
    );

    // 600 MiB is less than the 334 MiB reserve + the rest, and still 300 MiB per
    // plane - the pools are not part of it.
    let (cap, clamp) = capped_plane_bytes(&p, 2 * GIB, 600 * MIB, None).unwrap();
    assert_eq!(cap, 300 * MIB);
    assert_eq!(clamp, None);
}

/// Same KV allowance, two accountings: an explicit 600 MiB *is* 600 MiB of KV,
/// while the clamp's number comes from free VRAM and must pay for the pools first.
#[test]
fn only_the_free_memory_clamp_is_charged_the_pools() {
    let p = ignition_plane_plan(4);
    let reserve = reserved_pool_bytes_with_state(&p, state_pool_bytes(&p));
    let explicit = capped_plane_bytes(&p, 2 * GIB, 600 * MIB, None).unwrap().0;
    assert_eq!(explicit, 150 * MIB);

    // A card that reports "pools + 600 MiB + margin" free. The clamp's number is
    // the pools plus 600 MiB, and subtracting them leaves the same 600 MiB of KV.
    // Without the subtraction the clamp would hand the planes 838 MiB / 4.
    let free = reserve + 600 * MIB + PLANE_FREE_MARGIN + 1;
    let (clamped, clamp) = capped_plane_bytes(&p, 2 * GIB, 0, Some(free)).unwrap();
    assert!(clamp.is_some(), "the clamp must fire");
    assert_eq!(clamped, explicit);
}

#[test]
fn an_explicit_budget_never_maps_a_declared_plane_twice() {
    let p = ignition_plane_plan(4);
    let layout = declared_plane_layout(&p, 600 * MIB);
    let declared = &layout.declared;
    assert!(declared.mapped >= 5, "4 KV planes + continuations");

    let declared_vas: Vec<u64> = layout
        .entries
        .iter()
        .filter(|e| e.maps)
        .map(|e| e.va)
        .collect();
    let region = region_planes(&p);
    assert!(!region.is_empty(), "the region mapper has a plane set here");
    for (va, _) in &region {
        assert!(
            declared_vas.contains(va),
            "the region mapper would remap {va:#x}, which the declared mapper mapped"
        );
    }
    assert!(
        !explicit_region_mapper_runs(Some(declared)),
        "these virtual addresses must have exactly one mapper"
    );
    // A boot with no declared-plane mapper (a VMM trace or the reference layout)
    // still places its region.
    assert!(explicit_region_mapper_runs(None));
}

/// The pages a request may name come from the same mapping: the narrowest plane's
/// count, at that plane's width. A boot that backs no pages bounds nothing.
#[test]
fn the_backed_pages_are_the_narrowest_mapped_plane() {
    let p = ignition_plane_plan(2);
    let layout = declared_plane_layout(&p, 3 * MIB);
    let backed = layout.declared.backed().expect("two mapped planes");
    assert_eq!(backed.pages, 48, "3 MiB / 65,536 B");
    assert_eq!(backed.page_bytes, 65_536);

    // A layout that mapped nothing has nothing to bound against.
    assert_eq!(Declared::default().backed(), None);
}

/// A page table of any four-byte dtype is entries, not one big page: a `uint32`
/// declaration used to fall out of the `"int32"` comparison and make the package
/// a one-page server.
#[test]
fn a_uint32_page_table_sized_table_is_entries_not_one_page() {
    let mut table = page_table(&[]);
    table.dtype = "uint32".to_string();
    table.capacity = 262_144;
    let p = plan(Vec::new(), vec![table], 0);
    assert_eq!(page_table_reach(&p), 65_536);

    // A dtype outside the page-id contract is still one entry, never `capacity`.
    let mut odd = page_table(&[]);
    odd.dtype = "uint8".to_string();
    odd.capacity = 262_144;
    let p = plan(Vec::new(), vec![odd], 0);
    assert_eq!(page_table_reach(&p), 1);
}

/// `reach * page_bytes` is package-controlled on both sides. In a release build a
/// wrapping product maps *fewer* bytes than the request can address; the
/// saturating product keeps the map at the ceiling.
#[test]
fn a_hostile_page_table_reach_saturates_instead_of_wrapping() {
    let a = alloc("kv-wide", 0x1000, 0, 2 * MIB);
    // The scheduler entry says 2^40 pages of 128 KiB (2^57 B), and the page
    // table's row declares 2^63 entries: 2^63 * 2^17 = 2^80 wraps to 0 in u64.
    let p = plan(
        vec![a.clone()],
        vec![
            buf("cache.kv-wide", (1 << 40) * 131_072, &[1 << 40, 131_072]),
            page_table(&[1, 4096]),
        ],
        0,
    );
    assert_eq!(scheduler_page_width(&p, &a), 131_072);
    assert_eq!(kv_plane_bytes(&p, &a, 1 << 63, 4 * GIB), 4 * GIB);
}

/// With no budget the default ceiling stands unless free memory clamps it;
/// the clamp then splits what is left after the pools.
#[test]
fn the_no_budget_path_defaults_and_then_clamps_from_free_memory() {
    let p = budget_plan();
    assert_eq!(
        capped_plane_bytes(&p, 2 * GIB, 0, None).unwrap(),
        (2 * GIB, None)
    );

    let natural = natural_plane_bytes_with_state(&p, 2 * GIB, state_pool_bytes(&p));
    // Both 3 GiB scheduler planes are page-width-uniform, so the whole
    // 2 GiB per-plane ceiling maps (32,768 pages x 65,536 B each); the
    // state pool contributes its actual 100 MiB.
    assert_eq!(natural, 2 * 2 * GIB + 100 * MIB);
    assert_eq!(
        capped_plane_bytes(&p, 2 * GIB, 0, Some(natural + 2 * GIB)).unwrap(),
        (2 * GIB, None)
    );

    let free = 2 * GIB + 534 * MIB;
    let (cap, clamp) = capped_plane_bytes(&p, 2 * GIB, 0, Some(free)).unwrap();
    assert_eq!(clamp, Some((534 * MIB, natural)));
    assert_eq!(cap, 100 * MIB);
}

/// The mapped range list is the mapping, in plan order: zero-size and covered
/// planes contribute nothing and are counted as covered instead.
#[test]
fn the_mapped_ranges_are_exactly_the_ranges_mapped() {
    let p = plan(
        vec![
            alloc("kv-live", 0x1000, 0, 65_536),
            alloc("kv-empty", 0x200000, 0, 0),
            alloc("kv-covered", 0x300000, 0, 65_536),
            alloc("weights", 0x280000, 0x400000, 0x400000),
            alloc("continuations", 0x700000, 0, 2 * MIB),
        ],
        vec![
            buf("cache.kv-live", MIB, &[16, 65_536]),
            buf("cache.kv-covered", MIB, &[16, 65_536]),
            buf("state_pool", 512 * 1024, &[1, 8]),
            page_table(&[1, 16]),
        ],
        0,
    );
    let layout = declared_plane_layout(&p, 2 * GIB);
    assert_eq!(
        layout.declared.ranges,
        vec![
            ("kv-live".to_string(), 0x1000, 0x1000 + MIB),
            ("continuations".to_string(), 0x700000, 0x700000 + 512 * 1024),
        ]
    );
    assert_eq!(layout.declared.mapped, 2);
    assert_eq!(layout.declared.covered, 1);
    assert_eq!(layout.declared.bytes, MIB + 512 * 1024);
    // The small state pool is not a KV plane and must not lower the page count.
    assert_eq!(layout.declared.pages, 16);
    assert_eq!(layout.declared.page_bytes, 65_536);

    let empty = layout
        .entries
        .iter()
        .find(|e| e.name == "kv-empty")
        .unwrap();
    assert_eq!((empty.size, empty.maps), (0, false));
    let covered = layout
        .entries
        .iter()
        .find(|e| e.name == "kv-covered")
        .unwrap();
    assert_eq!((covered.size, covered.maps), (MIB, false));
}

/// The narrowest mapped plane is the advertised page count, and the page width
/// comes from that plane's scheduler shape.
#[test]
fn the_narrowest_mapped_plane_sets_the_advertised_page_count() {
    let p = plan(
        vec![
            alloc("layer1.key", 0x1000, 0, 131_072),
            alloc("layer2.key", 0x200000, 0, 131_072),
        ],
        vec![
            buf("cache.layer1.key", 4 * MIB, &[32, 131_072]),
            buf("cache.layer2.key", 3 * MIB, &[24, 131_072]),
            page_table(&[1, 64]),
        ],
        0,
    );
    let layout = declared_plane_layout(&p, 2 * GIB);
    assert_eq!(layout.declared.pages, 24);
    assert_eq!(layout.declared.page_bytes, 131_072);
}

#[test]
fn a_plane_at_the_snapshot_base_suppresses_the_pool_and_names_itself() {
    let a = alloc("kv-3-key", SNAPSHOT_BASE, 0, 2 * MIB);
    let p = plan(
        vec![a],
        vec![
            selector_buf(
                "cache.3.main_k_cache",
                "kv-3-key",
                PACKAGED_PLANE_BYTES,
                &[1056, 65_536],
            ),
            page_table(&[16, 4096]),
        ],
        0,
    );
    let layout = declared_plane_layout(&p, 2 * GIB);
    assert_eq!(
        snapshot_pool_decision(&p, &layout.declared.ranges, SNAPSHOT_BASE, SNAPSHOT_BYTES),
        SnapshotPool::Overlaps {
            name: "kv-3-key".to_string(),
            start: SNAPSHOT_BASE,
            end: SNAPSHOT_BASE + PACKAGED_PLANE_BYTES,
        }
    );
}

/// A range that merely crosses the base is also an overlap.
#[test]
fn a_range_intersecting_the_snapshot_pool_suppresses_it() {
    let p = plan(Vec::new(), Vec::new(), 0);
    let ranges = vec![(
        "kv-before".to_string(),
        SNAPSHOT_BASE - MIB,
        SNAPSHOT_BASE + MIB,
    )];
    assert_eq!(
        snapshot_pool_decision(&p, &ranges, SNAPSHOT_BASE, SNAPSHOT_BYTES),
        SnapshotPool::Overlaps {
            name: "kv-before".to_string(),
            start: SNAPSHOT_BASE - MIB,
            end: SNAPSHOT_BASE + MIB,
        }
    );
}

/// The ignition shape's `continuations` sits at the base: recognized through
/// `state_pool_bytes` even though the manifest extent is 0.
#[test]
fn continuations_covering_the_snapshot_base_is_recognized() {
    let p = plan(
        vec![alloc("continuations", SNAPSHOT_BASE, 0, 2 * MIB)],
        Vec::new(),
        5_452_595_200,
    );
    assert_eq!(
        snapshot_pool_decision(&p, &[], SNAPSHOT_BASE, SNAPSHOT_BYTES),
        SnapshotPool::Covered
    );
}

/// Nothing owns the base: map the pool, with its size raised by the package's
/// `state_pool_bytes` (and by an explicit diagnostic floor).
#[test]
fn an_uncovered_snapshot_base_still_maps_the_pool() {
    let p = plan(Vec::new(), Vec::new(), 0);
    let ranges = vec![("kv-elsewhere".to_string(), 0x1000, 0x1000 + MIB)];
    assert_eq!(
        snapshot_pool_decision(&p, &ranges, SNAPSHOT_BASE, SNAPSHOT_BYTES),
        SnapshotPool::Map {
            bytes: SNAPSHOT_BYTES
        }
    );

    let p = plan(Vec::new(), Vec::new(), 2 * SNAPSHOT_BYTES);
    assert_eq!(
        snapshot_pool_decision(&p, &[], SNAPSHOT_BASE, SNAPSHOT_BYTES),
        SnapshotPool::Map {
            bytes: 2 * SNAPSHOT_BYTES
        }
    );
    assert_eq!(
        snapshot_pool_decision(&p, &[], SNAPSHOT_BASE, 3 * SNAPSHOT_BYTES),
        SnapshotPool::Map {
            bytes: 3 * SNAPSHOT_BYTES
        }
    );
}

#[test]
fn snapshot_aliases_cover_every_row_without_extra_physical_storage() {
    const ROW: u64 = 122_023_177;
    const UNIT: u64 = 131_072;
    const PAGES: u64 = 4_096;
    const ROWS: u64 = 34;
    const EXECUTION: u64 = 2;
    const ALIGN: u64 = 2 * MIB;
    let mut allocations = Vec::new();
    let mut buffers = Vec::new();
    for layer in 0..12 {
        let name = format!("kv-{layer}");
        allocations.push(alloc(&name, 0x100000 + layer * GIB, 0, 2 * MIB));
        buffers.push(buf(&format!("cache.{name}"), PAGES * UNIT, &[PAGES, UNIT]));
    }
    allocations.push(alloc("continuations", 0x900000000, 0, 2 * MIB));
    buffers.push(buf("state_pool", 135 * ROW, &[135, ROW]));
    buffers.push(page_table(&[4, PAGES]));
    let mut p = plan(allocations, buffers, ROW);
    p.concurrency = 16;
    let dedicated = declared_plane_layout(&p, 2 * GIB);
    assert_eq!(dedicated.declared.pages, PAGES);
    let shared = shared_cache_layout(&p, &dedicated, EXECUTION, ROWS, ALIGN)
        .expect("the official-shaped KV pool covers all 32 snapshots");
    assert_eq!(shared.aliases.len(), 32);
    assert!(shared
        .aliases
        .iter()
        .all(|r| !r.is_empty() && r.end <= PAGES as u32));
    assert_eq!(
        shared.fixed_bytes,
        (EXECUTION * ROW).div_ceil(ALIGN) * ALIGN
    );
    assert_eq!(shared.row_end, (ROWS * ROW).div_ceil(ALIGN) * ALIGN);

    let physical = shared.fixed_bytes + shared.chunks.iter().map(|c| c.bytes).sum::<u64>();
    assert_eq!(physical, shared.fixed_bytes + 12 * PAGES * UNIT);
    assert!(physical < ROWS * ROW + 12 * PAGES * UNIT);
    for plane in 0..12 {
        let mut chunks: Vec<_> = shared.chunks.iter().filter(|c| c.plane == plane).collect();
        chunks.sort_by_key(|c| c.offset);
        let mut end = 0;
        for chunk in chunks {
            assert_eq!(
                chunk.offset, end,
                "plane {plane} has a hole or overlapping mapping"
            );
            assert!(chunk.row_offset + chunk.row_bytes <= shared.row_end);
            end += chunk.bytes;
        }
        assert_eq!(end, PAGES * UNIT);
    }
    // Every row's conflict interval describes exactly the page ids touched
    // by its aliased chunks (a conservative superset at partial pages).
    for (snapshot, range) in shared.aliases.iter().enumerate() {
        let start = (snapshot as u64 + EXECUTION) * ROW;
        let end = start + ROW;
        for chunk in &shared.chunks {
            let lo = start.max(chunk.row_offset);
            let hi = end.min(chunk.row_offset + chunk.row_bytes);
            if lo < hi {
                let first = (chunk.offset + lo - chunk.row_offset) / UNIT;
                let last = (chunk.offset + hi - chunk.row_offset)
                    .div_ceil(UNIT)
                    .min(PAGES);
                assert!(range.start as u64 <= first && range.end as u64 >= last);
            }
        }
    }
    let batched = shared_cache_layout(&p, &dedicated, 9, 41, ALIGN)
        .expect("eight live lanes plus 32 snapshots retain their row ids");
    assert_eq!(batched.fixed_bytes, (9 * ROW).div_ceil(ALIGN) * ALIGN);
    assert_eq!(batched.aliases.len(), 32);
    assert!(batched.fixed_bytes > shared.fixed_bytes);
}

/// A ring request larger than the KV aliases can lend is clipped to whole
/// backed rows; it never emits a partially backed snapshot row. The old
/// behaviour refused the whole shared layout (and mapped the full state
/// pool), which discarded every row the pool could have backed.
#[test]
fn a_kv_short_ring_is_clipped_to_whole_backed_rows() {
    let p = plan(
        vec![
            alloc("kv-small", 0x100000, 0, 2 * MIB),
            alloc("continuations", 0x900000000, 0, 2 * MIB),
        ],
        vec![
            buf("cache.kv-small", 4 * MIB, &[64, 65_536]),
            buf("state_pool", 64 * MIB, &[64, MIB]),
            page_table(&[1, 64]),
        ],
        MIB,
    );
    let dedicated = declared_plane_layout(&p, 2 * GIB);
    // 2 execution rows (2 MiB) + the 4 MiB KV plane = six 1 MiB rows;
    // the requested 64-row ring is clipped to the four snapshot rows the
    // 4 MiB alias window can back.
    let shared = shared_cache_layout(&p, &dedicated, 2, 64, 2 * MIB)
        .expect("the KV plane backs a smaller whole-row ring");
    assert_eq!(shared.rows, 6);
    assert_eq!(shared.aliases.len(), 4);
    assert!(shared.aliases.iter().all(|range| !range.is_empty()));
    assert!(shared.row_end <= shared.fixed_bytes + 4 * MIB);
    let execution_only = shared_cache_layout(&p, &dedicated, 2, 2, 2 * MIB)
        .expect("execution rows alone need no aliasable row");
    assert_eq!(execution_only.rows, 2);
    assert!(execution_only.aliases.is_empty());
    // A malformed declaration asking for an enormous ring is bounded
    // arithmetically: no row-by-row walk, and the same six whole rows.
    let huge = shared_cache_layout(&p, &dedicated, 2, u64::MAX, 2 * MIB)
        .expect("the pool/alias bounds clip even an absurd declaration");
    assert_eq!(huge.rows, 6);
    assert_eq!(huge.aliases.len(), 4);
}

#[test]
fn qwen35_declared_ring_is_clipped_to_the_kv_aliases() {
    const ROW: u64 = 122_023_177;
    const UNIT: u64 = 131_072;
    const PAGES: u64 = 8_208;
    const PLANES: u64 = 12;
    let mut allocations = Vec::new();
    let mut buffers = Vec::new();
    for layer in 0..PLANES {
        let name = format!("kv-{layer}");
        allocations.push(alloc(&name, 0x100000 + layer * GIB, 0, 2 * MIB));
        buffers.push(buf(&format!("cache.{name}"), PAGES * UNIT, &[PAGES, UNIT]));
    }
    allocations.push(alloc("continuations", 0x900000000, 0, 2 * MIB));
    buffers.push(buf("state_pool", 135 * ROW, &[135, ROW]));
    buffers.push(page_table(&[16, PAGES]));
    let mut p = plan(allocations, buffers, 117_993_200);
    p.concurrency = 4;
    let dedicated = declared_plane_layout(&p, 2 * GIB);
    assert_eq!(dedicated.declared.pages, PAGES);

    // Exact acceptance boot: rows 0..=118, live row 1, snapshot ring
    // 2..=118. The 117 declared snapshots need 14.28 GB of mutable rows
    // but the twelve 131,072 B planes hold only 12.91 GB. The layout keeps
    // the 105 whole rows those planes can back instead of refusing all of
    // them; 107 total rows is 2 + 105.
    let snapshot_bytes = 117 * ROW;
    let kv_bytes = PLANES * PAGES * UNIT;
    assert_eq!(snapshot_bytes, 14_276_711_709);
    assert_eq!(kv_bytes, 12_910_067_712);
    assert!(snapshot_bytes > kv_bytes);
    let shared = shared_cache_layout(&p, &dedicated, 2, 119, 2 * MIB)
        .expect("the KV planes back a clipped ring");
    assert_eq!(shared.rows, 107);
    assert_eq!(shared.aliases.len(), 105);
    assert!(shared.aliases.iter().all(|range| !range.is_empty()));

    // Max-batch adds dedicated live rows but does not change the alias
    // budget: nine total rows still leave 105 snapshot rows, all backed.
    assert!(114 * ROW > kv_bytes);
    let batched = shared_cache_layout(&p, &dedicated, 9, 119, 2 * MIB)
        .expect("the same alias budget backs 105 snapshot rows above row 9");
    assert_eq!(batched.rows, 114);
    assert_eq!(batched.aliases.len(), 105);
}

#[test]
fn qwen35_official_32_snapshots_fit_single_and_max_batch() {
    const ROW: u64 = 122_023_177;
    const UNIT: u64 = 131_072;
    const PAGES: u64 = 8_208;
    const PLANES: u64 = 12;
    let mut allocations = Vec::new();
    let mut buffers = Vec::new();
    for layer in 0..PLANES {
        let name = format!("kv-{layer}");
        allocations.push(alloc(&name, 0x100000 + layer * GIB, 0, 2 * MIB));
        buffers.push(buf(&format!("cache.{name}"), PAGES * UNIT, &[PAGES, UNIT]));
    }
    allocations.push(alloc("continuations", 0x900000000, 0, 2 * MIB));
    buffers.push(buf("state_pool", 135 * ROW, &[135, ROW]));
    buffers.push(page_table(&[16, PAGES]));
    let mut p = plan(allocations, buffers, 117_993_200);
    p.concurrency = 4;
    let dedicated = declared_plane_layout(&p, 2 * GIB);
    for (execution, rows) in [(3, 35), (9, 41)] {
        let shared = shared_cache_layout(&p, &dedicated, execution, rows, 2 * MIB)
            .expect("32 official snapshots fit the exact KV geometry");
        assert_eq!(shared.rows, rows);
        assert_eq!(shared.aliases.len(), 32);
        assert_eq!(
            shared.fixed_bytes,
            (execution * ROW).div_ceil(2 * MIB) * (2 * MIB)
        );
        assert!(shared
            .aliases
            .iter()
            .all(|r| !r.is_empty() && r.end <= PAGES as u32));
        let physical = shared.fixed_bytes + shared.chunks.iter().map(|c| c.bytes).sum::<u64>();
        assert_eq!(physical, shared.fixed_bytes + PLANES * PAGES * UNIT);
    }
}

/// The DSV41 shape: eight KV planes with mixed page widths and an 8 GiB
/// budget. `--cache-gib 8` is a *total* KV budget; a logical page costs the
/// sum of the plane widths (113,920 B here), so the boot backs
/// 8 GiB / 113,920 = 75,403 pages **in every plane**. The old equal-byte
/// split charged 1 GiB to each plane and made the 36,864 B plane the
/// limiter; the old per-row reach capped the whole boot at 8,192 pages.
/// 75,403 pages is 9,651,584 tokens, and 32 concurrent 129,280-token
/// requests need only 32,320 pages.
#[test]
fn a_mixed_width_pool_backs_the_whole_budget() {
    let widths = [
        18_432u64, 4_352, 18_432, 4_352, 18_432, 4_352, 36_864, 8_704,
    ];
    let page_bytes: u64 = widths.iter().sum();
    assert_eq!(page_bytes, 113_920);
    let declared_pages = 895_973u64;
    let mut allocations = Vec::new();
    let mut buffers = Vec::new();
    for (i, width) in widths.iter().enumerate() {
        let name = format!("kv-{i}");
        allocations.push(alloc(&name, 0x1000 + i as u64 * 0x200000, 0, 2 * MIB));
        buffers.push(selector_buf(
            &format!("cache.{i}"),
            &name,
            declared_pages * width,
            &[declared_pages, *width],
        ));
    }
    buffers.push(page_table(&[32, 8_192]));
    let p = plan(allocations, buffers, 0);

    let layout = declared_plane_layout(&p, GIB);
    assert_eq!(layout.declared.mapped, 8);
    assert_eq!(layout.declared.pages, 75_403);
    assert_eq!(layout.declared.bytes, 75_403 * page_bytes);
    assert_eq!(8 * GIB - layout.declared.bytes, 24_832);
    // The table's 262,144 ids and every plane's 895,973-page declaration
    // are both above the budget's page count.
    assert_eq!(page_table_total_entries(&p), 262_144);
}

/// DSV41's declared 256-row ring is backed in full at both execution
/// geometries. Its 8 GiB pool holds 75,403 pages and only the 36,864 B
/// plane is alias-eligible at the 2 MiB mapping granularity, so the whole
/// alias budget is 75,403 * 36,864 B = 2.78 GB: 913 whole state rows. The
/// declared 192/256 rows are far below that, so the runtime's old 32-row
/// constant was discarding 160-224 rows the device can back.
#[test]
fn dsv41_declared_ring_is_fully_backed_at_eight_gib() {
    const ROW: u64 = 3_043_840;
    const ROWS: u64 = 513;
    const PAGES: u64 = 895_973;
    const ALIGN: u64 = 2 * MIB;
    let widths = [
        18_432u64, 4_352, 18_432, 4_352, 18_432, 4_352, 36_864, 8_704,
    ];
    let mut allocations = Vec::new();
    let mut buffers = Vec::new();
    for (i, width) in widths.iter().enumerate() {
        let name = format!("kv-{i}");
        allocations.push(alloc(&name, 0x1000 + i as u64 * 0x200000, 0, ALIGN));
        buffers.push(selector_buf(
            &format!("cache.{i}"),
            &name,
            PAGES * width,
            &[PAGES, *width],
        ));
    }
    allocations.push(alloc("continuations", 0x900000000, 0, ALIGN));
    buffers.push(buf("state_pool", ROWS * ROW, &[ROWS, ROW]));
    buffers.push(page_table(&[32, 8_192]));
    let p = plan(allocations, buffers, ROWS * ROW);
    let dedicated = declared_plane_layout(&p, GIB);
    assert_eq!(dedicated.declared.pages, 75_403);

    // Dense batch 32: rows 0..=256, ring 65..=256 (192 declared rows).
    let dense = shared_cache_layout(&p, &dedicated, 65, 257, ALIGN)
        .expect("the declared dense ring fits");
    assert_eq!(dense.rows, 257);
    assert_eq!(dense.aliases.len(), 192);

    // ABI-6 batch 32: rows 0..=512, ring 257..=512 (256 declared rows).
    let abi6 = shared_cache_layout(&p, &dedicated, 257, 513, ALIGN)
        .expect("the declared ABI-6 ring fits");
    assert_eq!(abi6.rows, 513);
    assert_eq!(abi6.aliases.len(), 256);
    assert!(abi6.aliases.iter().all(|range| !range.is_empty()));
    // The last row ends inside the aligned state-pool extent: the pool is
    // 513 * 3,043,840 B, and its rows round up to 745 * 2 MiB, which is
    // also `row_end`. The sub-granule tail is reserved address space, not
    // another allocation (all placements are 2 MiB-aligned).
    let pool_bytes = ROWS * ROW;
    assert_eq!(pool_bytes, 1_561_489_920);
    assert_eq!(abi6.row_end, pool_bytes.div_ceil(ALIGN) * ALIGN);
    assert_eq!(abi6.row_end, 1_562_378_240);
    assert!(abi6.row_end - pool_bytes < ALIGN);
    // The alias planes alone back 2,779,656,192 B / 3,043,840 B = 913
    // whole rows on the official (unrounded) page count; Ember's
    // `shared_page_count` rounds the 75,403 pages to 73,728, so their
    // contribution is 892 rows. The clip's total also counts the aligned
    // execution block: 1,150 rows here, i.e. 893 ring rows at ABI-6.
    assert_eq!(75_403u64 * 36_864, 2_779_656_192u64);
    assert_eq!(2_779_656_192u64 / ROW, 913);
    assert_eq!(73_728u64 * 36_864 / ROW, 892);
    // 784,334,848 (fixed) + 73,728 * 36,864 = 3,502,243,840; the clip's
    // arithmetic bound is that / 3,043,840 = 1,150 rows.
    assert_eq!(3_502_243_840u64 / ROW, 1_150);
}

/// The P21 page-64 package's planes do not share one page width: twelve
/// sliding layers use 32,768 B pages, three full-attention layers 65,536 B.
/// The boot's cap is split proportionally by page width, so every plane
/// maps 14,233 pages (not the wide plane's 8,540): a page id must mean one
/// page in every plane. 14,233 * 65,536 is not a 2 MiB multiple. The shared
/// ring must still lend one page index from every plane: round the count
/// down to 14,208 and alias exactly that many pages, instead of disabling
/// the ring (0 rows).
#[test]
fn mixed_page_width_planes_share_one_page_index_for_the_snapshot_ring() {
    const ROW: u64 = 122_023_177;
    const ALIGN: u64 = 2 * MIB;
    const SLIDING_PAGES: u64 = 16_448;
    const SLIDING_UNIT: u64 = 32_768;
    const FULL_PAGES: u64 = 16_416;
    const FULL_UNIT: u64 = 65_536;
    let mut allocations = Vec::new();
    let mut buffers = Vec::new();
    for layer in 0..15u64 {
        let full = matches!(layer, 4 | 9 | 14);
        let (pages, unit) = if full {
            (FULL_PAGES, FULL_UNIT)
        } else {
            (SLIDING_PAGES, SLIDING_UNIT)
        };
        for kind in ["key", "value"] {
            let name = format!("kv-{layer}-{kind}");
            allocations.push(alloc(
                &name,
                0x88000000000 + allocations.len() as u64 * GIB,
                0,
                2 * MIB,
            ));
            buffers.push(selector_buf(
                &format!("cache.{layer}.main_{}_cache", &kind[..1]),
                &name,
                pages * unit,
                &[pages, 64, 1, unit / 512],
            ));
        }
    }
    allocations.push(alloc("continuations", 0x8A000000000, 0, 2 * MIB));
    buffers.push(buf("state_pool", 135 * ROW, &[135, ROW]));
    buffers.push(page_table(&[8, 16_384]));
    let mut p = plan(allocations, buffers, 119_514_760);
    p.concurrency = 8;

    // First-attempt cap on this card: (17.80 GiB - 17 execution rows *
    // 122,023,177 B - 234 MiB snapshot pool) / 30 planes = 559,701,906 B.
    // The page-width-proportional split charges the 30-plane page cost
    // (24 * 32,768 + 6 * 65,536) and backs the same 14,233 pages in every
    // plane; the old equal-byte split was limited by the 65,536 B planes
    // to 8,540.
    let dedicated = declared_plane_layout(&p, 559_701_906);
    assert_eq!(dedicated.declared.pages, 14_233);

    let shared = shared_cache_layout(&p, &dedicated, 17, 49, ALIGN)
        .expect("mixed page widths still lend one page index to the ring");
    assert_eq!(shared.aliases.len(), 32);
    // 14,233 pages is not a 2 MiB boundary in every plane; the common count
    // rounds down to 14,208, so no alias may name a page past it.
    assert!(shared
        .aliases
        .iter()
        .all(|r| !r.is_empty() && r.end <= 14_208));
    let physical = shared.fixed_bytes + shared.chunks.iter().map(|c| c.bytes).sum::<u64>();
    assert_eq!(
        physical,
        shared.fixed_bytes + 24 * 14_208 * SLIDING_UNIT + 6 * 14_208 * FULL_UNIT
    );
}

/// The 12B's state pool is tiny (no recurrent state), so `alias_plane`
/// rejects its 131,072 B full-attention planes: they back no snapshot row
/// and stay dedicated. Their clamped extent is 89,391,104 B - not a mapping
/// granularity multiple - and `cuMemMap` refuses such an extent with
/// CUDA_ERROR_NOT_SUPPORTED (measured at kv-5-key). A dedicated plane must
/// map the page ids the ring can name (`pages * unit`), not the clamp.
#[test]
fn a_dedicated_plane_maps_whole_pages_not_its_unaligned_extent() {
    const ALIGN: u64 = 2 * MIB;
    const CAP: u64 = 89_478_485;
    const SLIDING_UNIT: u64 = 524_288;
    const FULL_UNIT: u64 = 131_072;
    const SLIDING_PAGES: u64 = 170;
    const FULL_PAGES: u64 = 682;
    let mut allocations = Vec::new();
    let mut buffers = Vec::new();
    for layer in 0..48u64 {
        let (unit, pages) = if matches!(layer % 6, 5) {
            (FULL_UNIT, FULL_PAGES)
        } else {
            (SLIDING_UNIT, SLIDING_PAGES)
        };
        let name = format!("kv-{layer}-key");
        allocations.push(alloc(
            &name,
            0x88000000000 + layer * (4 * GIB + 4 * MIB),
            0,
            ALIGN,
        ));
        buffers.push(selector_buf(
            &format!("cache.{name}"),
            &name,
            pages * unit,
            &[pages, unit],
        ));
    }
    allocations.push(alloc("continuations", 0x8e000000000, 0, ALIGN));
    buffers.push(buf("state_pool", 4 * 4096, &[4, 4096]));
    buffers.push(page_table(&[4, 1024]));
    let mut p = plan(allocations, buffers, 4 * 4096);
    p.concurrency = 4;
    let dedicated = declared_plane_layout(&p, CAP);
    // The narrow planes are capped below their scheduler capacity, so the
    // shared count rounds down to a whole granularity in every plane.
    let shared = shared_cache_layout(&p, &dedicated, 2, 4, ALIGN)
        .expect("a tiny state pool still serves a shared layout");
    assert!(!shared.chunks.is_empty());
    for chunk in &shared.chunks {
        assert_eq!(
            chunk.bytes % ALIGN,
            0,
            "chunk maps {} B, not a {ALIGN}-B multiple",
            chunk.bytes
        );
        assert!(chunk.bytes <= CAP, "chunk maps past the clamped plane");
    }
    for layer in (5..48).step_by(6) {
        let chunks: Vec<_> = shared.chunks.iter().filter(|c| c.plane == layer).collect();
        assert_eq!(chunks.len(), 1, "full-attention plane {layer} is dedicated");
        assert_eq!(
            chunks[0].bytes,
            shared.pages * FULL_UNIT,
            "plane {layer} backs the ring's page ids, not the clamp"
        );
    }
}

#[test]
fn automatic_sizing_charges_only_fixed_rows_for_a_shared_candidate() {
    let p = ignition_plane_plan(4);
    let fixed = 4 * MIB;
    let free = reserved_pool_bytes_with_state(&p, fixed) + 600 * MIB + PLANE_FREE_MARGIN + 1;
    let (shared_cap, clamp) =
        capped_plane_bytes_with_state(&p, 2 * GIB, 0, Some(free), fixed).unwrap();
    assert!(clamp.is_some());
    assert_eq!(shared_cap, 150 * MIB);
    let full_free = reserved_pool_bytes_with_state(&p, state_pool_bytes(&p))
        + 600 * MIB
        + PLANE_FREE_MARGIN
        + 1;
    assert_eq!(
        capped_plane_bytes(&p, 2 * GIB, 0, Some(full_free))
            .unwrap()
            .0,
        shared_cap,
        "dedicated fallback retains its original full-pool accounting"
    );
}

#[test]
fn dedicated_scratch_requires_rows_through_twice_the_batch() {
    let p = ignition_plane_plan(4);
    assert!(scratch_state_requirement(&p, 4, None).is_err());

    let mut p = budget_plan();
    let pool = p
        .buffers
        .iter_mut()
        .find(|b| b.name == "state_pool")
        .unwrap();
    pool.shape = vec![9, 100];
    pool.capacity = 900;
    assert_eq!(
        scratch_state_requirement(&p, 4, None).unwrap(),
        (0x300000, 9, 900)
    );
    assert!(scratch_state_requirement(&p, 5, None).is_err());
}

#[test]
fn plane_lookup_and_coalesced_overlap_match_linear_oracle() {
    // Exercise selector-first precedence over `cache.<alloc>`, duplicate buffer
    // declarations (first-match wins), mixed page widths, continuations, and
    // overlapping/adjacent/disjoint mapped allocations.
    let p = plan(
        vec![
            alloc("weights-a", 0x500000, 0x100000, 0x100000),
            alloc("weights-b", 0x600000, 0x100000, 0x100000), // adjacent to weights-a
            alloc("weights-c", 0x580000, 0x040000, 0x040000), // nested inside weights-a
            alloc("kv-sel", 0x100000, 0, 2 * MIB),
            alloc("kv-cache", 0x300000, 0, 2 * MIB),
            alloc("kv-covered-mid", 0x5f0000, 0, 2 * MIB),
            alloc("kv-just-after", 0x700000, 0, 2 * MIB),
            alloc("continuations", 0x900000, 0, 2 * MIB),
        ],
        vec![
            // Duplicate selector & cache rows: first selector must beat both
            // later selector and `cache.<alloc>`.
            selector_buf("cache.0.k", "kv-sel", 16 * 65_536, &[16, 65_536]),
            selector_buf("cache.0.k.dup", "kv-sel", 32 * 131_072, &[32, 131_072]),
            buf("cache.kv-sel", 64 * 131_072, &[64, 131_072]),
            // Duplicate `cache.<alloc>` fallback: first match wins.
            buf("cache.kv-cache", 16 * 131_072, &[16, 131_072]),
            buf("cache.kv-cache", 8 * 65_536, &[8, 65_536]),
            buf("cache.kv-covered-mid", 16 * 65_536, &[16, 65_536]),
            buf("cache.kv-just-after", 16 * 65_536, &[16, 65_536]),
            buf("state_pool", 512 * 1024, &[2, 256 * 1024]),
            page_table(&[4, 64]),
        ],
        0,
    );

    let cap = 2 * GIB;
    let layout = declared_plane_layout(&p, cap);
    let page_cap = logical_page_cap(&p, cap);
    let entries = page_table_total_entries(&p);
    assert_eq!(kv_plane_widths(&p), vec![65_536, 131_072, 65_536, 65_536]);
    assert_eq!(
        natural_plane_bytes_with_state(&p, cap, state_pool_bytes(&p)),
        layout.entries.iter().map(|e| e.size).sum::<u64>()
    );
    for entry in &layout.entries {
        let a = p.allocations.iter().find(|x| x.name == entry.name).unwrap();
        let expected_width = scheduler_page_width(&p, a);
        let expected_size = allocation_bytes_with_page_cap(&p, a, entries, page_cap);
        let expected_overlap = expected_size > 0
            && p.allocations
                .iter()
                .any(|o| o.size > 0 && a.va < o.va + o.size && o.va < a.va + expected_size);
        assert_eq!(entry.unit_bytes, expected_width, "width for {}", entry.name);
        assert_eq!(entry.size, expected_size, "size for {}", entry.name);
        assert_eq!(
            entry.maps,
            expected_size > 0 && !expected_overlap,
            "maps for {}",
            entry.name
        );
    }
    assert_eq!(layout.declared.covered, 1);
    assert_eq!(layout.declared.mapped, 4);
}
