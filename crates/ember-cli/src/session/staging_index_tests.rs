use super::{
    feedback_row_bound_for_slot, feedback_row_bound_for_slots, record_layout, staging_va,
    StagingIndex,
};
use ember_core::manifest::{Backing, Memory, SchedulerBuffer};

fn gb202_directory() -> ember_core::Directory {
    ember_core::Manifest::parse(include_bytes!("../../../../fixtures/gb202-manifest.bin"))
        .unwrap()
        .directory()
        .unwrap()
}

#[test]
fn packed_draft_read_requires_the_whole_plane_in_one_host_mapping() {
    const BYTES: u64 = 32 * 7 * 4;
    const PAGE: u64 = 4096;
    const OFFSET: u64 = PAGE - BYTES / 2;
    let mut dir = gb202_directory();
    dir.scheduler
        .as_mut()
        .unwrap()
        .buffers
        .push(SchedulerBuffer {
            name: "packed_grammar_drafts".into(),
            capacity: BYTES,
            dtype: "int32".into(),
            shape: vec![32, 7],
            layout: vec![7, 1],
            backing: Backing::Device {
                device: "draft-backing".into(),
                offset: OFFSET,
            },
        });
    let mut plan = ember_core::LoadPlan::build(&dir).unwrap();
    plan.allocations.truncate(1);
    let alloc = &mut plan.allocations[0];
    alloc.name = "draft-backing".into();
    alloc.va = 0x10000;
    alloc.size = 2 * PAGE;
    alloc.memory = Memory::MappedHost;
    let base = alloc.va + OFFSET;
    let index = StagingIndex::new(&plan, &dir);
    assert!(index.covers_packed_drafts(base, BYTES));
    assert!(index.covers_packed_drafts(base + 31 * 28, 28));
    assert!(!index.covers_packed_drafts(base - 1, 4));
    assert!(!index.covers_packed_drafts(base + BYTES - 4, 8));
    assert!(!index.covers_packed_drafts(u64::MAX - 1, 4));

    plan.allocations[0].memory = Memory::Device;
    assert!(!StagingIndex::new(&plan, &dir).covers_packed_drafts(base, 4));
    plan.allocations[0].memory = Memory::MappedHost;
    plan.allocations[0].size = OFFSET + BYTES - 1;
    assert!(!StagingIndex::new(&plan, &dir).covers_packed_drafts(base, 4));

    // Split the same two pages into adjacent mappings, one per half-plane.
    // Even a row wholly inside one mapping cannot be read from a split plane.
    plan.allocations[0].size = PAGE;
    let mut adjacent = plan.allocations[0].clone();
    adjacent.name = "draft-continuation".into();
    adjacent.va += PAGE;
    plan.allocations.push(adjacent);
    let index = StagingIndex::new(&plan, &dir);
    assert!(!index.covers_packed_drafts(base, BYTES));
    assert!(!index.covers_packed_drafts(base + 31 * 28, 28));
}

#[test]
fn staging_index_matches_linear_staging_va_and_errors_on_gb202() {
    let dir = gb202_directory();
    let plan = ember_core::LoadPlan::build(&dir).unwrap();
    let index = StagingIndex::new(&plan, &dir);

    // Every plan buffer (valid, exact boundary, overflow).
    for buf in &plan.buffers {
        for &(offset, len) in &[(0u64, 0usize), (0, 8), (buf.capacity, 8)] {
            let w = ember_core::FrameWrite {
                launch: 0,
                buffer: buf.name.clone(),
                alloc: None,
                offset,
                data: None,
                len,
                addr: 0x1234,
                synchronous: false,
                stream: None,
            };
            let got = index.staging_va(&w).map_err(|e| e.to_string());
            let want = staging_va(&w, &plan, &dir).map_err(|e| e.to_string());
            assert_eq!(got, want, "buffer {} offset={offset} len={len}", buf.name);
        }
    }

    // Every direct allocation write (valid + overflow) and missing allocation.
    for alloc in &plan.allocations {
        for &(offset, len) in &[(0u64, 8usize), (alloc.size, 8)] {
            let w = ember_core::FrameWrite {
                launch: 0,
                buffer: String::new(),
                alloc: Some(alloc.name.clone()),
                offset,
                data: None,
                len,
                addr: 0,
                synchronous: false,
                stream: None,
            };
            let got = index.staging_va(&w).map_err(|e| e.to_string());
            let want = staging_va(&w, &plan, &dir).map_err(|e| e.to_string());
            assert_eq!(got, want, "alloc {} offset={offset}", alloc.name);
        }
    }

    // Non-scheduler fallback (`addr != 0` vs `addr == 0`) and unknown alloc.
    for w in [
        ember_core::FrameWrite {
            launch: 0,
            buffer: "nonexistent_buffer".into(),
            alloc: None,
            offset: 0,
            data: None,
            len: 8,
            addr: 0xfeed_face,
            synchronous: false,
            stream: None,
        },
        ember_core::FrameWrite {
            launch: 0,
            buffer: "nonexistent_buffer".into(),
            alloc: None,
            offset: 0,
            data: None,
            len: 8,
            addr: 0,
            synchronous: false,
            stream: None,
        },
        ember_core::FrameWrite {
            launch: 0,
            buffer: String::new(),
            alloc: Some("nonexistent_alloc".into()),
            offset: 0,
            data: None,
            len: 8,
            addr: 0,
            synchronous: false,
            stream: None,
        },
    ] {
        assert_eq!(
            index.staging_va(&w).map_err(|e| e.to_string()),
            staging_va(&w, &plan, &dir).map_err(|e| e.to_string()),
        );
    }

    // Cached layout and feedback span lookup.
    assert_eq!(index.record_layout, record_layout(&plan));
    for name in [
        "proposal_confidence",
        "completion_speculative_survival",
        "nonexistent",
    ] {
        let _ = index.feedback_frame_span(name, 0);
    }

    // O(1) `scheduler_va`, `allocation_va`, and `plan_buffer_capacity` must match
    // linear `RequestFrame::address` / `plan.allocations` / `plan.buffers` lookups verbatim.
    let linear_scheduler_va = |name: &str| -> std::result::Result<u64, String> {
        let (dev, off) = ember_core::RequestFrame::address(&dir, name)
            .ok_or_else(|| format!("{name} has no device backing"))?;
        let alloc = plan
            .allocations
            .iter()
            .find(|a| a.name == dev)
            .ok_or_else(|| format!("unknown allocation {dev}"))?;
        Ok(alloc.va + off)
    };
    for buf in &plan.buffers {
        assert_eq!(
            index.scheduler_va(&buf.name).map_err(|e| e.to_string()),
            linear_scheduler_va(&buf.name),
            "scheduler_va({})",
            buf.name
        );
        assert_eq!(
            index.plan_buffer_capacity(&buf.name),
            plan.buffers
                .iter()
                .find(|b| b.name == buf.name)
                .map_or(0, |b| b.capacity),
            "plan_buffer_capacity({})",
            buf.name
        );
    }
    assert_eq!(
        index
            .scheduler_va("nonexistent_buffer")
            .map_err(|e| e.to_string()),
        linear_scheduler_va("nonexistent_buffer"),
    );
    assert_eq!(index.plan_buffer_capacity("nonexistent_buffer"), 0);
    for alloc in &plan.allocations {
        assert_eq!(
            index.allocation_va(&alloc.name),
            plan.allocations
                .iter()
                .find(|a| a.name == alloc.name)
                .map(|a| a.va),
        );
    }
    assert_eq!(index.allocation_va("device-nonexistent"), None);
}

#[test]
fn sa_extension_buffers_index_valid_layout_and_refuse_misbacked_planes() {
    let mut dir = gb202_directory();
    let sched = dir.scheduler.as_mut().unwrap();
    let push_buf = |buffers: &mut Vec<SchedulerBuffer>,
                    name: &str,
                    shape: &[u64],
                    layout: &[u64],
                    device: &str,
                    offset: u64| {
        let cap = shape.iter().product::<u64>() * 4;
        buffers.push(SchedulerBuffer {
            name: name.into(),
            capacity: cap,
            dtype: "int32".into(),
            shape: shape.to_vec(),
            layout: layout.to_vec(),
            backing: Backing::Device {
                device: device.into(),
                offset,
            },
        });
    };
    push_buf(&mut sched.buffers, "packed_grammar_drafts", &[16, 5], &[5, 1], "sa-draft-backing", 0);
    push_buf(&mut sched.buffers, "sa_extension_drafts", &[16, 10], &[10, 1], "dev-sa", 0);
    push_buf(&mut sched.buffers, "sa_extension_lengths", &[16], &[1], "dev-sa", 1024);
    push_buf(
        &mut sched.buffers,
        ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER,
        &[32],
        &[1],
        "dev-sa",
        2048,
    );

    let mut plan = ember_core::LoadPlan::build(&dir).unwrap();
    let base_va = plan
        .allocations
        .iter()
        .map(|a| a.va.saturating_add(a.size))
        .max()
        .unwrap_or(0)
        .next_multiple_of(0x10_0000)
        + 0x10_0000;
    let template = plan.allocations[0].clone();
    let mut host_sa = template.clone();
    host_sa.name = "sa-draft-backing".into();
    host_sa.va = base_va;
    host_sa.size = 4096;
    host_sa.memory = Memory::MappedHost;
    plan.allocations.push(host_sa);
    let mut dev_sa = template;
    dev_sa.name = "dev-sa".into();
    dev_sa.va = base_va + 0x10_0000;
    dev_sa.size = 8192;
    dev_sa.memory = Memory::Device;
    plan.allocations.push(dev_sa);

    let idx = StagingIndex::new(&plan, &dir);
    let sa = idx.sa_extension.expect("valid SA extension buffers");
    assert_eq!(sa.packed_drafts_va, base_va);
    assert_eq!(sa.drafts_va, base_va + 0x10_0000);
    assert_eq!(sa.lengths_va, base_va + 0x10_0000 + 1024);
    assert_eq!(sa.prefix_limits_va, base_va + 0x10_0000 + 2048);
    assert_eq!(sa.max_batch, 16);
    assert_eq!(sa.prop_depth, 5);
    assert_eq!(sa.ext_depth, 10);

    // Non-mapped-host `packed_grammar_drafts` must leave `sa_extension == None`.
    let mut non_mapped_host = plan.clone();
    non_mapped_host
        .allocations
        .iter_mut()
        .find(|a| a.name == "sa-draft-backing")
        .unwrap()
        .memory = Memory::Device;
    assert!(StagingIndex::new(&non_mapped_host, &dir).sa_extension.is_none());

    // Mapped-host `sa_extension_drafts` (not device) must leave `sa_extension == None`.
    let mut mapped_sa = plan.clone();
    mapped_sa
        .allocations
        .iter_mut()
        .find(|a| a.name == "dev-sa")
        .unwrap()
        .memory = Memory::MappedHost;
    assert!(StagingIndex::new(&mapped_sa, &dir).sa_extension.is_none());

    // Mapped-host `speculative_prefix_limits` (even while `sa_extension_drafts`
    // and `sa_extension_lengths` are device-backed) must leave `sa_extension == None`.
    let mut mapped_limits_dir = dir.clone();
    let pl_buf = mapped_limits_dir
        .scheduler
        .as_mut()
        .unwrap()
        .buffers
        .iter_mut()
        .find(|b| b.name == ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER)
        .unwrap();
    pl_buf.backing = Backing::Device {
        device: "sa-draft-backing".into(),
        offset: 1024,
    };
    assert!(StagingIndex::new(&plan, &mapped_limits_dir).sa_extension.is_none());
}

#[test]
fn bounded_feedback_frames_cover_active_rows_inside_the_stack_fast_path() {
    // Build a package-shaped feedback buffer with the full signed request-slot
    // extent (512 rows x 5 drafts) that makes the whole frame 10,240 B, above
    // the 4,096 B mapped-host stack fast-path limit. A C=128 packed wave only
    // reads its 32 proposal rows (640 B) and a C=1 wave one row (20 B).
    let dir = gb202_directory();
    let mut plan = ember_core::LoadPlan::build(&dir).unwrap();
    assert!(!plan.allocations.is_empty());
    let device = plan.allocations[0].name.clone();
    const FRAMES: usize = 2;
    const LANES: usize = 512;
    const DEPTH: usize = 5;
    let table_bytes = FRAMES * LANES * DEPTH * 4;
    plan.buffers.push(ember_core::plan::BufferBinding {
        name: "proposal_confidence".into(),
        capacity: table_bytes as u64,
        dtype: "float32".into(),
        shape: vec![FRAMES as u64, LANES as u64, DEPTH as u64],
        device: Some(device),
        offset: Some(0),
        arena_selector: None,
    });
    // No scheduler entry is needed for the cached plan-buffer feedback fast path.
    let index = StagingIndex::new(&plan, &dir);
    let full = index
        .feedback_frame_span_cached("proposal_confidence", 0)
        .unwrap()
        .expect("declared feedback buffer");
    assert_eq!(full.2, LANES * DEPTH * 4, "full frame is above 4 KiB");
    assert!(full.2 > 4096);
    for (rows, expected_len) in [
        (1usize, DEPTH * 4),
        (32usize, 32 * DEPTH * 4),
        (LANES, LANES * DEPTH * 4),
        (usize::MAX, LANES * DEPTH * 4),
    ] {
        let (cap, _va, len, _mapped) = index
            .feedback_frame_span_cached_rows("proposal_confidence", 0, rows)
            .unwrap()
            .expect("declared feedback buffer");
        assert_eq!(cap, DEPTH);
        assert_eq!(len, expected_len, "rows={rows}");
    }
    let c128_len = index
        .feedback_frame_span_cached_rows("proposal_confidence", 0, 32)
        .unwrap()
        .unwrap()
        .2;
    let c1_len = index
        .feedback_frame_span_cached_rows("proposal_confidence", 0, 1)
        .unwrap()
        .unwrap()
        .2;
    assert_eq!(c128_len, 32 * DEPTH * 4);
    assert!(c128_len <= 4096, "C=128 feedback frame uses stack path");
    assert!(c1_len <= 4096, "C=1 feedback frame uses stack path");
    // Frame axis still advances by the full declared frame stride.
    let frame1 = index
        .feedback_frame_span_cached_rows("proposal_confidence", 1, 32)
        .unwrap()
        .unwrap();
    assert_eq!(frame1.1, full.1 + (LANES * DEPTH * 4) as u64);

    assert_eq!(feedback_row_bound_for_slots(&[]), 1);
    assert_eq!(feedback_row_bound_for_slots(&[0]), 1);
    assert_eq!(feedback_row_bound_for_slots(&[0, 31]), 32);
    assert_eq!(feedback_row_bound_for_slot(-1), 1);
    assert_eq!(feedback_row_bound_for_slot(0), 1);
    assert_eq!(feedback_row_bound_for_slot(7), 8);
}
