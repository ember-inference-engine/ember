use super::*;
use crate::logprobs_live::{LogprobRead, LogprobRow};
use ember_core::logprobs::LogprobGeometry;
use std::sync::atomic::{AtomicUsize, Ordering};

struct CountingReader {
    frame_bytes: Vec<u8>,
    alloc_calls: AtomicUsize,
    reuse_calls: AtomicUsize,
}

impl CountingReader {
    fn new(bytes: usize) -> Self {
        Self {
            frame_bytes: vec![0u8; bytes],
            alloc_calls: AtomicUsize::new(0),
            reuse_calls: AtomicUsize::new(0),
        }
    }
}

impl LogprobRead for CountingReader {
    fn row(
        &self,
        _slot: usize,
        _frame: usize,
        generation: i64,
        sequence: Option<i64>,
    ) -> Result<LogprobRow> {
        Ok(LogprobRow {
            tokens: vec![1],
            status: 0,
            generation,
            sequence: sequence.unwrap_or(1),
        })
    }

    fn frame(&self) -> Result<usize> {
        Ok(0)
    }

    fn table(&self, bytes: usize) -> Result<Vec<u8>> {
        Ok(vec![0u8; bytes])
    }

    fn frame_table(&self, geometry: &LogprobGeometry, frame: usize) -> Result<Vec<u8>> {
        self.alloc_calls.fetch_add(1, Ordering::Relaxed);
        let mut raw = Vec::new();
        self.read_frame_table_into(geometry, frame, &mut raw)?;
        Ok(raw)
    }

    fn read_frame_table_into(
        &self,
        geometry: &LogprobGeometry,
        _frame: usize,
        dst: &mut Vec<u8>,
    ) -> Result<()> {
        self.reuse_calls.fetch_add(1, Ordering::Relaxed);
        let len = geometry.frame_bytes();
        if dst.len() != len {
            dst.resize(len, 0);
        }
        dst[..len].copy_from_slice(&self.frame_bytes[..len]);
        Ok(())
    }
}

/// Simulates the legacy `SessionSlot` wrapper that omitted `read_frame_table_into`
/// and therefore fell back to `LogprobRead`'s default `*dst = self.frame_table(..)`.
struct LegacyNonForwardingWrapper<'a>(&'a CountingReader);

impl LogprobRead for LegacyNonForwardingWrapper<'_> {
    fn row(
        &self,
        slot: usize,
        frame: usize,
        generation: i64,
        sequence: Option<i64>,
    ) -> Result<LogprobRow> {
        self.0.row(slot, frame, generation, sequence)
    }

    fn frame(&self) -> Result<usize> {
        self.0.frame()
    }

    fn table(&self, bytes: usize) -> Result<Vec<u8>> {
        self.0.table(bytes)
    }

    fn frame_table(&self, geometry: &LogprobGeometry, frame: usize) -> Result<Vec<u8>> {
        self.0.frame_table(geometry, frame)
    }
}

/// Mirrors `SessionSlot`'s fixed `LogprobRead` forwarding impl.
struct ForwardingWrapper<'a>(&'a CountingReader);

impl LogprobRead for ForwardingWrapper<'_> {
    fn row(
        &self,
        slot: usize,
        frame: usize,
        generation: i64,
        sequence: Option<i64>,
    ) -> Result<LogprobRow> {
        self.0.row(slot, frame, generation, sequence)
    }

    fn frame(&self) -> Result<usize> {
        self.0.frame()
    }

    fn table(&self, bytes: usize) -> Result<Vec<u8>> {
        self.0.table(bytes)
    }

    fn frame_table(&self, geometry: &LogprobGeometry, frame: usize) -> Result<Vec<u8>> {
        self.0.frame_table(geometry, frame)
    }

    fn read_frame_table_into(
        &self,
        geometry: &LogprobGeometry,
        frame: usize,
        dst: &mut Vec<u8>,
    ) -> Result<()> {
        self.0.read_frame_table_into(geometry, frame, dst)
    }
}

#[test]
fn forwarding_read_frame_table_into_reuses_scratch_without_realloc() {
    let geometry = LogprobGeometry {
        frames: 2,
        lanes: 256,
        positions: 6,
        fields: 42,
        top_k: 20,
        selection_ids: false,
    };
    let frame_bytes = geometry.frame_bytes();
    let reader = CountingReader::new(frame_bytes);
    let fwd = ForwardingWrapper(&reader);
    let legacy = LegacyNonForwardingWrapper(&reader);

    let mut scratch = Vec::new();
    fwd.read_frame_table_into(&geometry, 0, &mut scratch)
        .unwrap();
    let ptr_before = scratch.as_ptr();
    let cap_before = scratch.capacity();
    for _ in 0..8 {
        fwd.read_frame_table_into(&geometry, 0, &mut scratch)
            .unwrap();
        assert_eq!(scratch.as_ptr(), ptr_before);
        assert_eq!(scratch.capacity(), cap_before);
    }
    assert_eq!(reader.alloc_calls.load(Ordering::Relaxed), 0);
    assert_eq!(reader.reuse_calls.load(Ordering::Relaxed), 9);

    // Contrast: omitting `read_frame_table_into` forces a fresh allocation every call.
    legacy
        .read_frame_table_into(&geometry, 0, &mut scratch)
        .unwrap();
    assert_eq!(reader.alloc_calls.load(Ordering::Relaxed), 1);
}

#[test]
#[ignore = "CPU release microbenchmark: run with --release -- --ignored --nocapture"]
fn bench_logprob_frame_table_scratch_reuse_vs_alloc_fallback() {
    for (label, lanes, positions) in [
        ("C256_d6_258KiB", 256usize, 6usize),
        ("C512_d6_516KiB", 512, 6),
        ("C1024_d6_1MiB", 1024, 6),
        ("C1024_d24_4MiB", 1024, 24),
    ] {
        let geometry = LogprobGeometry {
            frames: 2,
            lanes,
            positions,
            fields: 42,
            top_k: 20,
            selection_ids: false,
        };
        let frame_bytes = geometry.frame_bytes();
        let reader = CountingReader::new(frame_bytes);
        let legacy = LegacyNonForwardingWrapper(&reader);
        let fwd = ForwardingWrapper(&reader);
        let iters = if frame_bytes >= 1_000_000 { 400 } else { 1500 };

        let mut scratch = Vec::new();
        // Warm up once.
        fwd.read_frame_table_into(&geometry, 0, &mut scratch)
            .unwrap();
        let mut sum_legacy = 0u64;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            legacy
                .read_frame_table_into(&geometry, 0, &mut scratch)
                .unwrap();
            sum_legacy = sum_legacy.wrapping_add(u64::from(scratch[0]));
        }
        let legacy_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let mut sum_fwd = 0u64;
        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            fwd.read_frame_table_into(&geometry, 0, &mut scratch)
                .unwrap();
            sum_fwd = sum_fwd.wrapping_add(u64::from(scratch[0]));
        }
        let fwd_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        assert_eq!(sum_legacy, sum_fwd);
        eprintln!(
            "[bench_logprob_scratch] {label} ({frame_bytes} B): legacy_fallback={legacy_us:.2} us/step -> fwd_reuse={fwd_us:.2} us/step ({:.2}x)",
            legacy_us / fwd_us.max(1e-9)
        );
    }
}
