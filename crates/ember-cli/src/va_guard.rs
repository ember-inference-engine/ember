//! Pre-initialization Linux virtual-address bookend guards for fixed-address
//! package loading (`NVIDIA/hyperflare-inference#816`, `Refs #2008`).
//!
//! On Linux, the process's first `cuInit(0)` can issue a randomized `8.0625 GiB`
//! (`0x204000000`) anonymous `PROT_NONE` host virtual-address reservation via
//! `mmap(NULL, ...)`, which can overlap a recorded high external device
//! reservation or fixed `Memory::MappedHost` range.
//!
//! On tested Linux CUDA drivers (SM120 / CUDA 13.2 / driver 620.85.02), OS VMAs
//! already mapped during `cuInit(0)` are excluded from subsequent
//! `cuMemAddressReserve` calls: mapping a full-span shield *inside*
//! `[start, end)` before `cuInit(0)` causes `cuMemAddressReserve(start, len)`
//! to shift away from `start` even after the interior shield is `munmap`ped.
//!
//! To deflect large top-down `mmap(NULL, ...)` placements without mapping the
//! recorded interiors themselves, [`acquire`] places best-effort one-page
//! `PROT_NONE | MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE | MAP_NORESERVE`
//! exterior bookend guards strictly *outside* each merged protected interval at
//! `[start - page, start)` and `[end, end + page)`:
//!
//! - Device reservations are page-aligned outward; fixed `Memory::MappedHost`
//!   (and legacy `host-*`) spans are aligned outward to `max(page, 2 MiB)` for
//!   standard Linux CUDA VMM granules (`cuMemGetAllocationGranularity` cannot
//!   be queried before `cuInit(0)`).
//! - Recorded interiors are never mapped. While both exterior boundary pages
//!   remain occupied, no contiguous non-replacing mapping strictly larger than
//!   the merged interval span (such as `cuInit`'s 8.0625 GiB reservation over a
//!   `< 8.0625 GiB` merged window) can overlap that merged interval.
//! - Pre-existing mappings at a bookend address are never displaced
//!   (`MAP_FIXED_NOREPLACE`) and never unmapped on `Drop`.
//! - Non-Linux targets compile to a zero-sized no-op.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use ember_core::manifest::{Directory, Memory};

/// Host-backed CUDA VMM (`cuMemAddressReserve(host)`) rounds `MappedHost` spans
/// outward to `cuMemGetAllocationGranularity` (2 MiB on standard Linux
/// x86_64/arm64 configurations). Because CUDA cannot be queried before
/// `cuInit(0)`, aligning `MappedHost` spans outward to at least 2 MiB keeps
/// exterior bookends outside standard 2 MiB host VMM granules.
#[cfg(target_os = "linux")]
const HOST_VMM_BOOKEND_ALIGN: usize = 2 << 20;

/// One recorded fixed VA span extracted from package metadata prior to
/// `cuInit(0)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProtectedRange {
    /// Fixed device reservation (`cuMemAddressReserve`); page-aligned outward.
    Device { address: u64, nbytes: u64 },
    /// Fixed `Memory::MappedHost` (or legacy `host-*`) allocation; aligned
    /// outward to `max(page, 2 MiB)`.
    MappedHost { address: u64, nbytes: u64 },
}

/// Best-effort exterior `PROT_NONE` bookend guards released automatically on
/// `Drop`.
#[derive(Default)]
pub(crate) struct VaGuard {
    #[cfg(target_os = "linux")]
    bookends: Vec<(u64, usize)>,
}

/// Process-wide boot guard slot held from CLI package dispatch (before the
/// earliest `cuInit(0)` in `implicit_tp_devices`, `WorldPlacement::resolve_world`,
/// or `open_session_device`) until every rank finishes `prepare_session*` (or
/// the RAII [`BootVaGuardScope`] drops on early exit/error).
static BOOT_GUARD: Mutex<Option<VaGuard>> = Mutex::new(None);
static REMAINING_RANKS: AtomicUsize = AtomicUsize::new(0);

/// RAII scope ensuring the process-wide boot [`VaGuard`] is always released on
/// command exit or error even if a rank fails before [`note_rank_allocated`].
pub(crate) struct BootVaGuardScope;

impl Drop for BootVaGuardScope {
    fn drop(&mut self) {
        release_boot_guard();
    }
}

/// Read package metadata (pure host I/O, zero CUDA calls), acquire exterior
/// `PROT_NONE` bookends for all declared ranks' fixed device reservations and
/// `MappedHost` spans, and arm the process-wide boot guard for `1` rank by
/// default.
///
/// Best-effort: unreadable or invalid package paths yield an empty guard so
/// downstream verification and typed refusal paths stay completely unchanged.
#[must_use]
pub(crate) fn arm_for_package_path(path: &Path) -> BootVaGuardScope {
    let ranges = extract_protected_ranges_from_path(path);
    let guard = acquire(&ranges);
    install_boot_guard(guard, 1);
    BootVaGuardScope
}

/// Update the number of ranks expected to complete session preparation before
/// the process-wide boot [`VaGuard`] is released. Call before spawning a
/// multi-rank world.
pub(crate) fn set_expected_ranks(ranks: usize) {
    REMAINING_RANKS.store(ranks.max(1), Ordering::Release);
}

/// Record that one rank has finished reserving and allocating its fixed VA
/// ranges (`prepare_session*`). When the final rank completes, release the
/// process-wide boot [`VaGuard`] immediately so no bookend stays mapped during
/// serving.
pub(crate) fn note_rank_allocated() {
    let prev = REMAINING_RANKS.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
        Some(n.saturating_sub(1))
    });
    if matches!(prev, Ok(0 | 1)) {
        release_boot_guard();
    }
}

fn install_boot_guard(guard: VaGuard, expected_ranks: usize) {
    REMAINING_RANKS.store(expected_ranks.max(1), Ordering::Release);
    let mut slot = BOOT_GUARD
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *slot = Some(guard);
}

fn release_boot_guard() {
    REMAINING_RANKS.store(0, Ordering::Release);
    let mut slot = BOOT_GUARD
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _ = slot.take();
}

/// Extract all fixed device reservations and fixed `MappedHost` / `host-*`
/// spans from `dir`.
pub(crate) fn extract_protected_ranges_from_directory(
    dir: &Directory,
    out: &mut Vec<ProtectedRange>,
) {
    for reservation in &dir.reservations {
        if reservation.base != 0 && reservation.size != 0 {
            out.push(ProtectedRange::Device {
                address: reservation.base,
                nbytes: reservation.size,
            });
        }
    }
    for dev in &dir.devices {
        if dev.va != 0 && (dev.memory == Memory::MappedHost || dev.name.starts_with("host-")) {
            let nbytes = dev.size.max(dev.size2);
            if nbytes != 0 {
                out.push(ProtectedRange::MappedHost {
                    address: dev.va,
                    nbytes,
                });
            }
        }
    }
}

/// Best-effort pure-CPU extraction of all ranks' fixed reservations and
/// `MappedHost` spans from the package at `path` without touching CUDA.
pub(crate) fn extract_protected_ranges_from_path(path: &Path) -> Vec<ProtectedRange> {
    let Ok(pkg) = ember_core::Package::open(path) else {
        return Vec::new();
    };
    let mut ranges = Vec::new();
    if let Some(p2) = pkg.payload2_shared() {
        let views = p2.rank_views();
        if !views.is_empty() {
            for view in views {
                if let Ok(dir) = p2.rank_directory(view.rank) {
                    extract_protected_ranges_from_directory(dir, &mut ranges);
                }
            }
            return ranges;
        }
    }
    if let Ok(meta) = pkg.metadata() {
        if let Ok(dir) = meta.directory() {
            extract_protected_ranges_from_directory(&dir, &mut ranges);
        }
    }
    ranges
}

#[cfg(target_os = "linux")]
fn page_size() -> usize {
    // SAFETY: `sysconf(_SC_PAGESIZE)` is a thread-safe POSIX scalar query that
    // takes no pointer and accesses no caller memory.
    let raw = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    usize::try_from(raw)
        .ok()
        .filter(|&p| p > 0 && p.is_power_of_two())
        .unwrap_or(4096)
}

#[cfg(target_os = "linux")]
fn align_down(value: u64, align: usize) -> Option<u64> {
    if align == 0 || !align.is_power_of_two() {
        return None;
    }
    let mask = (align as u64) - 1;
    Some(value & !mask)
}

#[cfg(target_os = "linux")]
fn align_up(value: u64, align: usize) -> Option<u64> {
    if align == 0 || !align.is_power_of_two() {
        return None;
    }
    let mask = (align as u64) - 1;
    value.checked_add(mask).map(|v| v & !mask)
}

#[cfg(target_os = "linux")]
fn outward_aligned_span(address: u64, nbytes: u64, align: usize) -> Option<(u64, u64)> {
    if address == 0 || nbytes == 0 {
        return None;
    }
    let start = align_down(address, align)?;
    let end = address.checked_add(nbytes)?;
    let aligned_end = align_up(end, align)?;
    (aligned_end > start).then_some((start, aligned_end))
}

#[cfg(target_os = "linux")]
fn checked_mmap_addr(address: u64, len: usize) -> Option<*mut libc::c_void> {
    if address == 0 || len == 0 {
        return None;
    }
    address.checked_add(len as u64)?;
    let ptr = usize::try_from(address).ok()? as *mut libc::c_void;
    if ptr.is_null() || ptr == libc::MAP_FAILED {
        return None;
    }
    Some(ptr)
}

/// Merge all protected spans in `ranges` and return deduplicated one-page
/// exterior bookend addresses guaranteed not to overlap any protected span.
#[cfg(target_os = "linux")]
pub(crate) fn plan_bookends(ranges: &[ProtectedRange], page: usize) -> Vec<u64> {
    if page == 0 || !page.is_power_of_two() {
        return Vec::new();
    }
    let host_align = page.max(HOST_VMM_BOOKEND_ALIGN);
    let mut protected: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for range in ranges {
        let span = match *range {
            ProtectedRange::Device { address, nbytes } => {
                outward_aligned_span(address, nbytes, page)
            }
            ProtectedRange::MappedHost { address, nbytes } => {
                outward_aligned_span(address, nbytes, host_align)
            }
        };
        if let Some(span) = span {
            protected.push(span);
        }
    }
    if protected.is_empty() {
        return Vec::new();
    }
    protected.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(protected.len());
    for (start, end) in protected {
        if let Some(last) = merged.last_mut() {
            if start <= last.1 {
                last.1 = last.1.max(end);
                continue;
            }
        }
        merged.push((start, end));
    }

    let page_u64 = page as u64;
    let overlaps_any = |candidate_start: u64, candidate_end: u64| {
        let idx = merged.partition_point(|&(_, end)| end <= candidate_start);
        idx < merged.len() && merged[idx].0 < candidate_end
    };

    let mut bookends = Vec::with_capacity(merged.len() * 2);
    for &(start, end) in &merged {
        if let Some(low) = start.checked_sub(page_u64) {
            if low != 0 && !overlaps_any(low, start) {
                bookends.push(low);
            }
        }
        if let Some(high_end) = end.checked_add(page_u64) {
            if !overlaps_any(end, high_end) {
                bookends.push(end);
            }
        }
    }
    bookends.sort_unstable();
    bookends.dedup();
    bookends
}

/// Place best-effort exterior `PROT_NONE` bookend guards around every recorded
/// fixed device reservation and fixed `Memory::MappedHost` span before
/// `cuInit(0)`.
///
/// Off Linux this is a zero-sized no-op.
pub(crate) fn acquire(ranges: &[ProtectedRange]) -> VaGuard {
    #[cfg(target_os = "linux")]
    {
        let page = page_size();
        let addresses = plan_bookends(ranges, page);
        let mut bookends = Vec::with_capacity(addresses.len());
        for address in addresses {
            let Some(requested) = checked_mmap_addr(address, page) else {
                continue;
            };
            // SAFETY: `MAP_FIXED_NOREPLACE` fails with `EEXIST` instead of
            // displacing any existing VMA; `PROT_NONE | MAP_NORESERVE` maps no
            // accessible pages and consumes no physical RAM or swap accounting.
            let mapped = unsafe {
                libc::mmap(
                    requested,
                    page,
                    libc::PROT_NONE,
                    libc::MAP_PRIVATE
                        | libc::MAP_ANONYMOUS
                        | libc::MAP_FIXED_NOREPLACE
                        | libc::MAP_NORESERVE,
                    -1,
                    0,
                )
            };
            if mapped == requested {
                bookends.push((address, page));
            } else if mapped != libc::MAP_FAILED {
                // SAFETY: Defensive cleanup for kernels ignoring
                // `MAP_FIXED_NOREPLACE`: `mapped` was just returned by `mmap`
                // above with exact length `page` and has never been shared.
                unsafe {
                    libc::munmap(mapped, page);
                }
            }
        }
        VaGuard { bookends }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = ranges;
        VaGuard {}
    }
}

#[cfg(target_os = "linux")]
impl Drop for VaGuard {
    fn drop(&mut self) {
        for (address, len) in self.bookends.drain(..).rev() {
            if let Some(ptr) = checked_mmap_addr(address, len) {
                // SAFETY: Every recorded `(address, len)` was freshly mapped by
                // `acquire` with `MAP_FIXED_NOREPLACE` (pre-existing VMAs are
                // never pushed) and is unmapped exactly once here.
                unsafe {
                    libc::munmap(ptr, len);
                }
            }
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    const VA_RETRY_ATTEMPTS: usize = 32;

    // Serialize tests that punch temporary anonymous VA holes via `ProbeWindow`
    // so parallel test threads cannot nest one probe inside another's hole.
    static VA_TEST_LOCK: Mutex<()> = Mutex::new(());

    /// Reserves an anonymous `PROT_NONE` window, keeps its outer edges mapped,
    /// and punches a guaranteed-free aligned interior hole of `hole_len` bytes.
    struct ProbeWindow {
        base: u64,
        total: usize,
        hole_start: u64,
        hole_len: usize,
    }

    impl ProbeWindow {
        fn new(hole_len: usize, align: usize) -> Self {
            let page = page_size();
            let guard = page.max(align);
            let total = hole_len + 3 * guard;
            // SAFETY: Anonymous `PROT_NONE | MAP_NORESERVE` reservation with a
            // kernel-chosen address; result is checked against `MAP_FAILED`.
            let raw = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    total,
                    libc::PROT_NONE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                    -1,
                    0,
                )
            };
            assert_ne!(raw, libc::MAP_FAILED, "probe window mmap failed");
            let base = raw as u64;
            let hole_start = align_up(base + guard as u64, align).unwrap();
            assert!(hole_start + hole_len as u64 + guard as u64 <= base + total as u64);
            // SAFETY: `[hole_start, hole_start + hole_len)` lies strictly
            // inside the anonymous reservation owned exclusively by this test.
            let unmap_rc = unsafe { libc::munmap(hole_start as *mut libc::c_void, hole_len) };
            assert_eq!(unmap_rc, 0);
            Self {
                base,
                total,
                hole_start,
                hole_len,
            }
        }
    }

    impl Drop for ProbeWindow {
        fn drop(&mut self) {
            // Unmap only the two outer guard strips still owned by
            // `ProbeWindow`, never the punched interior hole.
            let lower_len = (self.hole_start - self.base) as usize;
            let hole_end = self.hole_start + self.hole_len as u64;
            let upper_len = ((self.base + self.total as u64) - hole_end) as usize;
            if lower_len > 0 {
                // SAFETY: Lower guard strip `[base, hole_start)` was mapped by
                // `ProbeWindow::new` and never unmapped until here.
                unsafe {
                    libc::munmap(self.base as *mut libc::c_void, lower_len);
                }
            }
            if upper_len > 0 {
                // SAFETY: Upper guard strip `[hole_end, base + total)` was
                // mapped by `ProbeWindow::new` and never unmapped until here.
                unsafe {
                    libc::munmap(hole_end as *mut libc::c_void, upper_len);
                }
            }
        }
    }

    fn is_unmapped(address: u64, len: usize) -> bool {
        let ptr = address as *mut libc::c_void;
        // SAFETY: `MAP_FIXED_NOREPLACE` probes availability without disturbing
        // any existing VMA; any newly created probe mapping is immediately
        // unmapped before returning.
        let mapped = unsafe {
            libc::mmap(
                ptr,
                len,
                libc::PROT_NONE,
                libc::MAP_PRIVATE
                    | libc::MAP_ANONYMOUS
                    | libc::MAP_FIXED_NOREPLACE
                    | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if mapped == ptr {
            // SAFETY: `mapped` was just created above with exact length `len`.
            unsafe {
                libc::munmap(mapped, len);
            }
            true
        } else {
            if mapped != libc::MAP_FAILED {
                // SAFETY: Defensive cleanup for a kernel-relocated mapping of
                // exact length `len` just returned by `mmap`.
                unsafe {
                    libc::munmap(mapped, len);
                }
            }
            false
        }
    }

    #[test]
    fn alignment_and_checked_addr_reject_zero_and_overflow() {
        assert_eq!(outward_aligned_span(0, 4096, 4096), None);
        assert_eq!(outward_aligned_span(0x10000, 0, 4096), None);
        assert_eq!(outward_aligned_span(u64::MAX - 16, 4096, 4096), None);
        assert_eq!(checked_mmap_addr(0, 4096), None);
        assert_eq!(checked_mmap_addr(u64::MAX, 4096), None);
        assert_eq!(checked_mmap_addr(0x10000, 0), None);
        assert_eq!(
            outward_aligned_span(0xc00_0000_1000, 4096, HOST_VMM_BOOKEND_ALIGN),
            Some((0xc00_0000_0000, 0xc00_0020_0000))
        );
    }

    #[test]
    fn plan_bookends_merges_adjacent_and_multi_rank_ranges_without_interior_overlap() {
        let page = 4096usize;
        let ranges = vec![
            ProtectedRange::Device {
                address: 0x800_0000_0000,
                nbytes: 1 << 30,
            },
            // Contiguous with the first reservation -> merges with no interior bookend.
            ProtectedRange::Device {
                address: 0x800_4000_0000,
                nbytes: 1 << 30,
            },
            ProtectedRange::MappedHost {
                address: 0xc00_0000_1000,
                nbytes: 4096,
            },
            ProtectedRange::Device {
                address: 0x7f65_c000_0000,
                nbytes: 1 << 30,
            },
            // Falls inside the same 2 MiB host VMM granule as the first MappedHost span.
            ProtectedRange::MappedHost {
                address: 0xc00_0010_0000,
                nbytes: 8192,
            },
        ];
        let bookends = plan_bookends(&ranges, page);
        assert_eq!(
            bookends,
            vec![
                0x800_0000_0000 - 4096,
                0x800_8000_0000,
                0xc00_0000_0000 - 4096,
                0xc00_0020_0000,
                0x7f65_c000_0000 - 4096,
                0x7f66_0000_0000,
            ]
        );
    }

    #[test]
    fn bookends_leave_target_window_unmapped_while_blocking_larger_anon_mmap() {
        let _va_lock = VA_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let page = page_size();
        let window_bytes = 64usize << 20;
        let cuinit_like_bytes = 128usize << 20;
        // 192 MiB free hole > 128 MiB so `ProbeWindow`'s outer strips do not
        // by themselves block a 128 MiB overlapping mapping.
        let hole_bytes = 3 * window_bytes;
        let mut verified = false;
        for _ in 0..VA_RETRY_ATTEMPTS {
            let probe = ProbeWindow::new(hole_bytes, 2 << 20);
            let target = probe.hole_start + window_bytes as u64;
            let overlap_start = target - (window_bytes / 2) as u64;

            // Negative control (no bookends): 128 MiB fits across `target`.
            if !is_unmapped(overlap_start, cuinit_like_bytes) {
                continue;
            }

            let guard = acquire(&[ProtectedRange::Device {
                address: target,
                nbytes: window_bytes as u64,
            }]);
            if guard.bookends
                != vec![
                    (target - page as u64, page),
                    (target + window_bytes as u64, page),
                ]
            {
                continue;
            }

            if !is_unmapped(target, window_bytes) {
                continue;
            }
            assert!(!is_unmapped(target - page as u64, page));
            assert!(!is_unmapped(target + window_bytes as u64, page));

            // Positive control (with bookends): 128 MiB overlapping `target` is
            // blocked, and a 128 MiB `mmap(NULL)` cannot overlap `[target, target + window)`.
            assert!(
                !is_unmapped(overlap_start, cuinit_like_bytes),
                "bookends must block contiguous 128 MiB mapping overlapping 64 MiB target window"
            );
            // SAFETY: Anonymous `PROT_NONE | MAP_NORESERVE` kernel-placed test
            // mapping; unmapped immediately after checking its range.
            let large = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    cuinit_like_bytes,
                    libc::PROT_NONE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                    -1,
                    0,
                )
            };
            assert_ne!(large, libc::MAP_FAILED);
            let large_start = large as u64;
            let large_end = large_start + cuinit_like_bytes as u64;
            assert!(
                large_end <= target || large_start >= target + window_bytes as u64,
                "large anon mmap overlapped bookended target window"
            );
            // SAFETY: `large` was returned by `mmap` above with exact length
            // `cuinit_like_bytes`.
            unsafe {
                libc::munmap(large, cuinit_like_bytes);
            }

            drop(guard);
            if !is_unmapped(target - page as u64, page)
                || !is_unmapped(target + window_bytes as u64, page)
            {
                continue;
            }
            verified = true;
            break;
        }
        assert!(
            verified,
            "failed to verify bookend deflection within retry budget"
        );
    }

    #[test]
    fn preexisting_mapping_at_bookend_is_preserved_across_acquire_and_drop() {
        let _va_lock = VA_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let page = page_size();
        let mut verified = false;
        for _ in 0..VA_RETRY_ATTEMPTS {
            let probe = ProbeWindow::new(4 * page, page);
            let low_bookend = probe.hole_start;
            let target = low_bookend + page as u64;
            // SAFETY: Mapping one writable anonymous page inside our probed
            // hole via `MAP_FIXED_NOREPLACE`; unmapped before returning.
            let pre = unsafe {
                libc::mmap(
                    low_bookend as *mut libc::c_void,
                    page,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                    -1,
                    0,
                )
            };
            if pre != low_bookend as *mut libc::c_void {
                if pre != libc::MAP_FAILED {
                    // SAFETY: `pre` was just mapped above with length `page`.
                    unsafe {
                        libc::munmap(pre, page);
                    }
                }
                continue;
            }
            // SAFETY: `pre` is a live, writable `page`-byte mapping owned by
            // this test.
            unsafe {
                *(pre as *mut u8) = 0x5a;
            }
            let guard = acquire(&[ProtectedRange::Device {
                address: target,
                nbytes: page as u64,
            }]);
            assert!(guard.bookends.iter().all(|&(addr, _)| addr != low_bookend));
            let acquired_upper = guard.bookends == vec![(target + page as u64, page)];
            drop(guard);
            // SAFETY: `pre` was never displaced or unmapped by `VaGuard`.
            let sentinel = unsafe { *(pre as *const u8) };
            assert_eq!(sentinel, 0x5a);
            // SAFETY: `pre` is still owned by this test with exact length `page`.
            unsafe {
                libc::munmap(pre, page);
            }
            if acquired_upper {
                verified = true;
                break;
            }
        }
        assert!(verified, "failed to stage pre-existing bookend test");
    }

    #[test]
    fn package_extraction_and_multirank_boot_guard_lifecycle() {
        let _va_lock = VA_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
        let tp2_path = fixtures.join("abi5-ple-spec-tp2.safetensors");
        let t0 = std::time::Instant::now();
        let ranges = extract_protected_ranges_from_path(&tp2_path);
        let extract_us = t0.elapsed().as_micros();
        assert!(
            !ranges.is_empty(),
            "multi-rank Payload-2 fixture must report at least one fixed VA range"
        );
        let t1 = std::time::Instant::now();
        let bookends = plan_bookends(&ranges, page_size());
        let plan_ns = t1.elapsed().as_nanos();
        eprintln!(
            "[va_guard_bench] tp2 ranges={} bookends={} extract_us={extract_us} plan_ns={plan_ns}",
            ranges.len(),
            bookends.len()
        );
        // Non-existent path fails open to an empty guard without error.
        assert!(extract_protected_ranges_from_path(Path::new("/nonexistent-va-guard")).is_empty());

        // Multi-rank boot guard lifecycle: stays installed across ranks 0..3
        // and releases on the final rank's `note_rank_allocated()`.
        let probe = ProbeWindow::new(4 * page_size(), page_size());
        let page = page_size();
        let target = probe.hole_start + page as u64;
        install_boot_guard(
            acquire(&[ProtectedRange::Device {
                address: target,
                nbytes: page as u64,
            }]),
            4,
        );
        for _ in 0..3 {
            note_rank_allocated();
            let slot = BOOT_GUARD
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            assert!(slot.is_some(), "boot guard must stay held until last rank");
        }
        note_rank_allocated();
        let slot = BOOT_GUARD
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(slot.is_none(), "boot guard must release after last rank");
    }
}
