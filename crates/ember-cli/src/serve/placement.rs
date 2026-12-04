//! NUMA placement of a `--gpus` world (`EMBER_NUMA_PLACEMENT`).
//!
//! Ember sets no CPU affinity by default, so on a two-socket host a rank
//! thread, the driver context it creates and every pinned host buffer it
//! allocates land on whichever node the scheduler picked at that moment
//!. This module pins each rank thread to the
//! CPUs of its card's NUMA node before the rank opens its context. Memory
//! follows by first touch: the context's host structures, the mapped host
//! allocations (`mmap` + `mlock` + `cuMemHostRegister`) and every
//! `cuMemHostAlloc` arena are faulted in by the pinned rank thread, and the
//! threads it spawns (Engram mailbox and gather workers, its front, its
//! publisher) inherit the mask. No memory policy is set: `set_mempolicy` and
//! `mbind` return EPERM in the containers Ember serves from.
//!
//! - unset, empty, `0`, `off`: nothing is read and nothing is pinned (today).
//! - `ranks`: each rank thread (and what it spawns) runs on its card's node.
//! - `process`: `ranks`, plus every other thread of the process (the world
//!   front, its dispatch and relays) on the union of the cards' nodes.
//!
//! Any other value refuses the boot, so a typo cannot turn an A/B arm into
//! the default. Placement is a hint: a card whose node is unknown, a node with
//! no CPU this process may use, or a refused affinity call leaves that thread
//! unpinned with a warning; it never fails the boot.
//!
//! `EMBER_ENGRAM_PLACEMENT=cards` is the Engram half and independent of the
//! switch above: the Engram warm thread runs on the cards' node, so the plane
//! pages it reads from disk are first-touched there (see
//! `crate::engram_resident`). Same off forms, same refusal of anything else.

use std::path::Path;

use crate::engram_resident::EngramTarget;

/// Highest CPU index a `cpu_set_t` can carry (`CPU_SETSIZE`).
const MAX_CPUS: usize = 1024;

/// The operator's choice, read once at boot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlacementMode {
    Off,
    Ranks,
    Process,
}

impl PlacementMode {
    /// Parse the switch value; `None` is unset.
    pub(crate) fn parse(value: Option<&str>) -> Result<Self, String> {
        let value = value.map(|v| v.trim().to_ascii_lowercase());
        match value.as_deref() {
            None | Some("" | "0" | "off") => Ok(Self::Off),
            Some("ranks") => Ok(Self::Ranks),
            Some("process") => Ok(Self::Process),
            Some(other) => Err(format!(
                "EMBER_NUMA_PLACEMENT={other:?} is not one of off, ranks, process"
            )),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Ranks => "ranks",
            Self::Process => "process",
        }
    }
}

/// One rank's card and the CPUs its thread is pinned to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RankNode {
    pub(crate) gpu: i32,
    /// The sysfs form of the card's PCI address (`0000:81:00.0`).
    pub(crate) bus_id: Option<String>,
    pub(crate) node: Option<u32>,
    /// The node's CPUs this process may run on; empty leaves the rank
    /// unpinned and `skip` says why.
    pub(crate) cpus: Vec<usize>,
    pub(crate) skip: Option<String>,
}

/// The resolved placement of every rank of a `--gpus` world.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WorldPlacement {
    pub(crate) mode: PlacementMode,
    /// Indexed by rank.
    pub(crate) ranks: Vec<RankNode>,
}

impl WorldPlacement {
    /// Read `EMBER_NUMA_PLACEMENT` and resolve each card's node. `off` reads
    /// no sysfs file and makes no driver call. An unrecognized value is the
    /// error (a configuration refusal at the call site).
    pub(crate) fn from_env(devices: &[i32]) -> Result<Self, String> {
        let mode = PlacementMode::parse(std::env::var("EMBER_NUMA_PLACEMENT").ok().as_deref())?;
        if mode == PlacementMode::Off {
            return Ok(Self {
                mode,
                ranks: Vec::new(),
            });
        }
        let allowed = allowed_cpus().unwrap_or_default();
        Ok(Self::resolve(
            mode,
            devices,
            |gpu| ember_cuda::Cuda::pci_bus_id(gpu).map_err(|e| format!("{e:#}")),
            Path::new("/sys"),
            &allowed,
        ))
    }

    /// Resolve against a sysfs root and the CPUs the process may use.
    pub(crate) fn resolve(
        mode: PlacementMode,
        devices: &[i32],
        bus_id: impl Fn(i32) -> Result<String, String>,
        sysfs: &Path,
        allowed: &[usize],
    ) -> Self {
        let ranks = devices
            .iter()
            .map(|&gpu| resolve_rank(gpu, &bus_id, sysfs, allowed))
            .collect();
        Self { mode, ranks }
    }

    /// The union of every pinned rank's CPUs, ascending.
    fn union_cpus(&self) -> Vec<usize> {
        let mut cpus: Vec<usize> = self
            .ranks
            .iter()
            .flat_map(|r| r.cpus.iter().copied())
            .collect();
        cpus.sort_unstable();
        cpus.dedup();
        cpus
    }

    /// The boot line's detail, `None` when placement is off.
    pub(crate) fn summary(&self) -> Option<String> {
        if self.mode == PlacementMode::Off {
            return None;
        }
        let ranks: Vec<String> = self
            .ranks
            .iter()
            .enumerate()
            .map(|(rank, r)| {
                let bus = r.bus_id.as_deref().unwrap_or("?");
                match (&r.skip, r.node) {
                    (Some(why), _) => format!("rank {rank} gpu {} {bus} unpinned ({why})", r.gpu),
                    (None, Some(node)) => format!(
                        "rank {rank} gpu {} {bus} node {node} cpus {}",
                        r.gpu,
                        format_cpulist(&r.cpus)
                    ),
                    (None, None) => format!("rank {rank} gpu {} {bus} unpinned", r.gpu),
                }
            })
            .collect();
        let mut line = format!(
            "EMBER_NUMA_PLACEMENT={}: {}",
            self.mode.name(),
            ranks.join("; ")
        );
        if self.mode == PlacementMode::Process {
            let union = self.union_cpus();
            if union.is_empty() {
                line.push_str("; process unpinned (no rank resolved a node)");
            } else {
                line.push_str(&format!("; process cpus {}", format_cpulist(&union)));
            }
        }
        Some(line)
    }

    /// Whether any rank was left unpinned (the boot line is then a warning).
    pub(crate) fn degraded(&self) -> bool {
        self.ranks.iter().any(|r| r.skip.is_some())
    }

    /// `process` mode: move every existing thread of the process onto the
    /// union of the cards' nodes; threads created later inherit the calling
    /// thread's mask. Other modes do nothing. Returns the number of threads
    /// moved.
    pub(crate) fn apply_process(&self) -> Result<usize, String> {
        if self.mode != PlacementMode::Process {
            return Ok(0);
        }
        let union = self.union_cpus();
        if union.is_empty() {
            return Ok(0);
        }
        let tasks = std::fs::read_dir("/proc/self/task")
            .map_err(|e| format!("listing /proc/self/task: {e}"))?;
        let mut moved = 0;
        for task in tasks.flatten() {
            let Some(tid) = task
                .file_name()
                .to_str()
                .and_then(|t| t.parse::<i32>().ok())
            else {
                continue;
            };
            match set_affinity(tid, &union) {
                Ok(()) => moved += 1,
                // The thread exited between the listing and the call.
                Err(e) if e.raw_os_error() == Some(libc::ESRCH) => {}
                Err(e) => return Err(format!("thread {tid}: {e}")),
            }
        }
        Ok(moved)
    }

    /// Pin the calling thread, rank `rank`'s driver, to its card's node.
    /// Call it first in the rank thread, before the context exists. Returns
    /// the warning to print when the pin was refused.
    pub(crate) fn pin_rank(&self, rank: usize) -> Option<String> {
        if self.mode == PlacementMode::Off {
            return None;
        }
        let r = self.ranks.get(rank)?;
        if r.cpus.is_empty() {
            return None;
        }
        set_affinity(0, &r.cpus).err().map(|e| {
            format!(
                "rank {rank} gpu {} left unpinned: sched_setaffinity({}): {e}",
                r.gpu,
                format_cpulist(&r.cpus)
            )
        })
    }
}

/// The operator's `EMBER_ENGRAM_PLACEMENT` choice, read once at boot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EngramPlacement {
    /// The warm runs wherever the scheduler puts it and reads pages where
    /// they are (today).
    Off,
    /// The warm runs on the cards' node and re-homes off-node plane pages.
    Cards,
}

impl EngramPlacement {
    /// Parse the switch value; `None` is unset.
    pub(crate) fn parse(value: Option<&str>) -> Result<Self, String> {
        let value = value.map(|v| v.trim().to_ascii_lowercase());
        match value.as_deref() {
            None | Some("" | "0" | "off") => Ok(Self::Off),
            Some("cards") => Ok(Self::Cards),
            Some(other) => Err(format!(
                "EMBER_ENGRAM_PLACEMENT={other:?} is not one of off, cards"
            )),
        }
    }
}

/// Read `EMBER_ENGRAM_PLACEMENT`, resolve the cards' node and hand the target
/// to the Engram warm before any rank calls `engram_resident::start`.
///
/// Off (unset) reads no sysfs file, makes no driver call, prints nothing and
/// installs nothing. An unrecognized value is the error (a configuration
/// refusal at the call site). A target that does not resolve is a warning and
/// leaves the warm where it is: placement is a hint, never a boot failure.
pub(crate) fn install_engram_placement(devices: &[i32]) -> Result<(), String> {
    let mode = EngramPlacement::parse(std::env::var("EMBER_ENGRAM_PLACEMENT").ok().as_deref())?;
    if mode == EngramPlacement::Off {
        return Ok(());
    }
    let allowed = allowed_cpus().unwrap_or_default();
    let target = resolve_engram_target(
        devices,
        |gpu| ember_cuda::Cuda::pci_bus_id(gpu).map_err(|e| format!("{e:#}")),
        Path::new("/sys"),
        &allowed,
    );
    match target {
        Ok(target) => {
            serve_out!(
                "[    OK    ] Engram placement.  cards on node {}; the warm runs on CPUs {}",
                target.node,
                format_cpulist(&target.cpus)
            );
            crate::engram_resident::set_placement(Some(target));
        }
        Err(why) => {
            serve_err!("[  warn  ] Engram placement.  off: {why}");
            crate::engram_resident::set_placement(None);
        }
    }
    Ok(())
}

/// The node every card sits on and its CPUs this process may use.
///
/// One warm serves every rank's plane mapping and the page cache is shared,
/// so there is one target or none: cards on two nodes, a card whose node is
/// unknown, or a node with no CPU this process may use is the `Err` reason.
pub(crate) fn resolve_engram_target(
    devices: &[i32],
    bus_id: impl Fn(i32) -> Result<String, String>,
    sysfs: &Path,
    allowed: &[usize],
) -> Result<EngramTarget, String> {
    let mut target: Option<EngramTarget> = None;
    for &gpu in devices {
        let card = resolve_rank(gpu, &bus_id, sysfs, allowed);
        if let Some(why) = card.skip {
            return Err(format!("gpu {gpu}: {why}"));
        }
        let Some(node) = card.node else {
            return Err(format!("gpu {gpu}: the card reports no NUMA node"));
        };
        match &target {
            None => {
                target = Some(EngramTarget {
                    node,
                    cpus: card.cpus,
                });
            }
            Some(first) if first.node != node => {
                return Err(format!(
                    "the cards span nodes {} and {node} (gpu {gpu}); one warm cannot be local \
                     to both",
                    first.node
                ));
            }
            Some(_) => {}
        }
    }
    target.ok_or_else(|| "no card to place the warm next to".to_string())
}

fn resolve_rank(
    gpu: i32,
    bus_id: &impl Fn(i32) -> Result<String, String>,
    sysfs: &Path,
    allowed: &[usize],
) -> RankNode {
    let mut rank = RankNode {
        gpu,
        bus_id: None,
        node: None,
        cpus: Vec::new(),
        skip: None,
    };
    let raw = match bus_id(gpu) {
        Ok(raw) => raw,
        Err(e) => {
            rank.skip = Some(format!("no PCI address: {e}"));
            return rank;
        }
    };
    let Some(bdf) = sysfs_bdf(&raw) else {
        rank.skip = Some(format!("unparsed PCI address {raw:?}"));
        return rank;
    };
    let node_path = sysfs.join("bus/pci/devices").join(&bdf).join("numa_node");
    rank.bus_id = Some(bdf);
    let node = match std::fs::read_to_string(&node_path) {
        Ok(text) => text.trim().parse::<i64>().ok(),
        Err(e) => {
            rank.skip = Some(format!("{}: {e}", node_path.display()));
            return rank;
        }
    };
    let Some(node) = node.and_then(|n| u32::try_from(n).ok()) else {
        rank.skip = Some("the card reports no NUMA node".into());
        return rank;
    };
    rank.node = Some(node);
    let list_path = sysfs.join(format!("devices/system/node/node{node}/cpulist"));
    let cpus = match std::fs::read_to_string(&list_path) {
        Ok(text) => parse_cpulist(&text),
        Err(e) => {
            rank.skip = Some(format!("{}: {e}", list_path.display()));
            return rank;
        }
    };
    let Some(cpus) = cpus else {
        rank.skip = Some(format!("unparsed cpulist in {}", list_path.display()));
        return rank;
    };
    rank.cpus = cpus.into_iter().filter(|c| allowed.contains(c)).collect();
    if rank.cpus.is_empty() {
        rank.skip = Some(format!("node {node} has no CPU this process may use"));
    }
    rank
}

/// The driver's `[domain]:[bus]:[device].[function]` (hex, any case, any
/// domain width) in the sysfs form `dddd:bb:dd.f`.
pub(crate) fn sysfs_bdf(raw: &str) -> Option<String> {
    let mut parts = raw.trim().split(':');
    let (domain, bus, devfn) = (parts.next()?, parts.next()?, parts.next()?);
    if parts.next().is_some() {
        return None;
    }
    let (device, function) = devfn.split_once('.')?;
    let domain = u32::from_str_radix(domain, 16).ok()?;
    let bus = u8::from_str_radix(bus, 16).ok()?;
    let device = u8::from_str_radix(device, 16).ok()?;
    let function = u8::from_str_radix(function, 16).ok()?;
    if domain > 0xffff || device > 0x1f || function > 7 {
        return None;
    }
    Some(format!("{domain:04x}:{bus:02x}:{device:02x}.{function:x}"))
}

/// Parse a kernel cpulist (`8-15,24-31`); `None` on malformed input or a CPU
/// beyond `CPU_SETSIZE`.
pub(crate) fn parse_cpulist(text: &str) -> Option<Vec<usize>> {
    let mut cpus = Vec::new();
    for part in text.trim().split(',').filter(|p| !p.is_empty()) {
        let (lo, hi) = match part.split_once('-') {
            Some((lo, hi)) => (lo.parse::<usize>().ok()?, hi.parse::<usize>().ok()?),
            None => {
                let cpu = part.parse::<usize>().ok()?;
                (cpu, cpu)
            }
        };
        if lo > hi || hi >= MAX_CPUS {
            return None;
        }
        cpus.extend(lo..=hi);
    }
    cpus.sort_unstable();
    cpus.dedup();
    Some(cpus)
}

/// The kernel cpulist form of ascending `cpus`.
pub(crate) fn format_cpulist(cpus: &[usize]) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < cpus.len() {
        let start = cpus[i];
        let mut end = start;
        while i + 1 < cpus.len() && cpus[i + 1] == end + 1 {
            i += 1;
            end = cpus[i];
        }
        out.push(if start == end {
            start.to_string()
        } else {
            format!("{start}-{end}")
        });
        i += 1;
    }
    out.join(",")
}

/// The CPUs the calling thread may run on.
#[cfg(target_os = "linux")]
pub(crate) fn allowed_cpus() -> std::io::Result<Vec<usize>> {
    // SAFETY: `cpu_set_t` is a plain bit array for which all-zero is the
    // empty set; `sched_getaffinity` writes at most `size_of::<cpu_set_t>()`
    // bytes into the live local `set`, and `CPU_ISSET` reads it with an index
    // below `CPU_SETSIZE`.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) != 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok((0..MAX_CPUS)
            .filter(|&c| libc::CPU_ISSET(c, &set))
            .collect())
    }
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn allowed_cpus() -> std::io::Result<Vec<usize>> {
    Err(std::io::Error::other("CPU affinity is Linux-only"))
}

/// Set thread `tid`'s affinity (`0` = the calling thread) to `cpus`.
#[cfg(target_os = "linux")]
pub(crate) fn set_affinity(tid: i32, cpus: &[usize]) -> std::io::Result<()> {
    // SAFETY: all-zero is the empty `cpu_set_t`; `CPU_SET` is called only
    // with indices below `CPU_SETSIZE` (`parse_cpulist` refuses larger ones
    // and `allowed_cpus` never yields one); `sched_setaffinity` reads exactly
    // `size_of::<cpu_set_t>()` bytes from the live local `set`.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        for &cpu in cpus.iter().filter(|&&c| c < MAX_CPUS) {
            libc::CPU_SET(cpu, &mut set);
        }
        if libc::sched_setaffinity(tid, std::mem::size_of::<libc::cpu_set_t>(), &set) != 0 {
            return Err(std::io::Error::last_os_error());
        }
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn set_affinity(_tid: i32, _cpus: &[usize]) -> std::io::Result<()> {
    Err(std::io::Error::other("CPU affinity is Linux-only"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_accepts_three_modes_and_refuses_anything_else() {
        for off in [None, Some(""), Some("0"), Some("off"), Some(" OFF ")] {
            assert_eq!(PlacementMode::parse(off), Ok(PlacementMode::Off), "{off:?}");
        }
        assert_eq!(
            PlacementMode::parse(Some("ranks")),
            Ok(PlacementMode::Ranks)
        );
        assert_eq!(
            PlacementMode::parse(Some("Process")),
            Ok(PlacementMode::Process)
        );
        for typo in ["1", "on", "rank", "node", "true"] {
            let error = PlacementMode::parse(Some(typo)).expect_err(typo);
            assert!(error.contains("off, ranks, process"), "{error}");
        }
    }

    #[test]
    fn driver_addresses_map_to_the_sysfs_name() {
        assert_eq!(sysfs_bdf("0000:81:00.0").as_deref(), Some("0000:81:00.0"));
        assert_eq!(
            sysfs_bdf("00000000:A1:00.0").as_deref(),
            Some("0000:a1:00.0")
        );
        assert_eq!(sysfs_bdf("0001:c1:1f.7\n").as_deref(), Some("0001:c1:1f.7"));
        for bad in [
            "",
            "81:00.0",
            "0000:81:00",
            "0000:81:20.0",
            "0000:81:00.8",
            "x:81:00.0",
        ] {
            assert_eq!(sysfs_bdf(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn cpulists_round_trip() {
        let node1 = parse_cpulist("8-15,24-31\n").expect("node 1");
        assert_eq!(
            node1,
            [8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31]
        );
        assert_eq!(format_cpulist(&node1), "8-15,24-31");
        assert_eq!(parse_cpulist("3,1,2,7").as_deref(), Some(&[1, 2, 3, 7][..]));
        assert_eq!(format_cpulist(&[1, 2, 3, 7]), "1-3,7");
        assert_eq!(parse_cpulist("").as_deref(), Some(&[][..]));
        for bad in ["5-3", "a", "1-", "1024", "0-1024"] {
            assert_eq!(parse_cpulist(bad), None, "{bad:?}");
        }
    }

    /// A two-node sysfs tree shaped like the four-card host: node 0 = 0-7,16-23,
    /// node 1 = 8-15,24-31; cards 0-2 on node 1, card 3 reports -1. Removed on
    /// drop.
    struct FakeSysfs(std::path::PathBuf);

    impl FakeSysfs {
        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for FakeSysfs {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn fake_sysfs() -> FakeSysfs {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let root = FakeSysfs(
            std::env::temp_dir().join(format!("ember-placement-sysfs-{}-{n}", std::process::id())),
        );
        for (node, list) in [(0, "0-7,16-23"), (1, "8-15,24-31")] {
            let dir = root.path().join(format!("devices/system/node/node{node}"));
            std::fs::create_dir_all(&dir).expect("node dir");
            std::fs::write(dir.join("cpulist"), format!("{list}\n")).expect("cpulist");
        }
        for (bus, node) in [("81", "1"), ("a1", "1"), ("c1", "1"), ("e1", "-1")] {
            let dir = root.path().join(format!("bus/pci/devices/0000:{bus}:00.0"));
            std::fs::create_dir_all(&dir).expect("device dir");
            std::fs::write(dir.join("numa_node"), format!("{node}\n")).expect("numa_node");
        }
        root
    }

    fn driver_address(gpu: i32) -> Result<String, String> {
        match gpu {
            0 => Ok("00000000:81:00.0".into()),
            1 => Ok("00000000:A1:00.0".into()),
            2 => Ok("00000000:C1:00.0".into()),
            3 => Ok("00000000:E1:00.0".into()),
            _ => Err("invalid device ordinal".into()),
        }
    }

    #[test]
    fn each_rank_gets_its_cards_node_within_the_allowed_cpus() {
        let sysfs = fake_sysfs();
        // A cpuset that excludes CPU 15 and 31 (e.g. an IRQ core kept free).
        let allowed: Vec<usize> = (0..32).filter(|c| *c != 15 && *c != 31).collect();
        let world = WorldPlacement::resolve(
            PlacementMode::Ranks,
            &[2, 0],
            driver_address,
            sysfs.path(),
            &allowed,
        );
        for rank in &world.ranks {
            assert_eq!(rank.node, Some(1));
            assert_eq!(format_cpulist(&rank.cpus), "8-14,24-30");
            assert_eq!(rank.skip, None);
        }
        assert_eq!(world.ranks[0].bus_id.as_deref(), Some("0000:c1:00.0"));
        assert!(!world.degraded());
        let line = world.summary().expect("ranks prints a line");
        assert!(line.starts_with("EMBER_NUMA_PLACEMENT=ranks: rank 0 gpu 2 0000:c1:00.0 node 1"));
        assert!(!line.contains("process cpus"), "{line}");
    }

    #[test]
    fn a_card_without_a_node_or_address_stays_unpinned_and_says_why() {
        let sysfs = fake_sysfs();
        let allowed: Vec<usize> = (0..32).collect();
        let world = WorldPlacement::resolve(
            PlacementMode::Process,
            &[0, 3, 9],
            driver_address,
            sysfs.path(),
            &allowed,
        );
        assert_eq!(world.ranks[0].skip, None);
        assert_eq!(world.ranks[1].cpus, Vec::<usize>::new());
        assert!(world.ranks[1]
            .skip
            .as_deref()
            .unwrap()
            .contains("no NUMA node"));
        assert!(world.ranks[2]
            .skip
            .as_deref()
            .unwrap()
            .contains("invalid device ordinal"));
        assert!(world.degraded());
        let line = world.summary().expect("process prints a line");
        assert!(line.ends_with("; process cpus 8-15,24-31"), "{line}");
        assert!(line.contains("rank 1 gpu 3 0000:e1:00.0 unpinned (the card reports no NUMA node)"));
    }

    #[test]
    fn a_node_outside_the_cpuset_leaves_the_rank_unpinned() {
        let sysfs = fake_sysfs();
        let node0: Vec<usize> = (0..8).chain(16..24).collect();
        let world = WorldPlacement::resolve(
            PlacementMode::Ranks,
            &[0],
            driver_address,
            sysfs.path(),
            &node0,
        );
        assert!(world.ranks[0]
            .skip
            .as_deref()
            .unwrap()
            .contains("no CPU this process may use"));
        // Nothing to pin is not a refusal.
        assert_eq!(world.pin_rank(0), None);
    }

    #[test]
    fn off_prints_nothing_and_pins_nothing() {
        let world = WorldPlacement {
            mode: PlacementMode::Off,
            ranks: Vec::new(),
        };
        assert_eq!(world.summary(), None);
        assert_eq!(world.pin_rank(0), None);
        assert_eq!(world.apply_process(), Ok(0));
    }

    /// The pin the rank thread takes is the mask the kernel reports back, and
    /// a thread it spawns inherits it.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_pinned_rank_thread_and_its_children_run_on_the_rank_cpus() {
        std::thread::spawn(|| {
            let allowed = allowed_cpus().expect("sched_getaffinity");
            let first = allowed[0];
            let world = WorldPlacement {
                mode: PlacementMode::Ranks,
                ranks: vec![RankNode {
                    gpu: 0,
                    bus_id: None,
                    node: Some(0),
                    cpus: vec![first],
                    skip: None,
                }],
            };
            assert_eq!(world.pin_rank(0), None);
            assert_eq!(allowed_cpus().expect("after the pin"), [first]);
            let child = std::thread::spawn(|| allowed_cpus().expect("child mask"))
                .join()
                .expect("child");
            assert_eq!(child, [first]);
        })
        .join()
        .expect("rank thread");
    }

    #[test]
    fn the_engram_switch_accepts_cards_and_refuses_anything_else() {
        for off in [None, Some(""), Some("0"), Some("off"), Some(" Off\n")] {
            assert_eq!(
                EngramPlacement::parse(off),
                Ok(EngramPlacement::Off),
                "{off:?}"
            );
        }
        assert_eq!(
            EngramPlacement::parse(Some(" CARDS ")),
            Ok(EngramPlacement::Cards)
        );
        for typo in ["1", "on", "card", "ranks", "node1", "true"] {
            let error = EngramPlacement::parse(Some(typo)).expect_err(typo);
            assert!(error.contains("off, cards"), "{error}");
            assert!(error.contains("EMBER_ENGRAM_PLACEMENT"), "{error}");
        }
    }

    #[test]
    fn cards_on_one_node_target_that_node_within_the_allowed_cpus() {
        let sysfs = fake_sysfs();
        let allowed: Vec<usize> = (0..32).filter(|c| *c != 15 && *c != 31).collect();
        let target = resolve_engram_target(&[0, 1, 2], driver_address, sysfs.path(), &allowed)
            .expect("every card on node 1");
        assert_eq!(target.node, 1);
        assert_eq!(format_cpulist(&target.cpus), "8-14,24-30");
    }

    #[test]
    fn cards_on_two_nodes_leave_the_warm_unplaced_and_say_why() {
        let sysfs = fake_sysfs();
        let dir = sysfs.path().join("bus/pci/devices/0000:41:00.0");
        std::fs::create_dir_all(&dir).expect("device dir");
        std::fs::write(dir.join("numa_node"), "0\n").expect("numa_node");
        let bus_id = |gpu| match gpu {
            4 => Ok("00000000:41:00.0".to_string()),
            other => driver_address(other),
        };
        let allowed: Vec<usize> = (0..32).collect();
        let why = resolve_engram_target(&[0, 4], bus_id, sysfs.path(), &allowed)
            .expect_err("node 1 and node 0");
        assert!(why.contains("span nodes 1 and 0"), "{why}");
    }

    #[test]
    fn an_unresolved_card_or_an_empty_cpu_set_leaves_the_warm_unplaced() {
        let sysfs = fake_sysfs();
        let all: Vec<usize> = (0..32).collect();
        let why = resolve_engram_target(&[0, 3], driver_address, sysfs.path(), &all)
            .expect_err("gpu 3 has no node");
        assert!(
            why.contains("gpu 3") && why.contains("no NUMA node"),
            "{why}"
        );
        let node0: Vec<usize> = (0..8).chain(16..24).collect();
        let why = resolve_engram_target(&[0], driver_address, sysfs.path(), &node0)
            .expect_err("node 1 is outside the cpuset");
        assert!(why.contains("no CPU this process may use"), "{why}");
        let why =
            resolve_engram_target(&[], driver_address, sysfs.path(), &all).expect_err("no card");
        assert!(why.contains("no card"), "{why}");
    }
}
