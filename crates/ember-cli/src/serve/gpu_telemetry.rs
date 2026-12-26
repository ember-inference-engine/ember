//! Live per-GPU NVML hardware telemetry for `/metrics`.
//!
//! Dynamically loads `libnvidia-ml.so.1` at boot (with zero compile-time or
//! link-time dependency on NVML) and resolves the physical GPU handles for the
//! world's CUDA PCI bus IDs. Scrapes on `/metrics` read a 1-second TTL-cached
//! snapshot on the HTTP front thread without touching the dispatch loop or any
//! CUDA stream.
//!
//! On hosts without CUDA or NVML (including CPU-only unit tests), opening
//! fails closed to `None` and `/metrics` emits no `ember_gpu_*` series.

use std::fmt::Write as _;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Minimum interval between live NVML hardware queries across rapid `/metrics`
/// scrapes.
const REFRESH_TTL: Duration = Duration::from_secs(1);

/// One GPU's point-in-time hardware telemetry reading.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GpuDeviceReading {
    pub(crate) rank: usize,
    pub(crate) gpu: i32,
    pub(crate) name: Option<String>,
    pub(crate) power_mw: Option<u32>,
    pub(crate) power_limit_mw: Option<u32>,
    pub(crate) temperature_c: Option<u32>,
    pub(crate) gpu_util_pct: Option<u32>,
    pub(crate) mem_util_pct: Option<u32>,
    pub(crate) mem_used_bytes: Option<u64>,
    pub(crate) mem_total_bytes: Option<u64>,
    pub(crate) sm_clock_mhz: Option<u32>,
    pub(crate) sm_max_clock_mhz: Option<u32>,
    pub(crate) mem_clock_mhz: Option<u32>,
    pub(crate) mem_max_clock_mhz: Option<u32>,
    pub(crate) gpc_vf_offset_mhz: Option<i32>,
    pub(crate) mem_vf_offset_mhz: Option<i32>,
}

/// Fleet snapshot of all locally attached GPUs for one `/metrics` scrape.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct GpuTelemetrySnapshot {
    pub(crate) devices: Vec<GpuDeviceReading>,
}

impl GpuTelemetrySnapshot {
    pub(crate) fn is_empty(&self) -> bool {
        self.devices.is_empty()
    }
}

trait GpuProbeBackend: Send {
    fn sample(&self) -> GpuTelemetrySnapshot;
}

struct CachedGpuTelemetry {
    backend: Box<dyn GpuProbeBackend>,
    ttl: Duration,
    last_sampled: Option<Instant>,
    cached: GpuTelemetrySnapshot,
}

/// Shareable live GPU telemetry handle attached once at boot on
/// `front::MetricsSnapshot`.
#[derive(Clone)]
pub(crate) struct GpuTelemetryHandle {
    inner: Arc<Mutex<CachedGpuTelemetry>>,
}

impl std::fmt::Debug for GpuTelemetryHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuTelemetryHandle").finish_non_exhaustive()
    }
}

impl GpuTelemetryHandle {
    /// Resolve PCI bus IDs for `(rank, cuda_device_ordinal)` pairs and open a
    /// dynamic NVML telemetry session. Returns `None` when built without CUDA,
    /// when no PCI bus IDs resolve, when `libnvidia-ml` is absent, or when
    /// NVML cannot resolve any target device.
    pub(crate) fn try_open_for_devices(targets: &[(usize, i32)]) -> Option<Self> {
        if targets.is_empty() {
            return None;
        }
        let mut resolved: Vec<(usize, i32, String)> = Vec::with_capacity(targets.len());
        for &(rank, gpu) in targets {
            if let Ok(bus_id) = ember_cuda::Cuda::pci_bus_id(gpu) {
                if !bus_id.trim().is_empty() {
                    resolved.push((rank, gpu, bus_id));
                }
            }
        }
        if resolved.is_empty() {
            return None;
        }
        let backend = nvml::NvmlBackend::open(&resolved)?;
        Some(Self::from_backend(Box::new(backend), REFRESH_TTL))
    }

    fn from_backend(backend: Box<dyn GpuProbeBackend>, ttl: Duration) -> Self {
        Self {
            inner: Arc::new(Mutex::new(CachedGpuTelemetry {
                backend,
                ttl,
                last_sampled: None,
                cached: GpuTelemetrySnapshot::default(),
            })),
        }
    }

    #[cfg(test)]
    pub(crate) fn from_snapshot_for_test(snapshot: GpuTelemetrySnapshot) -> Self {
        struct StaticBackend(GpuTelemetrySnapshot);
        impl GpuProbeBackend for StaticBackend {
            fn sample(&self) -> GpuTelemetrySnapshot {
                self.0.clone()
            }
        }
        Self::from_backend(Box::new(StaticBackend(snapshot)), Duration::ZERO)
    }

    /// Take a TTL-cached hardware telemetry snapshot for one `/metrics` scrape.
    pub(crate) fn snapshot(&self) -> Option<GpuTelemetrySnapshot> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        let fresh = guard
            .last_sampled
            .is_some_and(|prev| now.saturating_duration_since(prev) < guard.ttl);
        if !fresh {
            guard.cached = guard.backend.sample();
            guard.last_sampled = Some(now);
        }
        if guard.cached.is_empty() {
            None
        } else {
            Some(guard.cached.clone())
        }
    }
}

fn push_prom_label_escaped(out: &mut String, raw: &str) {
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => {}
            other => out.push(other),
        }
    }
}

fn push_json_escaped_key(out: &mut String, key: &str) {
    out.push('"');
    for ch in key.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            other => out.push(other),
        }
    }
    out.push('"');
}

fn push_milliwatts_as_watts(out: &mut String, mw: u32) {
    let whole = mw / 1000;
    let frac = mw % 1000;
    let _ = write!(out, "{whole}.{frac:03}");
}

fn push_prom_family_u64(
    out: &mut String,
    name: &str,
    help: &str,
    devices: &[GpuDeviceReading],
    extract: impl Fn(&GpuDeviceReading) -> Option<u64>,
) {
    if !devices.iter().any(|d| extract(d).is_some()) {
        return;
    }
    let _ = write!(out, "# HELP {name} {help}\n# TYPE {name} gauge\n");
    for d in devices {
        if let Some(val) = extract(d) {
            let _ = writeln!(out, "{name}{{rank=\"{}\",gpu=\"{}\"}} {val}", d.rank, d.gpu);
        }
    }
}

fn push_prom_family_i64(
    out: &mut String,
    name: &str,
    help: &str,
    devices: &[GpuDeviceReading],
    extract: impl Fn(&GpuDeviceReading) -> Option<i64>,
) {
    if !devices.iter().any(|d| extract(d).is_some()) {
        return;
    }
    let _ = write!(out, "# HELP {name} {help}\n# TYPE {name} gauge\n");
    for d in devices {
        if let Some(val) = extract(d) {
            let _ = writeln!(out, "{name}{{rank=\"{}\",gpu=\"{}\"}} {val}", d.rank, d.gpu);
        }
    }
}

fn push_prom_family_mw(
    out: &mut String,
    name: &str,
    help: &str,
    devices: &[GpuDeviceReading],
    extract: impl Fn(&GpuDeviceReading) -> Option<u32>,
) {
    if !devices.iter().any(|d| extract(d).is_some()) {
        return;
    }
    let _ = write!(out, "# HELP {name} {help}\n# TYPE {name} gauge\n");
    for d in devices {
        if let Some(mw) = extract(d) {
            let _ = write!(out, "{name}{{rank=\"{}\",gpu=\"{}\"}} ", d.rank, d.gpu);
            push_milliwatts_as_watts(out, mw);
            out.push('\n');
        }
    }
}

/// Append live `ember_gpu_*` Prometheus gauges onto `out`.
pub(in crate::serve) fn append_gpu_telemetry_text(out: &mut String, snap: &GpuTelemetrySnapshot) {
    if snap.devices.is_empty() {
        return;
    }
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    if snap.devices.iter().any(|d| d.name.is_some()) {
        out.push_str(
            "# HELP ember_gpu_info Static hardware identity for each GPU served by this Ember instance.\n\
             # TYPE ember_gpu_info gauge\n",
        );
        for d in &snap.devices {
            if let Some(name) = d.name.as_deref() {
                let _ = write!(
                    out,
                    "ember_gpu_info{{rank=\"{}\",gpu=\"{}\",name=\"",
                    d.rank, d.gpu
                );
                push_prom_label_escaped(out, name);
                out.push_str("\"} 1\n");
            }
        }
    }
    push_prom_family_mw(
        out,
        "ember_gpu_power_watts",
        "Instantaneous board power draw in watts reported by NVML.",
        &snap.devices,
        |d| d.power_mw,
    );
    push_prom_family_mw(
        out,
        "ember_gpu_power_limit_watts",
        "Enforced (or management) GPU power cap in watts reported by NVML.",
        &snap.devices,
        |d| d.power_limit_mw,
    );
    push_prom_family_u64(
        out,
        "ember_gpu_temperature_celsius",
        "GPU die temperature in degrees Celsius reported by NVML.",
        &snap.devices,
        |d| d.temperature_c.map(u64::from),
    );
    push_prom_family_u64(
        out,
        "ember_gpu_utilization_percent",
        "GPU compute utilization percentage (0-100) reported by NVML.",
        &snap.devices,
        |d| d.gpu_util_pct.map(u64::from),
    );
    push_prom_family_u64(
        out,
        "ember_gpu_memory_utilization_percent",
        "GPU memory controller utilization percentage (0-100) reported by NVML.",
        &snap.devices,
        |d| d.mem_util_pct.map(u64::from),
    );
    push_prom_family_u64(
        out,
        "ember_gpu_memory_used_bytes",
        "Allocated physical device memory in bytes reported by NVML.",
        &snap.devices,
        |d| d.mem_used_bytes,
    );
    push_prom_family_u64(
        out,
        "ember_gpu_memory_total_bytes",
        "Total physical device memory in bytes reported by NVML.",
        &snap.devices,
        |d| d.mem_total_bytes,
    );
    push_prom_family_u64(
        out,
        "ember_gpu_sm_clock_mhz",
        "Current GPU SM clock frequency in MHz reported by NVML.",
        &snap.devices,
        |d| d.sm_clock_mhz.map(u64::from),
    );
    push_prom_family_u64(
        out,
        "ember_gpu_sm_max_clock_mhz",
        "Maximum GPU SM clock frequency in MHz reported by NVML.",
        &snap.devices,
        |d| d.sm_max_clock_mhz.map(u64::from),
    );
    push_prom_family_u64(
        out,
        "ember_gpu_mem_clock_mhz",
        "Current GPU memory clock frequency in MHz reported by NVML.",
        &snap.devices,
        |d| d.mem_clock_mhz.map(u64::from),
    );
    push_prom_family_u64(
        out,
        "ember_gpu_mem_max_clock_mhz",
        "Maximum GPU memory clock frequency in MHz reported by NVML.",
        &snap.devices,
        |d| d.mem_max_clock_mhz.map(u64::from),
    );
    push_prom_family_i64(
        out,
        "ember_gpu_gpc_clock_vf_offset_mhz",
        "Active GPC/core VF clock offset in MHz reported by NVML (0 at stock clocks).",
        &snap.devices,
        |d| d.gpc_vf_offset_mhz.map(i64::from),
    );
    push_prom_family_i64(
        out,
        "ember_gpu_mem_clock_vf_offset_mhz",
        "Active memory VF clock offset in MHz reported by NVML (0 at stock clocks).",
        &snap.devices,
        |d| d.mem_vf_offset_mhz.map(i64::from),
    );
}

fn gpu_info_key(d: &GpuDeviceReading, name: &str) -> String {
    let mut key = format!(
        "ember_gpu_info{{rank=\"{}\",gpu=\"{}\",name=\"",
        d.rank, d.gpu
    );
    push_prom_label_escaped(&mut key, name);
    key.push_str("\"}");
    key
}

fn gpu_series_key(metric: &str, d: &GpuDeviceReading) -> String {
    format!("{metric}{{rank=\"{}\",gpu=\"{}\"}}", d.rank, d.gpu)
}

/// Append live `ember_gpu_*` gauge fields onto a JSON object buffer (before the
/// closing `}`).
pub(in crate::serve) fn append_gpu_telemetry_json_fields(
    out: &mut String,
    mut has_existing: bool,
    snap: &GpuTelemetrySnapshot,
) {
    let mut emit_raw = |key: &str, value_writer: &mut dyn FnMut(&mut String)| {
        if has_existing {
            out.push(',');
        }
        has_existing = true;
        push_json_escaped_key(out, key);
        out.push(':');
        value_writer(out);
    };

    for d in &snap.devices {
        if let Some(name) = d.name.as_deref() {
            let key = gpu_info_key(d, name);
            emit_raw(&key, &mut |dst| dst.push('1'));
        }
        if let Some(mw) = d.power_mw {
            let key = gpu_series_key("ember_gpu_power_watts", d);
            emit_raw(&key, &mut |dst| push_milliwatts_as_watts(dst, mw));
        }
        if let Some(mw) = d.power_limit_mw {
            let key = gpu_series_key("ember_gpu_power_limit_watts", d);
            emit_raw(&key, &mut |dst| push_milliwatts_as_watts(dst, mw));
        }
        if let Some(v) = d.temperature_c {
            let key = gpu_series_key("ember_gpu_temperature_celsius", d);
            emit_raw(&key, &mut |dst| {
                let _ = write!(dst, "{v}");
            });
        }
        if let Some(v) = d.gpu_util_pct {
            let key = gpu_series_key("ember_gpu_utilization_percent", d);
            emit_raw(&key, &mut |dst| {
                let _ = write!(dst, "{v}");
            });
        }
        if let Some(v) = d.mem_util_pct {
            let key = gpu_series_key("ember_gpu_memory_utilization_percent", d);
            emit_raw(&key, &mut |dst| {
                let _ = write!(dst, "{v}");
            });
        }
        if let Some(v) = d.mem_used_bytes {
            let key = gpu_series_key("ember_gpu_memory_used_bytes", d);
            emit_raw(&key, &mut |dst| {
                let _ = write!(dst, "{v}");
            });
        }
        if let Some(v) = d.mem_total_bytes {
            let key = gpu_series_key("ember_gpu_memory_total_bytes", d);
            emit_raw(&key, &mut |dst| {
                let _ = write!(dst, "{v}");
            });
        }
        if let Some(v) = d.sm_clock_mhz {
            let key = gpu_series_key("ember_gpu_sm_clock_mhz", d);
            emit_raw(&key, &mut |dst| {
                let _ = write!(dst, "{v}");
            });
        }
        if let Some(v) = d.sm_max_clock_mhz {
            let key = gpu_series_key("ember_gpu_sm_max_clock_mhz", d);
            emit_raw(&key, &mut |dst| {
                let _ = write!(dst, "{v}");
            });
        }
        if let Some(v) = d.mem_clock_mhz {
            let key = gpu_series_key("ember_gpu_mem_clock_mhz", d);
            emit_raw(&key, &mut |dst| {
                let _ = write!(dst, "{v}");
            });
        }
        if let Some(v) = d.mem_max_clock_mhz {
            let key = gpu_series_key("ember_gpu_mem_max_clock_mhz", d);
            emit_raw(&key, &mut |dst| {
                let _ = write!(dst, "{v}");
            });
        }
        if let Some(v) = d.gpc_vf_offset_mhz {
            let key = gpu_series_key("ember_gpu_gpc_clock_vf_offset_mhz", d);
            emit_raw(&key, &mut |dst| {
                let _ = write!(dst, "{v}");
            });
        }
        if let Some(v) = d.mem_vf_offset_mhz {
            let key = gpu_series_key("ember_gpu_mem_clock_vf_offset_mhz", d);
            emit_raw(&key, &mut |dst| {
                let _ = write!(dst, "{v}");
            });
        }
    }
}

/// Insert live `ember_gpu_*` gauge fields into a parsed JSON metrics object.
pub(in crate::serve) fn insert_gpu_telemetry_json(
    value: &mut serde_json::Value,
    snap: &GpuTelemetrySnapshot,
) {
    let Some(map) = value.as_object_mut() else {
        return;
    };
    for d in &snap.devices {
        if let Some(name) = d.name.as_deref() {
            map.insert(gpu_info_key(d, name), 1u64.into());
        }
        if let Some(mw) = d.power_mw {
            if let Some(n) = serde_json::Number::from_f64(f64::from(mw) / 1000.0) {
                map.insert(
                    gpu_series_key("ember_gpu_power_watts", d),
                    serde_json::Value::Number(n),
                );
            }
        }
        if let Some(mw) = d.power_limit_mw {
            if let Some(n) = serde_json::Number::from_f64(f64::from(mw) / 1000.0) {
                map.insert(
                    gpu_series_key("ember_gpu_power_limit_watts", d),
                    serde_json::Value::Number(n),
                );
            }
        }
        if let Some(v) = d.temperature_c {
            map.insert(gpu_series_key("ember_gpu_temperature_celsius", d), v.into());
        }
        if let Some(v) = d.gpu_util_pct {
            map.insert(gpu_series_key("ember_gpu_utilization_percent", d), v.into());
        }
        if let Some(v) = d.mem_util_pct {
            map.insert(
                gpu_series_key("ember_gpu_memory_utilization_percent", d),
                v.into(),
            );
        }
        if let Some(v) = d.mem_used_bytes {
            map.insert(gpu_series_key("ember_gpu_memory_used_bytes", d), v.into());
        }
        if let Some(v) = d.mem_total_bytes {
            map.insert(gpu_series_key("ember_gpu_memory_total_bytes", d), v.into());
        }
        if let Some(v) = d.sm_clock_mhz {
            map.insert(gpu_series_key("ember_gpu_sm_clock_mhz", d), v.into());
        }
        if let Some(v) = d.sm_max_clock_mhz {
            map.insert(gpu_series_key("ember_gpu_sm_max_clock_mhz", d), v.into());
        }
        if let Some(v) = d.mem_clock_mhz {
            map.insert(gpu_series_key("ember_gpu_mem_clock_mhz", d), v.into());
        }
        if let Some(v) = d.mem_max_clock_mhz {
            map.insert(gpu_series_key("ember_gpu_mem_max_clock_mhz", d), v.into());
        }
        if let Some(v) = d.gpc_vf_offset_mhz {
            map.insert(
                gpu_series_key("ember_gpu_gpc_clock_vf_offset_mhz", d),
                v.into(),
            );
        }
        if let Some(v) = d.mem_vf_offset_mhz {
            map.insert(
                gpu_series_key("ember_gpu_mem_clock_vf_offset_mhz", d),
                v.into(),
            );
        }
    }
}

#[cfg(unix)]
mod nvml {
    use super::{GpuDeviceReading, GpuProbeBackend, GpuTelemetrySnapshot};
    use libc::{c_char, c_int, c_uint, c_ulonglong, c_void};
    use std::ffi::{CStr, CString};

    type NvmlReturn = c_uint;
    type NvmlDevice = *mut c_void;
    type NvmlClockType = c_uint;
    type NvmlTempSensor = c_uint;
    type NvmlPstate = c_uint;

    const NVML_SUCCESS: NvmlReturn = 0;
    const NVML_CLOCK_GRAPHICS: NvmlClockType = 0;
    const NVML_CLOCK_SM: NvmlClockType = 1;
    const NVML_CLOCK_MEM: NvmlClockType = 2;
    const NVML_TEMPERATURE_GPU: NvmlTempSensor = 0;
    const NVML_PSTATE_0: NvmlPstate = 0;

    #[repr(C)]
    struct NvmlUtilization {
        gpu: c_uint,
        memory: c_uint,
    }

    #[repr(C)]
    struct NvmlMemory {
        total: c_ulonglong,
        free: c_ulonglong,
        used: c_ulonglong,
    }

    #[repr(C)]
    struct NvmlTemperatureV1 {
        version: c_uint,
        sensor_type: NvmlTempSensor,
        temperature: c_int,
    }

    const NVML_TEMPERATURE_V1: c_uint =
        (std::mem::size_of::<NvmlTemperatureV1>() as c_uint) | (1u32 << 24);

    #[repr(C)]
    struct NvmlClockOffsetV1 {
        version: c_uint,
        clock_type: NvmlClockType,
        pstate: NvmlPstate,
        clock_offset_mhz: c_int,
        min_clock_offset_mhz: c_int,
        max_clock_offset_mhz: c_int,
    }

    const NVML_CLOCK_OFFSET_V1: c_uint =
        (std::mem::size_of::<NvmlClockOffsetV1>() as c_uint) | (1u32 << 24);

    type FnInit = unsafe extern "C" fn() -> NvmlReturn;
    type FnShutdown = unsafe extern "C" fn() -> NvmlReturn;
    type FnHandleByPci = unsafe extern "C" fn(*const c_char, *mut NvmlDevice) -> NvmlReturn;
    type FnGetName = unsafe extern "C" fn(NvmlDevice, *mut c_char, c_uint) -> NvmlReturn;
    type FnGetU32 = unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> NvmlReturn;
    type FnGetTemp = unsafe extern "C" fn(NvmlDevice, NvmlTempSensor, *mut c_uint) -> NvmlReturn;
    type FnGetTempV = unsafe extern "C" fn(NvmlDevice, *mut NvmlTemperatureV1) -> NvmlReturn;
    type FnGetUtil = unsafe extern "C" fn(NvmlDevice, *mut NvmlUtilization) -> NvmlReturn;
    type FnGetMem = unsafe extern "C" fn(NvmlDevice, *mut NvmlMemory) -> NvmlReturn;
    type FnGetClock = unsafe extern "C" fn(NvmlDevice, NvmlClockType, *mut c_uint) -> NvmlReturn;
    type FnGetI32 = unsafe extern "C" fn(NvmlDevice, *mut c_int) -> NvmlReturn;
    type FnGetClockOffsets = unsafe extern "C" fn(NvmlDevice, *mut NvmlClockOffsetV1) -> NvmlReturn;

    struct NvmlTarget {
        rank: usize,
        gpu: i32,
        handle: NvmlDevice,
        name: Option<String>,
    }

    pub(super) struct NvmlBackend {
        lib: *mut c_void,
        shutdown: FnShutdown,
        power_usage: Option<FnGetU32>,
        enforced_power_limit: Option<FnGetU32>,
        power_mgmt_limit: Option<FnGetU32>,
        temp_v: Option<FnGetTempV>,
        temp_legacy: Option<FnGetTemp>,
        utilization: Option<FnGetUtil>,
        memory_info: Option<FnGetMem>,
        clock_info: Option<FnGetClock>,
        max_clock_info: Option<FnGetClock>,
        gpc_vf_offset: Option<FnGetI32>,
        mem_vf_offset: Option<FnGetI32>,
        clock_offsets: Option<FnGetClockOffsets>,
        targets: Vec<NvmlTarget>,
    }

    // SAFETY: NVML library handles and `nvmlDevice_t` handles are process-wide
    // opaque handles thread-safe under NVML's API contract, and `NvmlBackend`
    // is exclusively accessed under `GpuTelemetryHandle`'s `Mutex`.
    unsafe impl Send for NvmlBackend {}

    impl Drop for NvmlBackend {
        fn drop(&mut self) {
            // SAFETY: `NvmlBackend::open` succeeded on `nvmlInit*` before
            // constructing `self`, so calling `nvmlShutdown` once pairs the
            // library refcount before `dlclose`.
            unsafe {
                let _ = (self.shutdown)();
            }
            // SAFETY: `self.lib` is a non-null handle returned by `dlopen` and
            // owned exclusively by `self`.
            unsafe {
                libc::dlclose(self.lib);
            }
        }
    }

    /// Resolve an exported C symbol from an open shared library handle.
    ///
    /// # Safety
    /// `lib` must be a live handle returned by `libc::dlopen`, and `T` must be
    /// a `Copy` `extern "C" fn` type whose signature matches the C ABI of
    /// `name_nul` in `libnvidia-ml`.
    unsafe fn load_sym<T: Copy>(lib: *mut c_void, name_nul: &'static [u8]) -> Option<T> {
        let cname = CStr::from_bytes_with_nul(name_nul).ok()?;
        // SAFETY: Caller guarantees `lib` is a valid `dlopen` handle and
        // `cname` is a NUL-terminated C string validated above.
        let ptr = unsafe { libc::dlsym(lib, cname.as_ptr()) };
        if ptr.is_null() {
            return None;
        }
        debug_assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<*mut c_void>());
        // SAFETY: POSIX guarantees function addresses returned by `dlsym` fit
        // in `*mut c_void`, `ptr` is non-null, and the caller guarantees `T`
        // matches the exported NVML C function signature.
        Some(unsafe { std::mem::transmute_copy(&ptr) })
    }

    impl NvmlBackend {
        pub(super) fn open(targets: &[(usize, i32, String)]) -> Option<Self> {
            let mut lib: *mut c_void = std::ptr::null_mut();
            for candidate_bytes in [b"libnvidia-ml.so.1\0".as_slice(), b"libnvidia-ml.so\0"] {
                let Ok(candidate) = CStr::from_bytes_with_nul(candidate_bytes) else {
                    continue;
                };
                // SAFETY: `candidate` is a valid NUL-terminated C string;
                // `RTLD_LAZY | RTLD_LOCAL` loads NVML without polluting the
                // global symbol table.
                let opened =
                    unsafe { libc::dlopen(candidate.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
                if !opened.is_null() {
                    lib = opened;
                    break;
                }
            }
            if lib.is_null() {
                return None;
            }

            // SAFETY: `lib` is a non-null `dlopen` handle to `libnvidia-ml` and
            // each function type matches the corresponding `nvml.h` prototype.
            let init: Option<FnInit> =
                unsafe { load_sym(lib, b"nvmlInit_v2\0").or_else(|| load_sym(lib, b"nvmlInit\0")) };
            // SAFETY: `lib` is live and `FnShutdown` matches `nvmlShutdown`.
            let shutdown: Option<FnShutdown> = unsafe { load_sym(lib, b"nvmlShutdown\0") };
            // SAFETY: `lib` is live and `FnHandleByPci` matches
            // `nvmlDeviceGetHandleByPciBusId[_v2]`.
            let handle_by_pci: Option<FnHandleByPci> = unsafe {
                load_sym(lib, b"nvmlDeviceGetHandleByPciBusId_v2\0")
                    .or_else(|| load_sym(lib, b"nvmlDeviceGetHandleByPciBusId\0"))
            };

            let (Some(init), Some(shutdown), Some(handle_by_pci)) = (init, shutdown, handle_by_pci)
            else {
                // SAFETY: `lib` is non-null and owned locally on this early
                // error exit before `NvmlBackend` is constructed.
                unsafe {
                    libc::dlclose(lib);
                }
                return None;
            };

            // SAFETY: `init` is the resolved `nvmlInit[_v2]` entry point; it
            // takes no arguments and increments NVML's internal init refcount.
            if unsafe { init() } != NVML_SUCCESS {
                // SAFETY: `lib` is non-null and `init` failed, so only
                // `dlclose` is required.
                unsafe {
                    libc::dlclose(lib);
                }
                return None;
            }

            // SAFETY: `lib` is live and each `Fn*` type matches the
            // corresponding `nvml.h` prototype.
            let get_name: Option<FnGetName> = unsafe { load_sym(lib, b"nvmlDeviceGetName\0") };
            // SAFETY: Matches `nvmlDeviceGetPowerUsage` in `nvml.h`.
            let power_usage: Option<FnGetU32> =
                unsafe { load_sym(lib, b"nvmlDeviceGetPowerUsage\0") };
            // SAFETY: Matches `nvmlDeviceGetEnforcedPowerLimit` in `nvml.h`.
            let enforced_power_limit: Option<FnGetU32> =
                unsafe { load_sym(lib, b"nvmlDeviceGetEnforcedPowerLimit\0") };
            // SAFETY: Matches `nvmlDeviceGetPowerManagementLimit` in `nvml.h`.
            let power_mgmt_limit: Option<FnGetU32> =
                unsafe { load_sym(lib, b"nvmlDeviceGetPowerManagementLimit\0") };
            // SAFETY: Matches `nvmlDeviceGetTemperatureV` in `nvml.h`.
            let temp_v: Option<FnGetTempV> =
                unsafe { load_sym(lib, b"nvmlDeviceGetTemperatureV\0") };
            // SAFETY: Matches `nvmlDeviceGetTemperature` in `nvml.h`.
            let temp_legacy: Option<FnGetTemp> =
                unsafe { load_sym(lib, b"nvmlDeviceGetTemperature\0") };
            // SAFETY: Matches `nvmlDeviceGetUtilizationRates` in `nvml.h`.
            let utilization: Option<FnGetUtil> =
                unsafe { load_sym(lib, b"nvmlDeviceGetUtilizationRates\0") };
            // SAFETY: Matches `nvmlDeviceGetMemoryInfo` in `nvml.h`.
            let memory_info: Option<FnGetMem> =
                unsafe { load_sym(lib, b"nvmlDeviceGetMemoryInfo\0") };
            // SAFETY: Matches `nvmlDeviceGetClockInfo` in `nvml.h`.
            let clock_info: Option<FnGetClock> =
                unsafe { load_sym(lib, b"nvmlDeviceGetClockInfo\0") };
            // SAFETY: Matches `nvmlDeviceGetMaxClockInfo` in `nvml.h`.
            let max_clock_info: Option<FnGetClock> =
                unsafe { load_sym(lib, b"nvmlDeviceGetMaxClockInfo\0") };
            // SAFETY: Matches `nvmlDeviceGetGpcClkVfOffset[_v2]` in `nvml.h`.
            let gpc_vf_offset: Option<FnGetI32> = unsafe {
                load_sym(lib, b"nvmlDeviceGetGpcClkVfOffset\0")
                    .or_else(|| load_sym(lib, b"nvmlDeviceGetGpcClkVfOffset_v2\0"))
            };
            // SAFETY: Matches `nvmlDeviceGetMemClkVfOffset[_v2]` in `nvml.h`.
            let mem_vf_offset: Option<FnGetI32> = unsafe {
                load_sym(lib, b"nvmlDeviceGetMemClkVfOffset\0")
                    .or_else(|| load_sym(lib, b"nvmlDeviceGetMemClkVfOffset_v2\0"))
            };
            // SAFETY: Matches `nvmlDeviceGetClockOffsets` in `nvml.h`.
            let clock_offsets: Option<FnGetClockOffsets> =
                unsafe { load_sym(lib, b"nvmlDeviceGetClockOffsets\0") };

            let mut resolved = Vec::with_capacity(targets.len());
            for (rank, gpu, bus_id) in targets {
                let Ok(c_bus) = CString::new(bus_id.trim()) else {
                    continue;
                };
                let mut dev: NvmlDevice = std::ptr::null_mut();
                // SAFETY: `c_bus` is a NUL-terminated PCI bus ID string and
                // `dev` is a live writable local; NVML initialized above.
                let rc = unsafe { handle_by_pci(c_bus.as_ptr(), &mut dev) };
                if rc != NVML_SUCCESS || dev.is_null() {
                    continue;
                }
                let name = get_name.and_then(|f| {
                    let mut buf = [0 as c_char; 96];
                    // SAFETY: `dev` is a valid NVML device handle and `buf` is
                    // a live writable buffer whose length is passed as
                    // `buf.len()`. The final byte is forced to NUL before
                    // reading via `CStr::from_ptr`.
                    let rc = unsafe { f(dev, buf.as_mut_ptr(), buf.len() as c_uint) };
                    if rc != NVML_SUCCESS {
                        return None;
                    }
                    buf[buf.len() - 1] = 0;
                    // SAFETY: `buf` is NUL-terminated within its bounds.
                    let s = unsafe { CStr::from_ptr(buf.as_ptr()) }
                        .to_string_lossy()
                        .trim()
                        .to_owned();
                    (!s.is_empty()).then_some(s)
                });
                resolved.push(NvmlTarget {
                    rank: *rank,
                    gpu: *gpu,
                    handle: dev,
                    name,
                });
            }

            if resolved.is_empty() {
                // SAFETY: `nvmlInit` succeeded above and `lib` is non-null;
                // unwind both cleanly before returning `None`.
                unsafe {
                    let _ = shutdown();
                    libc::dlclose(lib);
                }
                return None;
            }

            Some(Self {
                lib,
                shutdown,
                power_usage,
                enforced_power_limit,
                power_mgmt_limit,
                temp_v,
                temp_legacy,
                utilization,
                memory_info,
                clock_info,
                max_clock_info,
                gpc_vf_offset,
                mem_vf_offset,
                clock_offsets,
                targets: resolved,
            })
        }

        fn query_u32(f: Option<FnGetU32>, dev: NvmlDevice) -> Option<u32> {
            let f = f?;
            let mut val: c_uint = 0;
            // SAFETY: `dev` is a live NVML device handle initialized by
            // `NvmlBackend::open` and `val` is a valid writable local.
            if unsafe { f(dev, &mut val) } == NVML_SUCCESS {
                Some(val)
            } else {
                None
            }
        }

        fn query_clock(f: Option<FnGetClock>, dev: NvmlDevice, kind: NvmlClockType) -> Option<u32> {
            let f = f?;
            let mut val: c_uint = 0;
            // SAFETY: `dev` is a live NVML device handle and `val` is a valid
            // writable local.
            if unsafe { f(dev, kind, &mut val) } == NVML_SUCCESS {
                Some(val)
            } else {
                None
            }
        }

        fn query_temp(&self, dev: NvmlDevice) -> Option<u32> {
            if let Some(f) = self.temp_v {
                let mut info = NvmlTemperatureV1 {
                    version: NVML_TEMPERATURE_V1,
                    sensor_type: NVML_TEMPERATURE_GPU,
                    temperature: 0,
                };
                // SAFETY: `dev` is a live NVML device handle and `info` has
                // its version header set to `NVML_TEMPERATURE_V1`.
                if unsafe { f(dev, &mut info) } == NVML_SUCCESS && info.temperature >= 0 {
                    return Some(info.temperature as u32);
                }
            }
            let f = self.temp_legacy?;
            let mut temp: c_uint = 0;
            // SAFETY: `dev` is a live NVML device handle and `temp` is a valid
            // writable local.
            if unsafe { f(dev, NVML_TEMPERATURE_GPU, &mut temp) } == NVML_SUCCESS {
                Some(temp)
            } else {
                None
            }
        }

        fn query_vf_offset(
            &self,
            dev: NvmlDevice,
            direct: Option<FnGetI32>,
            clock_type: NvmlClockType,
        ) -> Option<i32> {
            if let Some(f) = direct {
                let mut offset: c_int = 0;
                // SAFETY: `dev` is a live NVML device handle and `offset` is a
                // valid writable local.
                if unsafe { f(dev, &mut offset) } == NVML_SUCCESS {
                    return Some(offset);
                }
            }
            let f = self.clock_offsets?;
            let mut info = NvmlClockOffsetV1 {
                version: NVML_CLOCK_OFFSET_V1,
                clock_type,
                pstate: NVML_PSTATE_0,
                clock_offset_mhz: 0,
                min_clock_offset_mhz: 0,
                max_clock_offset_mhz: 0,
            };
            // SAFETY: `dev` is a live NVML device handle and `info` carries
            // the `NVML_CLOCK_OFFSET_V1` struct version header.
            if unsafe { f(dev, &mut info) } == NVML_SUCCESS {
                Some(info.clock_offset_mhz)
            } else {
                None
            }
        }
    }

    impl GpuProbeBackend for NvmlBackend {
        fn sample(&self) -> GpuTelemetrySnapshot {
            let mut devices = Vec::with_capacity(self.targets.len());
            for target in &self.targets {
                let dev = target.handle;
                let power_mw = Self::query_u32(self.power_usage, dev);
                let power_limit_mw = Self::query_u32(self.enforced_power_limit, dev)
                    .or_else(|| Self::query_u32(self.power_mgmt_limit, dev));
                let temperature_c = self.query_temp(dev);
                let (gpu_util_pct, mem_util_pct) = self
                    .utilization
                    .and_then(|f| {
                        let mut util = NvmlUtilization { gpu: 0, memory: 0 };
                        // SAFETY: `dev` is a live NVML device handle and `util`
                        // is a writable `nvmlUtilization_t` struct.
                        (unsafe { f(dev, &mut util) } == NVML_SUCCESS)
                            .then_some((Some(util.gpu), Some(util.memory)))
                    })
                    .unwrap_or((None, None));
                let (mem_used_bytes, mem_total_bytes) = self
                    .memory_info
                    .and_then(|f| {
                        let mut mem = NvmlMemory {
                            total: 0,
                            free: 0,
                            used: 0,
                        };
                        // SAFETY: `dev` is a live NVML device handle and `mem`
                        // is a writable `nvmlMemory_t` struct.
                        (unsafe { f(dev, &mut mem) } == NVML_SUCCESS)
                            .then_some((Some(mem.used), Some(mem.total)))
                    })
                    .unwrap_or((None, None));
                let sm_clock_mhz = Self::query_clock(self.clock_info, dev, NVML_CLOCK_SM);
                let sm_max_clock_mhz = Self::query_clock(self.max_clock_info, dev, NVML_CLOCK_SM);
                let mem_clock_mhz = Self::query_clock(self.clock_info, dev, NVML_CLOCK_MEM);
                let mem_max_clock_mhz = Self::query_clock(self.max_clock_info, dev, NVML_CLOCK_MEM);
                let gpc_vf_offset_mhz =
                    self.query_vf_offset(dev, self.gpc_vf_offset, NVML_CLOCK_GRAPHICS);
                let mem_vf_offset_mhz =
                    self.query_vf_offset(dev, self.mem_vf_offset, NVML_CLOCK_MEM);

                devices.push(GpuDeviceReading {
                    rank: target.rank,
                    gpu: target.gpu,
                    name: target.name.clone(),
                    power_mw,
                    power_limit_mw,
                    temperature_c,
                    gpu_util_pct,
                    mem_util_pct,
                    mem_used_bytes,
                    mem_total_bytes,
                    sm_clock_mhz,
                    sm_max_clock_mhz,
                    mem_clock_mhz,
                    mem_max_clock_mhz,
                    gpc_vf_offset_mhz,
                    mem_vf_offset_mhz,
                });
            }
            GpuTelemetrySnapshot { devices }
        }
    }
}

#[cfg(not(unix))]
mod nvml {
    use super::{GpuProbeBackend, GpuTelemetrySnapshot};

    pub(super) struct NvmlBackend;

    impl NvmlBackend {
        pub(super) fn open(_targets: &[(usize, i32, String)]) -> Option<Self> {
            None
        }
    }

    impl GpuProbeBackend for NvmlBackend {
        fn sample(&self) -> GpuTelemetrySnapshot {
            GpuTelemetrySnapshot::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn sample_snapshot() -> GpuTelemetrySnapshot {
        GpuTelemetrySnapshot {
            devices: vec![
                GpuDeviceReading {
                    rank: 0,
                    gpu: 0,
                    name: Some("NVIDIA RTX PRO 6000 \"Blackwell\"".to_owned()),
                    power_mw: Some(324_512),
                    power_limit_mw: Some(325_000),
                    temperature_c: Some(61),
                    gpu_util_pct: Some(98),
                    mem_util_pct: Some(84),
                    mem_used_bytes: Some(90_000_000_000),
                    mem_total_bytes: Some(102_600_000_000),
                    sm_clock_mhz: Some(2715),
                    sm_max_clock_mhz: Some(3090),
                    mem_clock_mhz: Some(17001),
                    mem_max_clock_mhz: Some(17001),
                    gpc_vf_offset_mhz: Some(250),
                    mem_vf_offset_mhz: Some(6000),
                },
                GpuDeviceReading {
                    rank: 1,
                    gpu: 1,
                    name: Some("NVIDIA RTX PRO 6000 \"Blackwell\"".to_owned()),
                    power_mw: Some(318_005),
                    power_limit_mw: Some(325_000),
                    temperature_c: Some(64),
                    gpu_util_pct: Some(97),
                    mem_util_pct: Some(82),
                    mem_used_bytes: Some(89_500_000_000),
                    mem_total_bytes: Some(102_600_000_000),
                    sm_clock_mhz: Some(2700),
                    sm_max_clock_mhz: Some(3090),
                    mem_clock_mhz: Some(17001),
                    mem_max_clock_mhz: Some(17001),
                    gpc_vf_offset_mhz: Some(-50),
                    mem_vf_offset_mhz: Some(0),
                },
            ],
        }
    }

    #[test]
    fn prometheus_and_json_render_preserve_values_escaping_and_negative_offsets() {
        let snap = sample_snapshot();

        let mut prom = String::from("ember_requests_total 7\n");
        append_gpu_telemetry_text(&mut prom, &snap);
        assert!(
            prom.contains(
                "ember_gpu_info{rank=\"0\",gpu=\"0\",name=\"NVIDIA RTX PRO 6000 \\\"Blackwell\\\"\"} 1\n"
            ),
            "{prom}"
        );
        assert!(
            prom.contains("ember_gpu_power_watts{rank=\"0\",gpu=\"0\"} 324.512\n"),
            "{prom}"
        );
        assert!(
            prom.contains("ember_gpu_power_limit_watts{rank=\"1\",gpu=\"1\"} 325.000\n"),
            "{prom}"
        );
        assert!(
            prom.contains("ember_gpu_gpc_clock_vf_offset_mhz{rank=\"0\",gpu=\"0\"} 250\n"),
            "{prom}"
        );
        assert!(
            prom.contains("ember_gpu_gpc_clock_vf_offset_mhz{rank=\"1\",gpu=\"1\"} -50\n"),
            "{prom}"
        );
        assert!(
            prom.contains("ember_gpu_mem_clock_vf_offset_mhz{rank=\"0\",gpu=\"0\"} 6000\n"),
            "{prom}"
        );
        assert!(
            prom.contains("ember_gpu_mem_clock_vf_offset_mhz{rank=\"1\",gpu=\"1\"} 0\n"),
            "{prom}"
        );

        let mut raw_json = String::from("{\"ember_requests_total\":7");
        append_gpu_telemetry_json_fields(&mut raw_json, true, &snap);
        raw_json.push('}');
        let parsed: serde_json::Value =
            serde_json::from_str(&raw_json).expect("valid appended json");

        let mut dom = serde_json::json!({"ember_requests_total": 7});
        insert_gpu_telemetry_json(&mut dom, &snap);

        assert_eq!(parsed, dom);
        assert_eq!(
            parsed["ember_gpu_info{rank=\"0\",gpu=\"0\",name=\"NVIDIA RTX PRO 6000 \\\"Blackwell\\\"\"}"],
            1
        );
        assert_eq!(
            parsed["ember_gpu_power_watts{rank=\"0\",gpu=\"0\"}"],
            324.512
        );
        assert_eq!(
            parsed["ember_gpu_gpc_clock_vf_offset_mhz{rank=\"1\",gpu=\"1\"}"],
            -50
        );
        assert_eq!(
            parsed["ember_gpu_mem_clock_vf_offset_mhz{rank=\"0\",gpu=\"0\"}"],
            6000
        );
    }

    #[test]
    fn ttl_cache_coalesces_rapid_scrapes_and_omits_unsupported_families() {
        struct CountingBackend {
            calls: Arc<AtomicUsize>,
        }
        impl GpuProbeBackend for CountingBackend {
            fn sample(&self) -> GpuTelemetrySnapshot {
                let n = self.calls.fetch_add(1, Ordering::Relaxed) + 1;
                GpuTelemetrySnapshot {
                    devices: vec![GpuDeviceReading {
                        rank: 0,
                        gpu: 0,
                        name: None,
                        power_mw: Some((n as u32) * 100_000),
                        power_limit_mw: None,
                        temperature_c: None,
                        gpu_util_pct: None,
                        mem_util_pct: None,
                        mem_used_bytes: None,
                        mem_total_bytes: None,
                        sm_clock_mhz: None,
                        sm_max_clock_mhz: None,
                        mem_clock_mhz: None,
                        mem_max_clock_mhz: None,
                        gpc_vf_offset_mhz: None,
                        mem_vf_offset_mhz: None,
                    }],
                }
            }
        }

        let calls = Arc::new(AtomicUsize::new(0));
        let handle = GpuTelemetryHandle::from_backend(
            Box::new(CountingBackend {
                calls: Arc::clone(&calls),
            }),
            Duration::from_secs(60),
        );
        let s1 = handle.snapshot().expect("non-empty snapshot");
        let s2 = handle.snapshot().expect("cached snapshot");
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(s1, s2);

        let mut prom = String::new();
        append_gpu_telemetry_text(&mut prom, &s1);
        assert!(prom.contains("ember_gpu_power_watts{rank=\"0\",gpu=\"0\"} 100.000\n"));
        assert!(!prom.contains("ember_gpu_gpc_clock_vf_offset_mhz"));
        assert!(!prom.contains("ember_gpu_info"));
    }
}
