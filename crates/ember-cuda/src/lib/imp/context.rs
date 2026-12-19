//! The driver context and its rank-local submission state.
use super::*;
use std::collections::HashMap;

pub struct Cuda {
    pub device: sys::CUdevice,
    pub ctx: sys::CUcontext,
    /// The ordinal this context was opened on (`cuDeviceGet`).
    pub(super) index: i32,
    /// Monotonic identifier unique to this [`Cuda`] instance, never reused when
    /// a context is dropped and recreated.
    pub(super) instance_id: u64,
    /// Only contexts returned by cuCtxCreate are owned and destroyed.
    pub(super) owned: bool,
    /// The ordinals of every device that must be able to read this rank's
    /// mappings. Empty for a single-rank session; a same-process TP world
    /// sets every rank's ordinal, and `set_access` grants them all at once.
    pub(super) peer_devices: Vec<i32>,
    /// The lockstep gate shared by every rank of the world. When present,
    /// `graph_launch` waits here before enqueueing, so no rank runs a graph
    /// while a peer is still staging or has already failed.
    pub(super) launch_gate: Option<Arc<LaunchGate>>,
    pub(super) copy_order: copy_order::CopyOrder,
    /// This rank's ordinal in the world; the gate records per-rank state
    /// under it. Set with the gate.
    pub(super) launch_rank: Option<usize>,
    /// The wave or single-request generation the next gated launch names.
    pub(super) launch_generation: std::cell::Cell<u64>,
    /// This rank's lifetime count of gate entries, votes included.
    pub(super) launch_ordinal: std::cell::Cell<u64>,
    /// Launch capture, installed only when `EMBER_CAPTURE` was set at boot.
    /// `None` is the shipped path: one `Option` check per launch.
    pub(super) capture: Option<Arc<dyn crate::CaptureSink>>,
    /// The byte widths `cuFuncGetParamInfo` reports, once per loaded
    /// `CUfunction`. A graph builder asks for the same widths at every
    /// node, so this is one driver query per function rather than one per
    /// node; `Function::key` is the stable `CUfunction` handle.
    pub(super) param_widths: Mutex<HashMap<usize, Arc<[usize]>>>,
    /// The process-wide graph-build guard of the graph this context has
    /// created but not yet instantiated. `EMBER_PROFILER_SAFE=1` fills it
    /// in `graph_create` and empties it in `graph_instantiate*`, so one
    /// rank builds at a time across create, nodes, edges and instantiate.
    /// Unset: always `None`, and no process-wide gate is taken.
    pub(super) serial_build: Mutex<Option<SerialGraphBuild>>,
}

impl Cuda {
    pub fn new(index: i32) -> anyhow::Result<Self> {
        // SAFETY: `cuInit` takes no pointer; every other call writes one
        // driver handle into a live local of the exact type. `index` is the
        // CLI's device ordinal, which the driver range-checks. The retained
        // context is owned by the driver (not `Cuda`) until process exit.
        unsafe {
            check("cuInit", sys::cuInit(0))?;
            let mut dev: sys::CUdevice = 0;
            check("cuDeviceGet", sys::cuDeviceGet(&mut dev, index))?;
            let mut ctx: sys::CUcontext = std::ptr::null_mut();
            check(
                "cuDevicePrimaryCtxRetain",
                sys::cuDevicePrimaryCtxRetain(&mut ctx, dev),
            )?;
            check("cuCtxSetCurrent", sys::cuCtxSetCurrent(ctx))?;
            Ok(Cuda {
                device: dev,
                ctx,
                index,
                instance_id: crate::next_cuda_instance_id(),
                owned: false,
                peer_devices: Vec::new(),
                launch_gate: None,
                copy_order: Default::default(),
                launch_rank: None,
                launch_generation: std::cell::Cell::new(0),
                launch_ordinal: std::cell::Cell::new(0),
                capture: None,
                param_widths: Mutex::new(HashMap::new()),
                serial_build: Mutex::new(None),
            })
        }
    }

    /// Count process-visible ordinals (after CUDA masking/remapping), without
    /// opening a context or substituting physical device IDs.
    pub fn visible_device_count() -> anyhow::Result<usize> {
        let mut count = 0;
        // SAFETY: cuInit takes no pointer and cuDeviceGetCount writes one int
        // into a live local without retaining it.
        unsafe {
            check("cuInit", sys::cuInit(0))?;
            check("cuDeviceGetCount", sys::cuDeviceGetCount(&mut count))?;
        }
        Ok(usize::try_from(count)?)
    }

    /// The driver's PCI address of ordinal `index`
    /// (`[domain]:[bus]:[device].[function]`, hex). It opens no context, so a
    /// caller can place a thread on the card's NUMA node before the rank
    /// creates its context there.
    pub fn pci_bus_id(index: i32) -> anyhow::Result<String> {
        let mut buf = [0 as std::ffi::c_char; 32];
        // SAFETY: `cuInit` takes no pointer; `cuDeviceGet` writes one handle
        // into a live local; `cuDeviceGetPCIBusId` writes at most `buf.len()`
        // bytes (the length passed) into the live local array. The last byte
        // is forced to NUL after the call, so `CStr::from_ptr` stops inside
        // `buf` even if the driver filled it.
        unsafe {
            check("cuInit", sys::cuInit(0))?;
            let mut dev: sys::CUdevice = 0;
            check("cuDeviceGet", sys::cuDeviceGet(&mut dev, index))?;
            check(
                "cuDeviceGetPCIBusId",
                sys::cuDeviceGetPCIBusId(buf.as_mut_ptr(), buf.len() as i32, dev),
            )?;
            buf[buf.len() - 1] = 0;
            Ok(std::ffi::CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned())
        }
    }

    /// Create and configure the package-owned context, matching the
    /// official runtime's initialization order: flags, limits, then cache.
    pub fn new_configured(index: i32, context: &CudaContext) -> anyhow::Result<Self> {
        Self::new_configured_with_stack_policy(index, context, false)
    }

    /// Create and configure the package-owned context while deferring
    /// `CU_LIMIT_STACK_SIZE` (`id == 0`) so automatic ELF64 cubin stack-limit
    /// analysis can set the final limit before any module loads without
    /// pre-sizing the context at the package's inflated default.
    pub fn new_configured_defer_stack_limit(
        index: i32,
        context: &CudaContext,
    ) -> anyhow::Result<Self> {
        Self::new_configured_with_stack_policy(index, context, true)
    }

    fn new_configured_with_stack_policy(
        index: i32,
        context: &CudaContext,
        defer_stack_limit: bool,
    ) -> anyhow::Result<Self> {
        context.validate()?;
        // SAFETY: `context.validate()` refused cache modes and limit ids the
        // enum conversions below do not have (the `unreachable!` arms are
        // therefore unreachable from package data). Every driver call writes
        // one handle/value into a live local of the exact type; the created
        // context is adopted by `owner` immediately and destroyed by its
        // `Drop` if a later configuration call fails.
        unsafe {
            check("cuInit", sys::cuInit(0))?;
            let mut dev: sys::CUdevice = 0;
            check("cuDeviceGet", sys::cuDeviceGet(&mut dev, index))?;
            let mut ctx: sys::CUcontext = std::ptr::null_mut();
            check(
                "cuCtxCreate_v4",
                sys::cuCtxCreate_v4(&mut ctx, std::ptr::null_mut(), context.flags, dev),
            )?;
            // From here onward `owner` destroys the new context on every
            // configuration error; success transfers ownership to caller.
            let owner = Cuda {
                device: dev,
                ctx,
                index,
                instance_id: crate::next_cuda_instance_id(),
                owned: true,
                peer_devices: Vec::new(),
                launch_gate: None,
                copy_order: Default::default(),
                launch_rank: None,
                launch_generation: std::cell::Cell::new(0),
                launch_ordinal: std::cell::Cell::new(0),
                capture: None,
                param_widths: Mutex::new(HashMap::new()),
                serial_build: Mutex::new(None),
            };
            for limit in &context.limits {
                // Defer `CU_LIMIT_STACK_SIZE` until ELF64 cubin analysis decides
                // the final bound so the driver never pre-sizes the per-thread
                // local-memory stack pool at the inflated default.
                if defer_stack_limit && limit.id == ember_core::stack_limit::STACK_LIMIT_ID {
                    continue;
                }
                let id = match limit.id {
                    0 => sys::CUlimit::CU_LIMIT_STACK_SIZE,
                    1 => sys::CUlimit::CU_LIMIT_PRINTF_FIFO_SIZE,
                    2 => sys::CUlimit::CU_LIMIT_MALLOC_HEAP_SIZE,
                    3 => sys::CUlimit::CU_LIMIT_DEV_RUNTIME_SYNC_DEPTH,
                    4 => sys::CUlimit::CU_LIMIT_DEV_RUNTIME_PENDING_LAUNCH_COUNT,
                    5 => sys::CUlimit::CU_LIMIT_MAX_L2_FETCH_GRANULARITY,
                    6 => sys::CUlimit::CU_LIMIT_PERSISTING_L2_CACHE_SIZE,
                    _ => unreachable!("validated CUDA limit id"),
                };
                let value = usize::try_from(limit.value)
                    .map_err(|_| anyhow::anyhow!("CUDA limit {} exceeds usize", limit.id))?;
                check("cuCtxSetLimit", sys::cuCtxSetLimit(id, value))?;
            }
            let cache = match context.cache {
                0 => sys::CUfunc_cache::CU_FUNC_CACHE_PREFER_NONE,
                1 => sys::CUfunc_cache::CU_FUNC_CACHE_PREFER_SHARED,
                2 => sys::CUfunc_cache::CU_FUNC_CACHE_PREFER_L1,
                3 => sys::CUfunc_cache::CU_FUNC_CACHE_PREFER_EQUAL,
                _ => unreachable!("validated CUDA cache config"),
            };
            check("cuCtxSetCacheConfig", sys::cuCtxSetCacheConfig(cache))?;
            Ok(owner)
        }
    }

    /// Monotonic identifier unique to this [`Cuda`] context instance.
    pub fn instance_id(&self) -> u64 {
        self.instance_id
    }

    /// Update `CU_LIMIT_STACK_SIZE` (bytes per hardware thread) on this
    /// context.
    pub fn set_stack_limit(&self, bytes: usize) -> anyhow::Result<()> {
        // SAFETY: `self.ctx` is the live CUDA context bound to this thread;
        // `CU_LIMIT_STACK_SIZE` takes a scalar byte count and retains no
        // host pointer.
        unsafe {
            check(
                "cuCtxSetLimit",
                sys::cuCtxSetLimit(sys::CUlimit::CU_LIMIT_STACK_SIZE, bytes),
            )
        }
    }

    /// Read one loaded kernel's static per-thread local-memory bytes via
    /// `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES`.
    pub fn function_local_bytes(&self, f: &Function) -> anyhow::Result<u32> {
        // SAFETY: `f.0` is a `CUfunction` returned by `cuModuleGetFunction`
        // on a module loaded in this context; `cuFuncGetAttribute` writes one
        // `c_int` into the live local and retains no pointer.
        unsafe {
            let mut value = 0i32;
            check(
                "cuFuncGetAttribute",
                sys::cuFuncGetAttribute(
                    &mut value,
                    sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
                    f.0,
                ),
            )?;
            u32::try_from(value).map_err(|_| {
                anyhow::anyhow!("CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES {value} is not a valid u32")
            })
        }
    }
}
