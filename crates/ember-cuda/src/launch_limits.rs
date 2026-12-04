//! Device and per-function launch ceilings.
//!
//! The package path launches the captured grid/block verbatim. An
//! experimental overlay replaces a kernel or a launch shape without a signed
//! export, so its replacement must be checked against what the device reports
//! before the node exists. Keeping the definitions and their driver queries
//! here leaves `lib.rs` under the repository's file-size limit.

/// The device launch limits a graph node's geometry must respect.
///
/// A captured node's grid and block are written into
/// `CUDA_KERNEL_NODE_PARAMS` as `u32`; a value wider than the device's limit is
/// truncated by the driver or refused at instantiation, and a block over the
/// thread ceiling launches nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaunchLimits {
    pub max_grid: [u32; 3],
    pub max_block: [u32; 3],
    pub max_threads_per_block: u32,
    /// The dynamic shared-memory ceiling after
    /// `cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)`, not the 48 KiB
    /// default. A replacement node above 48 KiB needs that attribute, which
    /// the graph builder already applies.
    pub max_shared_per_block: u32,
}

impl LaunchLimits {
    /// The limits of any CUDA 12/13 device, for a build or a CPU test with no
    /// driver. Conservative: a real device reports at least these.
    pub fn conservative() -> Self {
        Self {
            max_grid: [u32::MAX >> 1, 65_535, 65_535],
            max_block: [1024, 1024, 64],
            max_threads_per_block: 1024,
            max_shared_per_block: 48 * 1024,
        }
    }

    /// Refuse a launch shape the device cannot run.
    pub fn check(&self, grid: [u64; 3], block: [u64; 3], shared: u64) -> anyhow::Result<()> {
        const DIMS: [&str; 3] = ["x", "y", "z"];
        for (axis, dim) in DIMS.iter().enumerate() {
            if grid[axis] == 0 {
                anyhow::bail!("grid.{dim} is zero");
            }
            if grid[axis] > u64::from(self.max_grid[axis]) {
                anyhow::bail!(
                    "grid.{dim} {} exceeds the device maximum {}",
                    grid[axis],
                    self.max_grid[axis]
                );
            }
            if block[axis] == 0 {
                anyhow::bail!("block.{dim} is zero");
            }
            if block[axis] > u64::from(self.max_block[axis]) {
                anyhow::bail!(
                    "block.{dim} {} exceeds the device maximum {}",
                    block[axis],
                    self.max_block[axis]
                );
            }
        }
        let threads = threads_per_block(block)?;
        if threads > u64::from(self.max_threads_per_block) {
            anyhow::bail!(
                "block {block:?} is {threads} thread(s), over the device maximum {}",
                self.max_threads_per_block
            );
        }
        let shared = u32::try_from(shared)
            .map_err(|_| anyhow::anyhow!("shared memory {shared} B does not fit u32"))?;
        if shared > self.max_shared_per_block {
            anyhow::bail!(
                "shared memory {shared} B exceeds the device maximum {} B",
                self.max_shared_per_block
            );
        }
        Ok(())
    }
}

/// The per-function launch ceilings a replacement kernel reports.
///
/// A device limit says what the card accepts; a function's own limit says what
/// that kernel was compiled to accept. A replacement compiled with a lower
/// `__launch_bounds__` thread ceiling, or with static shared memory, can be
/// unlaunchable at a shape the device would accept. The overlay checks both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FunctionLimits {
    pub max_threads_per_block: u32,
    pub static_shared_bytes: u32,
    /// The current dynamic shared-memory ceiling. The graph builder raises it
    /// with `cuFuncSetAttribute` when a node asks for more than the 48 KiB
    /// default; the device's opt-in ceiling is the real bound.
    pub max_dynamic_shared_bytes: u32,
}

impl FunctionLimits {
    pub fn conservative() -> Self {
        Self {
            max_threads_per_block: 1024,
            static_shared_bytes: 0,
            max_dynamic_shared_bytes: 48 * 1024,
        }
    }

    /// Refuse a replacement shape the function itself cannot accept.
    ///
    /// The device check has already admitted the shape. A function limit is
    /// narrower: a kernel compiled for fewer threads cannot be launched at the
    /// device's ceiling, and static shared memory is charged against the same
    /// per-block budget as the dynamic bytes the node asks for.
    pub fn check(&self, device: &LaunchLimits, block: [u64; 3], shared: u64) -> anyhow::Result<()> {
        let threads = threads_per_block(block)?;
        if threads > u64::from(self.max_threads_per_block) {
            anyhow::bail!(
                "block {block:?} is {threads} thread(s), over the function maximum {}",
                self.max_threads_per_block
            );
        }
        let total = u64::from(self.static_shared_bytes)
            .checked_add(shared)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "shared memory {} + {shared} overflows",
                    self.static_shared_bytes
                )
            })?;
        if total > u64::from(device.max_shared_per_block) {
            anyhow::bail!(
                "static {} B + dynamic {shared} B of shared memory exceeds the device maximum {} B",
                self.static_shared_bytes,
                device.max_shared_per_block
            );
        }
        if u32::try_from(shared).is_err() {
            anyhow::bail!("shared memory {shared} B does not fit u32");
        }
        Ok(())
    }
}

fn threads_per_block(block: [u64; 3]) -> anyhow::Result<u64> {
    block[0]
        .checked_mul(block[1])
        .and_then(|n| n.checked_mul(block[2]))
        .ok_or_else(|| anyhow::anyhow!("block {block:?} overflows the thread count"))
}

/// Read the device ceilings through `cuDeviceGetAttribute`.
#[cfg(feature = "cuda")]
pub(crate) fn device_limits(device: cudarc::driver::sys::CUdevice) -> anyhow::Result<LaunchLimits> {
    use cudarc::driver::sys;
    // SAFETY: `device` is the handle `cuDeviceGet` returned to the caller's
    // context; every call writes one `c_int` into a live local and retains no
    // pointer. The attribute values are scalar device properties.
    unsafe {
        let mut value = 0i32;
        let mut read = |attribute: sys::CUdevice_attribute| -> anyhow::Result<i32> {
            crate::imp::check(
                "cuDeviceGetAttribute",
                sys::cuDeviceGetAttribute(&mut value, attribute, device),
            )?;
            Ok(value)
        };
        let max_grid = [
            read(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X)?,
            read(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y)?,
            read(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z)?,
        ];
        let max_block = [
            read(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X)?,
            read(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y)?,
            read(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z)?,
        ];
        let threads = read(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?;
        let per_block =
            read(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)?;
        // Attribute 97 is the opt-in ceiling Ember raises with
        // `set_max_dynamic_smem`; drivers before 11 report it as an error, in
        // which case the default per-block limit is also the opt-in ceiling.
        let opt_in =
            read(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
                .unwrap_or(per_block)
                .max(per_block);
        let positive = |values: [i32; 3], what: &str| -> anyhow::Result<[u32; 3]> {
            let mut out = [0u32; 3];
            for (slot, value) in values.iter().enumerate() {
                out[slot] = u32::try_from(*value)
                    .map_err(|_| anyhow::anyhow!("{what} limit {value} is not a positive u32"))?;
                if out[slot] == 0 {
                    anyhow::bail!("{what} limit is zero");
                }
            }
            Ok(out)
        };
        Ok(LaunchLimits {
            max_grid: positive(max_grid, "grid")?,
            max_block: positive(max_block, "block")?,
            max_threads_per_block: u32::try_from(threads).map_err(|_| {
                anyhow::anyhow!("threads-per-block limit {threads} is not a positive u32")
            })?,
            max_shared_per_block: u32::try_from(opt_in).map_err(|_| {
                anyhow::anyhow!("shared-memory limit {opt_in} is not a positive u32")
            })?,
        })
    }
}

/// Read one loaded kernel's own ceilings through `cuFuncGetAttribute`.
#[cfg(feature = "cuda")]
pub(crate) fn function_limits(
    function: cudarc::driver::sys::CUfunction,
) -> anyhow::Result<FunctionLimits> {
    use cudarc::driver::sys;
    // SAFETY: `function` is a handle `cuModuleGetFunction` returned for a
    // module this context loaded; each call writes one `c_int` into a live
    // local and retains no pointer.
    unsafe {
        let mut value = 0i32;
        let mut read = |attribute: sys::CUfunction_attribute| -> anyhow::Result<u32> {
            crate::imp::check(
                "cuFuncGetAttribute",
                sys::cuFuncGetAttribute(&mut value, attribute, function),
            )?;
            u32::try_from(value).map_err(|_| {
                anyhow::anyhow!("cuFuncGetAttribute {attribute:?} is not a positive u32")
            })
        };
        Ok(FunctionLimits {
            max_threads_per_block: read(
                sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
            )?,
            static_shared_bytes: read(
                sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
            )?,
            max_dynamic_shared_bytes: read(
                sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            )?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An overlay replacement shape is refused before it becomes a node when
    /// any dimension is zero, over the device ceiling, over the block thread
    /// budget, or over the opt-in shared-memory ceiling.
    #[test]
    fn launch_limits_refuse_an_overlay_shape_above_the_device() {
        let limits = LaunchLimits::conservative();
        assert!(limits.check([1, 1, 1], [128, 1, 1], 0).is_ok());
        assert!(limits
            .check([limits.max_grid[0] as u64, 1, 1], [1, 1, 1], 0)
            .is_ok());
        assert!(limits
            .check([limits.max_grid[0] as u64 + 1, 1, 1], [1, 1, 1], 0)
            .unwrap_err()
            .to_string()
            .contains("grid.x"));
        assert!(limits
            .check([1, 1, 1], [0, 1, 1], 0)
            .unwrap_err()
            .to_string()
            .contains("block.x"));
        assert!(limits
            .check([1, 1, 1], [1024, 2, 1], 0)
            .unwrap_err()
            .to_string()
            .contains("thread"));
        assert!(limits
            .check(
                [1, 1, 1],
                [1, 1, 1],
                u64::from(limits.max_shared_per_block) + 1
            )
            .unwrap_err()
            .to_string()
            .contains("shared memory"));
        assert!(limits
            .check([1, 1, 1], [1, 1, 1], u64::from(limits.max_shared_per_block))
            .is_ok());
        assert!(limits.check([u64::MAX, 1, 1], [1, 1, 1], 0).is_err());
    }

    /// A kernel compiled for fewer threads refuses a device-legal block, and
    /// static shared memory leaves less room for the dynamic bytes a node
    /// requests.
    #[test]
    fn function_limits_narrow_the_device_shape() {
        let device = LaunchLimits::conservative();
        let function = FunctionLimits {
            max_threads_per_block: 256,
            static_shared_bytes: 16 * 1024,
            max_dynamic_shared_bytes: 48 * 1024,
        };
        assert!(function.check(&device, [128, 1, 1], 0).is_ok());
        assert!(function
            .check(&device, [512, 1, 1], 0)
            .unwrap_err()
            .to_string()
            .contains("function maximum 256"));
        assert!(function.check(&device, [128, 1, 1], 40 * 1024).is_err());
        assert!(function.check(&device, [128, 1, 1], 32 * 1024).is_ok());
    }
}
