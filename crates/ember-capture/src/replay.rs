//! Replay a record on one GPU: allocate one fresh buffer per recorded
//! allocation, copy the full before-images, rewrite the pointers, launch once
//! and compare every allocation byte.

use anyhow::{bail, Context, Result};
use ember_cuda::{AlignedArgs, Cuda};
use serde::Serialize;
use std::path::PathBuf;
use std::time::Instant;

use crate::package::module_image;
use crate::relocate::{apply, plan, Assignment};

#[derive(Debug, Clone)]
pub struct ReplayOptions {
    pub record: PathBuf,
    pub gpu: i32,
    /// A cubin to use instead of the package's module (a replacement kernel).
    pub cubin: Option<PathBuf>,
    /// Entry point to run instead of the catalog entry.
    pub entry: Option<String>,
    /// Package to read the module from; defaults to the path in the record.
    pub package: Option<PathBuf>,
    pub publisher: Option<PathBuf>,
    pub namespace: Option<String>,
    pub rank: Option<u32>,
    /// Measure this many launches after the comparison launch.
    pub time: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct OutputCheck {
    pub index: usize,
    pub device: i32,
    pub extent: u64,
    pub equal: bool,
    pub first_difference: Option<usize>,
    /// Before-image re-read from the relocated buffer before the launch.
    pub input_equal: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct RelocationLine {
    pub device: i32,
    pub old_base: u64,
    pub new_base: u64,
    /// Bytes the record captured from `old_base`.
    pub size: u64,
    pub size_known: bool,
    pub captured: u64,
    pub ranges: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReplayReport {
    pub graph: String,
    pub node: String,
    pub module: String,
    pub entry: String,
    pub gpu: i32,
    pub substitute: bool,
    pub module_sha256_ok: Option<bool>,
    pub buffers: usize,
    pub pointers: usize,
    pub relocations: Vec<RelocationLine>,
    pub outputs: Vec<OutputCheck>,
    pub matches: bool,
    pub timing_ms: Vec<f64>,
}

impl ReplayReport {
    pub fn render(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "replay: {} node {} {} (module {}, entry {})\n",
            self.graph, self.node, self.module, self.module, self.entry
        ));
        if self.substitute {
            out.push_str(&format!(
                "  substitute: module hash {}\n",
                match self.module_sha256_ok {
                    Some(true) => "matches the record",
                    Some(false) => "differs from the record",
                    None => "unknown (record has no hash)",
                }
            ));
        }
        out.push_str(&format!(
            "  {} allocation(s), {} pointer(s), device {}\n",
            self.buffers, self.pointers, self.gpu
        ));
        for line in &self.relocations {
            out.push_str(&format!(
                "  device {} {:#x} -> {:#x} ({} B captured from {}{})\n",
                line.device,
                line.old_base,
                line.new_base,
                line.captured,
                line.size,
                if line.size_known {
                    ""
                } else {
                    ", caller-sized"
                }
            ));
        }
        for output in &self.outputs {
            out.push_str(&format!(
                "  arg {} device {} extent {}: input {}, output {}",
                output.index,
                output.device,
                output.extent,
                if output.input_equal { "SAME" } else { "DIFF" },
                if output.equal { "SAME" } else { "DIFF" }
            ));
            if !output.equal {
                out.push_str(&format!(
                    " (first +{})",
                    output.first_difference.unwrap_or(0)
                ));
            }
            out.push('\n');
        }
        if !self.timing_ms.is_empty() {
            let count = self.timing_ms.len();
            let sum: f64 = self.timing_ms.iter().sum();
            let min = self.timing_ms.iter().copied().fold(f64::INFINITY, f64::min);
            let max = self
                .timing_ms
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            out.push_str(&format!(
                "  timing: {count} launch(es), mean {:.3} ms, min {:.3}, max {:.3}\n",
                sum / count as f64,
                min,
                max
            ));
        }
        out.push_str(if self.matches {
            "  verdict: MATCH\n"
        } else {
            "  verdict: MISMATCH\n"
        });
        out
    }
}

/// Run one replay. Every recorded allocation is re-created on `options.gpu`;
/// recorded peer devices are kept in the relocation table but are local
/// shadows, because a single launch does not need the peer mesh to read the
/// same bytes.
pub fn replay(options: &ReplayOptions) -> Result<ReplayReport> {
    let loaded = crate::record::Record::load(&options.record)
        .with_context(|| format!("loading record {}", options.record.display()))?;
    let record = &loaded.record;
    let module_name = &record.node.module;
    let package_path = options
        .package
        .clone()
        .unwrap_or_else(|| PathBuf::from(&record.package.path));
    let (image, substitute) = match &options.cubin {
        Some(path) => (
            std::fs::read(path)
                .with_context(|| format!("reading substitute cubin {}", path.display()))?,
            true,
        ),
        None => (
            module_image(
                &package_path,
                module_name,
                options.rank.unwrap_or(record.package.rank) as usize,
                options.publisher.as_deref(),
                options.namespace.as_deref(),
            )
            .with_context(|| format!("reading module {module_name} from the package"))?,
            options.entry.is_some(),
        ),
    };
    let image_sha = crate::sha256_hex(&image);
    let module_sha256_ok = record
        .node
        .module_sha256
        .as_ref()
        .map(|expected| *expected == image_sha);
    if !substitute && module_sha256_ok == Some(false) {
        bail!(
            "module {module_name} has sha256 {image_sha}, but the record says {}; \
             pass --cubin to replay a substitute",
            record.node.module_sha256.as_deref().unwrap_or("-")
        );
    }
    let entry = options
        .entry
        .clone()
        .unwrap_or_else(|| record.node.entry.clone());
    let cuda = Cuda::new(options.gpu)?;
    let module = cuda.load_module(&image)?;
    let function = cuda
        .function(&module, &entry)
        .with_context(|| format!("module {module_name}: no entry point {entry}"))?;
    let declared_params = cuda.param_count(&function)?;
    if declared_params != record.args.len() {
        bail!(
            "entry {entry} declares {declared_params} parameter(s) but the record has {}",
            record.args.len()
        );
    }
    if record.node.shared > 48 * 1024 {
        cuda.set_max_dynamic_smem(&function, record.node.shared)?;
    }
    let buffers = plan(&loaded)?;
    let mut assignments = Vec::with_capacity(buffers.len());
    let mut handles = Vec::with_capacity(buffers.len());
    for (index, buffer) in buffers.iter().enumerate() {
        let size = buffer.captured.max(1);
        let va = cuda
            .reserve(size, 0)
            .with_context(|| format!("reserving {size} B for replay allocation {index}"))?;
        let handle = cuda
            .map_at(va, size)
            .with_context(|| format!("mapping {size} B at {va:#x}"))?;
        if !buffer.data.is_empty() {
            cuda.copy_htod(va, &buffer.data)
                .with_context(|| format!("uploading {size} B at {va:#x}"))?;
        }
        assignments.push(Assignment {
            device: buffer.device,
            old_base: buffer.old_base,
            new_base: va,
            size,
        });
        handles.push(handle);
    }
    let relocated = apply(&loaded, &assignments)?;
    let aligned = AlignedArgs::new(&relocated.args)
        .map_err(|error| anyhow::anyhow!("record argument layout: {error}"))?;
    let stream = cuda.stream_create()?;
    let graph = cuda.graph_create()?;
    let _node_id = cuda.graph_add_kernel(
        graph,
        &[],
        &function,
        record.node.grid,
        record.node.block,
        record.node.shared,
        &aligned,
    )?;

    // Verify the upload before the launch: a relocation that put a pointer in
    // the wrong place, or a truncated before-image, must be named here rather
    // than blamed on the kernel.
    let mut allocation_input_ok = Vec::with_capacity(buffers.len());
    for (index, buffer) in buffers.iter().enumerate() {
        let relocation = &relocated.relocations[index];
        let mut before = vec![0u8; buffer.captured as usize];
        cuda.copy_dtoh(&mut before, relocation.new_base)
            .with_context(|| format!("re-reading allocation {index} before the launch"))?;
        allocation_input_ok.push(before == buffer.data);
    }
    let exec = cuda.graph_instantiate(graph)?;
    cuda.graph_launch(exec, stream)?;
    cuda.stream_sync(stream)?;
    let mut allocation_after: Vec<Vec<u8>> = Vec::with_capacity(buffers.len());
    let mut allocation_output_ok = Vec::with_capacity(buffers.len());
    for (index, buffer) in buffers.iter().enumerate() {
        let relocation = &relocated.relocations[index];
        let mut after = vec![0u8; buffer.captured as usize];
        cuda.copy_dtoh(&mut after, relocation.new_base)
            .with_context(|| format!("reading allocation {index} after the launch"))?;
        let expected = loaded
            .allocation_after(index)
            .ok_or_else(|| anyhow::anyhow!("allocation {index} has no after-image"))?;
        allocation_output_ok.push(expected == after.as_slice());
        allocation_after.push(after);
    }
    let mut outputs = Vec::new();
    for (index, arg) in record.args.iter().enumerate() {
        let Some(pointer) = &arg.pointer else {
            continue;
        };
        let allocation = pointer.allocation;
        let expected = loaded
            .allocation_after(allocation)
            .ok_or_else(|| anyhow::anyhow!("argument {index}: no allocation image"))?;
        let actual = &allocation_after[allocation];
        let start = pointer.offset as usize;
        let stop = start + pointer.extent as usize;
        let equal = allocation_output_ok
            .get(allocation)
            .copied()
            .unwrap_or(false)
            && expected.get(start..stop) == actual.get(start..stop);
        let first_difference = expected
            .get(start..stop)
            .zip(actual.get(start..stop))
            .and_then(|(a, b)| crate::record::first_diff(a, b));
        outputs.push(OutputCheck {
            index,
            device: pointer.device,
            extent: pointer.extent,
            equal,
            first_difference,
            input_equal: allocation_input_ok
                .get(allocation)
                .copied()
                .unwrap_or(false),
        });
    }
    let _ = cuda.graph_exec_destroy(exec);
    let mut timing_ms = Vec::new();
    if options.time > 0 {
        for _ in 0..options.time {
            let exec = cuda.graph_instantiate(graph)?;
            let start = Instant::now();
            cuda.graph_launch(exec, stream)?;
            cuda.stream_sync(stream)?;
            timing_ms.push(start.elapsed().as_secs_f64() * 1000.0);
            let _ = cuda.graph_exec_destroy(exec);
        }
    }
    let _ = cuda.graph_destroy(graph);
    let matches =
        allocation_input_ok.iter().all(|ok| *ok) && allocation_output_ok.iter().all(|ok| *ok);
    let pointers = outputs.len();
    Ok(ReplayReport {
        graph: record.graph.clone(),
        node: format!("{} {}", record.node.ordinal, record.node.function),
        module: module_name.clone(),
        entry,
        gpu: options.gpu,
        substitute,
        module_sha256_ok,
        buffers: buffers.len(),
        pointers,
        relocations: relocated
            .relocations
            .iter()
            .zip(&buffers)
            .map(|(line, buffer)| RelocationLine {
                device: line.device,
                old_base: line.old_base,
                new_base: line.new_base,
                size: buffer.size,
                size_known: line.size_known,
                captured: buffer.captured,
                ranges: buffer.ranges.len(),
            })
            .collect(),
        outputs,
        matches,
        timing_ms,
    })
}
