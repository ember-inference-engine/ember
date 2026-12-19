//! Startup tuning: launch every referenced tuning graph before serving.
//!
//! A package whose serving graphs read `tuned_bindings` ships the startup
//! producers that write those persistent buffers (Wave-6's gb202 TP4 package
//! carries 163 `collective-tuning-N` graphs). Flare runs each referenced
//! producer once, in manifest order, on every rank before the first serving
//! launch (`helios/src/execution/transport.rs` `run_tuning_graph`): write -1
//! into the producer's `int32[1]` status buffer, launch it on the model
//! stream, wait up to 120 s for it to complete, read the status back and
//! require 0. This is the same sequence.
//!
//! The 120 s deadline covers the launch-to-completion wait only; graph
//! instantiation and the world launch gate keep their own bounds. Inside a
//! same-process `--gpus` world the wait also polls the world's abort reason,
//! so a rank that failed stops the others. A separate-process `--peer` boot
//! has no in-process world to poll: a hung peer there is bounded by the
//! deadline alone.
//!
//! Every rank of a `--gpus` world launches the same names in the same order,
//! so the world launch gate pairs them like any serving launch; a rank whose
//! list diverged fails the gate by name. A failed rank returns its error and
//! the rank body poisons the world, which the other ranks' polls observe.
use super::*;

/// Flare's per-producer completion deadline.
const TUNING_DEADLINE: std::time::Duration = std::time::Duration::from_secs(120);

impl Serving {
    /// Run the package's referenced startup tuning graphs, each to status 0.
    /// A package without any returns at once and launches nothing.
    pub(crate) fn run_startup_tuning(&mut self) -> Result<()> {
        let producers: Vec<(String, String)> = match &self.s.dir.scheduler {
            Some(scheduler) => scheduler
                .referenced_tuning_graphs()
                .into_iter()
                .map(|g| (g.name.clone(), g.status_buffer.clone()))
                .collect(),
            None => Vec::new(),
        };
        if producers.is_empty() {
            return Ok(());
        }
        let started = std::time::Instant::now();
        let free_before = self.s.cuda.mem_info().ok().map(|(free, _total)| free);
        let event = self.s.cuda.event_create_disable_timing()?;
        let result = producers
            .iter()
            .try_for_each(|(name, status)| self.run_tuning_graph(name, status, event));
        let destroyed = self.s.cuda.event_destroy(event);
        result?;
        destroyed?;
        let degree = self.rank_world_ref().map_or(1, |w| w.degree());
        crate::vram_ledger::trim_and_log_graph_stage(
            &self.s.cuda,
            self.rank,
            degree,
            "startup-tuning",
            &format!("{} graph(s) run & destroyed", producers.len()),
            free_before,
        );
        serve_out!(
            "[    OK    ] Startup tuning.  {} graph(s) reached status 0, {:.1}s",
            producers.len(),
            started.elapsed().as_secs_f32()
        );
        Ok(())
    }

    fn run_tuning_graph(&mut self, name: &str, status: &str, event: u64) -> Result<()> {
        let (device, offset) = crate::session::plan_buffer_address(&self.s.plan, status)
            .ok_or_else(|| {
                anyhow::anyhow!("tuning graph {name}: status buffer {status} is not mapped")
            })?;
        let status_va = self
            .s
            .plan
            .allocations
            .iter()
            .find(|a| a.name == device)
            .map(|a| a.va + offset)
            .ok_or_else(|| {
                anyhow::anyhow!("tuning graph {name}: status allocation {device} is not mapped")
            })?;
        // A producer runs once; its executable is released after the status
        // read, so the 163 Wave-6 producers do not stay resident.
        let exec = build_graphs(&mut self.s, &[name], self.namespace)?
            .remove(name)
            .ok_or_else(|| anyhow::anyhow!("tuning graph {name} was not instantiated"))?;
        let ran = self.launch_tuning_graph(exec, name, status_va, event);
        let destroyed = self.s.cuda.graph_exec_destroy(exec);
        let code = ran?;
        destroyed?;
        if code != 0 {
            anyhow::bail!("startup tuning graph {name:?} failed with status {code}");
        }
        Ok(())
    }

    /// Reset the status word, launch, wait for completion within the deadline
    /// and return the status the producer wrote.
    fn launch_tuning_graph(
        &self,
        exec: u64,
        name: &str,
        status_va: u64,
        event: u64,
    ) -> Result<i32> {
        let cuda = &self.s.cuda;
        // A synchronous 4-byte copy: the reset has landed before the launch is
        // enqueued, and no host buffer must outlive an async copy on an error
        // path. The previous producer's event was already waited on.
        let reset = (-1i32).to_le_bytes();
        cuda.copy_htod(status_va, &reset)?;
        // Direct, unshaped: `Serving::launch` refuses the untagged boot
        // generation in a world, and a producer belongs to no request cohort.
        cuda.graph_launch_shaped(exec, self.stream, name, BatchFingerprint::unshaped())?;
        cuda.event_record(event, self.stream)?;
        let started = std::time::Instant::now();
        while !cuda.event_query(event)? {
            if let Some(reason) = self.rank_world().and_then(|world| world.abort_reason()) {
                anyhow::bail!(
                    "startup tuning graph {name:?} stopped: the world aborted ({reason})"
                );
            }
            if started.elapsed() > TUNING_DEADLINE {
                anyhow::bail!(
                    "startup tuning graph {name:?} did not complete within {}s",
                    TUNING_DEADLINE.as_secs()
                );
            }
            std::thread::sleep(std::time::Duration::from_micros(50));
        }
        let mut word = [0u8; 4];
        self.s.readback().read_on(
            crate::session::readback::Site::TuningStatus,
            Some(self.stream),
            &mut word,
            status_va,
        )?;
        Ok(i32::from_le_bytes(word))
    }
}
