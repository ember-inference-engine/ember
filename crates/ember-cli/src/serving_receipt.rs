//! The consolidated serving-configuration lines of the boot receipt.
//!
//! One serving boot prints its effective configuration in two lines: the
//! decode policy, admission mode, cache budget, Engram arm and logits gather
//! on the first; the batch, queue and connection limits on the second.
//! The detailed lines (decode ladder, gather routes, cache pages, admission
//! chunk) stay where they are; these make a copied receipt self-describing, so
//! a GPU log shows which arm actually ran without the boot command.

/// The effective configuration one serving boot runs.
pub(crate) struct EffectiveServing {
    /// `--decode-wave`, after the legacy alias and the deterministic override.
    pub decode_wave: &'static str,
    /// `--admission`, after the deterministic override.
    pub admission: &'static str,
    /// The KV budget the boot applied.
    pub cache: String,
    /// `--engram full|skip`; `skip` is the non-conformant no-Engram image.
    pub engram: &'static str,
    /// What the logits gather actually does on this boot.
    pub logits_gather: &'static str,
    /// The wave width the package and the CLI allowed.
    pub max_batch: usize,
    /// The admission queue depth.
    pub max_queue: usize,
    /// The accept-front permit count; 0 is the diagnostics-only escape.
    pub max_connections: usize,
    /// Whether the connection limit was derived rather than passed.
    pub connections_derived: bool,
}

impl EffectiveServing {
    /// The two receipt lines, without the emit.
    #[must_use]
    pub(crate) fn lines(&self) -> [String; 2] {
        let connections = if self.max_connections == 0 {
            "unbounded (diagnostics only)".to_string()
        } else if self.connections_derived {
            format!(
                "{} (derived: max(--max-queue + --max-batch + 32, 64))",
                self.max_connections
            )
        } else {
            self.max_connections.to_string()
        };
        [
            format!(
                "[    OK    ] Serving config.  decode {} · admission {} · cache {} · Engram {} \
                 · logits gather {}",
                self.decode_wave, self.admission, self.cache, self.engram, self.logits_gather
            ),
            format!(
                "[    OK    ] Limits.  batch {} · queue {} · connections {}",
                self.max_batch, self.max_queue, connections
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::EffectiveServing;

    fn default_boot() -> EffectiveServing {
        EffectiveServing {
            decode_wave: "serial",
            admission: "wave",
            cache: "package geometry, clamped to free memory".to_string(),
            engram: "full",
            logits_gather: "fast",
            max_batch: 1,
            max_queue: 16,
            max_connections: 64,
            connections_derived: true,
        }
    }

    #[test]
    fn the_default_boot_names_every_effective_knob() {
        let [config, limits] = default_boot().lines();
        assert_eq!(
            config,
            "[    OK    ] Serving config.  decode serial · admission wave · cache package \
             geometry, clamped to free memory · Engram full · logits gather fast"
        );
        assert_eq!(
            limits,
            "[    OK    ] Limits.  batch 1 · queue 16 · connections 64 (derived: max(--max-queue \
             + --max-batch + 32, 64))"
        );
    }

    #[test]
    fn a_gpu_boot_reports_its_own_arm_and_explicit_limit() {
        let mut boot = default_boot();
        boot.decode_wave = "batched";
        boot.cache = "--cache-gib 8 GiB".to_string();
        boot.engram = "skip";
        boot.max_batch = 32;
        boot.max_queue = 64;
        boot.max_connections = 128;
        boot.connections_derived = false;
        let [config, limits] = boot.lines();
        assert_eq!(
            config,
            "[    OK    ] Serving config.  decode batched · admission wave · cache --cache-gib 8 \
             GiB · Engram skip · logits gather fast"
        );
        assert_eq!(
            limits,
            "[    OK    ] Limits.  batch 32 · queue 64 · connections 128"
        );
    }

    #[test]
    fn the_diagnostics_escape_is_named_not_numbered() {
        let mut boot = default_boot();
        boot.max_connections = 0;
        boot.connections_derived = false;
        let [_, limits] = boot.lines();
        assert!(
            limits.ends_with("connections unbounded (diagnostics only)"),
            "{limits}"
        );
    }
}
