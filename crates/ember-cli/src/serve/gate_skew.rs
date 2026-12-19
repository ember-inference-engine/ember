//! A fault-injection seam that fails one wave at a launch barrier on purpose.
//!
//! `EMBER_DEBUG_GATE_SKEW=<wave>:<rank>[:<entry>]` renames this rank's
//! `entry`-th gated entry (1-based, default 1) of wave `wave` to a graph no
//! peer names. Every rank reaches that entry with the same wave and ordinal,
//! so the gate fails that one generation with a wave-scoped
//! `IdentityMismatch` before any rank launched it: the lockstep pre-launch
//! failure `david/ember#998` makes survivable. The next wave must serve.
//!
//! The switch is honoured only by a binary built with the `fault-injection`
//! cargo feature. A shipped binary logs that it ignored the variable and
//! never skews, so the live command cannot arm it by accident.

use super::*;

/// The graph name a skewed entry carries. No package graph has this name.
pub(crate) const SKEWED_GRAPH: &str = "debug_gate_skew";

/// The environment variable that arms the skew.
pub(crate) const GATE_SKEW_ENV: &str = "EMBER_DEBUG_GATE_SKEW";

/// Which gated entry of which wave this rank renames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GateSkew {
    /// The front's wave id ([`Serving::begin_wave`]).
    pub wave: u64,
    /// The 1-based gated entry of that wave, votes included.
    pub entry: u64,
}

/// Parse `<wave>:<rank>[:<entry>]`; `None` when the skew names another rank.
#[cfg(any(test, feature = "fault-injection"))]
pub(crate) fn parse(value: &str, rank: usize) -> Result<Option<GateSkew>> {
    let fields: Vec<&str> = value.split(':').collect();
    let number = |field: &str| -> Result<u64> {
        field
            .trim()
            .parse::<u64>()
            .map_err(|_| anyhow::anyhow!("{GATE_SKEW_ENV}={value}: '{field}' is not a number"))
    };
    let (wave, target, entry) = match fields.as_slice() {
        [wave, target] => (number(wave)?, number(target)?, 1),
        [wave, target, entry] => (number(wave)?, number(target)?, number(entry)?),
        _ => anyhow::bail!("{GATE_SKEW_ENV}={value}: expected <wave>:<rank>[:<entry>]"),
    };
    if entry == 0 {
        anyhow::bail!("{GATE_SKEW_ENV}={value}: the entry is 1-based");
    }
    Ok((target == rank as u64).then_some(GateSkew { wave, entry }))
}

/// The boot's skew for `rank`: armed only in a `fault-injection` build with
/// the variable set and naming this rank.
pub(crate) fn from_boot(rank: usize) -> Result<Option<GateSkew>> {
    let Ok(value) = std::env::var(GATE_SKEW_ENV) else {
        return Ok(None);
    };
    #[cfg(feature = "fault-injection")]
    {
        let skew = parse(&value, rank)?;
        if let Some(skew) = skew {
            serve_err!(
                "[  warn  ] Fault injection.  {GATE_SKEW_ENV}: rank {rank} skews gated entry {} \
                 of wave {}",
                skew.entry,
                skew.wave
            );
        }
        Ok(skew)
    }
    #[cfg(not(feature = "fault-injection"))]
    {
        serve_err!(
            "[  warn  ] Fault injection.  {GATE_SKEW_ENV}={value} ignored on rank {rank}: this \
             binary was built without the fault-injection feature"
        );
        Ok(None)
    }
}

impl Serving {
    /// The graph name this gated entry carries: `graph`, or [`SKEWED_GRAPH`]
    /// at the armed skew's entry. Unarmed (every shipped boot), one branch.
    pub(crate) fn gate_graph<'a>(&self, graph: &'a str) -> &'a str {
        let Some(skew) = self.gate_skew else {
            return graph;
        };
        if skew.wave != self.generation {
            return graph;
        }
        let entry = self.gate_entries.get() + 1;
        self.gate_entries.set(entry);
        if entry != skew.entry {
            return graph;
        }
        serve_err!(
            "[  warn  ] Fault injection.  rank {} skews gated entry {entry} of wave {} ('{graph}')",
            self.rank,
            skew.wave
        );
        SKEWED_GRAPH
    }

    /// Arm a skew on this rank (the CPU harness; a boot uses [`from_boot`]).
    #[cfg(test)]
    pub(crate) fn arm_gate_skew(&mut self, skew: Option<GateSkew>) {
        self.gate_skew = skew;
        self.gate_entries.set(0);
    }
}

#[cfg(test)]
mod tests {
    use super::{parse, GateSkew};

    #[test]
    fn the_skew_names_a_wave_a_rank_and_an_optional_entry() {
        assert_eq!(
            parse("12:2", 2).unwrap(),
            Some(GateSkew { wave: 12, entry: 1 })
        );
        assert_eq!(
            parse("12:2:5", 2).unwrap(),
            Some(GateSkew { wave: 12, entry: 5 })
        );
        assert_eq!(parse("12:2:5", 1).unwrap(), None, "another rank's skew");
        assert!(parse("12", 2).is_err());
        assert!(parse("12:x", 2).is_err());
        assert!(parse("12:2:0", 2).is_err(), "entries are 1-based");
    }
}
