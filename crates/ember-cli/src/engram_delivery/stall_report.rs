

use super::*;
use std::fmt::Write as _;

impl MailboxDelivery {
    /// One line of this rank's delivery state for a stall report.
    pub(crate) fn stall_report(&self) -> String {
        let mut out = String::new();
        {
            let state = self.state.borrow();
            let _ = write!(
                out,
                "tickets {} (generation {}, last armed {:?}, pending frame {:?}, last consumer {:?})",
                state.tickets.len(),
                state.generation,
                state.last_armed,
                state.pending_frame,
                state.last_consumer
            );
            for ticket in &state.tickets {
                let _ = write!(
                    out,
                    "; ticket '{}' seq {} gen {} frame {} rows {} live {} host_prefetch {}",
                    ticket.graph,
                    ticket.sequence,
                    ticket.generation,
                    ticket.frame,
                    ticket.rows,
                    ticket.live_tokens,
                    ticket.host_prefetch
                );
            }
        }
        for table in &self.tables {
            let ready = match self.cuda.as_deref() {
                Some(cuda) => match cuda.event_query(table.event) {
                    Ok(true) => "complete".to_string(),
                    Ok(false) => "pending".to_string(),
                    Err(error) => format!("query failed: {error:#}"),
                },
                None => "no context".to_string(),
            };
            let flags: Vec<u32> = table
                .staging_flag
                .iter()
                .map(|flag| {
                    // SAFETY: the flag is the table's mapped-host word, four
                    // bytes, alive as long as the table (as in `signal`).
                    unsafe { AtomicU32::from_ptr(flag.as_ptr() as *mut u32) }
                        .load(Ordering::Acquire)
                })
                .collect();
            let ring = if table.ring == 0 {
                "none".to_string()
            } else {
                // SAFETY: mapped-host ring word validated at boot.
                unsafe { AtomicI64::from_ptr(table.ring_flag()) }
                    .load(Ordering::Acquire)
                    .to_string()
            };
            let _ = write!(
                out,
                "; layer {} ready {ready} staging flags {flags:?} ring flag {ring} ring consumed {}",
                table.layer,
                table.ring_consumed.load(Ordering::Acquire)
            );
        }
        out
    }
}

#[cfg(test)]
mod stall_report_tests {
    use super::MailboxDelivery;

    #[test]
    fn the_stall_report_names_the_armed_ticket() {
        let mut delivery = MailboxDelivery::empty_for_test();
        assert!(delivery.stall_report().starts_with("tickets 0"));
        let _guard = delivery.arm_for_test("terminal_prefill3072");
        let report = delivery.stall_report();
        assert!(report.starts_with("tickets 1"), "{report}");
        assert!(
            report.contains("ticket 'terminal_prefill3072' seq 1 gen 1 frame 0"),
            "{report}"
        );
    }
}
