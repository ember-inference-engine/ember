//! Where each speculative frame was built: during the previous round's flight
//! or after its sync.
use super::*;

impl Serving {
    /// Record where one speculative frame was built, for the recorded-round
    /// test and the `[ batch ] spec round` trace.
    pub(crate) fn note_spec_frame_built(&mut self, during_flight: bool) {
        if during_flight {
            self.spec_frames_built_during_flight =
                self.spec_frames_built_during_flight.saturating_add(1);
        } else {
            self.spec_frames_built_after_sync = self.spec_frames_built_after_sync.saturating_add(1);
        }
    }
}
