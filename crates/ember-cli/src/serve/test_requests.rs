//! The request-level test switches behind `--allow-test-requests`.
//!
//! A package gate needs the same package under settings that used to be boot
//! flags: no resident session cache, no speculation, argmax sampling. Each of
//! those was a whole boot, so one package cost three boots in three modes. The
//! `ember_test` request object moves the three switches onto the request, where
//! they change only the request that carries them.
//!
//! The object is refused on a boot without `--allow-test-requests`, and the
//! boot refuses every value it could carry — not only the non-neutral ones —
//! so a deployment either opted in or never sees the namespace; `null` is an
//! absent control, as on every other nullable control. On an opted-in boot an
//! unknown field, a non-boolean value, or a non-object body is a typed 400
//! rather than a silently dropped control (docs/49).
//!
//! Neutral values keep the boot's behaviour: `session_cache: true` and
//! `mtp: true` ask for what the boot already does, and `greedy: false` leaves
//! sampling alone. `session_cache: false` cannot enable a cache the boot
//! turned off, and `mtp: true` cannot add speculation to a boot without it.

use serde_json::Value;

/// The request field the switches travel under.
pub(crate) const TEST_REQUEST_FIELD: &str = "ember_test";

/// Every switch the object accepts, in the order the model card advertises
/// them.
pub(crate) const TEST_REQUEST_FIELDS: [&str; 3] = ["session_cache", "mtp", "greedy"];

/// The switches one request asked for, already resolved against the boot gate.
///
/// [`Default`] is the ordinary request: every switch absent or neutral.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TestControls {
    /// `session_cache: false`: this request neither reads nor writes the
    /// resident prefix cache and takes the cacheless prefill ladder.
    session_cache_bypass: bool,
    /// `mtp: false`: this request runs the dense ladder of an `--mtp` boot.
    speculative_off: bool,
    /// `greedy: true`: this request stages the argmax sampler.
    greedy: bool,
    /// The boot self-test window: this request is internal traffic, so it
    /// takes the same cache bypass `session_cache: false` takes without the
    /// client having to opt in (the public gate admits only internal traffic
    /// while this is set).
    self_test: bool,
}

impl TestControls {
    /// Read and validate the request's `ember_test` object.
    ///
    /// `allowed` is the boot's `--allow-test-requests`. The whole object is
    /// refused when the boot did not opt in: a neutral value is not a reason
    /// to accept a namespace the operator never enabled.
    pub(crate) fn parse(req: &Value, allowed: bool) -> Result<Self, String> {
        let Some(value) = req.get(TEST_REQUEST_FIELD).filter(|value| !value.is_null()) else {
            return Ok(Self::default());
        };
        if !allowed {
            return Err(format!(
                "{TEST_REQUEST_FIELD} is not supported: request-level test switches require \
                 --allow-test-requests"
            ));
        }
        let Some(object) = value.as_object() else {
            return Err(format!("{TEST_REQUEST_FIELD} must be an object"));
        };
        let mut controls = Self::default();
        for (name, value) in object {
            let Some(flag) = value.as_bool() else {
                return Err(format!("{TEST_REQUEST_FIELD}.{name} must be a boolean"));
            };
            match name.as_str() {
                "session_cache" => controls.session_cache_bypass = !flag,
                "mtp" => controls.speculative_off = !flag,
                "greedy" => controls.greedy = flag,
                other => {
                    return Err(format!(
                        "{TEST_REQUEST_FIELD}.{other} is not supported: the test switches are \
                         session_cache, mtp and greedy"
                    ));
                }
            }
        }
        Ok(controls)
    }

    /// Whether this request must leave the resident prefix cache alone.
    pub(crate) fn bypasses_cache(self) -> bool {
        self.session_cache_bypass || self.self_test
    }

    /// Whether this request must run the dense ladder on an `--mtp` boot.
    pub(crate) fn forces_dense(self) -> bool {
        self.speculative_off
    }

    /// Whether this request stages argmax sampling.
    pub(crate) fn forces_greedy(self) -> bool {
        self.greedy
    }

    /// Whether a lane or a multi-choice group cannot honour the request.
    ///
    /// A batch lane owns a sidecar and stores through the lane finalizer; a
    /// completion group shares one request across choices. Only the
    /// single-request path carries a cache bypass and the dense arm, so a
    /// request asking for either is deferred there (`admit_one_attempt`) and a
    /// multi-choice group refuses it by name instead of dropping the control.
    pub(crate) fn needs_single_path(self) -> bool {
        self.session_cache_bypass || self.speculative_off || self.self_test
    }

    /// Mark this request as the boot self-test's internal traffic.
    pub(crate) fn self_test_window(mut self, active: bool) -> Self {
        self.self_test = active;
        self
    }

    /// Whether this request is the boot self-test's internal traffic.
    pub(crate) fn is_self_test(self) -> bool {
        self.self_test
    }

    /// Copy the request's `ember_test` object onto the canonical chat body a
    /// protocol adapter builds.
    ///
    /// `/v1/messages`, `/v1/responses` and `/v1/completions` answer through a
    /// body that carries only the controls their protocol owns. Without this
    /// the object would be dropped before the one parser and one boot gate
    /// (`chat_input`) ever see it — a named control silently ignored.
    pub(crate) fn carry(from: &Value, to: &mut Value) {
        if let Some(value) = from.get(TEST_REQUEST_FIELD) {
            to[TEST_REQUEST_FIELD] = value.clone();
        }
    }
}
