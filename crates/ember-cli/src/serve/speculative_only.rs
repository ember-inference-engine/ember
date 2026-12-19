//! Serving a package that declares no dense decode graphs.
//!
//! `ignition export --mtp-only` writes the speculative catalog
//! (`speculative{B}x{W}`) and no `decode`/`decodeN` graph. The boot decides
//! this from the package's graph contracts, never from its name; such a boot
//! routes every step that would have been dense to width one on the catalog
//! (`mtp/width_one_cover.rs`) and refuses, typed, what only a dense graph could
//! serve (`docs/design/mtp-only-packages.md`).
use super::*;

/// What the boot and the package leave to decode with.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BootFacts {
    /// The package declares a dense `decode`/`decodeN` graph.
    pub dense_decode: bool,
    /// `--deterministic` was given (it turns speculation off).
    pub deterministic: bool,
    /// The package's speculative graphs form a usable catalog.
    pub speculative: bool,
}

/// Why this boot cannot decode the package. `None` when the package has dense
/// graphs, or when the speculative catalog will serve it.
pub(crate) fn boot_refusal(facts: BootFacts) -> Option<String> {
    if facts.dense_decode {
        return None;
    }
    let what = "this package has no dense decode graphs (it was exported for speculative \
                decoding only)";
    if !facts.speculative {
        return Some(format!(
            "{what}, and it declares no usable speculative graph either; nothing can decode it"
        ));
    }
    if facts.deterministic {
        return Some(format!(
            "{what}; --deterministic turns speculative decoding off, so it cannot serve this \
             package; drop --deterministic"
        ));
    }
    None
}

/// Why one request cannot be served on a package with no dense decode graphs.
/// Each case is a request the router would send to the dense ladder, which this
/// package does not have. Generation logprobs are refused through the logprob
/// surface instead (`logprobs_claim::SurfaceError::speculative_only`). Image
/// inputs are served: the one-request path prefills them on the media ladder
/// and decodes speculatively (`Serving::run_mtp`).
pub(crate) fn request_refusal(
    audio: bool,
    forces_dense: bool,
    sampling_supported: bool,
) -> Option<&'static str> {
    if audio {
        Some(
            "this package has no dense decode graphs, and audio inputs are served only by \
             the dense ladder; send the request without audio",
        )
    } else if forces_dense {
        Some(
            "this package has no dense decode graphs; ember_test.mtp=false asks for the \
             dense ladder it does not have",
        )
    } else if !sampling_supported {
        Some(
            "this package has no dense decode graphs, and its speculative sampler cannot run \
             these sampling settings: use top_k disabled or at least the vocabulary size, \
             top_p = 1 and min_p = 0",
        )
    } else {
        None
    }
}

/// The one-request path's refusal of a request admission let through that it
/// would still route dense. Every request shape is refused earlier
/// ([`request_refusal`], the logprob surface) except a package that declares
/// audio, which speculates no one-request turn (`mtp_request_eligible`).
pub(crate) const SINGLE_PATH_REFUSAL: &str =
    "this package has no dense decode graphs, and the one-request path can serve this \
     request only on the dense ladder";

/// How the boot decodes, for the request refusals that name the retained
/// control. `--deterministic` is the only dense-control boot; a package with
/// no dense graphs serves its speculative catalog only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Speculation {
    /// Dense decode (`--deterministic`).
    Off,
    /// Speculative decode on a package with dense graphs.
    On,
    /// Speculative decode on a package with no dense decode graphs: no boot
    /// switch serves what this boot refuses.
    Only,
}

impl Serving {
    /// The package has no dense decode graph and the boot serves its
    /// speculative catalog: every lane must take the speculative arm.
    pub(crate) fn speculative_only(&self) -> bool {
        !self.dense_decode && self.mtp_catalog.is_some()
    }

    /// How this boot decodes, given whether the refusing path counts it as
    /// speculative.
    pub(crate) fn speculation(&self, speculative: bool) -> Speculation {
        if self.speculative_only() {
            Speculation::Only
        } else if speculative {
            Speculation::On
        } else {
            Speculation::Off
        }
    }
}
