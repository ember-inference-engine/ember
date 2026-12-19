//! The package's structured-output claim, validated in one place.
//!
//! docs/67 defines the claim (`Facts.f12`) and the geometry that backs it: the
//! `sampling_grammar_mask`/`admission_grammar_mask`/`admission_grammar_enabled`
//! trio, a consumer node inside every sampling graph, and optionally a pinned
//! schema digest. This module turns those facts into a deterministic verdict so
//! the runtime refuses a claim it cannot honour before it boots. It is pure: no
//! CUDA, no package reader — the caller supplies the plan bindings, the sampling
//! graph count, the consumer result, and the pinned schema bytes.

use std::fmt;

use crate::manifest::GrammarCapability;
use crate::plan::BufferBinding;

/// The per-request-slot mask the sampler applies.
pub const SAMPLING_MASK: &str = "sampling_grammar_mask";
/// The per-active-lane mask written at admission.
pub const ADMISSION_MASK: &str = "admission_grammar_mask";
/// The per-active-lane admission enable flag.
pub const ADMISSION_ENABLED: &str = "admission_grammar_enabled";
/// The package asset a `schema_sha256` claim is verified against.
pub const GRAMMAR_SCHEMA_ASSET: &str = "grammar_schema";

/// Why a grammar claim cannot be honoured.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GrammarClaimError {
    /// The plan does not declare the named buffer at all.
    MissingBuffer(String),
    /// A grammar buffer has the wrong dtype (every one of the trio is int32).
    WrongDtype { buffer: String, dtype: String },
    /// A grammar buffer has the wrong rank or axis width.
    WrongShape {
        buffer: String,
        shape: Vec<u64>,
        reason: String,
    },
    /// A buffer's byte capacity does not match its declared row stride.
    WrongStride {
        buffer: String,
        capacity: u64,
        stride: u64,
        reason: String,
    },
    /// A buffer is shorter than the claim's geometry needs.
    Truncated {
        buffer: String,
        capacity: u64,
        needed: u64,
    },
    /// The row width does not agree with `ceil(vocabulary / 32)`.
    WrongVocabulary {
        words: u64,
        vocabulary: u64,
        needed: u64,
    },
    /// The package declares no sampling graph to consume the mask.
    NoSamplingGraph,
    /// No `grammar_mask_kernel` node binds `sampling_grammar_mask`.
    NoConsumer,
    /// The claim pins a schema hash but the package carries no schema asset.
    PinnedSchemaMissing,
    /// The pinned asset's SHA-256 differs from the claim's.
    SchemaHashMismatch { declared: String, actual: String },
}

impl fmt::Display for GrammarClaimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingBuffer(name) => write!(
                f,
                "grammar capability claim requires the {name} buffer; refusing the boot \
                 instead of serving the claim unconstrained"
            ),
            Self::WrongDtype { buffer, dtype } => {
                write!(f, "{buffer} is {dtype}, not int32")
            }
            Self::WrongShape {
                buffer,
                shape,
                reason,
            } => write!(
                f,
                "{buffer} shape {shape:?} is not the grammar geometry: {reason}"
            ),
            Self::WrongStride {
                buffer,
                capacity,
                stride,
                reason,
            } => write!(
                f,
                "{buffer} capacity {capacity} B does not match a {stride} B row stride: {reason}"
            ),
            Self::Truncated {
                buffer,
                capacity,
                needed,
            } => write!(
                f,
                "{buffer} capacity {capacity} B is shorter than the {needed} B the claim needs"
            ),
            Self::WrongVocabulary {
                words,
                vocabulary,
                needed,
            } => write!(
                f,
                "grammar mask row is {words} words for vocabulary {vocabulary}, \
                 which needs {needed}"
            ),
            Self::NoSamplingGraph => write!(
                f,
                "grammar capability claim but the package declares no sampling graph; \
                 refusing the boot"
            ),
            Self::NoConsumer => write!(
                f,
                "grammar capability claim has no grammar_mask_kernel binding \
                 {SAMPLING_MASK}; refusing the boot"
            ),
            Self::PinnedSchemaMissing => write!(
                f,
                "grammar capability claim pins a schema but the package carries no \
                 {GRAMMAR_SCHEMA_ASSET} asset; refusing the boot"
            ),
            Self::SchemaHashMismatch { declared, actual } => write!(
                f,
                "grammar schema sha256 mismatch: the claim declares {declared}, \
                 the package asset is {actual}"
            ),
        }
    }
}

impl std::error::Error for GrammarClaimError {}

/// Everything [`validate_claim`] needs, borrowed from the boot session.
pub struct GrammarClaimView<'a> {
    pub capability: GrammarCapability,
    pub buffers: &'a [BufferBinding],
    /// The declared model vocabulary (`ceil(vocab/32)` is the row width).
    pub vocabulary: u64,
    /// The load plan's request concurrency. The mask's first shape axis must
    /// equal this: a `[1, words]` row on an eight-lane plan cannot stage row 7.
    pub plan_concurrency: u64,
    /// The number of sampling graph kinds (4 `PREFILL`, 5 `DECODE`, 8
    /// `SPECULATIVE`, 12 `SCORED_PREFILL`).
    pub sampling_graphs: usize,
    /// True only when every sampling graph contains the consumer node.
    pub consumer_bound: bool,
    /// The bytes of the package's `grammar_schema` asset, when present.
    pub pinned_schema: Option<&'a [u8]>,
}

fn find<'a>(
    buffers: &'a [BufferBinding],
    name: &str,
) -> Result<&'a BufferBinding, GrammarClaimError> {
    buffers
        .iter()
        .find(|buffer| buffer.name == name)
        .ok_or_else(|| GrammarClaimError::MissingBuffer(name.to_string()))
}

/// A mask row's byte stride: `words` int32.
fn row_stride(buffer: &BufferBinding, words: u64) -> Result<u64, GrammarClaimError> {
    words
        .checked_mul(4)
        .ok_or_else(|| GrammarClaimError::WrongShape {
            buffer: buffer.name.clone(),
            shape: buffer.shape.clone(),
            reason: "row width overflows u64".into(),
        })
}

/// Check `capacity` against exactly `rows` rows of `row_bytes`.
///
/// A short buffer is [`GrammarClaimError::Truncated`] (the kernel would read
/// past it); anything else that is not exact is a stride mismatch.
fn check_capacity(
    buffer: &BufferBinding,
    capacity: u64,
    stride: u64,
    rows: u64,
    what: &str,
) -> Result<(), GrammarClaimError> {
    let needed = rows
        .checked_mul(stride)
        .ok_or_else(|| GrammarClaimError::WrongShape {
            buffer: buffer.name.clone(),
            shape: buffer.shape.clone(),
            reason: "capacity overflows u64".into(),
        })?;
    if capacity < needed {
        return Err(GrammarClaimError::Truncated {
            buffer: buffer.name.clone(),
            capacity,
            needed,
        });
    }
    if capacity != needed {
        return Err(GrammarClaimError::WrongStride {
            buffer: buffer.name.clone(),
            capacity,
            stride,
            reason: format!("{what} is exactly {rows} rows of {stride} B ({needed} B)"),
        });
    }
    Ok(())
}

fn check_dtype(buffer: &BufferBinding, dtype: &str) -> Result<(), GrammarClaimError> {
    if buffer.dtype != dtype {
        return Err(GrammarClaimError::WrongDtype {
            buffer: buffer.name.clone(),
            dtype: buffer.dtype.clone(),
        });
    }
    Ok(())
}

fn check_rank(buffer: &BufferBinding, rank: usize, reason: &str) -> Result<(), GrammarClaimError> {
    if buffer.shape.len() != rank {
        return Err(GrammarClaimError::WrongShape {
            buffer: buffer.name.clone(),
            shape: buffer.shape.clone(),
            reason: reason.to_string(),
        });
    }
    Ok(())
}

/// Validate a package's grammar claim against one load plan.
///
/// Checks run in a fixed order so the first violation is deterministic: the
/// full trio, the sampling mask's dtype/shape/capacity/vocabulary, the claim's
/// `mask_words`, the admission mask and flag, the sampling graph and consumer,
/// then the pinned schema digest.
pub fn validate_claim(view: &GrammarClaimView<'_>) -> Result<(), GrammarClaimError> {
    let sampling = find(view.buffers, SAMPLING_MASK)?;
    let admission_mask = find(view.buffers, ADMISSION_MASK)?;
    let admission_enabled = find(view.buffers, ADMISSION_ENABLED)?;

    // -- sampling_grammar_mask: [concurrency, words] int32, exact capacity.
    check_dtype(sampling, "int32")?;
    check_rank(
        sampling,
        2,
        "expected [concurrency, words] for the grammar mask",
    )?;
    let concurrency = sampling.shape[0];
    let words = sampling.shape[1];
    if concurrency == 0 {
        return Err(GrammarClaimError::WrongShape {
            buffer: SAMPLING_MASK.to_string(),
            shape: sampling.shape.clone(),
            reason: "concurrency is zero".into(),
        });
    }
    if concurrency != view.plan_concurrency {
        return Err(GrammarClaimError::WrongShape {
            buffer: SAMPLING_MASK.to_string(),
            shape: sampling.shape.clone(),
            reason: format!(
                "concurrency must match the load plan's {} request slot(s)",
                view.plan_concurrency
            ),
        });
    }
    if words == 0 {
        return Err(GrammarClaimError::WrongShape {
            buffer: SAMPLING_MASK.to_string(),
            shape: sampling.shape.clone(),
            reason: "row width is zero words".into(),
        });
    }
    let stride = row_stride(sampling, words)?;
    check_capacity(sampling, sampling.capacity, stride, concurrency, "capacity")?;

    // The declared row is the padded, whole-word vocabulary: a wider row is
    // not accepted, because a token outside it cannot be constrained (the
    // engine's own fit check would refuse it later).
    let needed_words = view.vocabulary.div_ceil(32);
    if words != needed_words {
        return Err(GrammarClaimError::WrongVocabulary {
            words,
            vocabulary: view.vocabulary,
            needed: needed_words,
        });
    }
    // `mask_words = 0` means "derive, then validate"; a non-zero value must
    // agree with the row it is describing.
    if view.capability.mask_words != 0 && view.capability.mask_words != words {
        return Err(GrammarClaimError::WrongVocabulary {
            words: view.capability.mask_words,
            vocabulary: view.vocabulary,
            needed: needed_words,
        });
    }

    // -- admission_grammar_mask: the same [concurrency, words] int32 grid.
    check_dtype(admission_mask, "int32")?;
    check_rank(
        admission_mask,
        2,
        "expected [concurrency, words] matching sampling_grammar_mask",
    )?;
    if admission_mask.shape[0] != concurrency {
        return Err(GrammarClaimError::WrongShape {
            buffer: ADMISSION_MASK.to_string(),
            shape: admission_mask.shape.clone(),
            reason: format!("concurrency must match sampling_grammar_mask ({concurrency})"),
        });
    }
    if admission_mask.shape[1] != words {
        return Err(GrammarClaimError::WrongShape {
            buffer: ADMISSION_MASK.to_string(),
            shape: admission_mask.shape.clone(),
            reason: format!("row width must match sampling_grammar_mask ({words} words)"),
        });
    }
    check_capacity(
        admission_mask,
        admission_mask.capacity,
        stride,
        concurrency,
        "capacity",
    )?;

    // -- admission_grammar_enabled: [concurrency] int32, one flag per lane.
    check_dtype(admission_enabled, "int32")?;
    check_rank(
        admission_enabled,
        1,
        "expected [concurrency] for the admission flag",
    )?;
    if admission_enabled.shape[0] != concurrency {
        return Err(GrammarClaimError::WrongShape {
            buffer: ADMISSION_ENABLED.to_string(),
            shape: admission_enabled.shape.clone(),
            reason: format!("concurrency must match sampling_grammar_mask ({concurrency})"),
        });
    }
    check_capacity(
        admission_enabled,
        admission_enabled.capacity,
        4,
        concurrency,
        "capacity",
    )?;

    // -- The consumer must exist, in at least one sampling graph.
    if view.sampling_graphs == 0 {
        return Err(GrammarClaimError::NoSamplingGraph);
    }
    if !view.consumer_bound {
        return Err(GrammarClaimError::NoConsumer);
    }

    // -- The optional pinned schema: declared means present and matching.
    if let Some(declared) = view.capability.schema_sha256 {
        let Some(pinned) = view.pinned_schema else {
            return Err(GrammarClaimError::PinnedSchemaMissing);
        };
        let actual = crate::crypto::sha256(pinned);
        if actual != declared {
            return Err(GrammarClaimError::SchemaHashMismatch {
                declared: hex::encode(declared),
                actual: hex::encode(actual),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const VOCABULARY: u64 = 128;
    const WORDS: u64 = 4;
    const CONCURRENCY: u64 = 2;

    fn buffer(name: &str, dtype: &str, shape: &[u64]) -> BufferBinding {
        BufferBinding {
            name: name.into(),
            capacity: shape.iter().product::<u64>() * 4,
            dtype: dtype.into(),
            shape: shape.to_vec(),
            device: Some("device-0".into()),
            offset: Some(0),
            arena_selector: None,
        }
    }

    fn trio() -> Vec<BufferBinding> {
        vec![
            buffer(SAMPLING_MASK, "int32", &[CONCURRENCY, WORDS]),
            buffer(ADMISSION_MASK, "int32", &[CONCURRENCY, WORDS]),
            buffer(ADMISSION_ENABLED, "int32", &[CONCURRENCY]),
        ]
    }

    fn capability() -> GrammarCapability {
        GrammarCapability {
            version: 1,
            consumer: 1,
            mask_words: WORDS,
            bit_order: 1,
            schema_sha256: None,
        }
    }

    fn validate(
        buffers: &[BufferBinding],
        capability: GrammarCapability,
    ) -> Result<(), GrammarClaimError> {
        validate_claim(&GrammarClaimView {
            capability,
            buffers,
            vocabulary: VOCABULARY,
            plan_concurrency: CONCURRENCY,
            sampling_graphs: 2,
            consumer_bound: true,
            pinned_schema: None,
        })
    }

    fn find_buffer<'a>(buffers: &'a mut [BufferBinding], name: &str) -> &'a mut BufferBinding {
        buffers.iter_mut().find(|b| b.name == name).unwrap()
    }

    #[test]
    fn a_complete_claim_is_accepted() {
        let buffers = trio();
        validate(&buffers, capability()).unwrap();
        // `mask_words = 0` derives the same width.
        let derived = GrammarCapability {
            mask_words: 0,
            ..capability()
        };
        validate(&buffers, derived).unwrap();
    }

    #[test]
    fn every_trio_member_is_required_by_name() {
        for name in [SAMPLING_MASK, ADMISSION_MASK, ADMISSION_ENABLED] {
            let mut buffers = trio();
            buffers.retain(|b| b.name != name);
            assert_eq!(
                validate(&buffers, capability()),
                Err(GrammarClaimError::MissingBuffer(name.into()))
            );
        }
    }

    #[test]
    fn the_mask_dtype_must_be_int32() {
        let mut buffers = trio();
        find_buffer(&mut buffers, SAMPLING_MASK).dtype = "int64".into();
        assert_eq!(
            validate(&buffers, capability()),
            Err(GrammarClaimError::WrongDtype {
                buffer: SAMPLING_MASK.into(),
                dtype: "int64".into(),
            })
        );
        let mut buffers = trio();
        find_buffer(&mut buffers, ADMISSION_ENABLED).dtype = "uint32".into();
        assert!(matches!(
            validate(&buffers, capability()),
            Err(GrammarClaimError::WrongDtype { buffer, .. }) if buffer == ADMISSION_ENABLED
        ));
    }

    #[test]
    fn the_sampling_mask_shape_must_be_two_dimensional() {
        let mut buffers = trio();
        {
            let sampling = find_buffer(&mut buffers, SAMPLING_MASK);
            sampling.shape = vec![WORDS];
            sampling.capacity = WORDS * 4;
        }
        assert_eq!(
            validate(&buffers, capability()),
            Err(GrammarClaimError::WrongShape {
                buffer: SAMPLING_MASK.into(),
                shape: vec![WORDS],
                reason: "expected [concurrency, words] for the grammar mask".into(),
            })
        );
    }

    #[test]
    fn the_mask_row_must_match_the_plan_concurrency() {
        let buffers = trio();
        let error = validate_claim(&GrammarClaimView {
            capability: capability(),
            buffers: &buffers,
            vocabulary: VOCABULARY,
            plan_concurrency: CONCURRENCY + 1,
            sampling_graphs: 2,
            consumer_bound: true,
            pinned_schema: None,
        })
        .unwrap_err();
        assert!(
            matches!(&error, GrammarClaimError::WrongShape { buffer, .. } if buffer == SAMPLING_MASK),
            "{error}"
        );
        assert!(error.to_string().contains("load plan"), "{error}");
    }

    #[test]
    fn the_admission_mask_row_must_match_the_sampling_row() {
        let mut buffers = trio();
        find_buffer(&mut buffers, ADMISSION_MASK).shape = vec![CONCURRENCY, WORDS + 1];
        assert!(matches!(
            validate(&buffers, capability()),
            Err(GrammarClaimError::WrongShape { buffer, .. }) if buffer == ADMISSION_MASK
        ));
        let mut buffers = trio();
        find_buffer(&mut buffers, ADMISSION_ENABLED).shape = vec![CONCURRENCY + 1];
        assert!(matches!(
            validate(&buffers, capability()),
            Err(GrammarClaimError::WrongShape { buffer, .. }) if buffer == ADMISSION_ENABLED
        ));
    }

    #[test]
    fn a_short_mask_is_reported_as_truncated() {
        let mut buffers = trio();
        find_buffer(&mut buffers, SAMPLING_MASK).capacity = CONCURRENCY * WORDS * 4 - 4;
        assert_eq!(
            validate(&buffers, capability()),
            Err(GrammarClaimError::Truncated {
                buffer: SAMPLING_MASK.into(),
                capacity: CONCURRENCY * WORDS * 4 - 4,
                needed: CONCURRENCY * WORDS * 4,
            })
        );
    }

    #[test]
    fn a_mask_that_is_not_a_whole_number_of_rows_is_a_wrong_stride() {
        let mut buffers = trio();
        find_buffer(&mut buffers, SAMPLING_MASK).capacity = CONCURRENCY * WORDS * 4 + 2;
        assert!(matches!(
            validate(&buffers, capability()),
            Err(GrammarClaimError::WrongStride { buffer, capacity, stride, .. })
                if buffer == SAMPLING_MASK
                    && capacity == CONCURRENCY * WORDS * 4 + 2
                    && stride == WORDS * 4
        ));
    }

    #[test]
    fn the_row_must_be_exactly_ceil_vocabulary_over_32() {
        // Too narrow.
        let mut buffers = vec![
            buffer(SAMPLING_MASK, "int32", &[CONCURRENCY, WORDS - 1]),
            buffer(ADMISSION_MASK, "int32", &[CONCURRENCY, WORDS - 1]),
            buffer(ADMISSION_ENABLED, "int32", &[CONCURRENCY]),
        ];
        assert_eq!(
            validate(&buffers, capability()),
            Err(GrammarClaimError::WrongVocabulary {
                words: WORDS - 1,
                vocabulary: VOCABULARY,
                needed: WORDS,
            })
        );
        // Too wide: a padded row is the declared vocabulary, not room to spare.
        buffers = vec![
            buffer(SAMPLING_MASK, "int32", &[CONCURRENCY, WORDS + 1]),
            buffer(ADMISSION_MASK, "int32", &[CONCURRENCY, WORDS + 1]),
            buffer(ADMISSION_ENABLED, "int32", &[CONCURRENCY]),
        ];
        assert_eq!(
            validate(&buffers, capability()),
            Err(GrammarClaimError::WrongVocabulary {
                words: WORDS + 1,
                vocabulary: VOCABULARY,
                needed: WORDS,
            })
        );
        // The claim's own mask_words must agree with the validated row.
        let disagreement = GrammarCapability {
            mask_words: WORDS + 1,
            ..capability()
        };
        assert_eq!(
            validate(&trio(), disagreement),
            Err(GrammarClaimError::WrongVocabulary {
                words: WORDS + 1,
                vocabulary: VOCABULARY,
                needed: WORDS,
            })
        );
    }

    #[test]
    fn a_claim_needs_a_sampling_graph_and_a_consumer() {
        let buffers = trio();
        let view = |sampling_graphs, consumer_bound| {
            validate_claim(&GrammarClaimView {
                capability: capability(),
                buffers: &buffers,
                vocabulary: VOCABULARY,
                plan_concurrency: CONCURRENCY,
                sampling_graphs,
                consumer_bound,
                pinned_schema: None,
            })
        };
        assert_eq!(view(0, true), Err(GrammarClaimError::NoSamplingGraph));
        assert_eq!(view(2, false), Err(GrammarClaimError::NoConsumer));
    }

    #[test]
    fn a_pinned_schema_must_be_present_and_match() {
        let buffers = trio();
        let schema = br#"{"type":"object"}"#;
        let digest = crate::crypto::sha256(schema);
        let pinned = GrammarCapability {
            schema_sha256: Some(digest),
            ..capability()
        };
        let run = |capability: GrammarCapability, pinned_schema: Option<&[u8]>| {
            validate_claim(&GrammarClaimView {
                capability,
                buffers: &buffers,
                vocabulary: VOCABULARY,
                plan_concurrency: CONCURRENCY,
                sampling_graphs: 2,
                consumer_bound: true,
                pinned_schema,
            })
        };
        run(pinned, Some(schema)).unwrap();
        // Declared, but the asset is missing.
        assert_eq!(
            run(pinned, None),
            Err(GrammarClaimError::PinnedSchemaMissing)
        );
        // Present, but the digest differs.
        let err = run(pinned, Some(b"{}")).unwrap_err();
        assert_eq!(
            err,
            GrammarClaimError::SchemaHashMismatch {
                declared: hex::encode(digest),
                actual: hex::encode(crate::crypto::sha256(b"{}")),
            }
        );
        // Absent claim: a stray asset is not checked.
        run(capability(), Some(b"{}")).unwrap();
    }

    #[test]
    fn errors_render_the_violation() {
        let missing = GrammarClaimError::MissingBuffer(SAMPLING_MASK.into()).to_string();
        assert!(missing.contains(SAMPLING_MASK), "{missing}");
        let consumer = GrammarClaimError::NoConsumer.to_string();
        assert!(consumer.contains("grammar_mask_kernel"), "{consumer}");
    }
}
