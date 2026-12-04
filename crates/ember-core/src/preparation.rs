//! The tensor-parallel width a package's preparation record declares.
//!
//! Older exports write it as `RebuildManifest.tensor_parallel` (field 6). New
//! exports no longer write `RebuildManifest`; they write a
//! `PreparationManifest` whose `parameters` (field 8) list
//! `PreparationParameter { key, scope, value }`, one of them keyed
//! `tensor_parallel` (`helios/proto/runtime_core.proto:85-148`). The loaders
//! cross-check this width against the rank sections the package signs, so a
//! package that carries only the new record must not lose the check.

use crate::pb::Msg;
use crate::{Error, Result};

/// `PreparationManifest.parameters`.
const PARAMETERS: u32 = 8;
/// The parameter key the exporter writes for the tensor-parallel width.
const TENSOR_PARALLEL_KEY: &str = "tensor_parallel";
/// `RebuildManifest.tensor_parallel`.
const REBUILD_TENSOR_PARALLEL: u32 = 6;

/// Which record a declared width came from, for the refusal text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Rebuild,
    Preparation,
}

impl Source {
    /// The record's name as a refusal names it.
    #[must_use]
    pub fn manifest(self) -> &'static str {
        match self {
            Self::Rebuild => "rebuild manifest",
            Self::Preparation => "preparation manifest",
        }
    }
}

/// The tensor-parallel width the preparation record declares: the rebuild
/// record's field when it is present and nonzero, else the preparation
/// manifest's `tensor_parallel` parameter. `None` when neither declares one.
///
/// A parameter that is not an integer, a negative one or a repeated key is a
/// typed refusal: a malformed record must not turn the cross-check off.
pub fn declared_tensor_parallel(
    rebuild: Option<Msg<'_>>,
    preparation: Option<Msg<'_>>,
) -> Result<Option<(usize, Source)>> {
    if let Some(rebuild) = rebuild {
        let tp = rebuild.u64_or(REBUILD_TENSOR_PARALLEL, 0)?;
        if tp != 0 {
            return Ok(Some((width(tp)?, Source::Rebuild)));
        }
    }
    let Some(preparation) = preparation else {
        return Ok(None);
    };
    Ok(preparation_tensor_parallel(preparation)?.map(|tp| (tp, Source::Preparation)))
}

/// The `tensor_parallel` parameter of one `PreparationManifest`.
fn preparation_tensor_parallel(preparation: Msg<'_>) -> Result<Option<usize>> {
    let mut found = None;
    for parameter in preparation.msgs(PARAMETERS)? {
        if parameter.str_or(1, "")? != TENSOR_PARALLEL_KEY {
            continue;
        }
        if found.is_some() {
            return Err(refuse("repeats the tensor_parallel parameter"));
        }
        let value = parameter
            .msg(3)?
            .ok_or_else(|| refuse("declares tensor_parallel with no value"))?;
        // `PreparationValue` is a oneof: `int_value = 2`, `uint_value = 3`.
        let tp = match (value.u64(2)?, value.u64(3)?) {
            (None, Some(tp)) => tp,
            (Some(raw), None) => {
                let signed = raw as i64;
                if signed < 0 {
                    return Err(refuse(format!("declares tensor_parallel={signed}")));
                }
                signed as u64
            }
            _ => {
                return Err(refuse(
                    "declares tensor_parallel with a value that is not one integer",
                ))
            }
        };
        found = Some(tp);
    }
    match found {
        Some(0) | None => Ok(None),
        Some(tp) => width(tp).map(Some),
    }
}

fn width(tp: u64) -> Result<usize> {
    usize::try_from(tp).map_err(|_| refuse(format!("declares tensor_parallel={tp}")))
}

fn refuse(detail: impl std::fmt::Display) -> Error {
    Error::Manifest(format!("the preparation manifest {detail}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pb::{put_msg, put_str, put_u64};

    /// One `PreparationParameter` with a oneof field and value.
    fn parameter(key: &str, field: u32, value: u64) -> Vec<u8> {
        let mut oneof = Vec::new();
        put_u64(&mut oneof, field, value);
        let mut parameter = Vec::new();
        put_str(&mut parameter, 1, key);
        put_u64(&mut parameter, 2, 1);
        put_msg(&mut parameter, 3, &oneof);
        parameter
    }

    fn preparation(parameters: &[Vec<u8>]) -> Vec<u8> {
        let mut manifest = Vec::new();
        put_u64(&mut manifest, 1, 1);
        for parameter in parameters {
            put_msg(&mut manifest, PARAMETERS, parameter);
        }
        manifest
    }

    fn rebuild(tp: u64) -> Vec<u8> {
        let mut rebuild = Vec::new();
        put_u64(&mut rebuild, REBUILD_TENSOR_PARALLEL, tp);
        rebuild
    }

    /// The official `1a828e72` record: `tensor_parallel` as `uint_value` 4,
    /// among other keys, with no rebuild record.
    #[test]
    fn the_preparation_parameter_declares_the_width_without_a_rebuild_record() {
        let bytes = preparation(&[
            parameter("max_concurrency", 3, 32),
            parameter("tensor_parallel", 3, 4),
        ]);
        assert_eq!(
            declared_tensor_parallel(None, Some(Msg::new(&bytes))).unwrap(),
            Some((4, Source::Preparation))
        );
        let signed = preparation(&[parameter("tensor_parallel", 2, 2)]);
        assert_eq!(
            declared_tensor_parallel(None, Some(Msg::new(&signed))).unwrap(),
            Some((2, Source::Preparation))
        );
    }

    #[test]
    fn a_nonzero_rebuild_width_wins_and_a_zero_one_falls_through() {
        let prep = preparation(&[parameter("tensor_parallel", 3, 4)]);
        let old = rebuild(2);
        assert_eq!(
            declared_tensor_parallel(Some(Msg::new(&old)), Some(Msg::new(&prep))).unwrap(),
            Some((2, Source::Rebuild))
        );
        let zero = rebuild(0);
        assert_eq!(
            declared_tensor_parallel(Some(Msg::new(&zero)), Some(Msg::new(&prep))).unwrap(),
            Some((4, Source::Preparation))
        );
    }

    #[test]
    fn no_record_or_no_parameter_declares_nothing() {
        assert_eq!(declared_tensor_parallel(None, None).unwrap(), None);
        let bytes = preparation(&[parameter("max_concurrency", 3, 32)]);
        assert_eq!(
            declared_tensor_parallel(None, Some(Msg::new(&bytes))).unwrap(),
            None
        );
    }

    #[test]
    fn a_malformed_parameter_is_refused_rather_than_skipped() {
        let repeated = preparation(&[
            parameter("tensor_parallel", 3, 4),
            parameter("tensor_parallel", 3, 4),
        ]);
        let negative = preparation(&[parameter("tensor_parallel", 2, (-4i64) as u64)]);
        let boolean = preparation(&[parameter("tensor_parallel", 1, 1)]);
        for bytes in [repeated, negative, boolean] {
            let error = declared_tensor_parallel(None, Some(Msg::new(&bytes)))
                .unwrap_err()
                .to_string();
            assert!(error.contains("preparation manifest"), "{error}");
            assert!(error.contains("tensor_parallel"), "{error}");
        }
    }
}
