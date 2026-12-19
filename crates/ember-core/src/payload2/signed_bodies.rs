//! Resolve the two carriers of signed child bodies in `core.proto` (#618).
//! A frame digest binds storage; it never substitutes for the signature and
//! parent commitment over the decoded bytes.

use super::schema::{S_EXTERNAL_BODY, S_SIGNED_DEPLOYMENT, S_SIGNED_RANK};
use super::*;
use crate::pb::{iter_fields, Field};
use crate::wire::{Message, Schema};

// Upstream bounds the selected ranks at 1 GiB. Ember retains *all* child
// bodies for authentication, so budget the whole set before decoding any.
const MAX_CHILD_METADATA: u64 = 1 << 30;

#[derive(Copy, Clone)]
enum Body<'a> {
    Inline(&'a [u8]),
    External {
        digest: [u8; 32],
        stored: u64,
        decoded: u64,
    },
}

impl Body<'_> {
    fn decoded_len(&self) -> u64 {
        match self {
            Self::Inline(bytes) => bytes.len() as u64,
            Self::External { decoded, .. } => *decoded,
        }
    }

    #[cfg(unix)]
    fn is_external(&self) -> bool {
        matches!(self, Self::External { .. })
    }

    fn resolve_with(
        self,
        layout: &Layout,
        read_frame: impl FnOnce(&str) -> Result<Option<Vec<u8>>>,
    ) -> Result<Vec<u8>> {
        let (digest, stored, decoded) = match self {
            Self::Inline(bytes) => return Ok(bytes.to_vec()),
            Self::External {
                digest,
                stored,
                decoded,
            } => (digest, stored, decoded),
        };
        let name = format!("flare.body.{}", hex::encode(digest));
        let tensor = layout
            .header
            .tensors
            .get(&name)
            .ok_or_else(|| Error::Container(format!("missing external body tensor {name}")))?;
        if tensor.dtype != "U8"
            || tensor.shape.as_slice() != [stored]
            || tensor.data_offsets[1].checked_sub(tensor.data_offsets[0]) != Some(stored)
        {
            return Err(Error::Container(format!(
                "{name} must be a U8[{stored}] tensor spanning exactly {stored} B"
            )));
        }
        let frame = read_frame(&name)?
            .ok_or_else(|| Error::Container(format!("invalid external body extent for {name}")))?;
        if sha256(&frame) != digest {
            return Err(Error::Crypto(format!(
                "{name}: compressed SHA-256 mismatch"
            )));
        }
        let decode_error = |e: std::io::Error| Error::Container(format!("{name}: zstd: {e}"));
        let mut decoder = zstd::stream::read::Decoder::with_buffer(frame.as_slice())
            .map_err(decode_error)?
            .single_frame();
        decoder.window_log_max(23).map_err(decode_error)?;
        let mut body = Vec::new();
        body.try_reserve_exact(decoded as usize)
            .map_err(|e| Error::Container(format!("cannot reserve {decoded} B for {name}: {e}")))?;
        // Cap output even if the unsigned descriptor understates the size, and
        // finish the frame (including its checksum) before returning any bytes.
        (&mut decoder)
            .take(decoded)
            .read_to_end(&mut body)
            .map_err(decode_error)?;
        if body.len() as u64 != decoded || decoder.read(&mut [0]).map_err(decode_error)? != 0 {
            return Err(Error::Container(format!(
                "{name}: decoded length differs from declared {decoded} B"
            )));
        }
        if !decoder.finish().is_empty() {
            return Err(Error::Container(format!(
                "{name}: trailing bytes after zstd frame"
            )));
        }
        Ok(body)
    }

    fn resolve(self, layout: &Layout, primary: &mut File) -> Result<Vec<u8>> {
        self.resolve_with(layout, |name| read_tensor(layout, primary, name))
    }

    #[cfg(unix)]
    fn resolve_at(self, layout: &Layout, primary: &File, file_len: u64) -> Result<Vec<u8>> {
        self.resolve_with(layout, |name| {
            read_tensor_at(layout, primary, file_len, name)
        })
    }
}

// All fields of the three records below are singular. Reject repeated values
// rather than letting different protobuf readers choose different bodies.
fn singular_fields<'a, const N: usize>(
    bytes: &'a [u8],
    schema: &'static Schema,
) -> Result<[Option<Field<'a>>; N]> {
    let mut fields = [None; N];
    Message::visit(bytes, schema, |field| {
        if let Some(slot) = fields.get_mut(field.num as usize - 1) {
            if slot.replace(field).is_some() {
                return Err(Error::Manifest(format!(
                    "duplicate {} field {}",
                    schema.name, field.num
                )));
            }
        }
        Ok(())
    })?;
    Ok(fields)
}

fn external(bytes: &[u8]) -> Result<Body<'_>> {
    let [digest, stored, decoded] = singular_fields(bytes, &S_EXTERNAL_BODY)?;
    let digest = fixed_digest(
        digest.and_then(|f| f.as_bytes()).unwrap_or_default(),
        "external body SHA-256",
    )?;
    let length = |field: Option<Field<'_>>, what| {
        field
            .and_then(|f| f.as_u64())
            .filter(|n| (1..=container::MAX_METADATA).contains(n))
            .ok_or_else(|| Error::Manifest(format!("invalid external body {what} length")))
    };
    Ok(Body::External {
        digest,
        stored: length(stored, "stored")?,
        decoded: length(decoded, "decoded")?,
    })
}

struct Child<'a> {
    deployment: usize,
    rank: Option<u32>,
    signature: &'a [u8],
    body: Body<'a>,
}

impl<'a> Child<'a> {
    fn parse(bytes: &'a [u8], is_rank: bool) -> Result<Self> {
        let (deployment, rank, inline, signature, reference) = if is_rank {
            let [dep, rank, body, sig, ext] = singular_fields(bytes, &S_SIGNED_RANK)?;
            (dep, Some(rank), body, sig, ext)
        } else {
            let [index, body, sig, ext] = singular_fields(bytes, &S_SIGNED_DEPLOYMENT)?;
            (index, None, body, sig, ext)
        };
        let index = |field: Option<Field<'_>>| {
            u32::try_from(field.and_then(|f| f.as_u64()).unwrap_or_default())
                .map_err(|_| Error::Manifest("signed body index exceeds uint32".into()))
        };
        let inline = inline.and_then(|f| f.as_bytes()).filter(|b| !b.is_empty());
        let reference = reference.and_then(|f| f.as_bytes());
        let body = match (inline, reference) {
            (Some(bytes), None) => Body::Inline(bytes),
            (None, Some(record)) => external(record)?,
            (Some(_), Some(_)) => {
                return Err(Error::Manifest(
                    "both inline and external signed bodies present".into(),
                ));
            }
            (None, None) => return Err(Error::Manifest("signed record has no body".into())),
        };
        Ok(Self {
            deployment: index(deployment)? as usize,
            rank: rank.map(index).transpose()?,
            signature: signature.and_then(|f| f.as_bytes()).unwrap_or_default(),
            body,
        })
    }
}

pub(super) fn read(
    envelope: Msg<'_>,
    layout: &Layout,
    primary: &mut File,
) -> Result<(Vec<SignedDeployment>, Vec<SignedRank>)> {
    let mut children = Vec::new();
    let mut total = 0;
    let mut deployment_count = 0;
    for field in iter_fields(envelope.0) {
        let field = field?;
        if !matches!(field.num, 6 | 7) {
            continue;
        }
        let bytes = field.as_bytes().ok_or_else(|| {
            Error::Manifest(format!(
                "signed envelope field {} is not a message",
                field.num
            ))
        })?;
        let child = Child::parse(bytes, field.num == 7)?;
        total += child.body.decoded_len(); // both operands bounded before each addition
        if total > MAX_CHILD_METADATA {
            return Err(Error::Manifest(format!(
                "aggregate signed child metadata exceeds {MAX_CHILD_METADATA} B"
            )));
        }
        deployment_count += usize::from(child.rank.is_none());
        children.push(child);
    }
    if deployment_count == 0 {
        return Err(Error::Manifest(
            "payload envelope signs no prepared deployment".into(),
        ));
    }
    let push_resolved = |child: Child<'_>,
                         body: Vec<u8>,
                         deployments: &mut Vec<SignedDeployment>,
                         ranks: &mut Vec<SignedRank>| {
        let signature = child.signature.to_vec();
        match child.rank {
            Some(rank) => ranks.push(SignedRank {
                deployment: child.deployment,
                rank,
                signature,
                body,
            }),
            None => deployments.push(SignedDeployment {
                index: child.deployment,
                signature,
                body,
                rank_commitments: Vec::new(),
            }),
        }
    };
    let mut deployments = Vec::with_capacity(deployment_count);
    let mut ranks = Vec::with_capacity(children.len() - deployment_count);
    #[cfg(unix)]
    {
        let external_count = children.iter().filter(|c| c.body.is_external()).count();
        let workers = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .clamp(1, 8)
            .min(external_count);
        if workers > 1 {
            if let Ok(file_len) = primary.metadata().map(|meta| meta.len()) {
                let primary_ref: &File = &*primary;
                let children_ref: &[Child<'_>] = &children;
                let next = AtomicUsize::new(0);
                let run_worker = || -> Vec<(usize, Result<Vec<u8>>)> {
                    let mut local = Vec::new();
                    loop {
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        if idx >= children_ref.len() {
                            break;
                        }
                        let res = children_ref[idx]
                            .body
                            .resolve_at(layout, primary_ref, file_len);
                        local.push((idx, res));
                    }
                    local
                };
                let mut resolved: Vec<Option<Result<Vec<u8>>>> =
                    (0..children.len()).map(|_| None).collect();
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(workers - 1);
                    for _ in 1..workers {
                        if let Ok(handle) =
                            std::thread::Builder::new().spawn_scoped(scope, run_worker)
                        {
                            handles.push(handle);
                        }
                    }
                    for (idx, res) in run_worker() {
                        resolved[idx] = Some(res);
                    }
                    for handle in handles {
                        if let Ok(items) = handle.join() {
                            for (idx, res) in items {
                                resolved[idx] = Some(res);
                            }
                        }
                    }
                });
                for (child, body) in children.into_iter().zip(resolved) {
                    let body = body.unwrap_or_else(|| {
                        Err(Error::Container(
                            "signed body decoder worker panicked".into(),
                        ))
                    })?;
                    push_resolved(child, body, &mut deployments, &mut ranks);
                }
                return Ok((deployments, ranks));
            }
        }
    }
    for child in children {
        let body = child.body.resolve(layout, primary)?;
        push_resolved(child, body, &mut deployments, &mut ranks);
    }
    Ok((deployments, ranks))
}
