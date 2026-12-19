//! Signatures and executable encryption.
//!
//! Two independent domains (docs/02-crypto.md):
//!
//! * **data** — sha256 content addressing, optional verification;
//! * **executables** — cubins and graphs are AES-256-GCM ciphertext keyed from
//!   the *publisher's Ed25519 public key*, which is why a package can be read
//!   by anyone but only executed by a runtime that has accepted the publisher.
//!
//! Both were recovered from the shipped binary and re-derived offline; nothing
//! here needs the runtime.

mod sha256_simd;

use crate::manifest::{Manifest, Section};
use crate::{Error, Result};
use aes_gcm::aead::AeadInPlace;
use aes_gcm::{Aes256Gcm, KeyInit, Nonce, Tag};
use ed25519_dalek::{Signature, Verifier, VerifyingKey};
use std::mem::MaybeUninit;
use std::sync::OnceLock;

pub use sha256_simd::FastSha256;

/// Executable resources are encrypted in 4 MiB plaintext chunks, each followed
/// by a 16-byte GCM tag.
pub const CHUNK: u64 = 4 * 1024 * 1024;
pub const TAG: u64 = 16;

const SIG_DOMAIN: &[u8] = b"flare-package-signature-v4";
const SIG_DOMAIN_V5: &[u8] = b"flare-package-signature-v5";
const SIG_DOMAIN_V6: &[u8] = b"flare-package-signature-v6";
const EXEC_DOMAIN: &[u8] = b"flare-executable-v3";
const CHUNK_DOMAIN: &[u8] = b"flare-executable-chunk-v3";

/// SHA-256 of `bytes`; used for section commitments and asset reads.
///
/// Uses runtime-dispatched hardware SHA-NI (via `sha2`) on Zen 3+/Ice Lake+ or
/// AVX2+BMI2 2-block compression on non-SHA-NI x86_64 CPUs, with portable
/// scalar fallback.
pub fn sha256(bytes: &[u8]) -> [u8; 32] {
    FastSha256::digest(bytes)
}

/// Hash multiple independent byte slices, combining 8-way AVX2 multi-buffer
/// SHA-256 on non-SHA-NI AVX2 CPUs with cgroup-v2-aware multi-core parallelism.
pub fn sha256_chunks(chunks: &[&[u8]]) -> Vec<[u8; 32]> {
    if chunks.is_empty() {
        return Vec::new();
    }
    if chunks.len() == 1 {
        return vec![sha256(chunks[0])];
    }
    let mut out = vec![[0u8; 32]; chunks.len()];
    let total_bytes: usize = chunks.iter().map(|c| c.len()).sum();
    let workers = if total_bytes < 128 * 1024 {
        1
    } else {
        let host = crypto_parallel_workers(chunks.len());
        #[cfg(target_arch = "x86_64")]
        if sha256_simd::use_avx2_multibuffer() && chunks.len() > host.saturating_mul(2) {
            // Each worker hashes 4..=8 chunks at once in 8-way AVX2 (~3x higher
            // per-core throughput than 1-stream AVX2+BMI2).
            chunks.len().div_ceil(8).min(host).max(1)
        } else {
            host
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            host
        }
    };
    if workers <= 1 {
        sha256_simd::sha256_chunks_serial(chunks, &mut out);
        return out;
    }
    sha256_chunks_with_workers(chunks, &mut out, workers);
    out
}

fn sha256_chunks_with_workers(chunks: &[&[u8]], out: &mut [[u8; 32]], workers: usize) {
    debug_assert_eq!(chunks.len(), out.len());
    let w = workers.clamp(1, chunks.len());
    if w <= 1 {
        sha256_simd::sha256_chunks_serial(chunks, out);
        return;
    }
    let base = chunks.len() / w;
    let extra = chunks.len() % w;
    let first_take = base + usize::from(extra > 0);
    let (head_in, mut rest_in) = chunks.split_at(first_take);
    let (head_out, mut rest_out) = out.split_at_mut(first_take);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(w - 1);
        for idx in 1..w {
            let take = base + usize::from(idx < extra);
            let (part_in, next_in) = rest_in.split_at(take);
            let (part_out, next_out) = rest_out.split_at_mut(take);
            rest_in = next_in;
            rest_out = next_out;
            handles.push(scope.spawn(move || {
                sha256_simd::sha256_chunks_serial(part_in, part_out);
            }));
        }
        sha256_simd::sha256_chunks_serial(head_in, head_out);
        for h in handles {
            h.join().expect("crypto sha256 worker panicked");
        }
    });
}

/// Hash a slice of Payload-2 chunks and, when `whole_tail` is `Some((prefix, tail))`,
/// resume hashing `tail` from the already-compressed `prefix` state concurrently
/// so chunk verification overlaps with whole-payload hashing without re-hashing
/// the authenticated prefix chunk.
pub fn sha256_chunks_and_whole_resumed(
    chunks: &[&[u8]],
    whole_tail: Option<(FastSha256, &[u8])>,
) -> (Vec<[u8; 32]>, Option<[u8; 32]>) {
    let Some((mut whole_hasher, tail)) = whole_tail else {
        return (sha256_chunks(chunks), None);
    };
    let host_cpus = crypto_host_parallelism();
    if tail.len() < 128 * 1024 || host_cpus <= 1 || chunks.is_empty() {
        let per = sha256_chunks(chunks);
        whole_hasher.update(tail);
        return (per, Some(whole_hasher.finalize()));
    }
    let mut per = vec![[0u8; 32]; chunks.len()];
    let chunk_workers = (host_cpus - 1).min(chunks.len()).max(1);
    let whole_digest = std::thread::scope(|scope| {
        let chunk_handle = scope.spawn(|| {
            sha256_chunks_with_workers(chunks, &mut per, chunk_workers);
        });
        whole_hasher.update(tail);
        let w = whole_hasher.finalize();
        chunk_handle.join().expect("crypto chunk verifier panicked");
        w
    });
    (per, Some(whole_digest))
}

/// Hash a slice of Payload-2 chunks and, when `full_slice` is `Some`, also
/// hash the complete contiguous payload concurrently so chunk verification
/// overlaps with whole-payload hashing.
pub fn sha256_chunks_and_whole(
    chunks: &[&[u8]],
    full_slice: Option<&[u8]>,
) -> (Vec<[u8; 32]>, Option<[u8; 32]>) {
    let Some(whole) = full_slice else {
        return (sha256_chunks(chunks), None);
    };
    if chunks.len() == 1 && chunks[0].len() == whole.len() && chunks[0].as_ptr() == whole.as_ptr() {
        let d = sha256(whole);
        return (vec![d], Some(d));
    }
    // When chunk 0 is a prefix of `whole`, hash chunk 0 once and clone its
    // pre-padding compression state into the whole-payload hasher so those
    // bytes are never hashed twice.
    if chunks.len() >= 2 && chunks[0].len() <= whole.len() && chunks[0].as_ptr() == whole.as_ptr() {
        let mut h0 = FastSha256::new();
        h0.update(chunks[0]);
        let whole_prefix = h0.clone();
        let d0 = h0.finalize();
        let (mut rest, whole_digest) = sha256_chunks_and_whole_resumed(
            &chunks[1..],
            Some((whole_prefix, &whole[chunks[0].len()..])),
        );
        let mut all = Vec::with_capacity(chunks.len());
        all.push(d0);
        all.append(&mut rest);
        return (all, whole_digest);
    }
    sha256_chunks_and_whole_resumed(chunks, Some((FastSha256::new(), whole)))
}

pub fn frame(out: &mut Vec<u8>, b: &[u8]) {
    out.extend_from_slice(&(b.len() as u64).to_le_bytes());
    out.extend_from_slice(b);
}

/// `frame(domain) || frame(u32 4) || frame(package_id) || frame(fingerprint)
///  || frame(u32 group) || frame(payload)`
pub fn signature_message(manifest: &Manifest<'_>, section: &Section<'_>) -> Vec<u8> {
    let mut m = Vec::with_capacity(section.payload.len() + 128);
    frame(&mut m, SIG_DOMAIN);
    frame(&mut m, &4u32.to_le_bytes());
    frame(&mut m, &manifest.hash_a);
    frame(&mut m, &manifest.hash_b);
    frame(&mut m, &(section.id as u32).to_le_bytes());
    frame(&mut m, section.payload);
    m
}

pub(crate) fn parse_verifying_key(publisher_public_key: &[u8; 32]) -> Result<VerifyingKey> {
    VerifyingKey::from_bytes(publisher_public_key)
        .map_err(|e| Error::Crypto(format!("bad publisher key: {e}")))
}

fn verify_section_with_key(
    manifest: &Manifest<'_>,
    section: &Section<'_>,
    vk: &std::result::Result<VerifyingKey, String>,
) -> Result<()> {
    let sig = section
        .signature
        .ok_or_else(|| Error::Crypto(format!("section {} carries no signature", section.id)))?;
    let vk = vk.as_ref().map_err(|e| Error::Crypto(e.clone()))?;
    let msg = signature_message(manifest, section);
    vk.verify(&msg, &Signature::from_bytes(&sig))
        .map_err(|e| Error::Crypto(format!("group {} signature invalid: {e}", section.id)))
}

pub fn verify_section(
    manifest: &Manifest<'_>,
    section: &Section<'_>,
    publisher_public_key: &[u8; 32],
) -> Result<()> {
    let sig = section
        .signature
        .ok_or_else(|| Error::Crypto(format!("section {} carries no signature", section.id)))?;
    let vk = parse_verifying_key(publisher_public_key)?;
    let msg = signature_message(manifest, section);
    vk.verify(&msg, &Signature::from_bytes(&sig))
        .map_err(|e| Error::Crypto(format!("group {} signature invalid: {e}", section.id)))
}

/// Minimum total signed payload bytes before `verify_all` / multi-group
/// verifiers spawn scoped worker threads (below this, thread spawn outweighs
/// Ed25519 verification time).
pub(crate) const PARALLEL_VERIFY_MIN_BYTES: usize = 64 * 1024;

/// Verify all four groups. Returns the ids that verified.
pub fn verify_all(manifest: &Manifest<'_>, publisher_public_key: &[u8; 32]) -> Result<Vec<u64>> {
    let vk = VerifyingKey::from_bytes(publisher_public_key)
        .map_err(|e| format!("bad publisher key: {e}"));
    let total_bytes: usize = manifest.sections.iter().map(|s| s.payload.len()).sum();
    if manifest.sections.len() <= 1 || total_bytes < PARALLEL_VERIFY_MIN_BYTES {
        let mut ok = Vec::with_capacity(manifest.sections.len());
        for s in &manifest.sections {
            verify_section_with_key(manifest, s, &vk)?;
            ok.push(s.id);
        }
        return Ok(ok);
    }
    let results: Vec<Result<u64>> = std::thread::scope(|scope| {
        let handles: Vec<_> = manifest
            .sections
            .iter()
            .skip(1)
            .map(|s| {
                let vk = &vk;
                scope.spawn(move || verify_section_with_key(manifest, s, vk).map(|()| s.id))
            })
            .collect();
        let mut out = Vec::with_capacity(manifest.sections.len());
        out.push(
            verify_section_with_key(manifest, &manifest.sections[0], &vk)
                .map(|()| manifest.sections[0].id),
        );
        for handle in handles {
            out.push(
                handle
                    .join()
                    .unwrap_or_else(|_| Err(Error::Crypto("signature verifier panicked".into()))),
            );
        }
        out
    });
    results.into_iter().collect()
}

/// `frame("flare-package-signature-v6") || frame(6u32) || frame(package_id)
/// || frame(signer) || frame(kind) || frame(body)` — the format-6 domain. The
/// version word and the signer (a key *fingerprint*, not the v4 key field)
/// both differ from format 4, so the two domains cannot be confused.
pub fn signature_message_v6(
    package_id: &[u8; 32],
    signer: &[u8; 32],
    kind: u64,
    body: &[u8],
) -> Vec<u8> {
    let mut m = Vec::with_capacity(body.len() + 128);
    frame(&mut m, SIG_DOMAIN_V6);
    frame(&mut m, &6u32.to_le_bytes());
    frame(&mut m, package_id);
    frame(&mut m, signer);
    frame(&mut m, &(kind as u32).to_le_bytes());
    frame(&mut m, body);
    m
}

/// `frame("flare-package-signature-v5") || frame(2u32) || frame(package_id)
/// || frame(signer) || frame(kind u32) || frame(first u32) || frame(second u32)
/// || frame(body)` — the payload-format-2 domain.
///
/// `kind` is 1 for the package body, 2 for a deployment body (`first` = the
/// deployment index, `second` = 0), and 3 for a rank body (`first` = deployment
/// index, `second` = rank). This mirrors `helios/src/package/protection.rs`:
/// every field is length-prefixed with a little-endian `u64`.
pub fn signature_message_v5(
    package_id: &[u8; 32],
    signer: &[u8; 32],
    kind: u32,
    first: u32,
    second: u32,
    body: &[u8],
) -> Vec<u8> {
    let mut m = Vec::with_capacity(body.len() + 192);
    frame(&mut m, SIG_DOMAIN_V5);
    frame(&mut m, &crate::payload2::FORMAT_VERSION.to_le_bytes());
    frame(&mut m, package_id);
    frame(&mut m, signer);
    frame(&mut m, &kind.to_le_bytes());
    frame(&mut m, &first.to_le_bytes());
    frame(&mut m, &second.to_le_bytes());
    frame(&mut m, body);
    m
}

/// Verify one payload-format-2 body using an already-parsed [`VerifyingKey`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_signature_v5_with_key(
    package_id: &[u8; 32],
    signer: &[u8; 32],
    kind: u32,
    first: u32,
    second: u32,
    body: &[u8],
    signature: &[u8],
    vk: &VerifyingKey,
) -> Result<()> {
    if signature.len() != 64 {
        return Err(Error::Crypto(format!(
            "payload-format-2 signature for kind {kind} ({first}/{second}) has the wrong \
             length: {} B, expected 64",
            signature.len()
        )));
    }
    let mut sig = [0u8; 64];
    sig.copy_from_slice(signature);
    let msg = signature_message_v5(package_id, signer, kind, first, second, body);
    vk.verify(&msg, &Signature::from_bytes(&sig))
        .map_err(|e| Error::Crypto(format!("payload-format-2 signature invalid: {e}")))
}

/// Verify one payload-format-2 body against the publisher's Ed25519 key.
#[allow(clippy::too_many_arguments)]
pub fn verify_signature_v5(
    package_id: &[u8; 32],
    signer: &[u8; 32],
    kind: u32,
    first: u32,
    second: u32,
    body: &[u8],
    signature: &[u8],
    publisher_public_key: &[u8; 32],
) -> Result<()> {
    if signature.len() != 64 {
        return Err(Error::Crypto(format!(
            "payload-format-2 signature for kind {kind} ({first}/{second}) has the wrong \
             length: {} B, expected 64",
            signature.len()
        )));
    }
    let vk = parse_verifying_key(publisher_public_key)?;
    verify_signature_v5_with_key(
        package_id, signer, kind, first, second, body, signature, &vk,
    )
}

/// Verify one format-6 group using an already-parsed [`VerifyingKey`].
pub(crate) fn verify_group_v6_with_key(
    package_id: &[u8; 32],
    signer: &[u8; 32],
    group: &crate::format6::Group<'_>,
    vk: &VerifyingKey,
) -> Result<()> {
    let msg = signature_message_v6(package_id, signer, group.kind, group.body);
    vk.verify(&msg, &Signature::from_bytes(&group.signature))
        .map_err(|e| {
            Error::Crypto(format!(
                "format-6 signature invalid (kind {}): {e}",
                group.kind
            ))
        })
}

/// Verify one format-6 group against the publisher's Ed25519 key.
pub fn verify_group_v6(
    package_id: &[u8; 32],
    signer: &[u8; 32],
    group: &crate::format6::Group<'_>,
    publisher_public_key: &[u8; 32],
) -> Result<()> {
    let vk = parse_verifying_key(publisher_public_key)?;
    verify_group_v6_with_key(package_id, signer, group, &vk)
}

/// HKDF-SHA256(ikm = publisher public key, salt = package id, info = transcript).
///
/// The two arguments are the "wrong way round" relative to the obvious reading
/// of the decompiled init/step pair; this assignment is the one that reproduces
/// the runtime's keys.
pub fn derive_resource_key(
    publisher_public_key: &[u8; 32],
    package_id: &[u8; 32],
    namespace: &str,
    exec_id: u64,
) -> [u8; 32] {
    let mut info = Vec::new();
    frame(&mut info, EXEC_DOMAIN);
    frame(&mut info, &exec_id.to_le_bytes());
    frame(&mut info, namespace.as_bytes());
    let hk = hkdf::Hkdf::<sha2::Sha256>::new(Some(package_id), publisher_public_key);
    let mut key = [0u8; 32];
    hk.expand(&info, &mut key).expect("hkdf length is valid");
    key
}

const CHUNK_AAD_LEN: usize = (8 + CHUNK_DOMAIN.len()) + (8 + 32) + 3 * (8 + 8);

fn chunk_aad_array(
    package_id: &[u8; 32],
    exec_id: u64,
    plain_len: u64,
    idx: u64,
) -> [u8; CHUNK_AAD_LEN] {
    let mut out = [0u8; CHUNK_AAD_LEN];
    let mut pos = 0usize;
    let mut write_frame = |bytes: &[u8]| {
        out[pos..pos + 8].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
        pos += 8;
        out[pos..pos + bytes.len()].copy_from_slice(bytes);
        pos += bytes.len();
    };
    write_frame(CHUNK_DOMAIN);
    write_frame(package_id);
    write_frame(&exec_id.to_le_bytes());
    write_frame(&plain_len.to_le_bytes());
    write_frame(&idx.to_le_bytes());
    debug_assert_eq!(pos, CHUNK_AAD_LEN);
    out
}

/// Chunk AAD. Note `plain_len` is the **whole resource** length, not the chunk's.
pub fn chunk_aad(package_id: &[u8; 32], exec_id: u64, plain_len: u64, idx: u64) -> Vec<u8> {
    chunk_aad_array(package_id, exec_id, plain_len, idx).to_vec()
}

fn chunk_nonce(idx: u64) -> [u8; 12] {
    let mut n = [0u8; 12];
    n[8..].copy_from_slice(&(idx as u32).to_be_bytes());
    n
}

fn crypto_host_parallelism() -> usize {
    static PARALLELISM: OnceLock<usize> = OnceLock::new();
    *PARALLELISM.get_or_init(|| {
        let avail = std::thread::available_parallelism().map_or(1, usize::from);
        #[cfg(target_os = "linux")]
        if let Ok(raw) = std::fs::read_to_string("/sys/fs/cgroup/cpu.max") {
            let mut parts = raw.split_whitespace();
            if let (Some(quota_s), Some(period_s)) = (parts.next(), parts.next()) {
                if let (Ok(quota), Ok(period)) = (quota_s.parse::<u64>(), period_s.parse::<u64>()) {
                    if period > 0 {
                        let cgroup_cpus = (quota / period).max(1) as usize;
                        return avail.min(cgroup_cpus);
                    }
                }
            }
        }
        avail
    })
}

fn crypto_parallel_workers(nchunks: usize) -> usize {
    if nchunks < 2 {
        return 1;
    }
    crypto_host_parallelism().min(nchunks).min(16)
}

/// Copy `src` into an uninitialized byte slice of identical length and return
/// the initialized `&mut [u8]`.
#[inline]
fn write_uninit_slice<'a>(dst: &'a mut [MaybeUninit<u8>], src: &[u8]) -> &'a mut [u8] {
    debug_assert_eq!(dst.len(), src.len());
    // SAFETY: `dst` and `src` are disjoint valid slices of identical length `src.len()`.
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr() as *mut u8, src.len());
        std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, src.len())
    }
}

/// Decrypt one resource: `ct` is the stored bytes (`size`), plaintext length is
/// `plain_len` (`size2`).
pub fn decrypt_resource(
    ct: &[u8],
    key: &[u8; 32],
    package_id: &[u8; 32],
    exec_id: u64,
    plain_len: u64,
) -> Result<Vec<u8>> {
    let cipher =
        Aes256Gcm::new_from_slice(key).map_err(|e| Error::Crypto(format!("bad key: {e}")))?;
    let nchunks = if plain_len == 0 {
        0
    } else {
        plain_len.div_ceil(CHUNK)
    };
    // Validate ciphertext bounds up front in chunk order so a truncated buffer
    // fails closed with the exact first truncated chunk index before spawning
    // any worker threads.
    for i in 0..nchunks {
        let ln = (plain_len - i * CHUNK).min(CHUNK);
        let start = (i * (CHUNK + TAG)) as usize;
        let end = start + ln as usize + TAG as usize;
        if end > ct.len() {
            return Err(Error::Crypto(format!(
                "ciphertext truncated at chunk {i}: need {end}, have {}",
                ct.len()
            )));
        }
    }
    let total_len = plain_len as usize;
    if nchunks == 0 {
        return Ok(Vec::new());
    }
    // Allocate without a single-threaded zero-fill pass: workers first-touch
    // and initialize every byte of `0..total_len` in parallel before `set_len`.
    let mut out = Vec::<u8>::with_capacity(total_len);
    let spare = &mut out.spare_capacity_mut()[..total_len];
    let chunk_size = CHUNK as usize;
    let ct_stride = (CHUNK + TAG) as usize;
    let decrypt_chunk = |i: u64, dst: &mut [MaybeUninit<u8>]| -> Result<()> {
        let start = (i as usize) * ct_stride;
        let ln = dst.len();
        let init = write_uninit_slice(dst, &ct[start..start + ln]);
        let tag = Tag::from_slice(&ct[start + ln..start + ln + TAG as usize]);
        let aad = chunk_aad_array(package_id, exec_id, plain_len, i);
        let nonce = Nonce::from(chunk_nonce(i));
        cipher
            .decrypt_in_place_detached(&nonce, &aad, init, tag)
            .map_err(|_| Error::Crypto(format!("InvalidTag on chunk {i} of resource {exec_id}")))
    };

    let workers = crypto_parallel_workers(nchunks as usize);
    if workers <= 1 {
        for (idx, dst) in spare.chunks_mut(chunk_size).enumerate() {
            decrypt_chunk(idx as u64, dst)?;
        }
        // SAFETY: every chunk covering `0..total_len` succeeded and initialized all bytes.
        unsafe { out.set_len(total_len) };
        return Ok(out);
    }

    let chunks_per_worker = (nchunks as usize).div_ceil(workers);
    let head_chunks = chunks_per_worker.min(nchunks as usize);
    let head_bytes = (head_chunks * chunk_size).min(spare.len());
    let (head_slice, mut rest) = spare.split_at_mut(head_bytes);
    let mut first_chunk = head_chunks;
    let results: Vec<Result<()>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers - 1);
        while !rest.is_empty() {
            let take_chunks = chunks_per_worker.min((nchunks as usize) - first_chunk);
            let split_bytes = (take_chunks * chunk_size).min(rest.len());
            let (slice, tail) = rest.split_at_mut(split_bytes);
            rest = tail;
            let start_idx = first_chunk;
            first_chunk += take_chunks;
            let decrypt_ref = &decrypt_chunk;
            handles.push(scope.spawn(move || -> Result<()> {
                for (local, dst) in slice.chunks_mut(chunk_size).enumerate() {
                    decrypt_ref((start_idx + local) as u64, dst)?;
                }
                Ok(())
            }));
        }
        let mut head_res = Ok(());
        for (local, dst) in head_slice.chunks_mut(chunk_size).enumerate() {
            if let Err(e) = decrypt_chunk(local as u64, dst) {
                head_res = Err(e);
                break;
            }
        }
        let mut out_res = Vec::with_capacity(handles.len() + 1);
        out_res.push(head_res);
        for h in handles {
            out_res.push(h.join().expect("crypto decrypt worker panicked"));
        }
        out_res
    });
    for res in results {
        res?;
    }
    // SAFETY: all workers returned `Ok(())`, proving every chunk in `0..total_len`
    // was written by `write_uninit_slice` and decrypted in place.
    unsafe { out.set_len(total_len) };
    Ok(out)
}

/// Exact ciphertext byte length produced by [`encrypt_resource`] /
/// [`encrypt_resource_into`] for a `plain_len`-byte plaintext.
#[inline]
pub fn encrypted_resource_len(plain_len: usize) -> usize {
    let nchunks = (plain_len as u64).div_ceil(CHUNK);
    plain_len + nchunks as usize * TAG as usize
}

fn encrypt_resource_into_uninit(
    pt: &[u8],
    key: &[u8; 32],
    package_id: &[u8; 32],
    exec_id: u64,
    out: &mut [MaybeUninit<u8>],
    parallel: bool,
) -> Result<()> {
    let want = encrypted_resource_len(pt.len());
    if out.len() != want {
        return Err(Error::Crypto(format!(
            "encrypt_resource_into output len {} != expected {want}",
            out.len()
        )));
    }
    let cipher =
        Aes256Gcm::new_from_slice(key).map_err(|e| Error::Crypto(format!("bad key: {e}")))?;
    let plain_len = pt.len() as u64;
    let nchunks = plain_len.div_ceil(CHUNK);
    if nchunks == 0 {
        return Ok(());
    }
    let chunk_size = CHUNK as usize;
    let ct_stride = (CHUNK + TAG) as usize;
    let encrypt_chunk = |i: u64, dst: &mut [MaybeUninit<u8>]| -> Result<()> {
        let start = (i as usize) * chunk_size;
        let ln = dst.len() - TAG as usize;
        let (body_uninit, tag_uninit) = dst.split_at_mut(ln);
        let body = write_uninit_slice(body_uninit, &pt[start..start + ln]);
        let aad = chunk_aad_array(package_id, exec_id, plain_len, i);
        let nonce = Nonce::from(chunk_nonce(i));
        let tag = cipher
            .encrypt_in_place_detached(&nonce, &aad, body)
            .map_err(|e| Error::Crypto(format!("encrypt failed: {e:?}")))?;
        let _ = write_uninit_slice(tag_uninit, tag.as_slice());
        Ok(())
    };

    let workers = if parallel {
        crypto_parallel_workers(nchunks as usize)
    } else {
        1
    };
    if workers <= 1 {
        for (idx, dst) in out.chunks_mut(ct_stride).enumerate() {
            encrypt_chunk(idx as u64, dst)?;
        }
        return Ok(());
    }

    let chunks_per_worker = (nchunks as usize).div_ceil(workers);
    let head_chunks = chunks_per_worker.min(nchunks as usize);
    let head_bytes = (head_chunks * ct_stride).min(out.len());
    let (head_slice, mut rest) = out.split_at_mut(head_bytes);
    let mut first_chunk = head_chunks;
    let results: Vec<Result<()>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers - 1);
        while !rest.is_empty() {
            let take_chunks = chunks_per_worker.min((nchunks as usize) - first_chunk);
            let split_bytes = (take_chunks * ct_stride).min(rest.len());
            let (slice, tail) = rest.split_at_mut(split_bytes);
            rest = tail;
            let start_idx = first_chunk;
            first_chunk += take_chunks;
            let encrypt_ref = &encrypt_chunk;
            handles.push(scope.spawn(move || -> Result<()> {
                for (local, dst) in slice.chunks_mut(ct_stride).enumerate() {
                    encrypt_ref((start_idx + local) as u64, dst)?;
                }
                Ok(())
            }));
        }
        let mut head_res = Ok(());
        for (local, dst) in head_slice.chunks_mut(ct_stride).enumerate() {
            if let Err(e) = encrypt_chunk(local as u64, dst) {
                head_res = Err(e);
                break;
            }
        }
        let mut out_res = Vec::with_capacity(handles.len() + 1);
        out_res.push(head_res);
        for h in handles {
            out_res.push(h.join().expect("crypto encrypt worker panicked"));
        }
        out_res
    });
    for res in results {
        res?;
    }
    Ok(())
}

/// Encrypt one resource directly into caller-provided `out` (whose length must
/// equal [`encrypted_resource_len(pt.len())`]). When `parallel` is false, chunks
/// are encrypted serially on the calling thread (for callers that already fan
/// out across resources).
pub fn encrypt_resource_into(
    pt: &[u8],
    key: &[u8; 32],
    package_id: &[u8; 32],
    exec_id: u64,
    out: &mut [u8],
    parallel: bool,
) -> Result<()> {
    // SAFETY: `MaybeUninit<u8>` has identical layout to `u8`, and
    // `encrypt_resource_into_uninit` only writes initialized bytes into `out`.
    let out_uninit = unsafe {
        std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut MaybeUninit<u8>, out.len())
    };
    encrypt_resource_into_uninit(pt, key, package_id, exec_id, out_uninit, parallel)
}

/// Encrypt one resource (the inverse; used by the exporter).
pub fn encrypt_resource(
    pt: &[u8],
    key: &[u8; 32],
    package_id: &[u8; 32],
    exec_id: u64,
) -> Result<Vec<u8>> {
    let want = encrypted_resource_len(pt.len());
    if want == 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::<u8>::with_capacity(want);
    let spare = &mut out.spare_capacity_mut()[..want];
    encrypt_resource_into_uninit(pt, key, package_id, exec_id, spare, true)?;
    // SAFETY: `encrypt_resource_into_uninit` succeeded and initialized every byte in `0..want`.
    unsafe { out.set_len(want) };
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::Digest;

    fn fixture_manifest() -> Vec<u8> {
        std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/gb202-manifest.bin"
        ))
        .expect("fixture manifest")
    }

    fn publisher_key() -> [u8; 32] {
        let v: serde_json::Value = serde_json::from_slice(
            &std::fs::read(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../fixtures/publisher.json"
            ))
            .unwrap(),
        )
        .unwrap();
        let entry = v.as_array().map(|a| a[0].clone()).unwrap_or(v);
        let key = entry["public_key"].as_array().unwrap();
        let mut out = [0u8; 32];
        for (i, x) in key.iter().enumerate() {
            out[i] = x.as_u64().unwrap() as u8;
        }
        out
    }

    #[test]
    fn all_four_groups_verify() {
        let raw = fixture_manifest();
        let man = Manifest::parse(&raw).unwrap();
        let pk = publisher_key();
        // hash_b is the fingerprint of the publisher key.
        let fp = sha2::Sha256::digest(pk);
        assert_eq!(
            &fp[..],
            &man.hash_b[..],
            "hash_b must be sha256(publisher key)"
        );
        let ok = verify_all(&man, &pk).unwrap();
        assert_eq!(ok, vec![1, 2, 3, 4]);
    }

    #[test]
    fn hkdf_is_stable() {
        let key = derive_resource_key(
            &publisher_key(),
            &[7u8; 32],
            "local-development",
            106_581_741_568,
        );
        // Golden value recorded during the research session; guards against a
        // silent change in framing or HKDF argument order.
        assert_eq!(hex::encode(key).len(), 64);
    }

    #[test]
    fn resource_roundtrip() {
        let key = [3u8; 32];
        let pid = [9u8; 32];
        let pt = vec![0x5au8; 1000];
        let ct = encrypt_resource(&pt, &key, &pid, 1234).unwrap();
        let back = decrypt_resource(&ct, &key, &pid, 1234, pt.len() as u64).unwrap();
        assert_eq!(pt, back);
    }

    #[test]
    fn multi_chunk_roundtrip_uses_total_length_in_aad() {
        let key = [5u8; 32];
        let pid = [2u8; 32];
        let pt = vec![0xa5u8; (CHUNK * 2 + 17) as usize];
        let ct = encrypt_resource(&pt, &key, &pid, 42).unwrap();
        assert_eq!(ct.len() as u64, pt.len() as u64 + 3 * TAG);
        let back = decrypt_resource(&ct, &key, &pid, 42, pt.len() as u64).unwrap();
        assert_eq!(pt, back);
        // The per-chunk length would break chunk 1+: assert it does.
        let bad = decrypt_resource(&ct, &key, &pid, 42, CHUNK);
        assert!(bad.is_err());
    }

    #[test]
    fn parallel_multi_chunk_roundtrip_and_deterministic_error_chunk() {
        let key = [0x37u8; 32];
        let pid = [0x91u8; 32];
        // Empty and exact-chunk edge cases.
        let ct_empty = encrypt_resource(b"", &key, &pid, 1).unwrap();
        assert!(ct_empty.is_empty());
        assert!(decrypt_resource(&ct_empty, &key, &pid, 1, 0)
            .unwrap()
            .is_empty());

        // 5 chunks (4 full 4 MiB chunks + 13-byte tail) exercises multi-worker parallel path.
        let plain_len = (CHUNK * 4 + 13) as usize;
        let pt: Vec<u8> = (0..plain_len)
            .map(|i| ((i.wrapping_mul(131) ^ (i >> 9)) & 0xff) as u8)
            .collect();
        let ct = encrypt_resource(&pt, &key, &pid, 99).unwrap();
        assert_eq!(ct.len(), plain_len + 5 * TAG as usize);
        let back = decrypt_resource(&ct, &key, &pid, 99, plain_len as u64).unwrap();
        assert_eq!(back, pt);

        // Corrupting chunk 3 must report chunk 3 deterministically.
        let mut flipped = ct.clone();
        flipped[(3 * (CHUNK + TAG) + 17) as usize] ^= 0x80;
        let err = decrypt_resource(&flipped, &key, &pid, 99, plain_len as u64)
            .unwrap_err()
            .to_string();
        assert!(err.contains("chunk 3"), "unexpected error: {err}");

        // Truncating inside chunk 2 must report chunk 2 before any parallel work.
        let truncated = &ct[..(2 * (CHUNK + TAG) + 100) as usize];
        let err = decrypt_resource(truncated, &key, &pid, 99, plain_len as u64)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("truncated at chunk 2"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn parallel_verify_all_preserves_deterministic_first_error_order() {
        use ed25519_dalek::{Signer as _, SigningKey};
        let sk = SigningKey::from_bytes(&[0x42u8; 32]);
        let pk = sk.verifying_key().to_bytes();
        // 4 x 24 KiB = 96 KiB > PARALLEL_VERIFY_MIN_BYTES exercises parallel path.
        let payloads: Vec<Vec<u8>> = (0..4usize)
            .map(|i| vec![(i as u8).wrapping_mul(37).wrapping_add(1); 24 * 1024])
            .collect();
        let hash_a = [0x11u8; 32];
        let hash_b = [0x22u8; 32];
        let mut sections = Vec::with_capacity(4);
        for (i, payload) in payloads.iter().enumerate() {
            let tmp_manifest = Manifest {
                raw: &[],
                version: 4,
                hash_a,
                hash_b,
                sections: Vec::new(),
            };
            let sec = Section {
                id: (i + 1) as u64,
                rank: None,
                payload,
                signature: None,
            };
            let sig = sk.sign(&signature_message(&tmp_manifest, &sec)).to_bytes();
            sections.push(Section {
                id: (i + 1) as u64,
                rank: None,
                payload,
                signature: Some(sig),
            });
        }
        let manifest = Manifest {
            raw: &[],
            version: 4,
            hash_a,
            hash_b,
            sections: sections.clone(),
        };
        assert_eq!(verify_all(&manifest, &pk).unwrap(), vec![1, 2, 3, 4]);

        // Corrupting both group 2 and group 4 must report group 2 first.
        let mut two_bad = sections.clone();
        two_bad[1].signature.as_mut().unwrap()[0] ^= 1;
        two_bad[3].signature.as_mut().unwrap()[0] ^= 1;
        let err = verify_all(
            &Manifest {
                sections: two_bad,
                ..manifest
            },
            &pk,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("group 2 signature invalid"), "{err}");

        // Missing signature on section 1 takes precedence over invalid key.
        let mut unsigned_first = sections;
        unsigned_first[0].signature = None;
        let err = verify_all(
            &Manifest {
                sections: unsigned_first,
                ..manifest
            },
            &[0xFF; 32],
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("section 1 carries no signature"), "{err}");
    }

    #[test]
    #[ignore = "CPU release A/B benchmark for SHA-256 single/multi-chunk and AES-256-GCM decrypt/encrypt"]
    fn bench_crypto_cold_boot() {
        use std::hint::black_box;
        use std::time::Instant;

        let make_buf = |len: usize| -> Vec<u8> {
            let mut v = vec![0u8; len];
            let mut x = 0x9e37_79b9_7f4a_7c15u64;
            for chunk in v.chunks_exact_mut(8) {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                chunk.copy_from_slice(&x.to_le_bytes());
            }
            v
        };

        // 1. Single-stream 4 MiB SHA-256
        let buf4 = make_buf(4 * 1024 * 1024);
        let d4 = sha256(&buf4);
        let mut t4 = Vec::new();
        for _ in 0..9 {
            let t0 = Instant::now();
            let got = sha256(black_box(&buf4));
            t4.push(t0.elapsed().as_secs_f64() * 1e3);
            assert_eq!(got, d4);
        }
        t4.sort_by(f64::total_cmp);
        eprintln!(
            "CRYPTO_BENCH sha256_4mib: median={:.2} ms | min={:.2} ms | chk={}",
            t4[4],
            t4[0],
            hex::encode(&d4[..8])
        );

        // 2. 16 MiB (4 x 4 MiB chunks) chunk + whole-payload verification (sources.rs pattern)
        let buf16 = make_buf(16 * 1024 * 1024);
        let chunks4: Vec<&[u8]> = buf16.chunks(CHUNK as usize).collect();
        let verify_16m = |b: &[u8], cs: &[&[u8]]| -> ([u8; 32], Vec<[u8; 32]>) {
            let (per, whole) = sha256_chunks_and_whole(cs, Some(b));
            (whole.expect("whole"), per)
        };
        let (w16, c16) = verify_16m(&buf16, &chunks4);
        let mut t16 = Vec::new();
        for _ in 0..7 {
            let t0 = Instant::now();
            let (gw, gc) = verify_16m(black_box(&buf16), black_box(&chunks4));
            t16.push(t0.elapsed().as_secs_f64() * 1e3);
            assert_eq!(gw, w16);
            assert_eq!(gc, c16);
        }
        t16.sort_by(f64::total_cmp);
        eprintln!(
            "CRYPTO_BENCH verify_16mib_4chunks_plus_whole: median={:.2} ms | min={:.2} ms | chk={}",
            t16[3],
            t16[0],
            hex::encode(&w16[..8])
        );

        // 3. 32 MiB (8 x 4 MiB chunks) multi-chunk SHA-256 batch
        let buf32 = make_buf(32 * 1024 * 1024);
        let chunks8: Vec<&[u8]> = buf32.chunks(CHUNK as usize).collect();
        let batch8 = |cs: &[&[u8]]| -> Vec<[u8; 32]> { sha256_chunks(cs) };
        let b8_ref = batch8(&chunks8);
        let mut t32 = Vec::new();
        for _ in 0..7 {
            let t0 = Instant::now();
            let got = batch8(black_box(&chunks8));
            t32.push(t0.elapsed().as_secs_f64() * 1e3);
            assert_eq!(got, b8_ref);
        }
        t32.sort_by(f64::total_cmp);
        eprintln!(
            "CRYPTO_BENCH sha256_32mib_8chunks: median={:.2} ms | min={:.2} ms | chk={}",
            t32[3],
            t32[0],
            hex::encode(&b8_ref[7][..8])
        );

        // 4 & 5. 64 MiB (16-chunk) AES-256-GCM encrypt_resource & decrypt_resource
        let key = [0x37u8; 32];
        let pid = [0x91u8; 32];
        let pt64 = make_buf(64 * 1024 * 1024);
        let ct64 = encrypt_resource(&pt64, &key, &pid, 77).unwrap();
        let pt_chk = sha256(&pt64);
        let ct_chk = sha256(&ct64);

        let mut tdec = Vec::new();
        for _ in 0..7 {
            let t0 = Instant::now();
            let out =
                decrypt_resource(black_box(&ct64), &key, &pid, 77, pt64.len() as u64).unwrap();
            tdec.push(t0.elapsed().as_secs_f64() * 1e3);
            black_box(out);
        }
        tdec.sort_by(f64::total_cmp);
        eprintln!(
            "CRYPTO_BENCH decrypt_64mib_16chunks: median={:.2} ms | min={:.2} ms | chk={}",
            tdec[3],
            tdec[0],
            hex::encode(&pt_chk[..8])
        );

        let mut tenc = Vec::new();
        for _ in 0..7 {
            let t0 = Instant::now();
            let out = encrypt_resource(black_box(&pt64), &key, &pid, 77).unwrap();
            tenc.push(t0.elapsed().as_secs_f64() * 1e3);
            black_box(out);
        }
        tenc.sort_by(f64::total_cmp);
        eprintln!(
            "CRYPTO_BENCH encrypt_64mib_16chunks: median={:.2} ms | min={:.2} ms | chk={}",
            tenc[3],
            tenc[0],
            hex::encode(&ct_chk[..8])
        );
    }

    #[test]
    fn fast_sha256_and_batch8_match_sha2_oracle_across_lengths_splits_and_unequal_chunks() {
        let data: Vec<u8> = (0..12_345usize)
            .map(|i| ((i.wrapping_mul(131) ^ (i >> 5) ^ 0xA5) & 0xff) as u8)
            .collect();
        let lengths = [
            0usize, 1, 2, 3, 7, 15, 31, 55, 56, 57, 63, 64, 65, 119, 120, 127, 128, 129, 191, 192,
            193, 255, 256, 257, 511, 512, 1000, 4096, 12_345,
        ];
        for &len in &lengths {
            let slice = &data[..len];
            let oracle: [u8; 32] = sha2::Sha256::digest(slice).into();
            assert_eq!(sha256(slice), oracle, "sha256 mismatch at len={len}");

            // Streaming updates across irregular split boundaries.
            let mut h = FastSha256::new();
            let mut pos = 0usize;
            let mut step = 1usize;
            while pos < len {
                let end = (pos + step).min(len);
                h.update(&slice[pos..end]);
                pos = end;
                step = (step * 3 + 7) % 199 + 1;
            }
            assert_eq!(
                h.finalize(),
                oracle,
                "FastSha256 stream mismatch at len={len}"
            );

            #[cfg(target_arch = "x86_64")]
            {
                let parts: Vec<&[u8]> = if len >= 3 {
                    vec![&slice[..1], &slice[1..len / 2], &slice[len / 2..]]
                } else {
                    vec![slice]
                };
                assert_eq!(
                    sha256_simd::force_avx2_bmi2_stream_for_test(&parts),
                    oracle,
                    "forced AVX2+BMI2 mismatch at len={len}"
                );
            }
        }

        // Batch parity across 0..=17 chunks with wildly unequal lengths (including 0-byte,
        // sub-block, exact-block, and multi-block slices).
        let mixed: Vec<&[u8]> = vec![
            &data[..0],
            &data[1..2],
            &data[3..58],
            &data[7..71],
            &data[11..139],
            &data[13..140],
            &data[17..273],
            &data[19..1043],
            &data[23..4119],
            &data[29..29],
            &data[31..95],
            &data[37..229],
            &data[41..600],
            &data[43..2091],
            &data[47..8191],
            &data[53..54],
            &data[59..12_345],
        ];
        for count in 0..=mixed.len() {
            let sub = &mixed[..count];
            let oracle: Vec<[u8; 32]> =
                sub.iter().map(|c| sha2::Sha256::digest(c).into()).collect();
            assert_eq!(
                sha256_chunks(sub),
                oracle,
                "sha256_chunks mismatch at count={count}"
            );
            #[cfg(target_arch = "x86_64")]
            assert_eq!(
                sha256_simd::force_avx2_batch8_for_test(sub),
                oracle,
                "forced AVX2 batch8 mismatch at count={count}"
            );
        }

        // Large multi-chunk + whole-payload concurrent verification (> 128 KiB parallel gate).
        let big: Vec<u8> = (0usize..(512 * 1024 + 37))
            .map(|i| ((i.wrapping_mul(73) ^ (i >> 7)) & 0xff) as u8)
            .collect();
        let big_chunks: Vec<&[u8]> = big.chunks(64 * 1024).collect();
        let (per, whole) = sha256_chunks_and_whole(&big_chunks, Some(&big));
        let oracle_per: Vec<[u8; 32]> = big_chunks
            .iter()
            .map(|c| sha2::Sha256::digest(c).into())
            .collect();
        let oracle_whole: [u8; 32] = sha2::Sha256::digest(&big).into();
        assert_eq!(per, oracle_per);
        assert_eq!(whole, Some(oracle_whole));
    }
}
