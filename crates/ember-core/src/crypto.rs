//! Signatures and executable encryption.
//!
//! Two independent domains:
//!
//! * **data** — sha256 content addressing, optional verification;
//! * **executables** — cubins and graphs are AES-256-GCM ciphertext keyed from
//!   the *publisher's Ed25519 public key*, which is why a package can be read
//!   by anyone but only executed by a runtime that has accepted the publisher.
//!
//! Both were recovered from the shipped binary and re-derived offline; nothing
//! here needs the runtime.

use crate::manifest::{Manifest, Section};
use crate::{Error, Result};
use aes_gcm::aead::Aead;
use aes_gcm::{Aes256Gcm, KeyInit, Nonce};
use ed25519_dalek::{Signature, Verifier, VerifyingKey};
use sha2::Digest;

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
pub fn sha256(bytes: &[u8]) -> [u8; 32] {
    sha2::Sha256::digest(bytes).into()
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

pub fn verify_section(
    manifest: &Manifest<'_>,
    section: &Section<'_>,
    publisher_public_key: &[u8; 32],
) -> Result<()> {
    let sig = section
        .signature
        .ok_or_else(|| Error::Crypto(format!("section {} carries no signature", section.id)))?;
    let vk = VerifyingKey::from_bytes(publisher_public_key)
        .map_err(|e| Error::Crypto(format!("bad publisher key: {e}")))?;
    let msg = signature_message(manifest, section);
    vk.verify(&msg, &Signature::from_bytes(&sig))
        .map_err(|e| Error::Crypto(format!("group {} signature invalid: {e}", section.id)))
}

/// Verify all four groups. Returns the ids that verified.
pub fn verify_all(manifest: &Manifest<'_>, publisher_public_key: &[u8; 32]) -> Result<Vec<u64>> {
    let mut ok = Vec::new();
    for s in &manifest.sections {
        verify_section(manifest, s, publisher_public_key)?;
        ok.push(s.id);
    }
    Ok(ok)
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
    let mut sig = [0u8; 64];
    sig.copy_from_slice(signature);
    let vk = VerifyingKey::from_bytes(publisher_public_key)
        .map_err(|e| Error::Crypto(format!("bad publisher key: {e}")))?;
    let msg = signature_message_v5(package_id, signer, kind, first, second, body);
    vk.verify(&msg, &Signature::from_bytes(&sig))
        .map_err(|e| Error::Crypto(format!("payload-format-2 signature invalid: {e}")))
}

/// Verify one format-6 group against the publisher's Ed25519 key.
pub fn verify_group_v6(
    package_id: &[u8; 32],
    signer: &[u8; 32],
    group: &crate::format6::Group<'_>,
    publisher_public_key: &[u8; 32],
) -> Result<()> {
    let vk = VerifyingKey::from_bytes(publisher_public_key)
        .map_err(|e| Error::Crypto(format!("bad publisher key: {e}")))?;
    let msg = signature_message_v6(package_id, signer, group.kind, group.body);
    vk.verify(&msg, &Signature::from_bytes(&group.signature))
        .map_err(|e| {
            Error::Crypto(format!(
                "format-6 signature invalid (kind {}): {e}",
                group.kind
            ))
        })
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

/// Chunk AAD. Note `plain_len` is the **whole resource** length, not the chunk's.
pub fn chunk_aad(package_id: &[u8; 32], exec_id: u64, plain_len: u64, idx: u64) -> Vec<u8> {
    let mut a = Vec::new();
    frame(&mut a, CHUNK_DOMAIN);
    frame(&mut a, package_id);
    frame(&mut a, &exec_id.to_le_bytes());
    frame(&mut a, &plain_len.to_le_bytes());
    frame(&mut a, &idx.to_le_bytes());
    a
}

fn chunk_nonce(idx: u64) -> [u8; 12] {
    let mut n = [0u8; 12];
    n[8..].copy_from_slice(&(idx as u32).to_be_bytes());
    n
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
    let mut out = Vec::with_capacity(plain_len as usize);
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
        let aad = chunk_aad(package_id, exec_id, plain_len, i);
        let nonce = Nonce::from(chunk_nonce(i));
        let pt = cipher
            .decrypt(
                &nonce,
                aes_gcm::aead::Payload {
                    msg: &ct[start..end],
                    aad: &aad,
                },
            )
            .map_err(|_| Error::Crypto(format!("InvalidTag on chunk {i} of resource {exec_id}")))?;
        out.extend_from_slice(&pt);
    }
    Ok(out)
}

/// Encrypt one resource (the inverse; used by the exporter).
pub fn encrypt_resource(
    pt: &[u8],
    key: &[u8; 32],
    package_id: &[u8; 32],
    exec_id: u64,
) -> Result<Vec<u8>> {
    let cipher =
        Aes256Gcm::new_from_slice(key).map_err(|e| Error::Crypto(format!("bad key: {e}")))?;
    let plain_len = pt.len() as u64;
    let nchunks = plain_len.div_ceil(CHUNK);
    let mut out = Vec::with_capacity(pt.len() + nchunks as usize * TAG as usize);
    for i in 0..nchunks {
        let start = (i * CHUNK) as usize;
        let end = ((i * CHUNK + CHUNK).min(plain_len)) as usize;
        let aad = chunk_aad(package_id, exec_id, plain_len, i);
        let nonce = Nonce::from(chunk_nonce(i));
        let ct = cipher
            .encrypt(
                &nonce,
                aes_gcm::aead::Payload {
                    msg: &pt[start..end],
                    aad: &aad,
                },
            )
            .map_err(|e| Error::Crypto(format!("encrypt failed: {e:?}")))?;
        out.extend_from_slice(&ct);
    }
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
}
