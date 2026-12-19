//! Test-only builder for disposable **signed** format-4 packages (B0.2,
//! docs/81). The rank-guard suites build unsigned manifests because the guard
//! fires before any key is read; the serving-verification suites need the
//! opposite: a package whose four sections carry real Ed25519 signatures over
//! the exact `flare-package-signature-v4` transcript, so a flipped body byte,
//! a dropped signature or a foreign publisher key is caught by the same
//! `crypto::verify_section` call the product uses.
//!
//! Nothing here is linked into the binary: the module is declared
//! `#[cfg(test)]` in `main.rs`, and `ed25519-dalek` is a dev-dependency.

use ed25519_dalek::{Signer, SigningKey};
use ember_core::manifest::CudaContext;
use ember_core::pb::{put_bytes, put_msg, put_str, put_u64};
use sha2::Digest as _;

/// Distinctive section bodies. A tamper test locates one of these inside the
/// finished manifest bytes and flips it, so the flipped byte is provably
/// inside a signed body rather than inside a signature or a length prefix.
pub(crate) const SECTION_BODIES: [&[u8]; 3] = [
    b"signed-section-one-body",
    b"signed-section-two-body",
    b"signed-section-three-body",
];

pub(crate) struct Fixture {
    /// The signing key; `verifying_key().to_bytes()` is the publisher key.
    pub signing: SigningKey,
    pub manifest: Vec<u8>,
    pub payload: Vec<u8>,
}

impl Fixture {
    pub fn public_key(&self) -> [u8; 32] {
        self.signing.verifying_key().to_bytes()
    }

    /// A publisher profile that names this fixture's key.
    pub fn publisher_profile(&self) -> Vec<u8> {
        publisher_profile(&self.public_key())
    }

    /// Wrap the fixture into a single-file `flare` container.
    pub fn container(&self) -> Vec<u8> {
        container(&self.payload, &self.manifest)
    }
}

/// How the fixture deliberately deviates from a valid package. Every option
/// produces bytes that still parse as protobuf; each one must be refused by
/// the serving path.
#[derive(Default)]
pub(crate) struct Opts {
    /// Omit section `id`'s signature field entirely (a missing signature).
    pub unsigned_section: Option<u64>,
    /// Drop section `id` from the manifest entirely (a missing section).
    pub missing_section: Option<u64>,
    /// One directory record per entry (`None` is a record whose rank field is
    /// omitted, i.e. rank 0). The default (`[]`) means a single rank-0 record.
    pub ranks: Vec<Option<u64>>,
    /// The CUDA context the bundle declares (field 8). `None` keeps the empty
    /// message the fixtures have always carried, which parses as the all-zero
    /// default context.
    pub context: Option<CudaContext>,
}

/// The v4 signature transcript, rebuilt standalone because
/// `crypto::signature_message` needs a parsed `Manifest`. `verify_section`
/// itself is the arbiter: every fixture built here is cross-checked against
/// `crypto::verify_all` in the tests, so a framing drift fails the good case
/// first (docs/02-crypto.md).
fn sign_section(
    key: &SigningKey,
    hash_a: &[u8; 32],
    hash_b: &[u8; 32],
    id: u64,
    payload: &[u8],
) -> [u8; 64] {
    let mut m = Vec::with_capacity(payload.len() + 128);
    ember_core::crypto::frame(&mut m, b"flare-package-signature-v4");
    ember_core::crypto::frame(&mut m, &4u32.to_le_bytes());
    ember_core::crypto::frame(&mut m, hash_a);
    ember_core::crypto::frame(&mut m, hash_b);
    ember_core::crypto::frame(&mut m, &(id as u32).to_le_bytes());
    ember_core::crypto::frame(&mut m, payload);
    key.sign(&m).to_bytes()
}

/// Build a signed manifest: sections 1-3 (field 4) plus one directory record
/// per entry of `opts.ranks` (field 5; the default is a single rank-0
/// record), all signed by the fixture's key.
pub(crate) fn build(opts: Opts) -> Fixture {
    build_with_seed(&[9u8; 32], opts)
}

/// Build a signed format-4 fixture with an explicit seed. Production-trust
/// tests generate their seed on the fly and pass it here, so no production key
/// is ever committed.
pub(crate) fn build_with_seed(seed: &[u8; 32], opts: Opts) -> Fixture {
    let signing = SigningKey::from_bytes(seed);
    let hash_a = [0x31u8; 32];
    let hash_b: [u8; 32] = sha2::Sha256::digest(signing.verifying_key().to_bytes()).into();
    let mut man = Vec::new();
    put_u64(&mut man, 1, 4);
    put_bytes(&mut man, 2, &hash_a);
    put_bytes(&mut man, 3, &hash_b);
    for (i, id) in (1u64..=3).enumerate() {
        if opts.missing_section == Some(id) {
            continue;
        }
        // Section 1 must parse as a real `Facts` message now that the trust
        // path reads the signed declaration. The marker lives in the signed
        // namespace string so the tamper tests can still find one unique run.
        let payload: Vec<u8> = if id == 1 {
            let mut facts = Vec::new();
            put_str(&mut facts, 2, "signed-section-one-body");
            facts
        } else {
            SECTION_BODIES[i].to_vec()
        };
        let mut body = Vec::new();
        put_u64(&mut body, 1, id);
        put_bytes(&mut body, 2, &payload);
        if opts.unsigned_section != Some(id) {
            put_bytes(
                &mut body,
                3,
                &sign_section(&signing, &hash_a, &hash_b, id, &payload),
            );
        }
        put_msg(&mut man, 4, &body);
    }
    let ranks: &[Option<u64>] = if opts.ranks.is_empty() {
        &[None]
    } else {
        &opts.ranks
    };
    for rank in ranks {
        if opts.missing_section == Some(4) {
            continue;
        }
        // One directory record per rank: `{ rank?, bundle }` with the rank
        // field omitted for rank 0, same shape as the rank-guard fixtures.
        let mut bundle = Vec::new();
        put_bytes(&mut bundle, 1, b"\x0c\x00");
        let mut execution = Vec::new();
        put_u64(&mut execution, 1, 3); // v4 execution ABI
        put_msg(&mut bundle, 7, &execution);
        let mut context = Vec::new();
        if let Some(c) = &opts.context {
            put_u64(&mut context, 1, u64::from(c.flags));
            put_u64(&mut context, 2, u64::from(c.cache));
            for limit in &c.limits {
                let mut entry = Vec::new();
                put_u64(&mut entry, 1, limit.id);
                put_u64(&mut entry, 2, limit.value);
                put_msg(&mut context, 3, &entry);
            }
        }
        put_msg(&mut bundle, 8, &context);
        let mut payload = Vec::new();
        if let Some(rank) = rank {
            put_u64(&mut payload, 1, *rank);
        }
        put_msg(&mut payload, 2, &bundle);
        let mut record = Vec::new();
        put_u64(&mut record, 1, 4);
        put_bytes(&mut record, 2, &payload);
        if opts.unsigned_section != Some(4) {
            put_bytes(
                &mut record,
                3,
                &sign_section(&signing, &hash_a, &hash_b, 4, &payload),
            );
        }
        put_msg(&mut man, 5, &record);
    }
    Fixture {
        signing,
        manifest: man,
        payload: vec![1u8, 2, 3, 4],
    }
}

/// A minimal publisher profile naming `pk`, in the object form
/// `publisher_key` reads.
pub(crate) fn publisher_profile(pk: &[u8; 32]) -> Vec<u8> {
    publisher_profile_with(pk, "signed-fixture", "local-development", true)
}

/// A publisher profile with an explicit name, namespace and development flag.
pub(crate) fn publisher_profile_with(
    pk: &[u8; 32],
    name: &str,
    namespace: &str,
    development: bool,
) -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({
        "name": name,
        "namespace": namespace,
        "public_key": pk.to_vec(),
        "development": development,
    }))
    .unwrap()
}

/// A production trust root listing `(name, namespace, key, development, revoked)`
/// entries. The fingerprint is computed, never supplied, so a test cannot
/// accidentally pin a key that does not match its fingerprint.
pub(crate) fn trust_root(entries: &[(&str, &str, &[u8; 32], bool, bool)]) -> Vec<u8> {
    let publishers: Vec<serde_json::Value> = entries
        .iter()
        .map(|(name, namespace, key, development, revoked)| {
            serde_json::json!({
                "name": name,
                "namespace": namespace,
                "public_key": key.to_vec(),
                "fingerprint": hex::encode(ember_core::crypto::sha256(*key)),
                "development": development,
                "revoked": revoked,
            })
        })
        .collect();
    serde_json::to_vec(&serde_json::json!({
        "schema": ember_core::TRUST_ROOT_SCHEMA,
        "publishers": publishers,
    }))
    .unwrap()
}

/// Single-file container bytes: JSON header, payload tensor, manifest tensor.
pub(crate) fn container(payload: &[u8], manifest: &[u8]) -> Vec<u8> {
    let header = serde_json::json!({
        "__metadata__": {"format": "flare"},
        "flare.payload": {
            "dtype": "U8", "shape": [payload.len()],
            "data_offsets": [0, payload.len()],
        },
        "flare.metadata": {
            "dtype": "U8", "shape": [manifest.len()],
            "data_offsets": [payload.len(), payload.len() + manifest.len()],
        },
    });
    let header = serde_json::to_vec(&header).unwrap();
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&header);
    bytes.extend_from_slice(payload);
    bytes.extend_from_slice(manifest);
    bytes
}

/// Flip one byte inside `marker` in `manifest`, returning the flipped offset.
/// The marker is a section body, so the flip lands inside signed content.
pub(crate) fn flip_byte_inside(manifest: &mut [u8], marker: &[u8]) -> usize {
    let at = manifest
        .windows(marker.len())
        .position(|w| w == marker)
        .unwrap_or_else(|| panic!("marker not found in manifest"));
    manifest[at] ^= 0xff;
    at
}

/// Run `f`, catching a panic as a value instead of crashing the test.
///
/// Under `--features cuda` on a machine with no driver, `Cuda::new` panics
/// inside cudarc ("Unable to dynamically load the cuda shared library")
/// rather than returning `Err`. For the ordering tests that panic is itself
/// the marker "execution moved past verification into the GPU stage", so the
/// valid-package cases need it as a string; the refusal cases use it to prove
/// they never got there.
pub(crate) fn catch_gpu_panic<T>(
    f: impl FnOnce() -> anyhow::Result<T>,
) -> std::result::Result<anyhow::Result<T>, String> {
    // The hook is process-global and the ordering tests run on parallel
    // threads; two interleaved take/set/restore pairs could leave the
    // silencing hook installed for the rest of the binary and swallow later
    // panic output. Serialize the whole window. A panic from the closure is
    // caught inside the window, so the lock should not be poisoned; recover
    // defensively anyway instead of failing every later test.
    static HOOK_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _window = HOOK_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    std::panic::set_hook(prev);
    out.map_err(|p| {
        if let Some(s) = p.downcast_ref::<&str>() {
            (*s).to_string()
        } else if let Some(s) = p.downcast_ref::<String>() {
            s.clone()
        } else {
            "panicked without a message".to_string()
        }
    })
}
