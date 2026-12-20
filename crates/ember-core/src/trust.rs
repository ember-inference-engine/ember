//! Pinned publisher trust roots and the production-trust check.
//!
//! A package's signatures prove that *some* Ed25519 key signed its bodies; they
//! do not say whether that key is allowed to publish production packages. The
//! trust root is the missing half: a small, committed JSON document listing the
//! publisher identities a verifier will accept for a production package.
//!
//! The root is deliberately separate from the per-invocation publisher profile:
//! the profile is supplied with the package, the root is pinned by the verifier.
//! An entry records the public key and its SHA-256 fingerprint; the two must
//! agree or the root is refused as malformed. Rotation is "edit the root so it
//! lists only the new key"; revocation is either the same edit or an explicit
//! `"revoked": true` tombstone that keeps the fingerprint visible while the key
//! is refused.

use crate::{Error, Result};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

/// The only trust-root schema this reader accepts.
pub const TRUST_ROOT_SCHEMA: &str = "flare.publisher-trust-root.v1";

/// The namespace reserved for the published test/development seed. A production
/// signer is never accepted under this namespace even if an entry forgot to set
/// `development: true`.
pub const RESERVED_DEV_NAMESPACE: &str = "local-development";

/// A pinned publisher trust root.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrustRoot {
    pub schema: String,
    pub publishers: Vec<TrustEntry>,
}

/// One publisher identity in a [`TrustRoot`].
///
/// `public_key` uses the same JSON array-of-0..255 encoding as the publisher
/// profiles, so the two files are visually and mechanically consistent. The
/// `fingerprint` is `sha256(public_key)` as lowercase hex and is validated on
/// load; a root whose fingerprint disagrees with its key is refused rather than
/// trusted.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrustEntry {
    pub name: String,
    pub namespace: String,
    pub public_key: Vec<u8>,
    pub fingerprint: String,
    #[serde(default)]
    pub development: bool,
    #[serde(default)]
    pub revoked: bool,
}

impl TrustRoot {
    /// Read and validate a trust root document.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)
            .map_err(|e| Error::Trust(format!("cannot read trust root {}: {e}", path.display())))?;
        let root: TrustRoot = serde_json::from_slice(&bytes).map_err(|e| {
            Error::Trust(format!(
                "trust root {} is not valid JSON: {e}",
                path.display()
            ))
        })?;
        root.validate()?;
        Ok(root)
    }

    /// Structural validation, including the fingerprint/key agreement. Runs
    /// before any entry is used to make a trust decision.
    pub fn validate(&self) -> Result<()> {
        if self.schema != TRUST_ROOT_SCHEMA {
            return Err(Error::Trust(format!(
                "trust root schema {:?} is unsupported, expected {TRUST_ROOT_SCHEMA:?}",
                self.schema
            )));
        }
        if self.publishers.is_empty() {
            return Err(Error::Trust("trust root lists no publishers".into()));
        }
        let mut seen: HashMap<&str, usize> = HashMap::with_capacity(self.publishers.len());
        for (index, entry) in self.publishers.iter().enumerate() {
            if entry.name.trim().is_empty() {
                return Err(Error::Trust(format!(
                    "trust root publisher {index} has an empty name"
                )));
            }
            if entry.namespace.trim().is_empty() {
                return Err(Error::Trust(format!(
                    "trust root publisher {index} has an empty namespace"
                )));
            }
            if entry.public_key.len() != 32 {
                return Err(Error::Trust(format!(
                    "trust root publisher {index} public_key has {} bytes, expected 32",
                    entry.public_key.len()
                )));
            }
            let fingerprint = hex::encode(crate::crypto::sha256(&entry.public_key));
            if entry.fingerprint != fingerprint {
                return Err(Error::Trust(format!(
                    "trust root publisher {index} fingerprint {} does not match \
                     sha256(public_key) {fingerprint}",
                    entry.fingerprint
                )));
            }
            if let Some(&previous) = seen.get(entry.fingerprint.as_str()) {
                return Err(Error::Trust(format!(
                    "trust root publisher {index} repeats fingerprint {} first listed by \
                     publisher {previous}; each publisher key may appear only once",
                    entry.fingerprint
                )));
            }
            seen.insert(entry.fingerprint.as_str(), index);
        }
        Ok(())
    }

    /// The 32-byte public key of an entry (length was checked by [`validate`]).
    pub fn entry_key(entry: &TrustEntry) -> [u8; 32] {
        let mut key = [0u8; 32];
        key.copy_from_slice(&entry.public_key);
        key
    }

    /// Require `publisher_public_key` to be a production publisher in this root.
    ///
    /// `declared_signer` is the package's own signer field (`hash_b` / format-6
    /// `signer` / payload-2 `signer`). It must equal `sha256(publisher_public_key)`,
    /// so a profile key that does not match the package's declared signer is
    /// refused here, before any body is trusted.
    ///
    /// The check refuses, in order: a key/fingerprint mismatch, an unknown
    /// fingerprint (not listed — which is also how rotation refuses the old key
    /// once the root lists only the new one), a fingerprint listed more than
    /// once (so a tombstone cannot be shadowed by an earlier active entry), an
    /// explicitly revoked entry, a `development: true` entry, and the reserved
    /// `local-development` namespace.
    pub fn require_production(
        &self,
        publisher_public_key: &[u8; 32],
        declared_signer: &[u8; 32],
    ) -> Result<()> {
        let actual = crate::crypto::sha256(publisher_public_key);
        if actual != *declared_signer {
            return Err(Error::Trust(format!(
                "publisher key {} fingerprints to {} but the package declares signer {}",
                hex::encode(publisher_public_key),
                hex::encode(actual),
                hex::encode(declared_signer)
            )));
        }
        let fingerprint = hex::encode(declared_signer);
        let mut matched: Option<&TrustEntry> = None;
        let mut matches = 0usize;
        for entry in &self.publishers {
            if entry.fingerprint == fingerprint && entry.public_key == publisher_public_key {
                matches += 1;
                if matched.is_none() {
                    matched = Some(entry);
                }
            }
        }
        if matches > 1 {
            return Err(Error::Trust(format!(
                "publisher fingerprint {fingerprint} is listed more than once in the \
                 production trust root"
            )));
        }
        let Some(entry) = matched else {
            return Err(Error::Trust(format!(
                "publisher fingerprint {fingerprint} is not listed in the production trust root"
            )));
        };
        if entry.revoked {
            return Err(Error::Trust(format!(
                "publisher {} ({fingerprint}) is revoked in the production trust root",
                entry.name
            )));
        }
        if entry.development {
            return Err(Error::Trust(format!(
                "publisher {} ({fingerprint}) is a development signer, not a production publisher",
                entry.name
            )));
        }
        if entry.namespace == RESERVED_DEV_NAMESPACE {
            return Err(Error::Trust(format!(
                "publisher {} uses the reserved test namespace {RESERVED_DEV_NAMESPACE}",
                entry.name
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root_with(entries: Vec<serde_json::Value>) -> TrustRoot {
        let doc = serde_json::json!({
            "schema": TRUST_ROOT_SCHEMA,
            "publishers": entries,
        });
        serde_json::from_value(doc).unwrap()
    }

    fn entry(
        name: &str,
        namespace: &str,
        key: &[u8; 32],
        development: bool,
        revoked: bool,
    ) -> serde_json::Value {
        serde_json::json!({
            "name": name,
            "namespace": namespace,
            "public_key": key.to_vec(),
            "fingerprint": hex::encode(crate::crypto::sha256(key)),
            "development": development,
            "revoked": revoked,
        })
    }

    #[test]
    fn a_malformed_fingerprint_is_refused() {
        let key = [9u8; 32];
        let doc = serde_json::json!({
            "schema": TRUST_ROOT_SCHEMA,
            "publishers": [{
                "name": "x",
                "namespace": "prod",
                "public_key": key.to_vec(),
                "fingerprint": "00".repeat(32),
                "development": false,
                "revoked": false,
            }],
        });
        let parsed: TrustRoot = serde_json::from_value(doc.clone()).unwrap();
        assert!(parsed.validate().is_err());
        // and the load path refuses it too, not just `validate`.
        let dir = std::env::temp_dir().join(format!("ember-trust-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("root.json");
        std::fs::write(&path, serde_json::to_vec(&doc).unwrap()).unwrap();
        assert!(TrustRoot::load(&path).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_committed_production_root_loads_and_is_not_development() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../trust/production-trust-root.json"
        );
        let root = TrustRoot::load(path).unwrap();
        assert_eq!(root.publishers.len(), 1);
        let entry = &root.publishers[0];
        assert!(!entry.development);
        assert!(!entry.revoked);
        assert_eq!(
            entry.fingerprint,
            hex::encode(crate::crypto::sha256(&entry.public_key))
        );
    }

    #[test]
    fn duplicate_publisher_entries_are_refused_and_cannot_shadow_a_revocation() {
        let key = [4u8; 32];
        let fingerprint = crate::crypto::sha256(&key);
        let active = entry("prod", "ember-production", &key, false, false);
        let revoked = entry("revoked", "ember-production", &key, false, true);

        for entries in [vec![active.clone(), revoked.clone()], vec![revoked, active]] {
            let root = root_with(entries);
            let err = root.validate().unwrap_err().to_string();
            assert!(err.contains("repeats fingerprint"), "{err}");
            let err = root
                .require_production(&key, &fingerprint)
                .unwrap_err()
                .to_string();
            assert!(err.contains("listed more than once"), "{err}");
        }

        // The load path refuses the same duplicate root before any production check.
        let dir = std::env::temp_dir().join(format!("ember-trust-dup-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("root.json");
        let doc = serde_json::json!({
            "schema": TRUST_ROOT_SCHEMA,
            "publishers": [
                entry("prod", "ember-production", &key, false, false),
                entry("revoked", "ember-production", &key, false, true),
            ],
        });
        std::fs::write(&path, serde_json::to_vec(&doc).unwrap()).unwrap();
        let err = TrustRoot::load(&path).unwrap_err().to_string();
        assert!(err.contains("repeats fingerprint"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn production_acceptance_and_each_refusal_reason() {
        let key = [1u8; 32];
        let fingerprint = crate::crypto::sha256(&key);
        let good = entry("prod", "ember-production", &key, false, false);
        let root = root_with(vec![good]);
        root.validate().unwrap();
        root.require_production(&key, &fingerprint).unwrap();

        // Unknown fingerprint (also the post-rotation state for an old key).
        let unknown_key = [2u8; 32];
        let unknown_fp = crate::crypto::sha256(&unknown_key);
        let err = root
            .require_production(&unknown_key, &unknown_fp)
            .unwrap_err()
            .to_string();
        assert!(err.contains("not listed"), "{err}");

        // Development signer.
        let dev = entry("dev", "ember-production", &key, true, false);
        let err = root_with(vec![dev])
            .require_production(&key, &fingerprint)
            .unwrap_err()
            .to_string();
        assert!(err.contains("development signer"), "{err}");

        // Reserved test namespace even with the flag left false.
        let dev_ns = entry("dev", RESERVED_DEV_NAMESPACE, &key, false, false);
        let err = root_with(vec![dev_ns])
            .require_production(&key, &fingerprint)
            .unwrap_err()
            .to_string();
        assert!(err.contains(RESERVED_DEV_NAMESPACE), "{err}");

        // Revoked tombstone.
        let revoked = entry("revoked", "ember-production", &key, false, true);
        let err = root_with(vec![revoked])
            .require_production(&key, &fingerprint)
            .unwrap_err()
            .to_string();
        assert!(err.contains("revoked"), "{err}");

        // Key/fingerprint mismatch: the profile key is not the package signer.
        let other = [3u8; 32];
        let err = root
            .require_production(&other, &fingerprint)
            .unwrap_err()
            .to_string();
        assert!(err.contains("declares signer"), "{err}");
    }
}
