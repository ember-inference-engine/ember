//! Read one module's decrypted cubin out of a package, the same way a serving
//! boot does, without opening a device.
//!
//! Format 4 needs the publisher key and namespace because its executables are
//! AES-GCM resources. Format 6 decompresses a signed resource. Payload format 2
//! authenticates its signed bodies and reads the planned resource; that needs
//! the publisher key too.

use anyhow::{bail, Context, Result};
use ember_core::{Metadata, Package};
use std::path::Path;

/// Extract the named module's cubin bytes.
pub fn module_image(
    package: &Path,
    module: &str,
    rank: usize,
    publisher: Option<&Path>,
    namespace: Option<&str>,
) -> Result<Vec<u8>> {
    let mut pkg =
        Package::open(package).with_context(|| format!("opening package {}", package.display()))?;
    let raw = pkg.manifest_raw.clone();
    let metadata = pkg.metadata_of(&raw)?;
    if metadata.as_payload2().is_some() {
        let publisher = publisher.ok_or_else(|| {
            anyhow::anyhow!(
                "a payload-format-2 package must be authenticated before its module is read; \
                 pass --publisher <profile>"
            )
        })?;
        let key = publisher_key(publisher)?;
        // `fast()` leaves the body authentication deferred: a replay needs one
        // planned resource, not the complete streaming pass, and replaying is
        // not a serving lifetime that can absorb it.
        pkg.admit_payload2(&key, ember_core::payload2::AdmissionOptions::fast())
            .map_err(|error| anyhow::anyhow!("admitting {}: {error}", package.display()))?;
    }
    let dir = metadata.directory_for_rank(rank)?;
    let module_row = dir
        .modules
        .iter()
        .find(|candidate| candidate.name == module)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "no module named {module} in {} (modules: {})",
                package.display(),
                dir.modules
                    .iter()
                    .map(|m| m.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })?;
    let file = dir.file(&module_row.cubin).ok_or_else(|| {
        anyhow::anyhow!(
            "module {module} names a cubin {} not in the file table",
            module_row.cubin
        )
    })?;
    let image = match &metadata {
        Metadata::V4(manifest) => {
            let publisher = publisher.ok_or_else(|| {
                anyhow::anyhow!(
                    "a format-4 package's cubin is encrypted; pass --publisher <profile>"
                )
            })?;
            let key = publisher_key(publisher)?;
            let namespace = namespace_for(publisher, namespace);
            let row = dir
                .table3
                .iter()
                .find(|row| row.offset == file.offset)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "no table-3 row at offset {} for module {module}",
                        file.offset
                    )
                })?;
            pkg.decrypt_resource(manifest, &key, &namespace, row)?
        }
        Metadata::V6(_) => pkg.read_resource(&metadata, file.offset, file.size)?,
        Metadata::P2(_) => pkg.read_payload2_resource(file.offset, file.size)?,
    };
    if image.is_empty() {
        bail!(
            "module {module} in {} decrypted to 0 bytes",
            package.display()
        );
    }
    Ok(image)
}

/// The publisher profile's public key, in the same shape every other CLI verb
/// accepts (an array of profiles, or one bare profile).
fn publisher_key(path: &Path) -> Result<[u8; 32]> {
    let value: serde_json::Value = serde_json::from_slice(
        &std::fs::read(path).with_context(|| format!("reading {}", path.display()))?,
    )
    .with_context(|| format!("parsing {}", path.display()))?;
    let entry = value.as_array().map(|a| a[0].clone()).unwrap_or(value);
    let array = entry
        .get("public_key")
        .and_then(|key| key.as_array())
        .with_context(|| format!("{} has no public_key array", path.display()))?;
    let mut key = [0u8; 32];
    for (index, value) in array.iter().enumerate().take(32) {
        key[index] = u8::try_from(value.as_u64().context("public_key entry")?)
            .context("public_key entry is wider than a byte")?;
    }
    Ok(key)
}

/// The namespace a publisher profile declares; the reference default otherwise.
fn namespace_for(path: &Path, explicit: Option<&str>) -> String {
    const DEFAULT: &str = "local-inference-lab";
    if let Some(value) = explicit.map(str::trim).filter(|value| !value.is_empty()) {
        return value.to_string();
    }
    let Ok(bytes) = std::fs::read(path) else {
        return DEFAULT.to_string();
    };
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return DEFAULT.to_string();
    };
    let entry = value.as_array().map(|a| a[0].clone()).unwrap_or(value);
    entry
        .get("namespace")
        .and_then(|value| value.as_str())
        .filter(|value| !value.trim().is_empty())
        .unwrap_or(DEFAULT)
        .to_string()
}
