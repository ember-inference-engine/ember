//! Match the measured one-lane calibration once at boot, never in the round loop.

use anyhow::{ensure, Context, Result};
use ember_core::{Package, Payload2};
use std::path::{Path, PathBuf};

const CARD: &str = "NVIDIA RTX PRO 6000 Blackwell Workstation Edition SM120";
// Measured signed package (#603 c41375 and c41461), not a primary-file digest.
const MEASURED_ID: [u8; 32] = [
    0x8a, 0x6b, 0x8d, 0x08, 0x85, 0x8d, 0xf6, 0x61, 0x3b, 0xa5, 0xa1, 0x13, 0x0b, 0x37, 0x74, 0x04,
    0xeb, 0x19, 0x33, 0x60, 0x81, 0xc7, 0xe9, 0x94, 0xaa, 0xb3, 0x1a, 0x81, 0x7f, 0xb8, 0xe1, 0x8d,
];
const MEASURED_SIGNER: [u8; 32] = [
    0xcf, 0x73, 0xc8, 0x93, 0x29, 0x6c, 0x7a, 0x55, 0xc0, 0x0f, 0x09, 0x59, 0x7a, 0x7c, 0x4f, 0x4b,
    0x5c, 0x30, 0x45, 0x33, 0x33, 0x66, 0x74, 0x8d, 0x80, 0x44, 0xc7, 0xdc, 0x14, 0x2a, 0xe8, 0x10,
];

fn measured_reference() -> Option<PathBuf> {
    std::env::var_os("XDG_CONFIG_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .filter(|v| !v.is_empty())
                .map(|v| PathBuf::from(v).join(".config"))
        })
        .map(|dir| dir.join("ember/one-lane-9j.safetensors"))
}

pub(crate) fn one_lane_calibration(
    package: &Payload2,
    card: &str,
    ranks: usize,
    publisher: &[u8; 32],
) -> Result<Option<u8>> {
    if card != CARD
        || ranks != 4
        || package.tensor_parallel != 4
        || package.rank_views().len() != 4
        || package.signer != MEASURED_SIGNER
    {
        return Ok(None);
    }
    if package.package_id == MEASURED_ID {
        return Ok(Some(7));
    }
    let Some(path) = measured_reference() else {
        return Ok(None);
    };
    if !path.try_exists()? {
        return Ok(None);
    }
    match_reference(package, publisher, &path)
        .with_context(|| format!("check one-lane calibration reference {}", path.display()))
}

fn match_reference(package: &Payload2, publisher: &[u8; 32], path: &Path) -> Result<Option<u8>> {
    let src = Package::open(path)?;
    let reference = src
        .payload2_shared()
        .context("expected a signed payload-2 reference")?;
    ensure!(
        reference.package_id == MEASURED_ID,
        "not the measured 9J reference"
    );
    if package.signer != reference.signer {
        return Ok(None);
    }
    reference.verify_signatures(publisher)?;
    reference.validate_rank_set()?;
    let matches = reference
        .matches_one_lane_family(package)
        .context("incomplete measured one-lane family")?;
    Ok(matches.then_some(7))
}
