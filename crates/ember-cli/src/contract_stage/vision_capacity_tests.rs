//! Vision capacity declarations. Moved out of `contract_stage.rs` unchanged.
use super::PackageContracts;

fn varint(mut v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let mut byte = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            break;
        }
        byte |= 0x80;
        out.push(byte);
    }
    out
}

fn key(field: u32, wire: u8) -> Vec<u8> {
    varint((u64::from(field) << 3) | u64::from(wire))
}

fn length_field(field: u32, body: &[u8]) -> Vec<u8> {
    let mut out = key(field, 2);
    out.extend(varint(body.len() as u64));
    out.extend_from_slice(body);
    out
}

fn varint_field(field: u32, value: u64) -> Vec<u8> {
    let mut out = key(field, 0);
    out.extend(varint(value));
    out
}

fn graph_record(name: &str, kind: u64) -> Vec<u8> {
    let mut body = length_field(1, name.as_bytes());
    // The byte scanner rejects a named record with no field-2 binding unless
    // it is an audio tower; a plain graph needs at least one input.
    let mut input = length_field(1, b"request_state_rows");
    input.extend(varint_field(2, 15));
    input.extend(varint_field(3, 3));
    body.extend(length_field(2, &input));
    body.extend(varint_field(8, kind));
    length_field(6, &body)
}

/// A package tail whose model contract carries a VisionCapacity and one
/// graph. `with_vision` selects a VISION graph; without it the package is
/// text-only and may omit the field entirely.
fn package_bytes(max_images: u64, with_vision: bool) -> Vec<u8> {
    // A ModelContract must carry its version and vocabulary. The parser
    // refuses a headerless record rather than defaulting both to zero.
    let mut out = varint_field(1, 1);
    out.extend(varint_field(2, 248_320));
    if with_vision {
        let mut vision = varint_field(1, 1824);
        vision.extend(varint_field(2, max_images));
        vision.extend(varint_field(3, 9));
        let mut capacities = Vec::new();
        for capacity in [261u64, 1026, 4104] {
            capacities.extend(varint(capacity));
        }
        vision.extend(length_field(4, &capacities));
        vision.extend(varint_field(5, 4));
        out.extend(length_field(4, &vision));
    }
    out.extend(graph_record(
        if with_vision { "vision261" } else { "init1" },
        if with_vision { 7 } else { 1 },
    ));
    out
}

fn load(bytes: &[u8]) -> anyhow::Result<PackageContracts> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "ember-vision-capacity-{}-{}.bin",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&path, bytes).expect("write the synthetic package tail");
    let result = PackageContracts::load_tail_for_test(&path);
    let _ = std::fs::remove_file(&path);
    result
}

/// The count check runs before any image is read or decoded, so a vision
/// package with no declared bound has nothing to check against. Such a
/// package is refused at boot; a text-only package may omit the field.
#[test]
fn a_vision_package_must_declare_a_positive_max_images() {
    let err = load(&package_bytes(0, true))
        .err()
        .expect("zero max_images is refused");
    let message = err.to_string();
    assert!(message.contains("max_images"), "{message}");
    assert!(message.contains("VISION"), "{message}");

    let text = load(&package_bytes(0, false)).expect("a text-only package may omit it");
    assert_eq!(text.model.vision.max_images, 0);
    assert!(text.model.graphs.iter().all(|graph| graph.kind != 7));

    let bounded = load(&package_bytes(4, true)).expect("a bounded vision package loads");
    assert_eq!(bounded.model.vision.max_images, 4);
}
