//! The #647 producer's default spill: a signed deployment and four signed
//! rank bodies in five zstd tensors. Authenticate the 128+ MiB of plaintext
//! once, then inspect and plan all four ranks using the same `Package`.

use ember_core::{container, rank, Package, Payload2};
use std::fs::File;
use std::path::Path;

#[derive(serde::Deserialize)]
struct Publisher {
    public_key: [u8; 32],
}

#[test]
fn producer_spill_authenticates_and_plans_each_rank_but_not_swapped_body_tensors() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/spill-symbol-647");
    let path = fixture.join("core/model.safetensors");
    let [publisher]: [Publisher; 1] =
        serde_json::from_reader(File::open(fixture.join("publisher.json")).unwrap()).unwrap();

    {
        let package = Package::open(&path).expect("open producer's spill");
        let metadata = package.metadata_of(&package.manifest_raw).unwrap();
        let p2 = metadata.as_payload2().expect("payload format 2");
        assert_eq!(p2.authenticate(&publisher.public_key).unwrap(), 6);
        assert_eq!(p2.execution_abi, 6);
        assert_eq!(p2.contract_version, 3);
        assert_eq!(p2.world(), 4);
        for r in 0..4 {
            let view = rank::plan_rank(&metadata, Some(r)).unwrap();
            p2.preflight_for_rank(r as u32).unwrap();
            let borrowed = p2.rank_directory(r as u32).unwrap();
            let owned = p2.directory_for_rank(r as u32).unwrap();
            assert_eq!(borrowed.devices.len(), owned.devices.len());
            assert_eq!(borrowed.modules.len(), owned.modules.len());
            assert_eq!(borrowed.catalog.len(), owned.catalog.len());
            assert_eq!(borrowed.graphs.len(), owned.graphs.len());
            assert_eq!(borrowed.files.len(), owned.files.len());
            assert_eq!(view.load.plan.graphs, 1);
            let rank_base = (r as u64) << 32;
            assert_eq!(view.load.plan.reservations[0].base, rank_base + 0x1000);
        }
        assert!(p2.rank_directory(4).is_err());
    }

    // Simulate a safetensors header with the file ranges of ranks 1 and 2
    // exchanged. Both frames are valid and have identical stored AND decoded
    // lengths. Neither length checks nor zstd parsing prove their identity.
    // Parallel external-body resolution must deterministically report RANK1
    // (the first failing child in envelope order) on every attempt.
    const RANK1: &str =
        "flare.body.47ba61f450cea8ad29c327632028b0dbb52073c709e49c18e0cae716583684c2";
    const RANK2: &str =
        "flare.body.ba1af2720dbcbda0504a9daebf6d9ce2bf4196b92395d55a6e7ccf41b02bae2b";
    let mut primary = File::open(&path).unwrap();
    let mut layout = container::read_header(&mut primary).unwrap();
    let tensors = &mut layout.header.tensors;
    let first = tensors[RANK1].data_offsets;
    let second = tensors[RANK2].data_offsets;
    tensors.get_mut(RANK1).unwrap().data_offsets = second;
    tensors.get_mut(RANK2).unwrap().data_offsets = first;
    for _ in 0..4 {
        let Err(error) = Payload2::open(&path, &layout, &mut primary) else {
            panic!("accepted swapped signed body tensors");
        };
        assert!(matches!(error, ember_core::Error::Crypto(_)), "{error}");
        let msg = error.to_string();
        assert!(
            msg.contains(RANK1),
            "expected first failing child {RANK1}, got {msg}"
        );
    }
}
