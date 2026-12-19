//! The committed M11 recipe is an artifact, not a snapshot of local state:
//! verify its signature, its input pins and its kernel stamp without any seed.
//! Building it needs the out-of-band seed reference (`m11-dev`), so the
//! byte-for-byte rebuild is recorded in `docs/receipts/m11/` instead.

use ember_repro::{Recipe, SCHEMA};
use std::path::PathBuf;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn the_committed_m11_recipe_verifies_and_every_input_matches_its_pin() {
    let root = repo_root().join("fixtures/repro");
    let recipe = Recipe::load_signed(root.join("recipe.json")).expect("signed recipe");
    assert_eq!(recipe.schema, SCHEMA);
    assert_eq!(recipe.name, "m11-format-package");
    assert_eq!(recipe.publisher.seed_ref, "m11-dev");
    assert_eq!(
        recipe.fingerprint().unwrap(),
        "099d922ecd7dc98de8b98f71669ca9d928caea804ca07f970b03f78a734157ad"
    );
    assert_eq!(
        recipe.tools.ember_sha256,
        "b252d33218668f66e77d4e491735f2680c774c4e7268d023ec567bb88dd00170"
    );
    let expected = recipe.expected.as_ref().expect("pinned output");
    assert_eq!(
        expected.package_sha256,
        "e7e6a6d95c56c1c539f4eaeef5af10b87bacc34b769816b8bc77f6c72cf77d3f"
    );
    assert_eq!(
        expected.content_id,
        "81548d9cc80b9b35d76cd81223e6a31d92d4e300bc490109b532a42306b51e52"
    );
    assert_eq!(expected.bytes, 2_645_890);
    assert_eq!(
        recipe.recompute_kernel_stamp().unwrap(),
        recipe.kernel_stamp
    );

    let inputs = recipe.read_inputs(&root).expect("pinned inputs");
    assert_eq!(inputs.checkpoint.len(), 4096);
    assert_eq!(inputs.graph.len(), 1_492_083);
    assert_eq!(inputs.kernels.len(), 1);
    assert_eq!(inputs.kernels[0].0, "rmsnorm_kernel");
    assert_eq!(inputs.kernels[0].1.len(), 1_141_032);
    assert_eq!(
        inputs
            .assets
            .iter()
            .map(|(name, _)| name.as_str())
            .collect::<Vec<_>>(),
        ["chat_template", "tokenizer"]
    );
}
