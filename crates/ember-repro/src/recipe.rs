//! The signed package recipe: the single document that determines a package.
//!
//! A recipe names every input by a repo-relative path and pins its SHA-256, the
//! complete plan flag set, the kernel stamp, the publisher namespace and a
//! **seed reference by name** (never key bytes). The canonical JSON body is
//! Ed25519-signed; the signature travels in the same document, so one committed
//! file is the artifact. A rebuild reads only the recipe, its relative inputs,
//! and the seed addressed by `publisher.seed_ref`.

use ed25519_dalek::{Signer, SigningKey, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

use crate::Error;

/// The only recipe schema this reader accepts.
pub const SCHEMA: &str = "flare.repro.recipe.v1";
/// The only package assembler version this reader accepts.
pub const PACK_FORMAT: u64 = 1;
/// Domain separator for the recipe signature transcript.
const RECIPE_DOMAIN: &[u8] = b"flare.repro.recipe.v1\0";
/// Longest accepted `seed_ref`; also keeps the seed-store filename bounded.
const SEED_REF_MAX: usize = 96;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    pub schema: String,
    pub name: String,
    pub created: String,
    pub model: Model,
    pub checkpoint: FilePin,
    pub plan: PlanFlags,
    pub kernel_stamp: String,
    pub kernels: Vec<NamedFilePin>,
    pub graph: NamedFilePin,
    pub assets: Assets,
    pub publisher: Publisher,
    pub tools: Tools,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected: Option<Expected>,
    /// Detached-in-document Ed25519 signature over [`Recipe::canonical_body`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Model {
    pub id: String,
    /// Free-form model commit; empty when the source does not expose one.
    #[serde(default)]
    pub commit: String,
    pub config: FilePin,
}

/// A file pinned by a repo-relative path, its SHA-256, and its byte length.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct FilePin {
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct NamedFilePin {
    /// The package-visible name (graph name or module name).
    pub name: String,
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
}

/// Every input the assembler consumes and every flag that reaches the package.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PlanFlags {
    pub page_size: u64,
    pub context: u64,
    pub concurrency: u64,
    pub prefill_chunk: u64,
    pub vocab: u64,
    #[serde(default)]
    pub stop_ids: Vec<u64>,
    /// Declared image bucket sizes; recorded in the signed plan descriptor.
    #[serde(default)]
    pub image_sizes: Vec<u64>,
    #[serde(default)]
    pub include: IncludeFlags,
    /// Optional geometry list; recorded in the prepared plan when non-empty.
    #[serde(default)]
    pub geometry: Vec<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(deny_unknown_fields)]
pub struct IncludeFlags {
    #[serde(default)]
    pub vision: bool,
    #[serde(default)]
    pub audio: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Assets {
    pub tokenizer: FilePin,
    pub chat_template: FilePin,
    /// The DeepSeek V4.1 encoder document (`deepseek-encoder/2` selects the
    /// vendored native DSML encoder). Optional: only a package that declares
    /// a DeepSeek frontend needs it, and the checkpoint never ships one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deepseek_encoder: Option<FilePin>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Publisher {
    pub name: String,
    pub namespace: String,
    /// 32-byte Ed25519 public key, lowercase hex, 64 characters.
    pub public_key: String,
    /// A name resolved against the seed store, never key material.
    pub seed_ref: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Tools {
    pub pack_format: u64,
    /// 40-hex source commit the recipe pins; a packing receipt records the
    /// actual build commit separately.
    pub source_commit: String,
    pub ember_version: String,
    /// 32-byte binary SHA-256 the recipe pins for its canonical builder; a
    /// rebuild records `tool_mismatch`.
    pub ember_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Expected {
    pub package_sha256: String,
    pub bytes: u64,
    pub content_id: String,
}

/// One pinned input file, verified against the recipe before it is read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinnedInput {
    pub path: PathBuf,
    pub sha256: String,
    pub bytes: u64,
}

/// The verified input bytes for a build.
#[derive(Debug, Clone)]
pub struct Inputs {
    pub checkpoint: Vec<u8>,
    pub config: Vec<u8>,
    pub graph: Vec<u8>,
    pub kernels: Vec<(String, Vec<u8>)>,
    pub assets: Vec<(String, Vec<u8>)>,
}

impl Recipe {
    /// Parse a recipe and verify its signature. A recipe without a signature
    /// is refused: only `recipe sign` reads an unsigned draft.
    pub fn parse_signed(bytes: &[u8]) -> Result<Self, Error> {
        let recipe: Recipe = serde_json::from_slice(bytes)?;
        recipe.validate_shape()?;
        recipe.verify_signature()?;
        Ok(recipe)
    }

    pub fn load_signed(path: impl AsRef<Path>) -> Result<Self, Error> {
        let bytes = std::fs::read(path)?;
        Self::parse_signed(&bytes)
    }

    /// Parse and validate the schema without requiring a signature.
    pub fn parse_unsigned(bytes: &[u8]) -> Result<Self, Error> {
        let recipe: Recipe = serde_json::from_slice(bytes)?;
        recipe.validate_shape()?;
        Ok(recipe)
    }

    /// Structural validation. This runs before any signature is trusted (the
    /// signature cannot protect a body the reader would interpret differently).
    pub fn validate_shape(&self) -> Result<(), Error> {
        if self.schema != SCHEMA {
            return Err(Error::Recipe(format!(
                "recipe schema {:?} is unsupported, expected {SCHEMA:?}",
                self.schema
            )));
        }
        if self.name.trim().is_empty() {
            return Err(Error::Recipe("recipe name is empty".into()));
        }
        if self.created.trim().is_empty() {
            return Err(Error::Recipe("recipe created is empty".into()));
        }
        if self.model.id.trim().is_empty() {
            return Err(Error::Recipe("model.id is empty".into()));
        }
        validate_relative("model.config", &self.model.config.path)?;
        validate_sha256("model.config.sha256", &self.model.config.sha256)?;
        validate_relative("checkpoint", &self.checkpoint.path)?;
        validate_sha256("checkpoint.sha256", &self.checkpoint.sha256)?;

        if self.plan.page_size == 0 {
            return Err(Error::Recipe("plan.page_size must be positive".into()));
        }
        if self.plan.context == 0 {
            return Err(Error::Recipe("plan.context must be positive".into()));
        }
        if self.plan.concurrency == 0 {
            return Err(Error::Recipe("plan.concurrency must be positive".into()));
        }
        if self.plan.prefill_chunk == 0 {
            return Err(Error::Recipe("plan.prefill_chunk must be positive".into()));
        }
        if self.plan.vocab == 0 {
            return Err(Error::Recipe("plan.vocab must be positive".into()));
        }
        if self.plan.image_sizes.windows(2).any(|w| w[0] >= w[1]) {
            return Err(Error::Recipe(
                "plan.image_sizes must be strictly increasing".into(),
            ));
        }
        if self.plan.image_sizes.contains(&0) {
            return Err(Error::Recipe("plan.image_sizes contains zero".into()));
        }
        if self.plan.include.vision && self.plan.image_sizes.is_empty() {
            return Err(Error::Recipe(
                "plan.include.vision requires at least one image size".into(),
            ));
        }
        if self.plan.stop_ids.windows(2).any(|w| w[0] >= w[1]) {
            return Err(Error::Recipe(
                "plan.stop_ids must be strictly increasing".into(),
            ));
        }

        validate_sha256("kernel_stamp", &self.kernel_stamp)?;
        if self.kernels.is_empty() {
            return Err(Error::Recipe("recipe has no kernels".into()));
        }
        let mut names = std::collections::BTreeSet::new();
        for kernel in &self.kernels {
            validate_name("kernel name", &kernel.name)?;
            validate_relative("kernel", &kernel.path)?;
            validate_sha256("kernel.sha256", &kernel.sha256)?;
            if !names.insert(kernel.name.as_str()) {
                return Err(Error::Recipe(format!(
                    "duplicate kernel name {:?}",
                    kernel.name
                )));
            }
        }
        validate_name("graph name", &self.graph.name)?;
        validate_relative("graph", &self.graph.path)?;
        validate_sha256("graph.sha256", &self.graph.sha256)?;

        validate_relative("assets.tokenizer", &self.assets.tokenizer.path)?;
        validate_sha256("assets.tokenizer.sha256", &self.assets.tokenizer.sha256)?;
        validate_relative("assets.chat_template", &self.assets.chat_template.path)?;
        validate_sha256(
            "assets.chat_template.sha256",
            &self.assets.chat_template.sha256,
        )?;

        if self.publisher.name.trim().is_empty() {
            return Err(Error::Recipe("publisher.name is empty".into()));
        }
        if self.publisher.namespace.trim().is_empty() {
            return Err(Error::Recipe("publisher.namespace is empty".into()));
        }
        validate_sha256("publisher.public_key", &self.publisher.public_key)?;
        validate_seed_ref(&self.publisher.seed_ref)?;

        if self.tools.pack_format != PACK_FORMAT {
            return Err(Error::Recipe(format!(
                "tools.pack_format {} is unsupported, expected {PACK_FORMAT}",
                self.tools.pack_format
            )));
        }
        validate_hex("tools.source_commit", &self.tools.source_commit, 20)?;
        if self.tools.ember_version.trim().is_empty() {
            return Err(Error::Recipe("tools.ember_version is empty".into()));
        }
        validate_sha256("tools.ember_sha256", &self.tools.ember_sha256)?;

        if let Some(expected) = &self.expected {
            validate_sha256("expected.package_sha256", &expected.package_sha256)?;
            validate_sha256("expected.content_id", &expected.content_id)?;
            if expected.bytes == 0 {
                return Err(Error::Recipe("expected.bytes must be positive".into()));
            }
        }
        if let Some(sig) = &self.signature {
            validate_hex("signature", sig, 64)?;
        }
        Ok(())
    }

    /// Canonical JSON body without the `signature` key. Object keys are
    /// recursively sorted and the encoding is compact, so an independent
    /// implementation can reproduce these exact bytes.
    pub fn canonical_body(&self) -> Result<Vec<u8>, Error> {
        let mut value = serde_json::to_value(self)?;
        if let serde_json::Value::Object(map) = &mut value {
            map.remove("signature");
        }
        let value = canonical_value(value);
        Ok(serde_json::to_vec(&value)?)
    }

    /// The bytes covered by the Ed25519 signature.
    pub fn signature_message(&self) -> Result<Vec<u8>, Error> {
        let body = self.canonical_body()?;
        let mut out = Vec::with_capacity(RECIPE_DOMAIN.len() + body.len());
        out.extend_from_slice(RECIPE_DOMAIN);
        out.extend_from_slice(&body);
        Ok(out)
    }

    /// Sign the canonical body and store the signature in this value.
    pub fn sign(&mut self, seed: &[u8; 32]) -> Result<(), Error> {
        let derived = SigningKey::from_bytes(seed).verifying_key().to_bytes();
        if derived != self.public_key()? {
            return Err(Error::Recipe(format!(
                "seed derives public key {} but the recipe declares {}",
                hex::encode(derived),
                hex::encode(self.public_key()?)
            )));
        }
        self.signature = None;
        let message = self.signature_message()?;
        let key = SigningKey::from_bytes(seed);
        self.signature = Some(hex::encode(key.sign(&message).to_bytes()));
        Ok(())
    }

    /// Sign for a **production** package: `seed` must derive the recipe's
    /// declared public key, and that key must be a non-development, non-revoked
    /// publisher in `root`. The ordinary [`Recipe::sign`] remains the
    /// development/test path; this gate is what refuses to turn a development
    /// identity into a production one.
    pub fn sign_production(
        &mut self,
        seed: &[u8; 32],
        root: &ember_core::trust::TrustRoot,
    ) -> Result<(), Error> {
        let key = public_key_from_seed(seed);
        if key != self.public_key()? {
            return Err(Error::Recipe(format!(
                "seed derives public key {} but the recipe declares {}",
                hex::encode(key),
                hex::encode(self.public_key()?)
            )));
        }
        let fingerprint: [u8; 32] = Sha256::digest(key).into();
        root.require_production(&key, &fingerprint)
            .map_err(Error::Core)?;
        self.sign(seed)
    }

    pub fn verify_signature(&self) -> Result<(), Error> {
        let signature = self
            .signature
            .as_deref()
            .ok_or_else(|| Error::Recipe("recipe is unsigned".into()))?;
        let sig_bytes = decode_fixed::<64>("signature", signature)?;
        let pk = self.public_key()?;
        let key = VerifyingKey::from_bytes(&pk)
            .map_err(|e| Error::Recipe(format!("publisher public key: {e}")))?;
        let message = self.signature_message()?;
        key.verify(&message, &ed25519_dalek::Signature::from_bytes(&sig_bytes))
            .map_err(|_| Error::Recipe("recipe signature does not verify".into()))
    }

    pub fn public_key(&self) -> Result<[u8; 32], Error> {
        decode_fixed::<32>("publisher.public_key", &self.publisher.public_key)
    }

    pub fn fingerprint(&self) -> Result<String, Error> {
        let pk = self.public_key()?;
        Ok(hex::encode(Sha256::digest(pk)))
    }

    /// Resolve `seed_ref` to key material. The caller supplies either the
    /// exact seed file or a seed store directory whose entries are named
    /// `<seed_ref>.hex` (64 hex characters) or `<seed_ref>.bin` (32 bytes).
    /// No seed path or key is part of the recipe.
    pub fn read_seed(
        &self,
        seed_store: Option<&Path>,
        explicit: Option<&Path>,
    ) -> Result<[u8; 32], Error> {
        validate_seed_ref(&self.publisher.seed_ref)?;
        let path = match explicit {
            Some(path) => path.to_path_buf(),
            None => {
                let root = seed_store.ok_or_else(|| {
                    Error::Recipe(
                        "no seed: pass --seed-file or --seed-store for the recipe's seed_ref"
                            .into(),
                    )
                })?;
                let hex_path = root.join(format!("{}.hex", self.publisher.seed_ref));
                let bin_path = root.join(format!("{}.bin", self.publisher.seed_ref));
                if hex_path.is_file() {
                    hex_path
                } else if bin_path.is_file() {
                    bin_path
                } else {
                    return Err(Error::Recipe(format!(
                        "seed_ref {:?} has no {}.hex or {}.bin under {}",
                        self.publisher.seed_ref,
                        self.publisher.seed_ref,
                        self.publisher.seed_ref,
                        root.display()
                    )));
                }
            }
        };
        let seed = read_seed_file(&path)?;
        let derived = SigningKey::from_bytes(&seed).verifying_key().to_bytes();
        let declared = self.public_key()?;
        if derived != declared {
            return Err(Error::Recipe(format!(
                "seed {} derives public key {} but the recipe declares {}",
                path.display(),
                hex::encode(derived),
                hex::encode(declared)
            )));
        }
        Ok(seed)
    }

    /// Read and digest-check every input. Every path is resolved against
    /// `root`; an absolute path was already refused by `validate_shape`.
    pub fn read_inputs(&self, root: &Path) -> Result<Inputs, Error> {
        let mut specs: Vec<(&str, &str, &str, u64)> = Vec::with_capacity(
            5 + self.kernels.len() + usize::from(self.assets.deepseek_encoder.is_some()),
        );
        specs.push((
            "checkpoint",
            &self.checkpoint.path,
            &self.checkpoint.sha256,
            self.checkpoint.bytes,
        ));
        specs.push((
            "model.config",
            &self.model.config.path,
            &self.model.config.sha256,
            self.model.config.bytes,
        ));
        specs.push((
            "graph",
            &self.graph.path,
            &self.graph.sha256,
            self.graph.bytes,
        ));
        for kernel in &self.kernels {
            specs.push(("kernel", &kernel.path, &kernel.sha256, kernel.bytes));
        }
        specs.push((
            "assets.tokenizer",
            &self.assets.tokenizer.path,
            &self.assets.tokenizer.sha256,
            self.assets.tokenizer.bytes,
        ));
        specs.push((
            "assets.chat_template",
            &self.assets.chat_template.path,
            &self.assets.chat_template.sha256,
            self.assets.chat_template.bytes,
        ));
        if let Some(encoder) = &self.assets.deepseek_encoder {
            specs.push((
                "assets.deepseek_encoder",
                &encoder.path,
                &encoder.sha256,
                encoder.bytes,
            ));
        }

        let total_bytes: u64 = specs.iter().map(|s| s.3).sum();
        let workers = if specs.len() >= 2 && total_bytes >= 64 * 1024 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(specs.len())
        } else {
            1
        };

        let results: Vec<Result<Vec<u8>, Error>> = if workers <= 1 {
            specs
                .iter()
                .map(|&(what, rel, sha, size)| read_pinned_parts(root, what, rel, sha, size))
                .collect()
        } else {
            let per_worker = specs.len().div_ceil(workers);
            let specs_slice = specs.as_slice();
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                for chunk in specs_slice.chunks(per_worker) {
                    handles.push(scope.spawn(move || {
                        chunk
                            .iter()
                            .map(|&(what, rel, sha, size)| {
                                read_pinned_parts(root, what, rel, sha, size)
                            })
                            .collect::<Vec<_>>()
                    }));
                }
                let mut all = Vec::with_capacity(specs.len());
                for h in handles {
                    all.extend(h.join().expect("read_inputs worker panicked"));
                }
                all
            })
        };

        let mut iter = results.into_iter();
        let checkpoint = iter.next().expect("checkpoint")?;
        let config = iter.next().expect("model.config")?;
        let graph = iter.next().expect("graph")?;
        let mut kernels = Vec::with_capacity(self.kernels.len());
        for kernel in &self.kernels {
            kernels.push((kernel.name.clone(), iter.next().expect("kernel")?));
        }
        let tokenizer = iter.next().expect("tokenizer")?;
        let template = iter.next().expect("chat_template")?;
        let mut assets = vec![
            ("chat_template".to_string(), template),
            ("tokenizer".to_string(), tokenizer),
        ];
        if self.assets.deepseek_encoder.is_some() {
            let bytes = iter.next().expect("deepseek_encoder")?;
            assets.push(("deepseek_encoder".to_string(), bytes));
        }
        assets.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(Inputs {
            checkpoint,
            config,
            graph,
            kernels,
            assets,
        })
    }

    /// The kernel stamp recomputed from the pinned kernel list: SHA-256 over
    /// sorted `name<TAB>sha256<LF>` lines, the same definition the recipe
    /// records. The recipe's literal is a redundant commitment to the list.
    pub fn recompute_kernel_stamp(&self) -> Result<String, Error> {
        let mut lines = String::new();
        let mut sorted: Vec<&NamedFilePin> = self.kernels.iter().collect();
        sorted.sort_by(|a, b| a.name.cmp(&b.name));
        for kernel in sorted {
            lines.push_str(&kernel.name);
            lines.push('\t');
            lines.push_str(&kernel.sha256);
            lines.push('\n');
        }
        Ok(hex::encode(Sha256::digest(lines.as_bytes())))
    }
}

fn read_pinned_parts(
    root: &Path,
    what: &str,
    relative: &str,
    sha256: &str,
    size: u64,
) -> Result<Vec<u8>, Error> {
    let path = root.join(relative);
    let bytes = std::fs::read(&path).map_err(|e| {
        Error::Recipe(format!(
            "{what}: cannot read {relative} ({}): {e}",
            path.display()
        ))
    })?;
    if bytes.len() as u64 != size {
        return Err(Error::Recipe(format!(
            "{what}: {relative} is {} B, the recipe pins {size} B",
            bytes.len()
        )));
    }
    let digest = hex::encode(Sha256::digest(&bytes));
    if digest != sha256 {
        return Err(Error::Recipe(format!(
            "{what}: {relative} hashes to {digest}, the recipe pins {sha256}"
        )));
    }
    Ok(bytes)
}

/// The Ed25519 public key a seed derives.
pub fn public_key_from_seed(seed: &[u8; 32]) -> [u8; 32] {
    SigningKey::from_bytes(seed).verifying_key().to_bytes()
}

/// Read a 32-byte Ed25519 seed: raw 32 bytes or 64 hex characters with
/// optional surrounding whitespace.
pub fn read_seed_file(path: &Path) -> Result<[u8; 32], Error> {
    let bytes =
        std::fs::read(path).map_err(|e| Error::Recipe(format!("seed {}: {e}", path.display())))?;
    if bytes.len() == 32 {
        return Ok(bytes.try_into().unwrap());
    }
    let text = std::str::from_utf8(&bytes)
        .map_err(|_| {
            Error::Recipe(format!(
                "seed {}: not UTF-8 or 32 raw bytes",
                path.display()
            ))
        })?
        .trim();
    decode_fixed::<32>("seed", text).map_err(|_| {
        Error::Recipe(format!(
            "seed {}: expected 64 hex characters",
            path.display()
        ))
    })
}

pub(crate) fn canonical_value(value: serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Object(map) => {
            let mut keys: Vec<String> = map.keys().cloned().collect();
            keys.sort();
            let mut out = serde_json::Map::new();
            for key in keys {
                let entry = map.get(&key).cloned().unwrap_or(serde_json::Value::Null);
                out.insert(key, canonical_value(entry));
            }
            serde_json::Value::Object(out)
        }
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.into_iter().map(canonical_value).collect())
        }
        other => other,
    }
}

fn validate_relative(what: &str, path: &str) -> Result<(), Error> {
    if path.trim().is_empty() {
        return Err(Error::Recipe(format!("{what}: path is empty")));
    }
    if Path::new(path).is_absolute() {
        return Err(Error::Recipe(format!(
            "{what}: path {path:?} is absolute; recipe inputs are relative to the recipe root"
        )));
    }
    if path.split(['/', '\\']).any(|c| c == "..") {
        return Err(Error::Recipe(format!(
            "{what}: path {path:?} escapes the recipe root"
        )));
    }
    Ok(())
}

fn validate_name(what: &str, name: &str) -> Result<(), Error> {
    if name.is_empty()
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
        || name.starts_with('.')
    {
        return Err(Error::Recipe(format!(
            "{what} {name:?} must be [A-Za-z0-9._-] and not start with '.'"
        )));
    }
    Ok(())
}

fn validate_seed_ref(seed_ref: &str) -> Result<(), Error> {
    if seed_ref.is_empty() || seed_ref.len() > SEED_REF_MAX {
        return Err(Error::Recipe(format!(
            "publisher.seed_ref must be 1..={SEED_REF_MAX} characters"
        )));
    }
    if seed_ref.contains(['/', '\\'])
        || seed_ref == "."
        || seed_ref == ".."
        || seed_ref.starts_with('.')
    {
        return Err(Error::Recipe(format!(
            "publisher.seed_ref {seed_ref:?} must be a plain name, not a path"
        )));
    }
    if !seed_ref
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(Error::Recipe(format!(
            "publisher.seed_ref {seed_ref:?} must be [A-Za-z0-9._-]"
        )));
    }
    // A seed reference is a name, never a hex key.
    if seed_ref.len() == 64 && seed_ref.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(Error::Recipe(
            "publisher.seed_ref looks like key material; reference a name instead".into(),
        ));
    }
    Ok(())
}

fn validate_sha256(what: &str, value: &str) -> Result<(), Error> {
    validate_hex(what, value, 32)
}

fn validate_hex(what: &str, value: &str, bytes: usize) -> Result<(), Error> {
    if value.len() != bytes * 2
        || !value
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(Error::Recipe(format!(
            "{what} must be {} lowercase hex characters",
            bytes * 2
        )));
    }
    Ok(())
}

/// Decode a fixed-size hex value. Seeds are user-supplied and may use either
/// case; recipe *pins* are validated separately as lowercase.
fn decode_fixed<const N: usize>(what: &str, value: &str) -> Result<[u8; N], Error> {
    if value.len() != N * 2 {
        return Err(Error::Recipe(format!(
            "{what} must be {} hex characters",
            N * 2
        )));
    }
    let mut out = [0u8; N];
    hex::decode_to_slice(value, &mut out).map_err(|e| Error::Recipe(format!("{what}: {e}")))?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pin(path: &str, bytes: &[u8]) -> FilePin {
        FilePin {
            path: path.into(),
            sha256: hex::encode(Sha256::digest(bytes)),
            bytes: bytes.len() as u64,
        }
    }

    fn recipe() -> Recipe {
        let seed = [7u8; 32];
        let pk = SigningKey::from_bytes(&seed).verifying_key().to_bytes();
        Recipe {
            schema: SCHEMA.into(),
            name: "unit-recipe".into(),
            created: "2026-10-29".into(),
            model: Model {
                id: "unit/model".into(),
                commit: "deadbeef".into(),
                config: pin("config.json", b"{}"),
            },
            checkpoint: pin("checkpoint.bin", b"weights"),
            plan: PlanFlags {
                page_size: 16,
                context: 4096,
                concurrency: 4,
                prefill_chunk: 128,
                vocab: 1024,
                stop_ids: vec![1, 2],
                image_sizes: vec![256, 512],
                include: IncludeFlags::default(),
                geometry: vec![4096, 4],
            },
            kernel_stamp: hex::encode(Sha256::digest(b"stamp")),
            kernels: vec![NamedFilePin {
                name: "kernel_a".into(),
                path: "kernels/a.cubin".into(),
                sha256: hex::encode(Sha256::digest(b"cubin")),
                bytes: 5,
            }],
            graph: NamedFilePin {
                name: "decode1".into(),
                path: "graph.bin".into(),
                sha256: hex::encode(Sha256::digest(b"graph")),
                bytes: 5,
            },
            assets: Assets {
                tokenizer: pin("tokenizer.json", b"tok"),
                chat_template: pin("chat_template.jinja", b"tpl"),
                deepseek_encoder: None,
            },
            publisher: Publisher {
                name: "unit".into(),
                namespace: "unit-development".into(),
                public_key: hex::encode(pk),
                seed_ref: "unit-seed".into(),
            },
            tools: Tools {
                pack_format: PACK_FORMAT,
                source_commit: "a".repeat(40),
                ember_version: "0.1.0".into(),
                ember_sha256: hex::encode(Sha256::digest(b"binary")),
            },
            expected: None,
            signature: None,
        }
    }

    #[test]
    fn signature_roundtrips_and_covers_the_body() {
        let mut r = recipe();
        r.sign(&[7u8; 32]).unwrap();
        r.validate_shape().unwrap();
        r.verify_signature().unwrap();
        let good = r.signature.clone().unwrap();

        let mut changed = r.clone();
        changed.plan.page_size = 32;
        assert!(changed.verify_signature().is_err());

        let mut changed = r.clone();
        changed.expected = Some(Expected {
            package_sha256: "b".repeat(64),
            bytes: 10,
            content_id: "c".repeat(64),
        });
        assert!(changed.verify_signature().is_err());

        let mut resigned = changed.clone();
        resigned.sign(&[7u8; 32]).unwrap();
        resigned.verify_signature().unwrap();
        assert_ne!(resigned.signature.unwrap(), good);
    }

    #[test]
    fn production_signing_requires_a_production_trust_entry() {
        let seed = [7u8; 32];
        let key = public_key_from_seed(&seed);
        let fingerprint = hex::encode(Sha256::digest(key));
        let good_root: ember_core::TrustRoot = serde_json::from_value(serde_json::json!({
            "schema": ember_core::TRUST_ROOT_SCHEMA,
            "publishers": [{
                "name": "prod",
                "namespace": "ember-production",
                "public_key": key.to_vec(),
                "fingerprint": fingerprint,
                "development": false,
                "revoked": false,
            }],
        }))
        .unwrap();
        let mut r = recipe();
        r.sign_production(&seed, &good_root).unwrap();
        r.verify_signature().unwrap();

        let dev_root: ember_core::TrustRoot = serde_json::from_value(serde_json::json!({
            "schema": ember_core::TRUST_ROOT_SCHEMA,
            "publishers": [{
                "name": "dev",
                "namespace": "local-development",
                "public_key": key.to_vec(),
                "fingerprint": fingerprint,
                "development": true,
                "revoked": false,
            }],
        }))
        .unwrap();
        let mut dev_recipe = recipe();
        let error = dev_recipe
            .sign_production(&seed, &dev_root)
            .unwrap_err()
            .to_string();
        assert!(error.contains("development signer"), "{error}");
    }

    #[test]
    fn canonical_body_is_compact_sorted_and_unsigned() {
        let mut r = recipe();
        r.sign(&[7u8; 32]).unwrap();
        let body = r.canonical_body().unwrap();
        let text = std::str::from_utf8(&body).unwrap();
        assert!(text.starts_with("{\"assets\":"));
        assert!(!text.contains("signature"));
        assert!(!text.contains(' '));
        let mut same = r.clone();
        same.signature = Some("00".repeat(64));
        assert_eq!(same.canonical_body().unwrap(), body);
    }

    #[test]
    fn absolute_and_escaping_paths_are_refused() {
        let mut r = recipe();
        r.checkpoint.path = "/host/checkpoint.bin".into();
        assert!(r.validate_shape().is_err());
        let mut r = recipe();
        r.graph.path = "../graph.bin".into();
        assert!(r.validate_shape().is_err());
        let mut r = recipe();
        r.model.config.path = "config/../../x".into();
        assert!(r.validate_shape().is_err());
    }

    #[test]
    fn uppercase_recipe_pins_are_refused() {
        let mut r = recipe();
        r.checkpoint.sha256 = "A".repeat(64);
        assert!(r.validate_shape().is_err());
        let mut r = recipe();
        r.expected = Some(Expected {
            package_sha256: "B".repeat(64),
            bytes: 1,
            content_id: "C".repeat(64),
        });
        assert!(r.validate_shape().is_err());
    }

    #[test]
    fn seed_ref_is_a_name_not_key_material() {
        let mut r = recipe();
        r.publisher.seed_ref = "a".repeat(64);
        assert!(r.validate_shape().is_err());
        let mut r = recipe();
        r.publisher.seed_ref = "../seed".into();
        assert!(r.validate_shape().is_err());
        let mut r = recipe();
        r.publisher.seed_ref = "m11-dev".into();
        r.validate_shape().unwrap();
    }

    #[test]
    fn wrong_seed_is_refused_before_hashing() {
        let mut r = recipe();
        r.sign(&[7u8; 32]).unwrap();
        let dir = std::env::temp_dir().join(format!(
            "ember-repro-recipe-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("unit-seed.hex"), hex::encode([8u8; 32])).unwrap();
        let err = r.read_seed(Some(&dir), None).unwrap_err().to_string();
        assert!(err.contains("derives public key"), "{err}");
        std::fs::write(dir.join("unit-seed.hex"), hex::encode([7u8; 32])).unwrap();
        assert_eq!(r.read_seed(Some(&dir), None).unwrap(), [7u8; 32]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn pinned_inputs_are_digest_checked() {
        let dir = std::env::temp_dir().join(format!(
            "ember-repro-inputs-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(dir.join("kernels")).unwrap();
        std::fs::write(dir.join("config.json"), b"{}").unwrap();
        std::fs::write(dir.join("checkpoint.bin"), b"weights").unwrap();
        std::fs::write(dir.join("graph.bin"), b"graph").unwrap();
        std::fs::write(dir.join("kernels/a.cubin"), b"cubin").unwrap();
        std::fs::write(dir.join("tokenizer.json"), b"tok").unwrap();
        std::fs::write(dir.join("chat_template.jinja"), b"tpl").unwrap();
        let r = recipe();
        let inputs = r.read_inputs(&dir).unwrap();
        assert_eq!(inputs.checkpoint, b"weights");
        assert_eq!(inputs.kernels[0].0, "kernel_a");
        assert_eq!(inputs.assets[0].0, "chat_template");
        std::fs::write(dir.join("checkpoint.bin"), b"changed").unwrap();
        assert!(r
            .read_inputs(&dir)
            .unwrap_err()
            .to_string()
            .contains("hashes"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn parallel_read_inputs_verifies_all_files_and_preserves_error_order() {
        let dir = std::env::temp_dir().join(format!(
            "ember-repro-par-inputs-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("kernels")).unwrap();
        let mk = |len: usize, seed: u8| -> Vec<u8> {
            (0..len)
                .map(|i| ((i.wrapping_mul(31) ^ usize::from(seed)) & 0xff) as u8)
                .collect()
        };
        let ckpt = mk(32 * 1024, 1);
        let cfg = mk(4 * 1024, 2);
        let gr = mk(24 * 1024, 3);
        let k0 = mk(16 * 1024, 4);
        let k1 = mk(16 * 1024, 5);
        let tok = mk(8 * 1024, 6);
        let tpl = mk(4 * 1024, 7);
        let enc = mk(8 * 1024, 8);
        std::fs::write(dir.join("checkpoint.bin"), &ckpt).unwrap();
        std::fs::write(dir.join("config.json"), &cfg).unwrap();
        std::fs::write(dir.join("graph.bin"), &gr).unwrap();
        std::fs::write(dir.join("kernels/a.cubin"), &k0).unwrap();
        std::fs::write(dir.join("kernels/b.cubin"), &k1).unwrap();
        std::fs::write(dir.join("tokenizer.json"), &tok).unwrap();
        std::fs::write(dir.join("chat_template.jinja"), &tpl).unwrap();
        std::fs::write(dir.join("encoder.json"), &enc).unwrap();

        let mut r = recipe();
        r.checkpoint = pin("checkpoint.bin", &ckpt);
        r.model.config = pin("config.json", &cfg);
        r.graph = NamedFilePin {
            name: "decode1".into(),
            path: "graph.bin".into(),
            sha256: hex::encode(Sha256::digest(&gr)),
            bytes: gr.len() as u64,
        };
        r.kernels = vec![
            NamedFilePin {
                name: "kernel_a".into(),
                path: "kernels/a.cubin".into(),
                sha256: hex::encode(Sha256::digest(&k0)),
                bytes: k0.len() as u64,
            },
            NamedFilePin {
                name: "kernel_b".into(),
                path: "kernels/b.cubin".into(),
                sha256: hex::encode(Sha256::digest(&k1)),
                bytes: k1.len() as u64,
            },
        ];
        r.assets.tokenizer = pin("tokenizer.json", &tok);
        r.assets.chat_template = pin("chat_template.jinja", &tpl);
        r.assets.deepseek_encoder = Some(pin("encoder.json", &enc));

        let inputs = r.read_inputs(&dir).unwrap();
        assert_eq!(inputs.checkpoint, ckpt);
        assert_eq!(inputs.config, cfg);
        assert_eq!(inputs.graph, gr);
        assert_eq!(inputs.kernels.len(), 2);
        assert_eq!(inputs.kernels[0], ("kernel_a".into(), k0.clone()));
        assert_eq!(inputs.kernels[1], ("kernel_b".into(), k1.clone()));
        assert_eq!(
            inputs
                .assets
                .iter()
                .map(|(n, _)| n.as_str())
                .collect::<Vec<_>>(),
            vec!["chat_template", "deepseek_encoder", "tokenizer"]
        );

        // Tamper both graph and kernel_b: earlier input (`graph`) must fail first.
        let mut bad_gr = gr.clone();
        bad_gr[0] ^= 0xff;
        let mut bad_k1 = k1.clone();
        bad_k1[0] ^= 0xff;
        std::fs::write(dir.join("graph.bin"), &bad_gr).unwrap();
        std::fs::write(dir.join("kernels/b.cubin"), &bad_k1).unwrap();
        let err = r.read_inputs(&dir).unwrap_err().to_string();
        assert!(err.contains("graph: graph.bin hashes to"), "{err}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
