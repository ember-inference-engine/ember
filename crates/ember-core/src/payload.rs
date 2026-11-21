//! Package access: the container plus the payload's virtual filesystem.
//!
//! `flare.payload` is one contiguous image with no per-tensor framing. All
//! structure lives in the manifest's file table (`directory.files`) and the
//! allocations' extent lists. Nothing here needs to read 100 GB: every access
//! is a seek.

use crate::container::{self, Layout};
use crate::format6::Format6;
use crate::graph::Graph;
use crate::manifest::{Asset, Directory, External, Facts, Manifest, Row};
use crate::payload2::{AdmissionMode, AdmissionOptions, AdmissionReport, Payload2, ReceiptStatus};
use crate::{Error, Result};
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// One `flare-data` companion: a safetensors file whose payload is a slice of the
/// package's logical payload. Only its geometry is kept: a 22 GiB package has over a
/// thousand companions and holding them all open runs into the default 1024-handle
/// limit (`Too many open files`), which is exactly why the packager needed
/// `--ulimit nofile=65536` for its own tools.
#[derive(Debug, Clone, Copy)]
struct Blob {
    base: u64,
    len: u64,
}

/// The export archive: a primary file plus companions, and how a logical file is
/// concatenated from them.
///
/// `flare.layout` is a JSON tensor in the primary:
/// `{ "version": 1, "files": { "<name>": [[size, "<blob>"],...] } }`. A blob entry
/// with an empty name is that many zero bytes. This is the format
/// `heliopause/src/export/archive.rs` writes (`Layout`), and the reason a package can
/// be 900 KB on disk with 22 GiB of companions behind it.
#[derive(Debug, Clone)]
pub struct Archive {
    /// Logical file name ("" is the payload) -> its ordered parts.
    files: std::collections::BTreeMap<String, Vec<(u64, String)>>,
}

impl Archive {
    fn parse(bytes: &[u8]) -> Result<Self> {
        #[derive(serde::Deserialize)]
        struct Raw {
            version: u32,
            files: std::collections::BTreeMap<String, Vec<(u64, String)>>,
        }
        let raw: Raw = serde_json::from_slice(bytes).map_err(|e| {
            Error::Container(format!("flare.layout is not the archive layout: {e}"))
        })?;
        if raw.version != 1 {
            return Err(Error::Container(format!(
                "archive layout version {} (this build reads version 1)",
                raw.version
            )));
        }
        if !raw.files.contains_key("") {
            return Err(Error::Container(
                "archive layout has no payload file (\"\")".into(),
            ));
        }
        Ok(Self { files: raw.files })
    }

    /// Total logical length of a named file.
    pub fn logical_len(&self, name: &str) -> Option<u64> {
        self.files.get(name).and_then(|parts| {
            parts
                .iter()
                .try_fold(0u64, |total, (nbytes, _)| total.checked_add(*nbytes))
        })
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.files.keys()
    }
}

/// The metadata a Flare package carries, in whichever envelope it uses.
///
/// Format 4 wraps four signed sections in a `Manifest`; format 6 wraps the
/// same logical bundle in a signed `ProtectedIndex`. Both parse natively into
/// ember's own structures and surface here behind one facade, so `serve`,
/// `plan` and `inspect` do not branch on format beyond this type.
#[derive(Debug, Clone)]
pub enum Metadata<'a> {
    V4(Manifest<'a>),
    V6(Format6<'a>),
    /// Payload format 2. The parsed package owns its synthetic payload (empty
    /// until [`Payload2::authenticate`] succeeds), so
    /// this variant is reference counted rather than borrowed: a caller can
    /// keep the metadata alive while it seeks in the package.
    P2(Arc<Payload2>),
}

impl<'a> Metadata<'a> {
    /// Parse `flare.metadata` bytes. `payload_len` bounds format-6 payload
    /// extents; pass `u64::MAX` for a bare envelope blob whose payload is not
    /// at hand (v4 never needed the bound).
    ///
    /// Version dispatch is fail-closed: `4` is the legacy manifest, `6` the
    /// protected index, and every other version is an error naming it. A
    /// payload-2 envelope is only readable through [`Package::open`], because
    /// its tensors and payload slices are needed to parse and later authenticate
    /// the image.
    pub fn parse(raw: &'a [u8], payload_len: u64) -> Result<Metadata<'a>> {
        let version = crate::pb::Msg::new(raw).u64_or(1, 0)?;
        match version {
            4 => Ok(Metadata::V4(Manifest::parse(raw)?)),
            crate::format6::VERSION => Ok(Metadata::V6(Format6::parse(raw, payload_len)?)),
            2 => Err(Error::Manifest(
                "payload-format-2 packages carry flare.manifest and are opened through \
                 Package::open, not parsed as a bare manifest"
                    .into(),
            )),
            other => Err(Error::Manifest(format!(
                "unsupported package manifest version {other}; this reader supports 4 \
                 (section manifest) and 6 (signed ProtectedIndex)"
            ))),
        }
    }

    /// The envelope's own version word (2, 4 or 6).
    pub fn version(&self) -> u64 {
        match self {
            Metadata::V4(m) => m.version,
            Metadata::V6(_) => crate::format6::VERSION,
            Metadata::P2(_) => crate::payload2::FORMAT_VERSION as u64,
        }
    }

    /// Execution ABI, when the carrier records one.
    pub fn abi_version(&self) -> Option<u32> {
        match self {
            Metadata::P2(p) => Some(p.execution_abi),
            Metadata::V4(_) => None,
            Metadata::V6(_) => None,
        }
    }

    /// Prepared model contract version, when the carrier records one.
    pub fn contract_version(&self) -> Option<u32> {
        match self {
            Metadata::P2(p) => Some(p.contract_version),
            Metadata::V4(_) => None,
            Metadata::V6(_) => None,
        }
    }

    /// The package id (`Manifest.hash_a` / `ProtectedIndex.package_id`).
    pub fn hash_a(&self) -> [u8; 32] {
        match self {
            Metadata::V4(m) => m.hash_a,
            Metadata::V6(f) => f.package_id,
            Metadata::P2(p) => p.package_id,
        }
    }

    /// The publisher key fingerprint (`Manifest.hash_b` / `ProtectedIndex.signer`).
    pub fn hash_b(&self) -> [u8; 32] {
        match self {
            Metadata::V4(m) => m.hash_b,
            Metadata::V6(f) => f.signer,
            Metadata::P2(p) => p.signer,
        }
    }

    pub fn directory(&self) -> Result<Directory> {
        match self {
            Metadata::V4(m) => m.directory(),
            Metadata::V6(f) => f.directory(),
            Metadata::P2(p) => Ok(p.directory.clone()),
        }
    }

    /// One rank's directory. Formats 4/6 select the rank's signed section;
    /// payload format 2 selects that rank's planned view. Rank 0 is the
    /// historical [`Metadata::directory`] for every format.
    pub fn directory_for_rank(&self, rank: crate::rank::RankId) -> Result<Directory> {
        match self {
            Metadata::V4(m) => {
                let set = crate::rank::RankSet::from_manifest(m)?;
                set.get(rank)?.directory()
            }
            Metadata::V6(f) => {
                let set = crate::rank::RankSet::from_format6(f)?;
                set.get(rank)?.directory()
            }
            Metadata::P2(p) => p.directory_for_rank(rank as u32),
        }
    }

    pub fn facts(&self) -> Result<Facts> {
        match self {
            Metadata::V4(m) => m.facts(),
            Metadata::V6(f) => f.facts(),
            Metadata::P2(p) => Ok(p.facts()),
        }
    }

    /// The declared external payload. Format 6 keeps every resource in the
    /// primary payload until model-index-5 companions, so its view is one file.
    pub fn external(&self) -> Result<External> {
        match self {
            Metadata::V4(m) => m.external(),
            Metadata::V6(f) => Ok(f.external(f.payload_len)),
            Metadata::P2(p) => Ok(p.external()),
        }
    }

    /// The named assets, with every digest cross-check the format provides.
    pub fn assets(&self) -> Result<Vec<Asset>> {
        match self {
            Metadata::V4(m) => m.assets(),
            Metadata::V6(f) => f.assets(),
            Metadata::P2(p) => Ok(p.assets.clone()),
        }
    }

    pub fn asset(&self, name: &str) -> Result<Asset> {
        self.assets()?
            .into_iter()
            .find(|asset| asset.name == name)
            .ok_or_else(|| Error::Container(format!("no asset {name} in the manifest")))
    }

    /// The declared asset names, without the section-2 digest join. This is
    /// the signed table a required-asset check reads; `assets()` remains the
    /// full validation when the bytes are consumed. Payload format 2 records
    /// its assets in the signed envelope body, so this is the same table.
    pub fn asset_names(&self) -> Result<Vec<String>> {
        let mut names = Vec::new();
        match self {
            Metadata::V4(m) => {
                for asset in &m.facts()?.info.blobs {
                    if !names.contains(&asset.name) {
                        names.push(asset.name.clone());
                    }
                }
            }
            Metadata::V6(f) => {
                for asset in f.assets()? {
                    if !names.contains(&asset.name) {
                        names.push(asset.name);
                    }
                }
            }
            Metadata::P2(p) => {
                for asset in &p.assets {
                    if !names.contains(&asset.name) {
                        names.push(asset.name.clone());
                    }
                }
            }
        }
        Ok(names)
    }

    /// The signed model contract: format 4 reads `Info.f10.f3` (the prepared
    /// plan), format 6 reads `ModelIndex.f10.f3`, payload format 2 reads the
    /// selected deployment's signed contract body. Never the file tail.
    pub fn model_contract(&self) -> Result<crate::contract::ModelContract> {
        match self {
            Metadata::V4(m) => {
                let base = m
                    .facts()?
                    .info
                    .base
                    .ok_or_else(|| Error::Manifest("manifest has no BaseModel block".into()))?;
                crate::contract::parse_model_contract(&base.plan.raw).ok_or_else(|| {
                    Error::Manifest("the signed plan carries no graph contracts".into())
                })
            }
            Metadata::V6(f) => f.model_contract(),
            Metadata::P2(p) => p.model_contract(),
        }
    }

    /// The signed frontend settings: format 4 `Info.f8`, format 6
    /// `ModelIndex.f8`. Payload format 2 keeps them in the package body's
    /// field 6 (`PackageBody.frontend`, key `0x32`); its stop ids, image
    /// placeholder and image profile are the fields this reader models, so
    /// the encoder selector and tokenizer spellings are absent rather than
    /// guessed.
    pub fn frontend_settings(&self) -> Result<crate::contract::FrontendSettings> {
        match self {
            Metadata::V4(m) => {
                let facts = m.facts()?;
                if facts.info.frontend_raw.is_empty() {
                    return Ok(crate::contract::FrontendSettings::default());
                }
                crate::contract::FrontendSettings::parse_record(&facts.info.frontend_raw)
            }
            Metadata::V6(f) => f.frontend_settings(),
            Metadata::P2(p) => Ok(crate::contract::FrontendSettings {
                eos_token_ids: p.frontend_eos.iter().map(|id| *id as u32).collect(),
                image_placeholder_token: p.frontend_placeholder,
                image: p.frontend_image,
                ..crate::contract::FrontendSettings::default()
            }),
        }
    }

    /// The signed serving contract: format 4 `BaseModel` (same wire shape),
    /// format 6 `ModelIndex.f10`. Payload format 2 carries the fields as its
    /// deployment's signed sizing, so they are read directly.
    pub fn serving_contract(&self) -> Result<crate::contract::ServingContract> {
        match self {
            Metadata::V4(m) => {
                let base = m
                    .facts()?
                    .info
                    .base
                    .ok_or_else(|| Error::Manifest("manifest has no BaseModel block".into()))?;
                crate::contract::ServingContract::parse_record(&base.raw).ok_or_else(|| {
                    Error::Manifest("the signed base-model record is not a serving contract".into())
                })
            }
            Metadata::V6(f) => f.serving_contract(),
            Metadata::P2(p) => Ok(crate::contract::ServingContract {
                model_id: p.model_id.clone(),
                identity: p.serving_identity.clone(),
                max_sequence_tokens: p.max_sequence_tokens,
                prefill_chunk_size: p.prefill_chunk_size,
                pages: p.pages,
                state_rows: p.state_rows,
                snapshots: p.snapshots,
                page_tokens: p.page_tokens,
                max_active: p.max_active,
                speculative_widths: p.speculative_widths.clone(),
                speculative_fixed_width: p.speculative_fixed_width,
                history_drafts: p.history_drafts,
                speculative_proposal_source: p.speculative_proposal_source.clone(),
                speculative_token_capacity: p.speculative_token_capacity,
            }),
        }
    }

    /// The declared `content_id`, if this package carries one. Payload format
    /// 2 carries it in `PackageBody.publisher.f13`; formats 4/6 use their own
    /// signed sections/groups.
    pub fn content(&self) -> Result<Option<crate::ContentIdentity>> {
        crate::content::read(self)
    }

    /// Tensor-parallel degree: the count of rank records in the envelope.
    pub fn ranks(&self) -> usize {
        match self {
            Metadata::V4(m) => m.ranks(),
            Metadata::V6(f) => f.ranks.len(),
            Metadata::P2(p) => p.ranks,
        }
    }

    /// The format-6 envelope, when this package is format 6.
    pub fn as_format6(&self) -> Option<&Format6<'a>> {
        match self {
            Metadata::V6(f) => Some(f),
            Metadata::V4(_) | Metadata::P2(_) => None,
        }
    }

    /// The format-4 manifest, when this package is format 4.
    pub fn as_manifest(&self) -> Option<&Manifest<'a>> {
        match self {
            Metadata::V4(m) => Some(m),
            Metadata::V6(_) | Metadata::P2(_) => None,
        }
    }

    /// The payload-2 package, when this package is payload format 2.
    pub fn as_payload2(&self) -> Option<&Payload2> {
        match self {
            Metadata::P2(p) => Some(p),
            Metadata::V4(_) | Metadata::V6(_) => None,
        }
    }

    /// Fail-closed load preflight. Format 4 and 6 have no tuning catalog, so
    /// this is a no-op for them; payload 2 validates the startup tuning
    /// bindings and refuses referenced producers.
    pub fn preflight(&self) -> Result<()> {
        match self {
            Metadata::P2(p) => p.preflight(),
            Metadata::V4(_) | Metadata::V6(_) => Ok(()),
        }
    }
}

pub struct Package {
    pub path: PathBuf,
    pub layout: Layout,
    pub manifest_raw: Vec<u8>,
    file: File,
    /// Set when the primary is only an index and the payload lives in `flare-data`
    /// companions (`flare.layout` tensor present).
    archive: Option<Archive>,
    /// Companion geometry, filled on first use. The files themselves are opened per
    /// read, not kept.
    blobs: HashMap<String, Blob>,
    /// The synthetic payload image of a payload-format-2 package, opened
    /// lazily on the first authenticated read (not in the reference-counted
    /// metadata) so payload reads need no lock. The image materializes range
    /// by range after authentication (`Payload2::ensure_range`); this handle
    /// is opened after the first range is covered and keeps addressing the
    /// same inode because lazy materialization never renames the file.
    p2_file: Option<File>,
    payload2: Option<Arc<Payload2>>,
}

impl Package {
    pub fn primary_path(path: impl AsRef<Path>) -> PathBuf {
        let path = path.as_ref();
        if path.is_dir() {
            path.join("model.safetensors")
        } else {
            path.to_path_buf()
        }
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = Self::primary_path(path);
        let mut f = File::open(&path)?;
        let layout = container::read_header(&mut f)?;
        layout.validate(f.metadata()?.len())?;
        // Carrier detection is by tensor presence, not by file name or extension:
        // a payload-format-2 primary carries `flare.manifest`, while format 4 and
        // 6 carry `flare.metadata`.
        if layout
            .header
            .tensors
            .contains_key(crate::payload2::MANIFEST)
        {
            let payload2 = Arc::new(Payload2::open(&path, &layout, &mut f)?);
            return Ok(Package {
                path,
                layout,
                manifest_raw: payload2.raw.clone(),
                file: f,
                archive: None,
                blobs: HashMap::new(),
                p2_file: None,
                payload2: Some(payload2),
            });
        }
        let (off, len) = layout
            .tensor_abs("flare.metadata")
            .ok_or_else(|| Error::Container("no flare.metadata tensor".into()))?;
        let file_len = f.metadata()?.len();
        let end = off.checked_add(len).ok_or_else(|| {
            Error::Container("flare.metadata extent overflows the file address space".into())
        })?;
        if end > file_len {
            return Err(Error::Container(format!(
                "flare.metadata needs {len} B at offset {off} but the file holds {file_len} B \
                 (truncated package?)"
            )));
        }
        if len > container::MAX_METADATA {
            return Err(Error::Container(format!(
                "flare.metadata declares {len} B; this reader accepts at most {} B",
                container::MAX_METADATA
            )));
        }
        let len = usize::try_from(len).map_err(|_| {
            Error::Container("flare.metadata is wider than the host address space".into())
        })?;
        f.seek(SeekFrom::Start(off))?;
        let mut raw = vec![0u8; len];
        f.read_exact(&mut raw)?;
        // An export archive keeps the payload in companions and describes the split
        // in `flare.layout`. Without this the primary's `flare.payload` is a
        // zero-length tensor and the first payload read runs past EOF.
        let archive = match layout.tensor_abs("flare.layout") {
            Some((off, len)) => {
                if len > container::MAX_METADATA {
                    return Err(Error::Container(format!(
                        "flare.layout declares {len} B; this reader accepts at most {} B",
                        container::MAX_METADATA
                    )));
                }
                let len = usize::try_from(len).map_err(|_| {
                    Error::Container("flare.layout is wider than the host address space".into())
                })?;
                f.seek(SeekFrom::Start(off))?;
                let mut bytes = vec![0u8; len];
                f.read_exact(&mut bytes)?;
                Some(Archive::parse(&bytes)?)
            }
            None => None,
        };
        Ok(Package {
            path,
            layout,
            manifest_raw: raw,
            file: f,
            archive,
            blobs: HashMap::new(),
            p2_file: None,
            payload2: None,
        })
    }

    /// True when this package is payload format 2.
    pub fn is_payload2(&self) -> bool {
        self.payload2.is_some()
    }

    /// The parsed payload-2 view, shared with another `Package` so parsing and
    /// authentication happen once per process.
    pub fn payload2_shared(&self) -> Option<Arc<Payload2>> {
        self.payload2.clone()
    }

    /// A boot rank's own direct-read handle set, for a payload-2 package.
    /// Each rank of a same-process world opens one so rank readers never
    /// serialize behind a shared mutex. `None` for formats 4/6, whose loader
    /// reads through `Package` and the OS page cache.
    pub fn payload2_reader(&self) -> Result<Option<crate::payload2::PayloadReader>> {
        match &self.payload2 {
            Some(payload) => Ok(Some(payload.reader()?)),
            None => Ok(None),
        }
    }

    /// Open a package around a shared payload-2 view. The view may still be
    /// unauthenticated; its payload reads stay refused until `authenticate`
    /// succeeds.
    pub fn from_payload2(path: impl AsRef<Path>, payload2: Arc<Payload2>) -> Result<Self> {
        // A caller may pass the package directory (the materialized deployment's
        // parent). Resolve its `model.safetensors` primary exactly as
        // `Package::open` does; opening the directory itself fails with EISDIR,
        // which surfaced only on the second and later ranks of a same-process
        // world because the first one took the `open` path.
        let path = Self::primary_path(path);
        let mut file = File::open(&path)?;
        let layout = container::read_header(&mut file)?;
        if !layout
            .header
            .tensors
            .contains_key(crate::payload2::MANIFEST)
        {
            return Err(Error::Container(
                "from_payload2 needs a payload-format-2 primary".into(),
            ));
        }
        Ok(Package {
            path,
            layout,
            manifest_raw: payload2.raw.clone(),
            file,
            archive: None,
            blobs: HashMap::new(),
            p2_file: None,
            payload2: Some(payload2),
        })
    }

    /// Parse metadata for a package whose manifest bytes the caller already
    /// holds. This is the call every loader wants: format 4/6 borrow `raw`
    /// (which may be a clone of `manifest_raw`, exactly as before), while a
    /// payload-2 package returns its reference-counted view.
    pub fn metadata_of<'a>(&self, raw: &'a [u8]) -> Result<Metadata<'a>> {
        if let Some(p2) = &self.payload2 {
            return Ok(Metadata::P2(p2.clone()));
        }
        Metadata::parse(raw, self.payload_len()?)
    }

    /// The archive layout, when this package is sharded.
    pub fn archive(&self) -> Option<&Archive> {
        self.archive.as_ref()
    }

    fn dir(&self) -> PathBuf {
        self.path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."))
    }

    /// A companion's geometry, read once from its header.
    fn blob(&mut self, name: &str) -> Result<Blob> {
        if let Some(b) = self.blobs.get(name) {
            return Ok(*b);
        }
        let mut f = File::open(self.dir().join(name))
            .map_err(|e| Error::Container(format!("companion {name}: {e}")))?;
        let layout = container::read_header(&mut f)?;
        if layout.header.__metadata__.get("format").map(String::as_str) != Some("flare-data") {
            return Err(Error::Container(format!(
                "companion {name} is not a flare-data file"
            )));
        }
        let (base, len) = layout
            .tensor_abs("flare.payload")
            .ok_or_else(|| Error::Container(format!("companion {name} has no payload")))?;
        let blob = Blob { base, len };
        self.blobs.insert(name.to_owned(), blob);
        Ok(blob)
    }

    /// Read `length` bytes of a logical file at `offset`, across as many companions as
    /// the range spans.
    fn read_logical(&mut self, name: &str, offset: u64, out: &mut [u8]) -> Result<()> {
        let parts = match &self.archive {
            Some(a) => a
                .files
                .get(name)
                .ok_or_else(|| Error::Container(format!("archive has no file {name:?}")))?
                .clone(),
            None => return Err(Error::Container("not an archive package".into())),
        };
        let end = offset
            .checked_add(out.len() as u64)
            .ok_or_else(|| Error::Container("logical range overflow".into()))?;
        let mut cursor = 0u64;
        let mut written = 0usize;
        for (size, blob) in parts {
            let stop = cursor + size;
            if cursor < end && offset < stop {
                let first = offset.max(cursor);
                let count = (end.min(stop) - first) as usize;
                let dst = &mut out[written..written + count];
                if blob.is_empty() {
                    dst.fill(0);
                } else {
                    let local = first - cursor;
                    let b = self.blob(&blob)?;
                    if b.len != size {
                        return Err(Error::Container(format!(
                            "companion {blob} holds {} bytes of payload, the layout declares {size}",
                            b.len
                        )));
                    }
                    let mut f = File::open(self.dir().join(&blob))
                        .map_err(|e| Error::Container(format!("companion {blob}: {e}")))?;
                    f.seek(SeekFrom::Start(b.base + local))?;
                    f.read_exact(dst)?;
                }
                written += count;
            }
            cursor = stop;
            if written == out.len() {
                break;
            }
        }
        if written != out.len() {
            return Err(Error::Container(format!(
                "archive file {name:?} holds fewer bytes than the read at {offset}"
            )));
        }
        Ok(())
    }

    pub fn manifest(&self) -> Result<Manifest<'_>> {
        Manifest::parse(&self.manifest_raw)
    }

    /// The package's metadata in whichever format it carries, parsed natively
    /// (format 4's `Manifest` or format 6's `ProtectedIndex`) and validated
    /// against this container's real payload length. This is the one facade
    /// both formats load through: callers see the same directory, facts and
    /// assets whichever envelope is on disk.
    pub fn metadata(&self) -> Result<Metadata<'_>> {
        if let Some(p2) = &self.payload2 {
            return Ok(Metadata::P2(p2.clone()));
        }
        let payload_len = self.payload_len()?;
        let metadata = Metadata::parse(&self.manifest_raw, payload_len)?;
        if let Metadata::V6(f6) = &metadata {
            if f6.payload_len != payload_len {
                return Err(Error::Container(format!(
                    "the container's flare.payload is {payload_len} B but the format-6 \
                     envelope was parsed against {} B",
                    f6.payload_len
                )));
            }
        }
        Ok(metadata)
    }

    /// Absolute file offset where `flare.payload` starts.
    pub fn payload_base(&self) -> u64 {
        self.layout
            .tensor_abs("flare.payload")
            .map(|(o, _)| o)
            .unwrap_or(0)
    }

    /// The lazily materialized synthetic image. A payload-2 package refuses
    /// every payload read until [`Payload2::authenticate`] has verified its
    /// signed bodies and every stored-data commitment; the image itself is
    /// written range by range (`Payload2::ensure_range`), so a read the
    /// planned layout does not cover is refused by name instead of being
    /// served an unwritten hole.
    fn payload2_file(&mut self) -> Result<&mut File> {
        let p2 = self
            .payload2
            .as_ref()
            .ok_or_else(|| Error::Container("not a payload-format-2 package".into()))?
            .clone();
        p2.require_authenticated()?;
        if self.p2_file.is_none() {
            self.p2_file = Some(File::open(p2.synthetic_path())?);
        }
        Ok(self.p2_file.as_mut().expect("opened above"))
    }

    pub fn read_payload_into(&mut self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let end = offset
            .checked_add(buf.len() as u64)
            .ok_or_else(|| Error::Container("payload read range overflows u64".into()))?;
        if end > self.payload_len()? {
            return Err(Error::Container(format!(
                "payload read {offset}+{} ends at {end} but the payload is {} B",
                buf.len(),
                self.payload_len()?
            )));
        }
        if self.payload2.is_some() {
            let p2 = self.payload2.as_ref().expect("checked above").clone();
            // Materializes exactly the planned steps covering this range;
            // an unplanned range is refused by name.
            p2.ensure_range(offset, buf.len() as u64)?;
            let file = self.payload2_file()?;
            file.seek(SeekFrom::Start(offset))?;
            file.read_exact(buf)?;
            return Ok(());
        }
        if self.archive.is_some() {
            return self.read_logical("", offset, buf);
        }
        let (base, _) = self
            .layout
            .tensor_abs("flare.payload")
            .ok_or_else(|| Error::Container("no flare.payload tensor".into()))?;
        let start = base.checked_add(offset).ok_or_else(|| {
            Error::Container("payload file offset overflows the host address space".into())
        })?;
        self.file.seek(SeekFrom::Start(start))?;
        self.file.read_exact(buf)?;
        Ok(())
    }

    /// Read a payload range straight from the stored spans, skipping the
    /// synthetic image where the plan allows it.
    ///
    /// A payload-2 weight range is copied once from the package file into
    /// `buf` ([`Payload2::read_direct_into`]); an executable-resource range
    /// falls back to the lazy image because it must be decompressed. Every
    /// other format is identical to [`Package::read_payload_into`]. This is
    /// the upload path: package → pinned host buffer → device, not
    /// package → temp image → host buffer → device.
    pub fn read_payload_direct_into(&mut self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let end = offset
            .checked_add(buf.len() as u64)
            .ok_or_else(|| Error::Container("payload read range overflows u64".into()))?;
        let payload_len = self.payload_len()?;
        if end > payload_len {
            return Err(Error::Container(format!(
                "payload read {offset}+{} ends at {end} but the payload is {payload_len} B",
                buf.len()
            )));
        }
        if let Some(p2) = self.payload2.as_ref().cloned() {
            if p2.read_direct_into(offset, buf)? {
                return Ok(());
            }
        }
        self.read_payload_into(offset, buf)
    }

    /// Payload bytes at a payload-relative offset.
    pub fn read_payload(&mut self, offset: u64, len: u64) -> Result<Vec<u8>> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| Error::Container("payload read range overflows u64".into()))?;
        let payload_len = self.payload_len()?;
        if end > payload_len {
            return Err(Error::Container(format!(
                "payload read {offset}+{len} ends at {end} but the payload is {payload_len} B"
            )));
        }
        let len = usize::try_from(len).map_err(|_| {
            Error::Container("payload read is wider than the host address space".into())
        })?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(len).map_err(|e| {
            Error::Container(format!("cannot allocate {len} B for a payload read: {e}"))
        })?;
        buf.resize(len, 0);
        self.read_payload_into(offset, &mut buf)?;
        Ok(buf)
    }

    /// Logical length of the package payload image.
    ///
    /// An archive's payload is the sum of its `flare.layout` parts; a
    /// single-file package uses the `flare.payload` tensor extent.
    pub fn payload_len(&self) -> Result<u64> {
        if let Some(p2) = &self.payload2 {
            return Ok(p2.payload_len);
        }
        if let Some(archive) = &self.archive {
            return archive.logical_len("").ok_or_else(|| {
                Error::Container("archive layout has no payload file (\"\")".into())
            });
        }
        self.layout
            .tensor_abs("flare.payload")
            .map(|(_, len)| len)
            .ok_or_else(|| Error::Container("no flare.payload tensor".into()))
    }

    /// The manifest's assets after joining `Info.blobs` with section 2 and
    /// rejecting duplicate names, bad digests and conflicting digest rows
    /// (format 4), or the `ModelIndex` assets checked against the signed
    /// catalog (format 6).
    pub fn assets(&self) -> Result<Vec<Asset>> {
        self.metadata()?.assets()
    }

    /// One asset's metadata, without reading its bytes.
    pub fn asset(&self, name: &str) -> Result<Asset> {
        self.metadata()?.asset(name)
    }

    /// Check every asset span against the logical payload without reading it.
    pub fn validate_assets(&self) -> Result<()> {
        let payload_len = self.payload_len()?;
        for asset in self.assets()? {
            let end = asset.end()?;
            if end > payload_len {
                return Err(Error::Container(format!(
                    "asset {} ends at {} B but the payload is only {} B",
                    asset.name, end, payload_len
                )));
            }
        }
        Ok(())
    }

    /// Read and hash-check every asset up front. A caller that reads assets on
    /// demand only when it needs them can use [`read_asset`] instead.
    pub fn verify_assets(&mut self) -> Result<()> {
        for asset in self.assets()? {
            self.read_asset(&asset.name)?;
        }
        Ok(())
    }

    /// Read one named asset and verify its SHA-256.
    ///
    /// A missing or out-of-bounds span, a malformed record and a digest
    /// mismatch are errors: this never returns a zero-filled buffer for an
    /// asset it could not read.
    pub fn read_asset(&mut self, name: &str) -> Result<Vec<u8>> {
        if let Some(p2) = &self.payload2 {
            let p2 = p2.clone();
            p2.require_authenticated()?;
            let asset = p2
                .assets
                .iter()
                .find(|asset| asset.name == name)
                .cloned()
                .ok_or_else(|| {
                    Error::Container(format!("no asset {name} in the payload package"))
                })?;
            // Materialize the asset's range (the only package-scoped bytes a
            // diagnostic or frontend reader touches) before reading it.
            p2.ensure_range(asset.offset, asset.size)?;
            if self.p2_file.is_none() {
                self.p2_file = Some(File::open(p2.synthetic_path())?);
            }
            let file = self.p2_file.as_mut().expect("opened above");
            return p2.read_asset(file, name);
        }
        // Parse from the owned copy: the metadata borrows these bytes, while
        // the read below needs `&mut self`.
        let raw = self.manifest_raw.clone();
        let metadata = Metadata::parse(&raw, self.payload_len()?)?;
        let asset = metadata.asset(name)?;
        let payload_len = self.payload_len()?;
        let end = asset.end()?;
        if end > payload_len {
            return Err(Error::Container(format!(
                "asset {} ends at {} B but the payload is only {} B",
                asset.name, end, payload_len
            )));
        }
        let bytes = self.read_payload(asset.offset, asset.size)?;
        let expected = match &metadata {
            Metadata::V4(_) => asset.digest()?,
            Metadata::V6(f6) => {
                // The join already proved the asset matches a one-digest
                // catalog row; verify the bytes against that signed row.
                let Some((_, entry)) = f6.resources.get(&asset.offset) else {
                    return Err(Error::Manifest(format!(
                        "asset {} at +{} is not covered by a signed catalog row",
                        asset.name, asset.offset
                    )));
                };
                *entry.sha256.first().ok_or_else(|| {
                    Error::Manifest(format!(
                        "asset {}: its signed catalog row carries no digest",
                        asset.name
                    ))
                })?
            }
            Metadata::P2(_) => unreachable!("payload-2 assets are served above"),
        };
        let actual = crate::crypto::sha256(&bytes);
        if actual != expected {
            return Err(Error::Container(format!(
                "asset {}: sha256 mismatch (expected {}, got {})",
                asset.name,
                hex::encode(expected),
                hex::encode(actual)
            )));
        }
        Ok(bytes)
    }

    /// Legacy spelling of [`read_asset`]: the tokenizer and the chat template
    /// are the two assets every served package carries.
    pub fn read_blob(&mut self, name: &str) -> Result<Vec<u8>> {
        self.read_asset(name)
    }

    /// Read a named logical file from the manifest's flat file table.
    ///
    /// An archive package splits the payload into logical files, so the file's own
    /// name is what the layout keys on; a single-file package addresses the same bytes
    /// by offset inside one payload image.
    pub fn read_file(&mut self, dir: &Directory, name: &str) -> Result<Vec<u8>> {
        let f = dir
            .file(name)
            .ok_or_else(|| Error::Container(format!("no file {name} in the payload table")))?;
        let (offset, size) = (f.offset, f.size);
        if let Some(a) = &self.archive {
            if a.files.contains_key(name) {
                let logical = a.logical_len(name).ok_or_else(|| {
                    Error::Container(format!("archive layout has no file {name:?}"))
                })?;
                if size > logical {
                    return Err(Error::Container(format!(
                        "file {name:?} declares {size} B but the archive holds {logical} B"
                    )));
                }
                let size = usize::try_from(size).map_err(|_| {
                    Error::Container("file read is wider than the host address space".into())
                })?;
                let mut buf = Vec::new();
                buf.try_reserve_exact(size).map_err(|e| {
                    Error::Container(format!("cannot allocate {size} B for a file read: {e}"))
                })?;
                buf.resize(size, 0);
                self.read_logical(name, 0, &mut buf)?;
                return Ok(buf);
            }
        }
        self.read_payload(offset, size)
    }

    /// Decrypt one table-3 resource (cubin or graph). Format 4 only: the
    /// executables of a format-6 package are zstd frames read through
    /// [`Package::read_resource`].
    pub fn decrypt_resource(
        &mut self,
        man: &Manifest<'_>,
        publisher_key: &[u8; 32],
        namespace: &str,
        row: &Row,
    ) -> Result<Vec<u8>> {
        let key =
            crate::crypto::derive_resource_key(publisher_key, &man.hash_a, namespace, row.offset);
        let ct = self.read_payload(row.offset, row.size)?;
        crate::crypto::decrypt_resource(&ct, &key, &man.hash_a, row.offset, row.plain)
    }

    /// Read one format-6 catalog resource by payload offset: the stored-chunk
    /// digests are verified, executables are decompressed as a single zstd
    /// frame, and the plain length is checked. `nbytes` is the span the
    /// package's own file table declares for the resource.
    pub fn read_resource(
        &mut self,
        metadata: &Metadata<'_>,
        offset: u64,
        nbytes: u64,
    ) -> Result<Vec<u8>> {
        if metadata.as_payload2().is_some() {
            // Request-time resource reads keep the synthetic image path. The
            // boot's module loop uses `read_payload2_resource` directly
            // routing graph resources through a second shared
            // `Sources` mutex while another rank materializes the image is a
            // lock-order hazard the image path does not have.
            return self.read_payload(offset, nbytes);
        }
        let f6 = metadata.as_format6().ok_or_else(|| {
            Error::Container("read_resource is the format-6 path; this package is format 4".into())
        })?;
        let Some((_, entry)) = f6.resources.get(&offset) else {
            return Err(Error::Manifest(format!(
                "no signed resource is catalogued at +{offset:#x}"
            )));
        };
        if entry.stored_bytes != nbytes {
            return Err(Error::Manifest(format!(
                "resource at +{offset:#x} stores {} B but the file table declares {nbytes} B",
                entry.stored_bytes
            )));
        }
        let mut read = |off: u64, len: u64| self.read_payload(off, len);
        f6.read_resource(offset, &mut read)
    }

    /// The payload-2 resource read used by the boot: verifies the stored chunk
    /// chain, the signed descriptor and the decoded length before returning the
    /// plaintext. Non-payload-2 formats use their own readers and are refused
    /// by name here.
    pub fn read_payload2_resource(&mut self, offset: u64, nbytes: u64) -> Result<Vec<u8>> {
        let p2 = self.payload2.as_ref().cloned().ok_or_else(|| {
            Error::Container(
                "read_payload2_resource is the payload-2 path; this package is not payload-2"
                    .into(),
            )
        })?;
        p2.read_resource(offset, nbytes)
    }

    /// Verify the publisher signatures: the four format-4 sections, every
    /// format-6 group (shared plus per-rank, then the membership rules), or
    /// every payload-format-2 body (package, deployments, ranks) under
    /// `flare-package-signature-v5` with its parent commitments.
    /// Returns the number of verified groups/bodies.
    pub fn verify_signatures(&self, publisher_public_key: &[u8; 32]) -> Result<usize> {
        if let Some(p2) = &self.payload2 {
            // Payload format 2 signs the exact package, deployment and rank
            // bodies under `flare-package-signature-v5`. Verify all of them,
            // including the parent commitments, under the trusted key.
            return p2.verify_signatures(publisher_public_key);
        }
        let raw = self.manifest_raw.clone();
        let metadata = Metadata::parse(&raw, self.payload_len()?)?;
        match &metadata {
            Metadata::V4(m) => Ok(crate::crypto::verify_all(m, publisher_public_key)?.len()),
            Metadata::V6(f6) => Ok(f6.verify(publisher_public_key)?.len()),
            Metadata::P2(_) => unreachable!("handled above"),
        }
    }

    /// Verify every payload digest the package declares: for format 6 that is
    /// every stored-data range (the weights) and every catalog resource
    /// (stored-chunk digests, the zstd frame and its plain length). A format-4
    /// package's payload is verified per resource as it is decrypted, exactly
    /// as before.
    pub fn verify_payload(&mut self) -> Result<()> {
        if let Some(p2) = &self.payload2 {
            // Authentication streams every stored payload and executable
            // chunk commitment exactly once and writes no image; ranges are
            // materialized lazily per read. This entry point therefore has no
            // second source copy to read, but it must still refuse a package
            // that was never authenticated.
            p2.require_authenticated()?;
            return Ok(());
        }
        let raw = self.manifest_raw.clone();
        let metadata = Metadata::parse(&raw, self.payload_len()?)?;
        let Some(f6) = metadata.as_format6() else {
            return Ok(());
        };
        f6.verify_stored_data(&mut |off, len| self.read_payload(off, len))?;
        f6.verify_resources(&mut |off, len| self.read_payload(off, len))?;
        Ok(())
    }

    /// B0.2: everything `serve`/`infer` verify before
    /// any plan, CUDA context, mapping or session exists — the package-level
    /// trust check `ember load`/`ember verify` already run, with no skip flag
    /// and no warn-only mode:
    ///
    /// * [`crate::rank::verify_rank`] — every signed group under the
    ///   publisher's Ed25519 key, with the rank-0 directory record among the
    ///   verified groups (format 4 sections / format 6 groups plus membership /
    ///   payload-2 package, deployment and rank bodies plus commitments);
    /// * [`Package::verify_payload`] — format-6 stored-data ranges and catalog
    ///   resource digests. Format 4 declares no payload digest; its
    ///   executables authenticate at AEAD decryption. Payload
    ///   format 2 re-hashes initializer/global payloads against their signed
    ///   descriptors while materializing, so this entry point has no second
    ///   source copy to check.
    ///
    /// Fail-closed on the first problem: an unknown publisher key, a tampered
    /// group body, a missing signature, tampered stored data, a malformed
    /// envelope or truncation is an error, never a warning.
    pub fn verify_serving(&mut self, publisher_public_key: &[u8; 32]) -> Result<()> {
        self.verify_serving_rank(publisher_public_key, 0)
    }

    /// Authenticate a payload-format-2 package end to end (every signed body,
    /// stored-data descriptor, executable chunk chain, asset, derivation and
    /// relocation) by streaming reads; the synthetic image materializes
    /// lazily per read range, never here. This is the explicit entry point
    /// for `ember verify`; a non-payload-2 package returns
    /// [`Error::Manifest`].
    pub fn authenticate_payload2(&self, publisher_public_key: &[u8; 32]) -> Result<usize> {
        let payload2 = self
            .payload2
            .as_ref()
            .ok_or_else(|| Error::Manifest("not a payload-format-2 package".into()))?;
        // `authenticate` verifies every signed body and parent commitment,
        // validates the complete ordered rank set and every rank-local storage
        // extent, and re-hashes every rank's stored bytes and content identity
        // by streaming reads, writing nothing. Calling that one path keeps the
        // direct entry point identical to `verify_content` and the CLI verify
        // path.
        payload2.authenticate(publisher_public_key)
    }

    /// Run the complete payload-2 pass and write an install-time sealed
    /// receipt for it. A first `serve` with that receipt starts no background
    /// byte pass. Non-payload-2 packages are refused by name.
    pub fn seal_payload2(
        &self,
        publisher_public_key: &[u8; 32],
        receipt_path: &std::path::Path,
    ) -> Result<usize> {
        let payload2 = self
            .payload2
            .as_ref()
            .ok_or_else(|| Error::Manifest("not a payload-format-2 package".into()))?;
        payload2.authenticate_and_seal(publisher_public_key, receipt_path)
    }

    /// Admit a payload-format-2 package under one boot policy.
    ///
    /// `Fast` verifies every signed body and the signed structure, then defers
    /// the byte-level pass (or accepts a matching receipt). `Paranoid` is
    /// exactly [`Package::authenticate_payload2`]. A non-payload-2 package is
    /// refused by name: formats 4/6 have no deferred admission.
    pub fn admit_payload2(
        &self,
        publisher_public_key: &[u8; 32],
        options: AdmissionOptions,
    ) -> Result<AdmissionReport> {
        let payload2 = self
            .payload2
            .as_ref()
            .ok_or_else(|| Error::Manifest("not a payload-format-2 package".into()))?;
        payload2.admit(publisher_public_key, options)
    }

    /// Admit the selected rank of a loaded package. This is the serving boot
    /// entry: payload format 2 uses the requested admission policy; every
    /// other format keeps [`Package::verify_serving_rank`]'s full pass.
    pub fn admit_serving_rank(
        &mut self,
        publisher_public_key: &[u8; 32],
        rank: crate::rank::RankId,
        options: AdmissionOptions,
    ) -> Result<AdmissionReport> {
        let raw = self.manifest_raw.clone();
        let metadata = self.metadata_of(&raw)?;
        if metadata.as_payload2().is_some() {
            let payload2 = self
                .payload2
                .clone()
                .ok_or_else(|| Error::Manifest("payload-2 view is missing".into()))?;
            // The rank's signed membership is a cheap signature check and is
            // kept in front of admission so an unknown rank is refused by name
            // before any read.
            crate::rank::verify_rank(&metadata, publisher_public_key, rank)?;
            let report = payload2.admit(publisher_public_key, options)?;
            payload2.preflight_for_rank(rank as u32)?;
            // For an admitted payload-2 package this reports the signed
            // declaration (and the verified digest once the deferred pass
            // lands); it does not hash the package again.
            crate::content::verify(self, &metadata, publisher_public_key)?;
            return Ok(report);
        }
        self.verify_serving_rank(publisher_public_key, rank)?;
        let bodies = match &metadata {
            crate::payload::Metadata::V4(m) => m.sections.len(),
            crate::payload::Metadata::V6(f6) => f6.groups.len(),
            crate::payload::Metadata::P2(p2) => p2.signed_body_count(),
        };
        Ok(AdmissionReport {
            bodies,
            mode: AdmissionMode::Paranoid,
            receipts: ReceiptStatus::Disabled,
            deferred: false,
            verified: true,
            bytes_hashed: 0,
        })
    }

    /// [`Package::verify_serving`] for a selected rank.
    ///
    /// `verify_rank` already verifies **every** signed group and requires the
    /// selected rank's record to be among them; this variant exists so a
    /// multi-rank process verifies the rank it selected instead of assuming
    /// rank 0. The payload and content checks are package-wide and run once.
    pub fn verify_serving_rank(
        &mut self,
        publisher_public_key: &[u8; 32],
        rank: crate::rank::RankId,
    ) -> Result<()> {
        let raw = self.manifest_raw.clone();
        let metadata = self.metadata_of(&raw)?;
        if let Some(p2) = metadata.as_payload2() {
            // Payload format 2 signs the exact package, deployment and rank
            // bodies under `flare-package-signature-v5`. Verify every
            // signature and parent commitment first, so a tampered body keeps
            // its named signature/commitment error, then require the selected
            // rank to be one the deployment signed. Authentication repeats
            // signature verification and validates the complete ordered rank
            // set before any payload byte is materialized, so an unknown or
            // incoherent rank set is never mapped to rank 0.
            crate::rank::verify_rank(&metadata, publisher_public_key, rank)?;
            p2.authenticate(publisher_public_key)?;
            // Payload-2 tuning references are refused against the selected
            // rank's own graph/buffer declarations.
            p2.preflight_for_rank(rank as u32)?;
            crate::content::verify(self, &metadata, publisher_public_key)?;
            return Ok(());
        }
        // Formats 4 and 6 keep their existing order: signature groups, then
        // the payload-2 tuning preflight (a no-op), then stored-data digests.
        crate::rank::verify_rank(&metadata, publisher_public_key, rank)?;
        metadata.preflight()?;
        self.verify_payload()?;
        // A declared content identity is recomputed and compared here, before
        // any plan, CUDA context or mapping. Legacy packages without one stay
        // valid; a present-but-wrong id is fatal. Payload format 2 reaches
        // this through its own authenticated carrier (`PackageBody.publisher.f13`).
        crate::content::verify(self, &metadata, publisher_public_key)?;
        Ok(())
    }

    /// Verify every rank record and the package-wide payload/content checks.
    ///
    /// [`Package::verify_serving`] verifies rank 0's membership record; this
    /// variant requires a record for every declared rank. It exists for a
    /// preflight that runs all ranks in one process; a serving process should
    /// still use [`Package::verify_serving_rank`] for its own rank.
    pub fn verify_serving_all_ranks(&mut self, publisher_public_key: &[u8; 32]) -> Result<usize> {
        let raw = self.manifest_raw.clone();
        let metadata = self.metadata_of(&raw)?;
        let degree = match metadata.as_payload2() {
            Some(p2) => p2.world(),
            None => metadata.ranks(),
        };
        if degree == 0 {
            return Err(Error::Manifest("package has no rank record".into()));
        }
        if let Some(p2) = metadata.as_payload2() {
            // Authentication verifies every signature, parent commitment and
            // the complete ordered rank set before materialization; then each
            // rank's own execution preflight runs.
            p2.authenticate(publisher_public_key)?;
            for rank in 0..degree {
                crate::rank::verify_rank(&metadata, publisher_public_key, rank)?;
                p2.preflight_for_rank(rank as u32)?;
            }
            crate::content::verify(self, &metadata, publisher_public_key)?;
            return Ok(degree);
        }
        for rank in 0..degree {
            crate::rank::verify_rank(&metadata, publisher_public_key, rank)?;
        }
        metadata.preflight()?;
        self.verify_payload()?;
        crate::content::verify(self, &metadata, publisher_public_key)?;
        Ok(degree)
    }

    /// Recompute and compare the declared `content_id`, if this package has
    /// one. The signed carrier is re-verified before a match is reported.
    pub fn verify_content(
        &mut self,
        publisher_public_key: &[u8; 32],
    ) -> Result<crate::ContentVerification> {
        let raw = self.manifest_raw.clone();
        let metadata = self.metadata_of(&raw)?;
        crate::content::verify(self, &metadata, publisher_public_key)
    }

    /// Require named assets before any device is opened. The declaration is
    /// read from the signed asset table only (format 4 `Info.blobs`, format 6
    /// `ModelIndex.assets`); each required asset's bytes are then read and
    /// digest-checked, so a corrupt required asset is also refused here.
    pub fn require_assets(&mut self, names: &[&str]) -> Result<()> {
        let raw = self.manifest_raw.clone();
        let metadata = self.metadata_of(&raw)?;
        let declared = metadata.asset_names()?;
        for name in names {
            if !declared.iter().any(|declared| declared == name) {
                return Err(Error::Container(format!(
                    "the package declares no required asset {name:?}"
                )));
            }
        }
        for name in names {
            self.read_asset(name)?;
        }
        Ok(())
    }

    /// Fetch and decode a graph by its manifest name (`decode1`).
    pub fn graph(
        &mut self,
        metadata: &Metadata<'_>,
        publisher_key: &[u8; 32],
        namespace: &str,
        name: &str,
    ) -> Result<Graph> {
        let dir = metadata.directory()?;
        let row = dir
            .graph(name)
            .ok_or_else(|| Error::Graph(format!("no graph named {name}")))?;
        let f = dir
            .file(&row.file)
            .ok_or_else(|| Error::Graph(format!("graph {} has no file row", row.file)))?;
        let plain = self.read_graph_blob(metadata, publisher_key, namespace, &dir, f)?;
        Graph::parse(&plain)
    }

    /// Check the rank membership of a rank whose package is already admitted.
    ///
    /// `graph_for_rank` used to call `verify_serving_rank`, and for a payload-2
    /// package that method runs `Payload2::authenticate`: the complete
    /// streaming byte pass. Fast admission has already proved every signed
    /// body and the signed structure, and the deferred pass owns the byte
    /// hash. Calling the full pass from the first graph build blocked the
    /// request behind that deferred pass (the observed first-request stall).
    /// An admitted package therefore pays only the cheap rank-membership and
    /// tuned-binding checks here. An unadmitted package keeps the full audit.
    fn ensure_rank_readable(
        &mut self,
        metadata: &Metadata<'_>,
        publisher_key: &[u8; 32],
        rank: crate::rank::RankId,
    ) -> Result<()> {
        if let Some(p2) = metadata.as_payload2() {
            if p2.is_authenticated() {
                crate::rank::verify_rank(metadata, publisher_key, rank)?;
                p2.preflight_for_rank(rank as u32)?;
                return Ok(());
            }
        }
        self.verify_serving_rank(publisher_key, rank)
    }

    /// Read one rank's graph blob without parsing it.
    ///
    /// The selected rank's **own** signed directory supplies the graph row and
    /// file table. Rank `r > 0` is never redirected to rank 0's graph rows: the
    /// rank's membership is checked before this method reads any payload or
    /// resource byte; a package that was not fast-admitted still gets the full
    /// [`Package::verify_serving_rank`] audit, then
    /// [`Metadata::directory_for_rank`] selects the rank-local directory. A
    /// rank outside the package is refused by id.
    ///
    /// The blob is returned unparsed so a caller can use the signed graph name
    /// even when a package (for example the ABI5 test fixtures) ships
    /// placeholder bytes. Parsing belongs to
    /// [`crate::rank::graph::RankGraph::parse`] or
    /// [`crate::rank::graph::lower_graph`], whose errors carry rank and graph.
    pub fn graph_for_rank(
        &mut self,
        metadata: &Metadata<'_>,
        publisher_key: &[u8; 32],
        namespace: &str,
        rank: crate::rank::RankId,
        name: &str,
    ) -> Result<crate::rank::graph::RankGraph> {
        self.ensure_rank_readable(metadata, publisher_key, rank)?;
        let directory = metadata.directory_for_rank(rank)?;
        let row = directory
            .graph(name)
            .cloned()
            .ok_or_else(|| Error::Graph(format!("rank {rank} has no graph named {name}")))?;
        let file = directory.file(&row.file).cloned().ok_or_else(|| {
            Error::Graph(format!("rank {rank} graph {} has no file row", row.file))
        })?;
        let bytes = self.read_graph_blob(metadata, publisher_key, namespace, &directory, &file)?;
        let binding = rank_graph_bindings(metadata, rank)?.and_then(|bindings| {
            bindings
                .into_iter()
                .find(|binding| binding.name == row.name)
        });
        Ok(crate::rank::graph::RankGraph {
            rank,
            name: row.name.clone(),
            row,
            binding,
            bytes,
        })
    }

    /// Read every graph in the selected rank's signed directory, unparsed.
    ///
    /// Authentication runs once, before the first graph byte is read. The
    /// returned vector is in the rank directory's signed order. For an ABI5
    /// payload the graph set is checked against the rank's `RankBody.graphs`
    /// bindings and speculative ladder (including ABI6 packed names) before the
    /// vector is returned; a mismatch is a typed
    /// [`crate::rank::RankGraphError`]. Format-4/6 graphs run the same duplicate
    /// and speculative-name checks without an ABI5 binding table.
    pub fn graphs_for_rank(
        &mut self,
        metadata: &Metadata<'_>,
        publisher_key: &[u8; 32],
        namespace: &str,
        rank: crate::rank::RankId,
    ) -> Result<Vec<crate::rank::graph::RankGraph>> {
        self.ensure_rank_readable(metadata, publisher_key, rank)?;
        let directory = metadata.directory_for_rank(rank)?;
        let bindings = rank_graph_bindings(metadata, rank)?;
        let speculation = rank_speculation(metadata, rank)?;
        let mut cache: HashMap<(u64, u64), Vec<u8>> = HashMap::new();
        let mut graphs = Vec::with_capacity(directory.graphs.len());
        for row in &directory.graphs {
            let file = directory.file(&row.file).cloned().ok_or_else(|| {
                Error::Graph(format!("rank {rank} graph {} has no file row", row.file))
            })?;
            let key = (file.offset, file.size);
            let bytes = match cache.get(&key) {
                Some(bytes) => bytes.clone(),
                None => {
                    let bytes = self.read_graph_blob(
                        metadata,
                        publisher_key,
                        namespace,
                        &directory,
                        &file,
                    )?;
                    cache.insert(key, bytes.clone());
                    bytes
                }
            };
            let binding = bindings
                .as_ref()
                .and_then(|bindings| bindings.iter().find(|binding| binding.name == row.name))
                .cloned();
            graphs.push(crate::rank::graph::RankGraph {
                rank,
                name: row.name.clone(),
                row: row.clone(),
                binding,
                bytes,
            });
        }
        crate::rank::graph::validate_graph_set(
            rank,
            &graphs,
            bindings.as_deref(),
            speculation.as_ref(),
        )
        .map_err(|error| Error::Graph(error.to_string()))?;
        Ok(graphs)
    }

    /// Read one graph file through the authenticated carrier path.
    fn read_graph_blob(
        &mut self,
        metadata: &Metadata<'_>,
        publisher_key: &[u8; 32],
        namespace: &str,
        directory: &Directory,
        file: &crate::manifest::FileRow,
    ) -> Result<Vec<u8>> {
        match metadata {
            Metadata::V4(man) => {
                let t3 = directory
                    .table3
                    .iter()
                    .find(|r| r.offset == file.offset)
                    .ok_or_else(|| {
                        Error::Graph(format!("graph file {} is not in table 3", file.name))
                    })?;
                self.decrypt_resource(man, publisher_key, namespace, t3)
            }
            Metadata::V6(_) => self.read_resource(metadata, file.offset, file.size),
            Metadata::P2(_) => self.read_payload(file.offset, file.size),
        }
    }
}

/// The selected rank's signed ABI5 graph bindings, when the carrier carries
/// them. Formats 4/6 have no `RankBody.graphs` table and return `None`.
fn rank_graph_bindings(
    metadata: &Metadata<'_>,
    rank: crate::rank::RankId,
) -> Result<Option<Vec<crate::payload2::RankGraphBinding>>> {
    let Some(p2) = metadata.as_payload2() else {
        return Ok(None);
    };
    let rank = u32::try_from(rank).map_err(|_| {
        Error::Manifest(format!(
            "rank {rank} is outside the payload-2 rank id space"
        ))
    })?;
    Ok(Some(p2.rank_view(rank)?.graphs.clone()))
}

/// The selected rank's signed ABI5 speculative declaration, when present.
fn rank_speculation(
    metadata: &Metadata<'_>,
    rank: crate::rank::RankId,
) -> Result<Option<crate::payload2::RankSpeculationBinding>> {
    let Some(p2) = metadata.as_payload2() else {
        return Ok(None);
    };
    let rank = u32::try_from(rank).map_err(|_| {
        Error::Manifest(format!(
            "rank {rank} is outside the payload-2 rank id space"
        ))
    })?;
    Ok(p2.rank_view(rank)?.speculation.clone())
}

/// Index over the file table and the allocation extents.
#[derive(Debug, Clone, Default)]
pub struct PayloadIndex {
    files: HashMap<String, (u64, u64)>,
    /// VA → (device name, size)
    va: Vec<(u64, u64, String)>,
}

impl PayloadIndex {
    pub fn from_directory(dir: &Directory) -> Self {
        Self::from_directory_sized(dir, &[])
    }

    /// As [`Self::from_directory`], with extents the scheduler (not the
    /// directory) owns.
    ///
    /// A payload-2 rank declares its runtime-sized planes (`layer2.latent_page`,
    /// `continuations`) at `size = size2 = 0`; the rank schedule carries the
    /// mapped extent. Resolving a graph argument inside such a plane therefore
    /// needs the schedule's extent, or every KV/snapshot pointer is
    /// "unresolved" and no rank-local graph can be lowered.
    pub fn from_directory_sized(dir: &Directory, extents: &[(String, u64)]) -> Self {
        let files = dir
            .files
            .iter()
            .map(|f| (f.name.clone(), (f.offset, f.size)))
            .collect();
        let mut sized: HashMap<&str, u64> = HashMap::new();
        for (name, bytes) in extents {
            let entry = sized.entry(name.as_str()).or_insert(0);
            *entry = (*entry).max(*bytes);
        }
        let mut va: Vec<(u64, u64, String)> = dir
            .devices
            .iter()
            .filter(|d| d.va != 0)
            .map(|d| {
                let scheduled = sized.get(d.name.as_str()).copied().unwrap_or(0);
                (d.va, d.size.max(d.size2).max(scheduled), d.name.clone())
            })
            .collect();
        va.sort_by_key(|x| x.0);
        PayloadIndex { files, va }
    }

    pub fn file(&self, name: &str) -> Option<(u64, u64)> {
        self.files.get(name).copied()
    }

    pub fn files(&self) -> impl Iterator<Item = (&String, &(u64, u64))> {
        self.files.iter()
    }

    /// Attribute a device address to the allocation containing it.
    pub fn resolve_va(&self, addr: u64) -> Option<(&str, u64)> {
        let i = self.va.partition_point(|e| e.0 <= addr);
        if i == 0 {
            return None;
        }
        let (base, size, name) = &self.va[i - 1];
        if addr < base + size {
            Some((name.as_str(), addr - base))
        } else {
            None
        }
    }

    /// Sum of stored bytes over all file-table entries.
    pub fn stored_bytes(&self) -> u64 {
        self.files.values().map(|(_, s)| *s).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pb::{put_bytes, put_msg, put_str, put_u64};
    use sha2::Digest;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn digest(bytes: &[u8]) -> [u8; 32] {
        sha2::Sha256::digest(bytes).into()
    }

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("ember-assets-{}-{n}", std::process::id()));
            std::fs::create_dir_all(&path).unwrap();
            TempDir(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn asset(name: &str, offset: u64, size: u64, sha: &[u8; 32]) -> Vec<u8> {
        let mut span = Vec::new();
        put_u64(&mut span, 1, offset);
        put_u64(&mut span, 2, size);
        let mut record = Vec::new();
        put_str(&mut record, 1, name);
        put_msg(&mut record, 2, &span);
        put_str(&mut record, 3, &hex::encode(sha));
        record
    }

    fn row(offset: u64, size: u64, sha: &[u8; 32]) -> Vec<u8> {
        let mut row = Vec::new();
        put_u64(&mut row, 1, offset);
        put_u64(&mut row, 2, size);
        put_u64(&mut row, 3, size);
        put_bytes(&mut row, 4, sha);
        row
    }

    fn manifest(assets: &[Vec<u8>], rows: &[Vec<u8>]) -> Vec<u8> {
        let mut sec1 = Vec::new();
        let mut info = Vec::new();
        put_u64(&mut info, 1, 1);
        for record in assets {
            put_msg(&mut info, 5, record);
        }
        put_msg(&mut sec1, 1, &info);

        let mut sec2 = Vec::new();
        for record in rows {
            put_msg(&mut sec2, 1, record);
        }

        let mut man = Vec::new();
        put_u64(&mut man, 1, 4);
        put_bytes(&mut man, 2, &[0x11; 32]);
        put_bytes(&mut man, 3, &[0x22; 32]);
        for (id, payload) in [(1u64, &sec1), (2, &sec2), (3, &vec![]), (4, &vec![])] {
            let mut rec = Vec::new();
            put_u64(&mut rec, 1, id);
            put_bytes(&mut rec, 2, payload);
            put_msg(&mut man, 4, &rec);
        }
        man
    }

    fn container(payload: &[u8], manifest: &[u8]) -> Vec<u8> {
        let header = serde_json::json!({
            "__metadata__": {"format": "flare"},
            "flare.payload": {
                "dtype": "U8",
                "shape": [payload.len()],
                "data_offsets": [0, payload.len()],
            },
            "flare.metadata": {
                "dtype": "U8",
                "shape": [manifest.len()],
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

    fn open(payload: &[u8], manifest: &[u8]) -> (TempDir, Package) {
        let dir = TempDir::new();
        let path = dir.path().join("pkg.safetensors");
        std::fs::write(&path, container(payload, manifest)).unwrap();
        let package = Package::open(&path).unwrap();
        (dir, package)
    }

    #[test]
    fn a_directory_opens_its_model_safetensors_primary() {
        let dir = TempDir::new();
        let primary = dir.path().join("model.safetensors");
        let manifest = manifest(&[], &[]);
        std::fs::write(&primary, container(&[1, 2, 3, 4], &manifest)).unwrap();

        let package = Package::open(dir.path()).unwrap();

        assert_eq!(package.path, primary);
        assert_eq!(package.manifest_raw, manifest);
    }

    fn companion(path: &Path, data: &[u8]) {
        let header = serde_json::json!({
            "__metadata__": {"format": "flare-data"},
            "flare.payload": {
                "dtype": "U8",
                "shape": [data.len()],
                "data_offsets": [0, data.len()],
            },
        });
        let header = serde_json::to_vec(&header).unwrap();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(data);
        std::fs::write(path, bytes).unwrap();
    }

    fn archive(manifest: &[u8], declared: u64, companion_bytes: &[u8]) -> (TempDir, Package) {
        let dir = TempDir::new();
        let layout = serde_json::json!({
            "version": 1,
            "files": {"": [[declared, "part.safetensors"]]},
        });
        let layout = serde_json::to_vec(&layout).unwrap();
        let header = serde_json::json!({
            "__metadata__": {"format": "flare"},
            "flare.payload": {"dtype": "U8", "shape": [0], "data_offsets": [0, 0]},
            "flare.metadata": {
                "dtype": "U8",
                "shape": [manifest.len()],
                "data_offsets": [0, manifest.len()],
            },
            "flare.layout": {
                "dtype": "U8",
                "shape": [layout.len()],
                "data_offsets": [manifest.len(), manifest.len() + layout.len()],
            },
        });
        let header = serde_json::to_vec(&header).unwrap();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(manifest);
        bytes.extend_from_slice(&layout);
        let path = dir.path().join("pkg.safetensors");
        std::fs::write(&path, bytes).unwrap();
        companion(&dir.path().join("part.safetensors"), companion_bytes);
        let package = Package::open(&path).unwrap();
        (dir, package)
    }

    #[test]
    fn reads_a_valid_asset_and_verifies_its_digest() {
        let payload = b"0123456789";
        let sha = digest(b"23456");
        let (_dir, mut package) = open(
            payload,
            &manifest(&[asset("tokenizer", 2, 5, &sha)], &[row(2, 5, &sha)]),
        );
        assert_eq!(package.payload_len().unwrap(), 10);
        assert_eq!(package.assets().unwrap().len(), 1);
        assert_eq!(package.asset("tokenizer").unwrap().offset, 2);
        assert_eq!(package.read_asset("tokenizer").unwrap(), b"23456");
        assert_eq!(package.read_blob("tokenizer").unwrap(), b"23456");
        package.validate_assets().unwrap();
        package.verify_assets().unwrap();
    }

    #[test]
    fn reads_multiple_assets() {
        let payload = b"AAAABBBB";
        let (a, b) = (digest(b"AAAA"), digest(b"BBBB"));
        let (_dir, mut package) = open(
            payload,
            &manifest(
                &[
                    asset("tokenizer", 0, 4, &a),
                    asset("chat_template", 4, 4, &b),
                ],
                &[row(0, 4, &a), row(4, 4, &b)],
            ),
        );
        assert_eq!(package.assets().unwrap().len(), 2);
        assert_eq!(package.read_asset("tokenizer").unwrap(), b"AAAA");
        assert_eq!(package.read_asset("chat_template").unwrap(), b"BBBB");
    }

    #[test]
    fn out_of_bounds_asset_is_rejected() {
        let payload = b"0123456789";
        let sha = digest(b"23456");
        let (_dir, mut package) = open(
            payload,
            &manifest(&[asset("tokenizer", 8, 5, &sha)], &[row(8, 5, &sha)]),
        );
        let err = package.validate_assets().unwrap_err().to_string();
        assert!(err.contains("ends at 13 B"), "{err}");
        let err = package.read_asset("tokenizer").unwrap_err().to_string();
        assert!(err.contains("ends at 13 B"), "{err}");
    }

    #[test]
    fn overflowing_asset_span_is_rejected_at_manifest_join() {
        let sha = digest(b"x");
        let (_dir, mut package) = open(
            b"0123456789",
            &manifest(
                &[asset("tokenizer", u64::MAX, 2, &sha)],
                &[row(u64::MAX, 2, &sha)],
            ),
        );
        // Overflow is a manifest-record error, so both the metadata view and
        // the read path fail here, before the payload-length guard is reached.
        let err = package.assets().unwrap_err().to_string();
        assert!(err.contains("overflows u64"), "{err}");
        let err = package.read_asset("tokenizer").unwrap_err().to_string();
        assert!(err.contains("overflows u64"), "{err}");
    }

    #[test]
    fn bad_digest_is_rejected_instead_of_returning_bytes() {
        let payload = b"hello";
        let wrong = digest(b"other");
        let (_dir, mut package) = open(
            payload,
            &manifest(&[asset("tokenizer", 0, 5, &wrong)], &[row(0, 5, &wrong)]),
        );
        // The manifest is internally consistent; only the payload disagrees.
        package.validate_assets().unwrap();
        let err = package.read_asset("tokenizer").unwrap_err().to_string();
        assert!(err.contains("sha256 mismatch"), "{err}");
        assert!(err.contains(&hex::encode(digest(b"hello"))), "{err}");
        assert!(package.verify_assets().is_err());
    }

    #[test]
    fn package_without_assets_reads_no_bytes() {
        let (_dir, mut package) = open(b"weights", &manifest(&[], &[]));
        assert!(package.assets().unwrap().is_empty());
        package.validate_assets().unwrap();
        let err = package.read_asset("tokenizer").unwrap_err().to_string();
        assert!(err.contains("no asset tokenizer"), "{err}");
    }

    #[test]
    fn asset_in_an_archive_companion_is_read_logically() {
        let payload = b"the-logical-payload";
        let sha = digest(b"logical");
        let man = manifest(&[asset("tokenizer", 4, 7, &sha)], &[row(4, 7, &sha)]);
        let (_dir, mut package) = archive(&man, payload.len() as u64, payload);
        assert_eq!(package.payload_len().unwrap(), payload.len() as u64);
        assert_eq!(package.read_asset("tokenizer").unwrap(), b"logical");
    }

    #[test]
    fn short_archive_companion_is_rejected() {
        let sha = digest(b"logical");
        let man = manifest(&[asset("tokenizer", 4, 7, &sha)], &[row(4, 7, &sha)]);
        // The layout claims 20 bytes; the companion holds 11. The span itself
        // is inside the declared logical payload, so only the actual read can
        // discover the truncation.
        let (_dir, mut package) = archive(&man, 20, b"the-logical");
        let err = package.read_asset("tokenizer").unwrap_err().to_string();
        assert!(err.contains("holds 11 bytes"), "{err}");
    }
}

#[cfg(test)]
mod format6_package_tests {
    use super::*;
    use crate::format6::tests::{build, Opts};

    fn container_bytes(payload: &[u8], manifest: &[u8]) -> Vec<u8> {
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

    fn write_package(dir: &Path, payload: &[u8], envelope: &[u8]) -> PathBuf {
        let path = dir.join("pkg6.safetensors");
        std::fs::write(&path, container_bytes(payload, envelope)).unwrap();
        path
    }

    fn temp_dir() -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ember-v6-{}-{}", std::process::id(), {
            use std::sync::atomic::{AtomicUsize, Ordering};
            static N: AtomicUsize = AtomicUsize::new(0);
            N.fetch_add(1, Ordering::Relaxed)
        }));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_format6_package_round_trips_through_the_facade() {
        let dir = temp_dir();
        let f = build(Opts::default());
        let path = write_package(&dir, &f.payload, &f.envelope);
        let mut pkg = Package::open(&path).unwrap();

        let meta = pkg.metadata().unwrap();
        assert!(meta.as_format6().is_some());
        assert_eq!(meta.version(), 6);
        assert_eq!(meta.hash_a(), [0x42u8; 32]);

        let key = f.signing.verifying_key().to_bytes();
        assert_eq!(pkg.verify_signatures(&key).unwrap(), 4);
        pkg.verify_payload().unwrap();

        // Assets read through the signed catalog; executables through the
        // chunk digests and the zstd decoder.
        assert_eq!(pkg.read_asset("tokenizer").unwrap(), f.asset);
        let exe_stored = {
            let meta = pkg.metadata().unwrap();
            let f6 = meta.as_format6().unwrap();
            f6.resources[&f.exe_offsets[0]].1.stored_bytes
        };
        // The documented caller pattern: parse from the owned copy so the
        // read below can take `&mut pkg`.
        let raw = pkg.manifest_raw.clone();
        let meta = Metadata::parse(&raw, pkg.payload_len().unwrap()).unwrap();
        assert_eq!(
            pkg.read_resource(&meta, f.exe_offsets[0], exe_stored)
                .unwrap(),
            f.graph_plain
        );

        // The directory view is the rank-0 bundle: the graph row resolves and
        // the facts carry the contract's model id.
        let dir_view = meta.directory().unwrap();
        assert_eq!(dir_view.graph("decode1").unwrap().file, "graph.bin");
        assert_eq!(
            meta.facts().unwrap().info.base.unwrap().id,
            "test/tiny-model"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_flipped_payload_byte_in_a_real_container_fails_closed() {
        let dir = temp_dir();
        let f = build(Opts::default());
        let mut payload = f.payload.clone();
        payload[f.exe_offsets[0] as usize + 5] ^= 0xff;
        let path = write_package(&dir, &payload, &f.envelope);
        let mut pkg = Package::open(&path).unwrap();
        let err = pkg.verify_payload().unwrap_err().to_string();
        assert!(err.contains("stored chunk 0 digest mismatch"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_truncated_container_names_the_metadata_tensor() {
        let dir = temp_dir();
        let f = build(Opts::default());
        let mut bytes = container_bytes(&f.payload, &f.envelope);
        bytes.truncate(bytes.len() - 16);
        let path = dir.join("pkg6-truncated.safetensors");
        std::fs::write(&path, &bytes).unwrap();
        let err = Package::open(&path)
            .err()
            .expect("truncated opens must fail")
            .to_string();
        assert!(err.contains("truncated package"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn metadata_dispatch_keeps_format4_on_its_own_path() {
        // The gb202 fixture is a real format-4 manifest: the facade must send
        // it down the unchanged v4 arm, where its own tests already parse it.
        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
        let raw = std::fs::read(format!("{base}/gb202-manifest.bin")).unwrap();
        let meta = Metadata::parse(&raw, u64::MAX).unwrap();
        assert!(meta.as_manifest().is_some());
        assert!(meta.as_format6().is_none());
        assert_eq!(meta.version(), 4);
        // and the fixture's real id:
        let man = Manifest::parse(&raw).unwrap();
        assert_eq!(meta.hash_a(), man.hash_a);
        assert_eq!(meta.hash_b(), man.hash_b);
        assert_eq!(
            meta.directory().unwrap().graphs.len(),
            man.directory().unwrap().graphs.len()
        );
    }

    // The serving-path verification entry: `serve`/`infer`
    // call `verify_serving` before any plan, CUDA context or session exists.
    // The matrix here is the format-6 half; the CLI seam in ember-cli proves
    // the ordering with signed format-4 fixtures.

    #[test]
    fn a_valid_format6_package_verifies_for_serving() {
        let dir = temp_dir();
        let f = build(Opts::default());
        let path = write_package(&dir, &f.payload, &f.envelope);
        let mut pkg = Package::open(&path).unwrap();
        pkg.verify_serving(&f.signing.verifying_key().to_bytes())
            .unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn serving_verification_selects_rank_one_and_requires_every_rank() {
        let dir = temp_dir();
        let f = crate::format6::tests::build_two_rank();
        let path = write_package(&dir, &f.payload, &f.envelope);
        let key = f.signing.verifying_key().to_bytes();
        let mut pkg = Package::open(&path).unwrap();
        pkg.verify_serving_rank(&key, 0).unwrap();
        pkg.verify_serving_rank(&key, 1).unwrap();
        let err = pkg.verify_serving_rank(&key, 2).unwrap_err().to_string();
        assert!(err.contains("no signed rank group covers rank 2"), "{err}");
        assert_eq!(pkg.verify_serving_all_ranks(&key).unwrap(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn serving_verification_refuses_a_foreign_publisher() {
        let dir = temp_dir();
        let f = build(Opts::default());
        let path = write_package(&dir, &f.payload, &f.envelope);
        let mut pkg = Package::open(&path).unwrap();
        let stranger = ed25519_dalek::SigningKey::from_bytes(&[77u8; 32])
            .verifying_key()
            .to_bytes();
        let err = pkg.verify_serving(&stranger).unwrap_err().to_string();
        assert!(err.contains("does not sign this package"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn serving_verification_refuses_tampered_stored_data() {
        // The weights are stored data: flipping one byte inside them must
        // refuse serving, not surface later during upload.
        let dir = temp_dir();
        let f = build(Opts::default());
        let mut payload = f.payload.clone();
        payload[100] ^= 0xff;
        let path = write_package(&dir, &payload, &f.envelope);
        let mut pkg = Package::open(&path).unwrap();
        let err = pkg
            .verify_serving(&f.signing.verifying_key().to_bytes())
            .unwrap_err()
            .to_string();
        assert!(err.contains("stored-data digest mismatch"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
