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
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Upper bound on concurrently open `flare-data` companion handles inside one
/// [`Package`]. Keeps scattered archive reads from re-opening the hot working
/// set on every call while staying far below the default 1024-FD process limit.
const MAX_OPEN_COMPANIONS: usize = 32;

/// Small LRU cache of open companion file handles.
#[derive(Default)]
struct CompanionHandles {
    entries: Vec<(String, File)>,
}

impl CompanionHandles {
    fn insert(&mut self, name: &str, file: File) {
        if let Some(pos) = self.entries.iter().position(|(k, _)| k == name) {
            self.entries[pos].1 = file;
            let last = self.entries.len() - 1;
            if pos != last {
                let item = self.entries.remove(pos);
                self.entries.push(item);
            }
            return;
        }
        if self.entries.len() >= MAX_OPEN_COMPANIONS {
            self.entries.remove(0);
        }
        self.entries.push((name.to_owned(), file));
    }

    fn get_or_open(&mut self, dir: &Path, name: &str) -> Result<&mut File> {
        if let Some(pos) = self.entries.iter().position(|(k, _)| k == name) {
            let last = self.entries.len() - 1;
            if pos + 8 < self.entries.len() {
                let item = self.entries.remove(pos);
                self.entries.push(item);
                return Ok(&mut self.entries[last].1);
            }
            return Ok(&mut self.entries[pos].1);
        }
        let file = File::open(dir.join(name))
            .map_err(|e| Error::Container(format!("companion {name}: {e}")))?;
        if self.entries.len() >= MAX_OPEN_COMPANIONS {
            self.entries.remove(0);
        }
        self.entries.push((name.to_owned(), file));
        Ok(&mut self.entries.last_mut().expect("just pushed").1)
    }
}

#[inline]
fn read_exact_at_offset(file: &mut File, offset: u64, dst: &mut [u8]) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        file.read_exact_at(dst, offset)
    }
    #[cfg(not(unix))]
    {
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(dst)
    }
}

/// Precomputed cumulative end-offsets for one logical archive file.
#[derive(Debug, Clone)]
struct ArchiveFileIndex {
    /// Total logical length, or `None` if summing part sizes overflowed `u64`.
    total: Option<u64>,
    /// Cumulative end-offset of each part (empty if summing overflowed `u64`).
    part_ends: Vec<u64>,
}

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
/// `{ "version": 1, "files": { "<name>": [[size, "<blob>"], ...] } }`. A blob entry
/// with an empty name is that many zero bytes. This is the format
/// `heliopause/src/export/archive.rs` writes (`Layout`), and the reason a package can
/// be 900 KB on disk with 22 GiB of companions behind it.
#[derive(Debug, Clone)]
pub struct Archive {
    /// Logical file name ("" is the payload) -> its ordered parts.
    files: std::collections::BTreeMap<String, Vec<(u64, String)>>,
    /// Precomputed per-file total length and cumulative part end-offsets for
    /// O(log P) random reads without scanning all preceding parts.
    index: HashMap<String, ArchiveFileIndex>,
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
        for parts in raw.files.values() {
            for (_, blob_name) in parts {
                if !safe_companion_blob_name(blob_name) {
                    return Err(Error::Container(format!(
                        "archive layout companion name {blob_name:?} escapes the package directory"
                    )));
                }
            }
        }
        let mut index = HashMap::with_capacity(raw.files.len());
        for (name, parts) in &raw.files {
            let mut total = Some(0u64);
            let mut part_ends = Vec::with_capacity(parts.len());
            let mut cursor = 0u64;
            for (nbytes, _) in parts {
                match cursor.checked_add(*nbytes) {
                    Some(next) => {
                        cursor = next;
                        part_ends.push(next);
                    }
                    None => {
                        total = None;
                        part_ends.clear();
                        break;
                    }
                }
            }
            if total.is_some() {
                total = Some(cursor);
            }
            index.insert(name.clone(), ArchiveFileIndex { total, part_ends });
        }
        Ok(Self {
            files: raw.files,
            index,
        })
    }

    /// Total logical length of a named file.
    pub fn logical_len(&self, name: &str) -> Option<u64> {
        self.index.get(name).and_then(|entry| entry.total)
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.files.keys()
    }
}

/// A `flare.layout` companion name is a single file in the primary package's
/// directory, or the empty string for a zero-filled span. Refuse absolute
/// paths, parent/current-directory components and separators so a layout
/// cannot make `CompanionHandles`/`blob_cached` open a file outside the
/// package directory.
fn safe_companion_blob_name(name: &str) -> bool {
    if name.is_empty() {
        return true;
    }
    if name.contains('/') || name.contains('\\') || name.contains('\0') {
        return false;
    }
    let mut components = Path::new(name).components();
    matches!(
        (components.next(), components.next()),
        (Some(std::path::Component::Normal(_)), None)
    )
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

    /// The signed [`crate::ParallelismContract`] declared in the package's
    /// preparation manifest (Format-6 `ModelIndex.f12` / Payload-2
    /// `DeploymentBody.f10`), defaulting to TP on legacy packages.
    pub fn parallelism(&self) -> Result<crate::ParallelismContract> {
        match self {
            Metadata::V4(m) => Ok(crate::ParallelismContract::tp_default(m.ranks())),
            Metadata::V6(f) => f.parallelism(),
            Metadata::P2(p) => Ok(p.parallelism),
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
    /// bindings. A referenced producer passes here: `serve` runs it, and every
    /// other launcher calls [`Metadata::refuse_startup_tuning`].
    pub fn preflight(&self) -> Result<()> {
        match self {
            Metadata::P2(p) => p.preflight(),
            Metadata::V4(_) | Metadata::V6(_) => Ok(()),
        }
    }

    /// Refuse a non-serving boot of a package whose serving graphs reference
    /// a startup tuning producer (see
    /// [`crate::payload2::Payload2::refuse_startup_tuning`]).
    /// Formats 4 and 6 have no tuning catalog.
    pub fn refuse_startup_tuning(&self, rank: usize) -> Result<()> {
        match self {
            Metadata::P2(p) => p.refuse_startup_tuning(rank as u32),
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
    /// Companion geometry, filled on first use.
    blobs: HashMap<String, Blob>,
    /// Bounded LRU cache of open companion handles (at most
    /// [`MAX_OPEN_COMPANIONS`], far below the 1024-FD process limit).
    companions: CompanionHandles,
    /// Cached `(abs_offset, byte_len)` of the primary's `flare.payload` tensor.
    payload_extent: Option<(u64, u64)>,
    /// The synthetic payload image of a payload-format-2 package, opened
    /// lazily on the first authenticated read (not in the reference-counted
    /// metadata) so payload reads need no lock. The image materializes range
    /// by range after authentication (`Payload2::ensure_range`); this handle
    /// is opened after the first range is covered and keeps addressing the
    /// same inode because lazy materialization never renames the file.
    p2_file: Option<File>,
    payload2: Option<Arc<Payload2>>,
    serving_envelope: Option<Arc<crate::payload2::ServingEnvelope>>,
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
        let payload_extent = layout.tensor_abs("flare.payload");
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
                companions: CompanionHandles::default(),
                payload_extent,
                p2_file: None,
                payload2: Some(payload2),
                serving_envelope: None,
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
            companions: CompanionHandles::default(),
            payload_extent,
            p2_file: None,
            payload2: None,
            serving_envelope: None,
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
        let payload_extent = layout.tensor_abs("flare.payload");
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
            companions: CompanionHandles::default(),
            payload_extent,
            p2_file: None,
            payload2: Some(payload2),
            serving_envelope: None,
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

    /// A companion's geometry, read once from its header. Keeps the opened file
    /// handle in the bounded LRU cache so the immediately following read avoids
    /// a second `open(2)`.
    fn blob_cached(
        dir: &Path,
        blobs: &mut HashMap<String, Blob>,
        companions: &mut CompanionHandles,
        name: &str,
    ) -> Result<Blob> {
        if let Some(b) = blobs.get(name) {
            return Ok(*b);
        }
        let mut f = File::open(dir.join(name))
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
        blobs.insert(name.to_owned(), blob);
        companions.insert(name, f);
        Ok(blob)
    }

    /// Read `length` bytes of a logical file at `offset`, across as many companions as
    /// the range spans. Uses precomputed cumulative part offsets (`O(log P)`) and
    /// the bounded companion handle cache (`pread` on Unix) with zero per-read
    /// heap allocations on warm handles.
    fn read_logical(&mut self, name: &str, offset: u64, out: &mut [u8]) -> Result<()> {
        let end = offset
            .checked_add(out.len() as u64)
            .ok_or_else(|| Error::Container("logical range overflow".into()))?;
        let archive = self
            .archive
            .as_ref()
            .ok_or_else(|| Error::Container("not an archive package".into()))?;
        let parts = archive
            .files
            .get(name)
            .ok_or_else(|| Error::Container(format!("archive has no file {name:?}")))?;
        let (start_idx, mut cursor) = match archive.index.get(name) {
            Some(entry) if entry.part_ends.len() == parts.len() => {
                let i = entry.part_ends.partition_point(|&stop| stop <= offset);
                let c = if i == 0 { 0 } else { entry.part_ends[i - 1] };
                (i, c)
            }
            _ => (0, 0),
        };
        if out.is_empty() {
            return Ok(());
        }
        let dir = self.path.parent().unwrap_or_else(|| Path::new("."));
        let blobs = &mut self.blobs;
        let companions = &mut self.companions;
        let mut written = 0usize;
        for &(size, ref blob_name) in &parts[start_idx..] {
            let stop = cursor + size;
            if cursor < end && offset < stop {
                let first = offset.max(cursor);
                let count = (end.min(stop) - first) as usize;
                let dst = &mut out[written..written + count];
                if blob_name.is_empty() {
                    dst.fill(0);
                } else {
                    let local = first - cursor;
                    let b = Self::blob_cached(dir, blobs, companions, blob_name)?;
                    if b.len != size {
                        return Err(Error::Container(format!(
                            "companion {blob_name} holds {} bytes of payload, the layout declares {size}",
                            b.len
                        )));
                    }
                    let f = companions.get_or_open(dir, blob_name)?;
                    read_exact_at_offset(f, b.base + local, dst)?;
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
        self.payload_extent.map(|(o, _)| o).unwrap_or(0)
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
        let payload_len = self.payload_len()?;
        if end > payload_len {
            return Err(Error::Container(format!(
                "payload read {offset}+{} ends at {end} but the payload is {payload_len} B",
                buf.len(),
            )));
        }
        if self.payload2.is_some() {
            let p2 = self.payload2.as_ref().expect("checked above").clone();
            // Materializes exactly the planned steps covering this range;
            // an unplanned range is refused by name.
            p2.ensure_range(offset, buf.len() as u64)?;
            let file = self.payload2_file()?;
            read_exact_at_offset(file, offset, buf)?;
            return Ok(());
        }
        if self.archive.is_some() {
            return self.read_logical("", offset, buf);
        }
        let (base, _) = self
            .payload_extent
            .ok_or_else(|| Error::Container("no flare.payload tensor".into()))?;
        let start = base.checked_add(offset).ok_or_else(|| {
            Error::Container("payload file offset overflows the host address space".into())
        })?;
        read_exact_at_offset(&mut self.file, start, buf)?;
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
        self.payload_extent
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
        if self.payload2.is_some() {
            for asset in self.assets()? {
                self.read_asset(&asset.name)?;
            }
            return Ok(());
        }
        let raw = self.manifest_raw.clone();
        let payload_len = self.payload_len()?;
        let metadata = Metadata::parse(&raw, payload_len)?;
        for asset in metadata.assets()? {
            self.read_asset_with_metadata(&metadata, &asset, payload_len)?;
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
            // Materializes the asset's range into the synthetic image on first
            // read and returns the just-verified bytes directly, avoiding a
            // temp-file readback and duplicate SHA-256 while keeping the image
            // populated identically.
            if let Some(bytes) = p2.ensure_asset_and_read(name)? {
                return Ok(bytes);
            }
            if self.p2_file.is_none() {
                self.p2_file = Some(File::open(p2.synthetic_path())?);
            }
            let file = self.p2_file.as_mut().expect("opened above");
            return p2.read_asset(file, name);
        }
        // Parse from the owned copy: the metadata borrows these bytes, while
        // the read below needs `&mut self`.
        let raw = self.manifest_raw.clone();
        let payload_len = self.payload_len()?;
        let metadata = Metadata::parse(&raw, payload_len)?;
        let asset = metadata.asset(name)?;
        self.read_asset_with_metadata(&metadata, &asset, payload_len)
    }

    fn read_asset_with_metadata(
        &mut self,
        metadata: &Metadata<'_>,
        asset: &Asset,
        payload_len: u64,
    ) -> Result<Vec<u8>> {
        let end = asset.end()?;
        if end > payload_len {
            return Err(Error::Container(format!(
                "asset {} ends at {} B but the payload is only {} B",
                asset.name, end, payload_len
            )));
        }
        let bytes = self.read_payload(asset.offset, asset.size)?;
        let expected = match metadata {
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
        if let Some(p2) = metadata.as_payload2() {
            // Decode executable resources directly from stored chunks via the
            // pooled `SourcesLease` (no nested lock, no synthetic-image disk
            // roundtrip), falling back to `read_payload` only for non-resource
            // spans.
            if let Some(bytes) = p2.try_read_resource(offset, nbytes)? {
                return Ok(bytes);
            }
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

    /// Whether this package is backed by a single primary `flare.payload` file
    /// (neither a multi-shard archive nor payload format 2), allowing concurrent
    /// lock-free `pread` reads through [`Self::read_primary_payload_at`].
    #[cfg(unix)]
    pub(crate) fn can_parallel_read_primary(&self) -> bool {
        self.archive.is_none() && self.payload2.is_none() && self.payload_extent.is_some()
    }

    #[cfg(unix)]
    pub(crate) fn read_primary_payload_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let end = offset
            .checked_add(buf.len() as u64)
            .ok_or_else(|| Error::Container("payload read range overflows u64".into()))?;
        let (base, payload_len) = self
            .payload_extent
            .ok_or_else(|| Error::Container("no flare.payload tensor".into()))?;
        if end > payload_len {
            return Err(Error::Container(format!(
                "payload read {offset}+{} ends at {end} but the payload is {payload_len} B",
                buf.len(),
            )));
        }
        let start = base.checked_add(offset).ok_or_else(|| {
            Error::Container("payload file offset overflows the host address space".into())
        })?;
        self.file.read_exact_at(buf, start)?;
        Ok(())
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
        #[cfg(unix)]
        if self.archive.is_none() && self.payload_extent.is_some() {
            f6.verify_stored_data_parallel(|off, dst| self.read_primary_payload_at(off, dst))?;
            f6.verify_resources_parallel(|off, dst| self.read_primary_payload_at(off, dst))?;
            return Ok(());
        }
        f6.verify_stored_data_into(&mut |off, dst| self.read_payload_into(off, dst))?;
        f6.verify_resources_into(&mut |off, dst| self.read_payload_into(off, dst))?;
        Ok(())
    }

    /// B0.2 (docs/57 §3.7, docs/81): everything `serve`/`infer` verify before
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
    ///   executables authenticate at AEAD decryption (docs/81 §2). Payload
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
            // Keep the immutable envelope proof alive across overlapping
            // rank sessions. Membership, policy and poison are still checked
            // in their original order on every admission.
            self.serving_envelope
                .get_or_insert_with(|| payload2.hold_serving_envelope());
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
        // The payload-2 directory already owns the decoded rank-0 catalogue.
        // A ladder scan must not clone its modules and functions per frame.
        let legacy;
        let dir = match metadata.as_payload2() {
            Some(p2) => &p2.directory,
            None => {
                legacy = metadata.directory()?;
                &legacy
            }
        };
        let row = dir
            .graph(name)
            .ok_or_else(|| Error::Graph(format!("no graph named {name}")))?;
        let f = dir
            .file(&row.file)
            .ok_or_else(|| Error::Graph(format!("graph {} has no file row", row.file)))?;
        let plain = self.read_graph_blob(metadata, publisher_key, namespace, dir, f)?;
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
                p2.require_authenticated()?;
                if let Ok(rank_u32) = u32::try_from(rank) {
                    if p2.is_rank_verified(rank_u32, publisher_key) {
                        return Ok(());
                    }
                    crate::rank::verify_rank(metadata, publisher_key, rank)?;
                    p2.preflight_for_rank(rank_u32)?;
                    p2.mark_rank_verified(rank_u32, publisher_key);
                    return Ok(());
                }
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
        if let Some(p2) = metadata.as_payload2() {
            let rank_u32 = u32::try_from(rank).map_err(|_| {
                Error::Manifest(format!(
                    "rank {rank} is outside the payload-2 rank id space"
                ))
            })?;
            let view = p2.rank_view(rank_u32)?;
            let row =
                view.directory.graph(name).cloned().ok_or_else(|| {
                    Error::Graph(format!("rank {rank} has no graph named {name}"))
                })?;
            let file = view.directory.file(&row.file).cloned().ok_or_else(|| {
                Error::Graph(format!("rank {rank} graph {} has no file row", row.file))
            })?;
            let binding = view
                .graphs
                .iter()
                .find(|binding| binding.name == row.name)
                .cloned();
            let bytes = match p2.try_read_resource(file.offset, file.size)? {
                Some(bytes) => bytes,
                None => self.read_payload(file.offset, file.size)?,
            };
            return Ok(crate::rank::graph::RankGraph {
                rank,
                name: row.name.clone(),
                row,
                binding,
                bytes,
            });
        }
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

    /// Verify rank membership once before a batch or pipelined read of graphs
    /// belonging to `rank`.
    pub fn prepare_rank_read(
        &mut self,
        metadata: &Metadata<'_>,
        publisher_key: &[u8; 32],
        rank: crate::rank::RankId,
    ) -> Result<()> {
        self.ensure_rank_readable(metadata, publisher_key, rank)
    }

    /// Fetch and decode a selected batch of rank-0 graph blobs in parallel,
    /// returning one `Result<Vec<u8>>` per requested name in exact order so a
    /// missing or corrupt graph stays isolated to its own slot.
    pub fn graph_blobs_batch(
        &mut self,
        metadata: &Metadata<'_>,
        publisher_key: &[u8; 32],
        namespace: &str,
        names: &[&str],
    ) -> Result<Vec<Result<Vec<u8>>>> {
        if names.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(p2) = metadata.as_payload2() {
            let direct = p2.read_graph_blobs_direct(names, usize::MAX)?;
            let mut out = Vec::with_capacity(names.len());
            for (name, res) in names.iter().zip(direct) {
                match res {
                    Ok(Some(bytes)) => out.push(Ok(bytes)),
                    Ok(None) => {
                        let fallback = (|| -> Result<Vec<u8>> {
                            let row = p2
                                .directory
                                .graph(name)
                                .ok_or_else(|| Error::Graph(format!("no graph named {name}")))?;
                            let f = p2.directory.file(&row.file).ok_or_else(|| {
                                Error::Graph(format!("graph {} has no file row", row.file))
                            })?;
                            self.read_payload(f.offset, f.size)
                        })();
                        out.push(fallback);
                    }
                    Err(e) => out.push(Err(e)),
                }
            }
            return Ok(out);
        }
        let dir = metadata.directory()?;
        let mut graph_by_name: HashMap<&str, &crate::manifest::GraphRow> =
            HashMap::with_capacity(dir.graphs.len());
        for row in &dir.graphs {
            graph_by_name.entry(row.name.as_str()).or_insert(row);
        }
        let mut file_by_name: HashMap<&str, &crate::manifest::FileRow> =
            HashMap::with_capacity(dir.files.len());
        for file in &dir.files {
            file_by_name.entry(file.name.as_str()).or_insert(file);
        }
        let table3_by_offset: Option<HashMap<u64, &Row>> = matches!(metadata, Metadata::V4(_))
            .then(|| {
                let mut map = HashMap::with_capacity(dir.table3.len());
                for r in &dir.table3 {
                    map.entry(r.offset).or_insert(r);
                }
                map
            });
        let mut unique_files: Vec<&crate::manifest::FileRow> = Vec::new();
        let mut span_to_unique: HashMap<(u64, u64), usize> = HashMap::new();
        let mut remaining: Vec<usize> = Vec::new();
        let mut slot_plan: Vec<Result<usize>> = Vec::with_capacity(names.len());
        for &name in names {
            let Some(&row) = graph_by_name.get(name) else {
                slot_plan.push(Err(Error::Graph(format!("no graph named {name}"))));
                continue;
            };
            let Some(&file) = file_by_name.get(row.file.as_str()) else {
                slot_plan.push(Err(Error::Graph(format!(
                    "graph {} has no file row",
                    row.file
                ))));
                continue;
            };
            let key = (file.offset, file.size);
            let u = match span_to_unique.get(&key) {
                Some(&u) => {
                    remaining[u] += 1;
                    u
                }
                None => {
                    let u = unique_files.len();
                    unique_files.push(file);
                    span_to_unique.insert(key, u);
                    remaining.push(1);
                    u
                }
            };
            slot_plan.push(Ok(u));
        }
        let mut unique_blobs: Vec<Option<Result<Vec<u8>>>> = self
            .read_unique_graph_blobs_fallible(
                metadata,
                publisher_key,
                namespace,
                &dir,
                &unique_files,
                table3_by_offset.as_ref(),
            )
            .into_iter()
            .map(Some)
            .collect();
        let mut out = Vec::with_capacity(names.len());
        for plan in slot_plan {
            let u = match plan {
                Ok(u) => u,
                Err(e) => {
                    out.push(Err(e));
                    continue;
                }
            };
            remaining[u] -= 1;
            let bytes = if remaining[u] == 0 {
                unique_blobs[u]
                    .take()
                    .expect("unique graph blob taken on last use")
            } else {
                match unique_blobs[u]
                    .as_ref()
                    .expect("unique graph blob present for alias")
                {
                    Ok(b) => Ok(b.clone()),
                    Err(e) => Err(Error::Graph(e.to_string())),
                }
            };
            out.push(bytes);
        }
        Ok(out)
    }

    /// Read a selected batch of rank-local graphs in parallel, unparsed, with
    /// one up-front rank authentication check and per-name error isolation.
    pub fn graphs_for_rank_batch(
        &mut self,
        metadata: &Metadata<'_>,
        publisher_key: &[u8; 32],
        namespace: &str,
        rank: crate::rank::RankId,
        names: &[&str],
    ) -> Result<Vec<Result<crate::rank::graph::RankGraph>>> {
        if names.is_empty() {
            return Ok(Vec::new());
        }
        self.ensure_rank_readable(metadata, publisher_key, rank)?;
        if let Some(p2) = metadata.as_payload2() {
            let rank_u32 = u32::try_from(rank).map_err(|_| {
                Error::Manifest(format!(
                    "rank {rank} is outside the payload-2 rank id space"
                ))
            })?;
            let direct = p2.read_rank_graphs_direct(rank_u32, names, usize::MAX)?;
            let mut out = Vec::with_capacity(names.len());
            for (&name, res) in names.iter().zip(direct) {
                match res {
                    Ok(Some(graph)) => out.push(Ok(graph)),
                    Ok(None) => {
                        out.push(self.graph_for_rank(
                            metadata,
                            publisher_key,
                            namespace,
                            rank,
                            name,
                        ));
                    }
                    Err(e) => out.push(Err(e)),
                }
            }
            return Ok(out);
        }
        let directory = metadata.directory_for_rank(rank)?;
        let bindings = rank_graph_bindings(metadata, rank)?;
        let mut graph_by_name: HashMap<&str, &crate::manifest::GraphRow> =
            HashMap::with_capacity(directory.graphs.len());
        for row in &directory.graphs {
            graph_by_name.entry(row.name.as_str()).or_insert(row);
        }
        let mut file_by_name: HashMap<&str, &crate::manifest::FileRow> =
            HashMap::with_capacity(directory.files.len());
        for f in &directory.files {
            file_by_name.entry(f.name.as_str()).or_insert(f);
        }
        let binding_by_name: Option<HashMap<&str, &crate::payload2::RankGraphBinding>> =
            bindings.as_ref().map(|bs| {
                let mut map = HashMap::with_capacity(bs.len());
                for b in bs {
                    map.entry(b.name.as_str()).or_insert(b);
                }
                map
            });
        let table3_by_offset: Option<HashMap<u64, &Row>> = matches!(metadata, Metadata::V4(_))
            .then(|| {
                let mut map = HashMap::with_capacity(directory.table3.len());
                for r in &directory.table3 {
                    map.entry(r.offset).or_insert(r);
                }
                map
            });
        let mut unique_files: Vec<&crate::manifest::FileRow> = Vec::new();
        let mut span_to_unique: HashMap<(u64, u64), usize> = HashMap::new();
        let mut remaining: Vec<usize> = Vec::new();
        let mut slot_plan: Vec<Result<(&crate::manifest::GraphRow, usize)>> =
            Vec::with_capacity(names.len());
        for &name in names {
            let Some(&row) = graph_by_name.get(name) else {
                slot_plan.push(Err(Error::Graph(format!(
                    "rank {rank} has no graph named {name}"
                ))));
                continue;
            };
            let Some(&file) = file_by_name.get(row.file.as_str()) else {
                slot_plan.push(Err(Error::Graph(format!(
                    "rank {rank} graph {} has no file row",
                    row.file
                ))));
                continue;
            };
            let key = (file.offset, file.size);
            let u = match span_to_unique.get(&key) {
                Some(&u) => {
                    remaining[u] += 1;
                    u
                }
                None => {
                    let u = unique_files.len();
                    unique_files.push(file);
                    span_to_unique.insert(key, u);
                    remaining.push(1);
                    u
                }
            };
            slot_plan.push(Ok((row, u)));
        }
        let mut unique_blobs: Vec<Option<Result<Vec<u8>>>> = self
            .read_unique_graph_blobs_fallible(
                metadata,
                publisher_key,
                namespace,
                &directory,
                &unique_files,
                table3_by_offset.as_ref(),
            )
            .into_iter()
            .map(Some)
            .collect();
        let mut out = Vec::with_capacity(names.len());
        for plan in slot_plan {
            let (row, u) = match plan {
                Ok(entry) => entry,
                Err(e) => {
                    out.push(Err(e));
                    continue;
                }
            };
            remaining[u] -= 1;
            let bytes = if remaining[u] == 0 {
                unique_blobs[u]
                    .take()
                    .expect("unique graph blob taken on last use")
            } else {
                match unique_blobs[u]
                    .as_ref()
                    .expect("unique graph blob present for alias")
                {
                    Ok(b) => Ok(b.clone()),
                    Err(e) => Err(Error::Graph(e.to_string())),
                }
            };
            match bytes {
                Ok(bytes) => {
                    let binding = binding_by_name
                        .as_ref()
                        .and_then(|map| map.get(row.name.as_str()).copied())
                        .cloned();
                    out.push(Ok(crate::rank::graph::RankGraph {
                        rank,
                        name: row.name.clone(),
                        row: row.clone(),
                        binding,
                        bytes,
                    }));
                }
                Err(e) => out.push(Err(e)),
            }
        }
        Ok(out)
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
        if let Some(p2) = metadata.as_payload2() {
            let rank_u32 = u32::try_from(rank).map_err(|_| {
                Error::Manifest(format!(
                    "rank {rank} is outside the payload-2 rank id space"
                ))
            })?;
            let view = p2.rank_view(rank_u32)?;
            let directory = &view.directory;
            let mut file_by_name: HashMap<&str, &crate::manifest::FileRow> =
                HashMap::with_capacity(directory.files.len());
            for f in &directory.files {
                file_by_name.entry(f.name.as_str()).or_insert(f);
            }
            let mut binding_by_name: HashMap<&str, &crate::payload2::RankGraphBinding> =
                HashMap::with_capacity(view.graphs.len());
            for b in &view.graphs {
                binding_by_name.entry(b.name.as_str()).or_insert(b);
            }
            let mut unique_spans: Vec<(u64, u64)> = Vec::new();
            let mut span_to_unique: HashMap<(u64, u64), usize> = HashMap::new();
            let mut row_to_unique: Vec<usize> = Vec::with_capacity(directory.graphs.len());
            let mut remaining: Vec<usize> = Vec::new();
            for row in &directory.graphs {
                let file = file_by_name
                    .get(row.file.as_str())
                    .copied()
                    .ok_or_else(|| {
                        Error::Graph(format!("rank {rank} graph {} has no file row", row.file))
                    })?;
                let key = (file.offset, file.size);
                let u = match span_to_unique.get(&key) {
                    Some(&u) => {
                        remaining[u] += 1;
                        u
                    }
                    None => {
                        let u = unique_spans.len();
                        unique_spans.push(key);
                        span_to_unique.insert(key, u);
                        remaining.push(1);
                        u
                    }
                };
                row_to_unique.push(u);
            }
            let decoded = p2.try_read_resources_parallel(&unique_spans)?;
            let mut unique_blobs: Vec<Option<Vec<u8>>> = Vec::with_capacity(unique_spans.len());
            for (u, item) in decoded.into_iter().enumerate() {
                let bytes = match item? {
                    Some(bytes) => bytes,
                    None => {
                        let (offset, size) = unique_spans[u];
                        self.read_payload(offset, size)?
                    }
                };
                unique_blobs.push(Some(bytes));
            }
            let mut graphs = Vec::with_capacity(directory.graphs.len());
            for (row, u) in directory.graphs.iter().zip(row_to_unique) {
                remaining[u] -= 1;
                let bytes = if remaining[u] == 0 {
                    unique_blobs[u]
                        .take()
                        .expect("unique graph blob taken on last use")
                } else {
                    unique_blobs[u]
                        .as_ref()
                        .expect("unique graph blob present for alias")
                        .clone()
                };
                let binding = binding_by_name.get(row.name.as_str()).copied().cloned();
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
                Some(view.graphs.as_slice()),
                view.speculation.as_ref(),
            )
            .map_err(|error| Error::Graph(error.to_string()))?;
            return Ok(graphs);
        }
        let directory = metadata.directory_for_rank(rank)?;
        let bindings = rank_graph_bindings(metadata, rank)?;
        let speculation = rank_speculation(metadata, rank)?;
        let mut file_by_name: HashMap<&str, &crate::manifest::FileRow> =
            HashMap::with_capacity(directory.files.len());
        for f in &directory.files {
            file_by_name.entry(f.name.as_str()).or_insert(f);
        }
        let binding_by_name: Option<HashMap<&str, &crate::payload2::RankGraphBinding>> =
            bindings.as_ref().map(|bs| {
                let mut map = HashMap::with_capacity(bs.len());
                for b in bs {
                    map.entry(b.name.as_str()).or_insert(b);
                }
                map
            });
        let table3_by_offset: Option<HashMap<u64, &Row>> = matches!(metadata, Metadata::V4(_))
            .then(|| {
                let mut map = HashMap::with_capacity(directory.table3.len());
                for r in &directory.table3 {
                    map.entry(r.offset).or_insert(r);
                }
                map
            });
        let mut unique_files: Vec<&crate::manifest::FileRow> = Vec::new();
        let mut span_to_unique: HashMap<(u64, u64), usize> = HashMap::new();
        let mut row_to_unique: Vec<usize> = Vec::with_capacity(directory.graphs.len());
        let mut remaining: Vec<usize> = Vec::new();
        for row in &directory.graphs {
            let file = file_by_name
                .get(row.file.as_str())
                .copied()
                .ok_or_else(|| {
                    Error::Graph(format!("rank {rank} graph {} has no file row", row.file))
                })?;
            let key = (file.offset, file.size);
            let u = match span_to_unique.get(&key) {
                Some(&u) => {
                    remaining[u] += 1;
                    u
                }
                None => {
                    let u = unique_files.len();
                    unique_files.push(file);
                    span_to_unique.insert(key, u);
                    remaining.push(1);
                    u
                }
            };
            row_to_unique.push(u);
        }
        let mut unique_blobs: Vec<Option<Vec<u8>>> = self.read_unique_graph_blobs(
            metadata,
            publisher_key,
            namespace,
            &directory,
            &unique_files,
            table3_by_offset.as_ref(),
        )?;
        let mut graphs = Vec::with_capacity(directory.graphs.len());
        for (row, u) in directory.graphs.iter().zip(row_to_unique) {
            remaining[u] -= 1;
            let bytes = if remaining[u] == 0 {
                unique_blobs[u]
                    .take()
                    .expect("unique graph blob taken on last use")
            } else {
                unique_blobs[u]
                    .as_ref()
                    .expect("unique graph blob present for alias")
                    .clone()
            };
            let binding = binding_by_name
                .as_ref()
                .and_then(|map| map.get(row.name.as_str()).copied())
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

    fn read_unique_graph_blobs(
        &mut self,
        metadata: &Metadata<'_>,
        publisher_key: &[u8; 32],
        namespace: &str,
        directory: &Directory,
        unique_files: &[&crate::manifest::FileRow],
        table3_by_offset: Option<&HashMap<u64, &Row>>,
    ) -> Result<Vec<Option<Vec<u8>>>> {
        #[cfg(unix)]
        if self.archive.is_none() && self.payload_extent.is_some() && unique_files.len() >= 2 {
            let workers = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(unique_files.len());
            if workers > 1 {
                match (metadata, table3_by_offset) {
                    (Metadata::V4(man), Some(t3_map)) => {
                        let rows: Vec<&Row> = unique_files
                            .iter()
                            .map(|file| {
                                t3_map.get(&file.offset).copied().ok_or_else(|| {
                                    Error::Graph(format!(
                                        "graph file {} is not in table 3",
                                        file.name
                                    ))
                                })
                            })
                            .collect::<Result<Vec<_>>>()?;
                        let pkg_ref: &Package = self;
                        let chunk = rows.len().div_ceil(workers);
                        let chunk_count = rows.len().div_ceil(chunk);
                        let results: Vec<Result<Vec<u8>>> = std::thread::scope(|scope| {
                            let mut handles = Vec::with_capacity(chunk_count);
                            let mut buckets: Vec<Option<Vec<Result<Vec<u8>>>>> =
                                (0..chunk_count).map(|_| None).collect();
                            for (worker_idx, slice) in rows.chunks(chunk).enumerate() {
                                let slice_len = slice.len();
                                let run_chunk = move || -> Vec<Result<Vec<u8>>> {
                                    let mut out = Vec::with_capacity(slice_len);
                                    for &row in slice {
                                        let res = (|| -> Result<Vec<u8>> {
                                            let key = crate::crypto::derive_resource_key(
                                                publisher_key,
                                                &man.hash_a,
                                                namespace,
                                                row.offset,
                                            );
                                            let size = usize::try_from(row.size).map_err(|_| {
                                                Error::Container(
                                                    "payload read is wider than the host address space"
                                                        .into(),
                                                )
                                            })?;
                                            let mut ct = Vec::new();
                                            ct.try_reserve_exact(size).map_err(|e| {
                                                Error::Container(format!(
                                                    "cannot allocate {size} B for a payload read: {e}"
                                                ))
                                            })?;
                                            ct.resize(size, 0);
                                            pkg_ref.read_primary_payload_at(row.offset, &mut ct)?;
                                            crate::crypto::decrypt_resource(
                                                &ct,
                                                &key,
                                                &man.hash_a,
                                                row.offset,
                                                row.plain,
                                            )
                                        })();
                                        out.push(res);
                                    }
                                    out
                                };
                                match std::thread::Builder::new().spawn_scoped(scope, run_chunk) {
                                    Ok(handle) => handles.push((worker_idx, slice_len, handle)),
                                    Err(_) => buckets[worker_idx] = Some(run_chunk()),
                                }
                            }
                            for (worker_idx, slice_len, handle) in handles {
                                let chunk_res = handle.join().unwrap_or_else(|_| {
                                    (0..slice_len)
                                        .map(|_| {
                                            Err(Error::Graph(
                                                "graph decrypt worker panicked".into(),
                                            ))
                                        })
                                        .collect()
                                });
                                buckets[worker_idx] = Some(chunk_res);
                            }
                            buckets.into_iter().flatten().flatten().collect()
                        });
                        return results
                            .into_iter()
                            .map(|res| res.map(Some))
                            .collect::<Result<Vec<_>>>();
                    }
                    (Metadata::V6(f6), _) => {
                        for file in unique_files {
                            let Some((_, entry)) = f6.resources.get(&file.offset) else {
                                return Err(Error::Manifest(format!(
                                    "no signed resource is catalogued at +{:#x}",
                                    file.offset
                                )));
                            };
                            if entry.stored_bytes != file.size {
                                return Err(Error::Manifest(format!(
                                    "resource at +{:#x} stores {} B but the file table declares {} B",
                                    file.offset, entry.stored_bytes, file.size
                                )));
                            }
                        }
                        let pkg_ref: &Package = self;
                        let chunk = unique_files.len().div_ceil(workers);
                        let chunk_count = unique_files.len().div_ceil(chunk);
                        let results: Vec<Result<Vec<u8>>> = std::thread::scope(|scope| {
                            let mut handles = Vec::with_capacity(chunk_count);
                            let mut buckets: Vec<Option<Vec<Result<Vec<u8>>>>> =
                                (0..chunk_count).map(|_| None).collect();
                            for (worker_idx, slice) in unique_files.chunks(chunk).enumerate() {
                                let slice_len = slice.len();
                                let run_chunk = move || -> Vec<Result<Vec<u8>>> {
                                    let mut out = Vec::with_capacity(slice_len);
                                    let mut stored_buf = Vec::new();
                                    let mut read_into = |off: u64, dst: &mut [u8]| {
                                        pkg_ref.read_primary_payload_at(off, dst)
                                    };
                                    for &file in slice {
                                        out.push(f6.read_resource_with_buf(
                                            file.offset,
                                            &mut stored_buf,
                                            &mut read_into,
                                        ));
                                    }
                                    out
                                };
                                match std::thread::Builder::new().spawn_scoped(scope, run_chunk) {
                                    Ok(handle) => handles.push((worker_idx, slice_len, handle)),
                                    Err(_) => buckets[worker_idx] = Some(run_chunk()),
                                }
                            }
                            for (worker_idx, slice_len, handle) in handles {
                                let chunk_res = handle.join().unwrap_or_else(|_| {
                                    (0..slice_len)
                                        .map(|_| {
                                            Err(Error::Graph("graph decode worker panicked".into()))
                                        })
                                        .collect()
                                });
                                buckets[worker_idx] = Some(chunk_res);
                            }
                            buckets.into_iter().flatten().flatten().collect()
                        });
                        return results
                            .into_iter()
                            .map(|res| res.map(Some))
                            .collect::<Result<Vec<_>>>();
                    }
                    _ => {}
                }
            }
        }
        let mut blobs = Vec::with_capacity(unique_files.len());
        for &file in unique_files {
            let bytes = match (metadata, table3_by_offset) {
                (Metadata::V4(man), Some(t3_map)) => {
                    let t3 = t3_map.get(&file.offset).copied().ok_or_else(|| {
                        Error::Graph(format!("graph file {} is not in table 3", file.name))
                    })?;
                    self.decrypt_resource(man, publisher_key, namespace, t3)?
                }
                _ => self.read_graph_blob(metadata, publisher_key, namespace, directory, file)?,
            };
            blobs.push(Some(bytes));
        }
        Ok(blobs)
    }

    /// Fallible parallel counterpart to [`Self::read_unique_graph_blobs`] that
    /// returns one `Result<Vec<u8>>` per unique file so one corrupt or missing
    /// entry does not abort sibling graphs in a batch seed pass.
    fn read_unique_graph_blobs_fallible(
        &mut self,
        metadata: &Metadata<'_>,
        publisher_key: &[u8; 32],
        namespace: &str,
        directory: &Directory,
        unique_files: &[&crate::manifest::FileRow],
        table3_by_offset: Option<&HashMap<u64, &Row>>,
    ) -> Vec<Result<Vec<u8>>> {
        #[cfg(unix)]
        if self.archive.is_none() && self.payload_extent.is_some() && unique_files.len() >= 2 {
            let workers = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(unique_files.len());
            if workers > 1 {
                match (metadata, table3_by_offset) {
                    (Metadata::V4(man), Some(t3_map)) => {
                        let pkg_ref: &Package = self;
                        let chunk = unique_files.len().div_ceil(workers);
                        let chunk_count = unique_files.len().div_ceil(chunk);
                        return std::thread::scope(|scope| {
                            let mut handles = Vec::with_capacity(chunk_count);
                            let mut buckets: Vec<Option<Vec<Result<Vec<u8>>>>> =
                                (0..chunk_count).map(|_| None).collect();
                            for (worker_idx, slice) in unique_files.chunks(chunk).enumerate() {
                                let slice_len = slice.len();
                                let run_chunk = move || -> Vec<Result<Vec<u8>>> {
                                    let mut out = Vec::with_capacity(slice_len);
                                    for &file in slice {
                                        let res = (|| -> Result<Vec<u8>> {
                                            let row = t3_map
                                                .get(&file.offset)
                                                .copied()
                                                .ok_or_else(|| {
                                                    Error::Graph(format!(
                                                        "graph file {} is not in table 3",
                                                        file.name
                                                    ))
                                                })?;
                                            let key = crate::crypto::derive_resource_key(
                                                publisher_key,
                                                &man.hash_a,
                                                namespace,
                                                row.offset,
                                            );
                                            let size = usize::try_from(row.size).map_err(|_| {
                                                Error::Container(
                                                    "payload read is wider than the host address space"
                                                        .into(),
                                                )
                                            })?;
                                            let mut ct = Vec::new();
                                            ct.try_reserve_exact(size).map_err(|e| {
                                                Error::Container(format!(
                                                    "cannot allocate {size} B for a payload read: {e}"
                                                ))
                                            })?;
                                            ct.resize(size, 0);
                                            pkg_ref.read_primary_payload_at(row.offset, &mut ct)?;
                                            crate::crypto::decrypt_resource(
                                                &ct,
                                                &key,
                                                &man.hash_a,
                                                row.offset,
                                                row.plain,
                                            )
                                        })();
                                        out.push(res);
                                    }
                                    out
                                };
                                match std::thread::Builder::new().spawn_scoped(scope, run_chunk) {
                                    Ok(handle) => handles.push((worker_idx, slice_len, handle)),
                                    Err(_) => buckets[worker_idx] = Some(run_chunk()),
                                }
                            }
                            for (worker_idx, slice_len, handle) in handles {
                                let chunk_res = handle.join().unwrap_or_else(|_| {
                                    (0..slice_len)
                                        .map(|_| {
                                            Err(Error::Graph(
                                                "graph decrypt worker panicked".into(),
                                            ))
                                        })
                                        .collect()
                                });
                                buckets[worker_idx] = Some(chunk_res);
                            }
                            buckets.into_iter().flatten().flatten().collect()
                        });
                    }
                    (Metadata::V6(f6), _) => {
                        let pkg_ref: &Package = self;
                        let chunk = unique_files.len().div_ceil(workers);
                        let chunk_count = unique_files.len().div_ceil(chunk);
                        return std::thread::scope(|scope| {
                            let mut handles = Vec::with_capacity(chunk_count);
                            let mut buckets: Vec<Option<Vec<Result<Vec<u8>>>>> =
                                (0..chunk_count).map(|_| None).collect();
                            for (worker_idx, slice) in unique_files.chunks(chunk).enumerate() {
                                let slice_len = slice.len();
                                let run_chunk = move || -> Vec<Result<Vec<u8>>> {
                                    let mut out = Vec::with_capacity(slice_len);
                                    let mut stored_buf = Vec::new();
                                    let mut read_into = |off: u64, dst: &mut [u8]| {
                                        pkg_ref.read_primary_payload_at(off, dst)
                                    };
                                    for &file in slice {
                                        let res = match f6.resources.get(&file.offset) {
                                            None => Err(Error::Manifest(format!(
                                                "no signed resource is catalogued at +{:#x}",
                                                file.offset
                                            ))),
                                            Some((_, entry)) if entry.stored_bytes != file.size => {
                                                Err(Error::Manifest(format!(
                                                    "resource at +{:#x} stores {} B but the file table declares {} B",
                                                    file.offset, entry.stored_bytes, file.size
                                                )))
                                            }
                                            Some(_) => f6.read_resource_with_buf(
                                                file.offset,
                                                &mut stored_buf,
                                                &mut read_into,
                                            ),
                                        };
                                        out.push(res);
                                    }
                                    out
                                };
                                match std::thread::Builder::new().spawn_scoped(scope, run_chunk) {
                                    Ok(handle) => handles.push((worker_idx, slice_len, handle)),
                                    Err(_) => buckets[worker_idx] = Some(run_chunk()),
                                }
                            }
                            for (worker_idx, slice_len, handle) in handles {
                                let chunk_res = handle.join().unwrap_or_else(|_| {
                                    (0..slice_len)
                                        .map(|_| {
                                            Err(Error::Graph("graph decode worker panicked".into()))
                                        })
                                        .collect()
                                });
                                buckets[worker_idx] = Some(chunk_res);
                            }
                            buckets.into_iter().flatten().flatten().collect()
                        });
                    }
                    _ => {}
                }
            }
        }
        let mut blobs = Vec::with_capacity(unique_files.len());
        for &file in unique_files {
            let res = match (metadata, table3_by_offset) {
                (Metadata::V4(man), Some(t3_map)) => match t3_map.get(&file.offset).copied() {
                    Some(t3) => self.decrypt_resource(man, publisher_key, namespace, t3),
                    None => Err(Error::Graph(format!(
                        "graph file {} is not in table 3",
                        file.name
                    ))),
                },
                _ => self.read_graph_blob(metadata, publisher_key, namespace, directory, file),
            };
            blobs.push(res);
        }
        blobs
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
            Metadata::P2(p2) => match p2.try_read_resource(file.offset, file.size)? {
                Some(bytes) => Ok(bytes),
                None => self.read_payload(file.offset, file.size),
            },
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
#[rustfmt::skip]
mod tests;

#[cfg(test)]
#[rustfmt::skip]
mod format6_package_tests;
