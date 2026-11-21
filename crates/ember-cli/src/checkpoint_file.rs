//! One checkpoint, one file: the disk tier's record layer.
//!
//! The warm-restart store (`warm_restart.rs`) writes every resident idle
//! session into one `warm-restart.bin` on the SIGINT drain. A persistent cache
//! needs the opposite shape: one checkpoint per file, addressed by the prefix
//! chain the cache already computes, so an admission can read one record
//! without scanning a store. This module is the file layer only; the bounded
//! write-behind worker and the memory-miss lookup are `checkpoint_store.rs`.
//! It reuses [`SessionRecord`] for the payload, so the bytes, the state row and
//! the geometry checks are the ones the warm-restart path already runs.
//!
//! The key is `(world package, chain head, span, page width, arm)`. The world
//! package is the PX1 package identity (`PackageIdentity::domain_digest`)
//! without the mapped weights plan, which differs per rank of a tensor-parallel
//! world: every rank names its shard with the same key, so a four-rank world
//! publishes one logical checkpoint. `chain` is the last 16-byte step of a
//! [`BlockChain`] over the span seeded with that world package, so two
//! conversations that share a prefix but diverge before the span cannot
//! collide. The arm is part of the key because a state row staged by the dense
//! ladder is not restorable by the speculative arm (`prefix_cache::StateArm`).
//!
//! The per-rank KV domain (`PackageIdentity::domain_digest` with the mapped
//! weights plan) is *not* part of the name: it is the [`CheckpointKey::rank`]
//! header field and must equal the record's own `domain_digest` on read. A
//! shard written by another rank, or by a boot whose plan mapped different
//! weights, is refused even when the shared name matches.
//!
//! The file is a 256-byte header followed by one encoded [`SessionRecord`].
//! The header carries the key, the payload length and an xxh3-128 digest of
//! the payload. A read checks the key, the file length, the digest, the
//! record's own geometry and the re-derived key before it returns any bytes:
//! a missing, truncated, corrupt or foreign checkpoint is an error, never a
//! partial record. Writes go to a temporary file in the same directory and
//! rename into place, so a crash leaves no half checkpoint at the final name.

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{anyhow, bail, Context, Result};
use xxhash_rust::xxh3::{xxh3_128, Xxh3};

use crate::session_cache::BlockChain;
use crate::warm_restart::SessionRecord;

/// The header every checkpoint file starts with.
const MAGIC: &[u8; 16] = b"EMBER-CKPT\0\0\0\0\0\0";

/// The current format version. A reader refuses any other version. Version 2
/// separates the world package from the per-rank KV domain; version 1 conflated
/// them into one field, so no version-1 file can name a shared four-rank shard.
pub(crate) const VERSION: u32 = 2;

/// Header bytes, so the payload starts on a fixed boundary.
const HEADER_BYTES: usize = 256;

/// Offset of the payload digest in the header.
const DIGEST_OFFSET: usize = 136;

/// A sanity bound on one checkpoint. A 500k-token conversation is ~450 MB per
/// rank; 2 GiB leaves room for the next context class without letting a
/// corrupt length drive a multi-gigabyte allocation.
const MAX_RECORD_BYTES: u64 = 2 << 30;

/// The dense ladder staged the state row.
pub(crate) const ARM_DENSE: u8 = 0;

/// The speculative publisher ladder staged the state row.
pub(crate) const ARM_SPECULATIVE: u8 = 1;

/// A checkpoint's content address: the world package, the prefix chain head,
/// the span, the page width and the arm that staged the row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CheckpointKey {
    /// `PackageIdentity::domain_digest` over the package, tokenizer, namespace,
    /// context, adapter, render and images. The mapped weights identity is
    /// deliberately absent: it hashes per-rank plan allocations, so it rides in
    /// [`Self::rank`] instead. Every rank of a same-process world shares this
    /// value, so the file name is shared.
    pub(crate) package: [u8; 32],
    /// This rank's own KV domain: `PackageIdentity::domain_digest` including
    /// the mapped weights plan. It is in the header, never the file name; a
    /// read demands the record's `domain_digest` equal it, so a peer rank's
    /// shard or a remapped plan is refused.
    pub(crate) rank: [u8; 32],
    /// The last cumulative step of a [`BlockChain`] over the span, seeded with
    /// [`Self::package`]. Two prompts that share a prefix but diverge before
    /// the span have different heads.
    pub(crate) chain: [u8; 16],
    /// Tokens the checkpoint covers; a whole number of pages.
    pub(crate) span_tokens: u64,
    /// Tokens one KV page holds (128 on DSV41).
    pub(crate) page_tokens: u32,
    /// [`ARM_DENSE`] or [`ARM_SPECULATIVE`]: the arm whose prefill staged the
    /// state row. A row from one arm is not restorable by the other.
    pub(crate) arm: u8,
}

impl CheckpointKey {
    /// The key for `record` under `arm` and the world `package`.
    ///
    /// The record must pass its own geometry validation, and `arm` must be one
    /// of the two arm codes. The chain is rebuilt from the record's tokens and
    /// `package` here; it is never trusted from a caller. The per-rank domain
    /// is the record's own.
    pub(crate) fn for_record(record: &SessionRecord, package: [u8; 32], arm: u8) -> Result<Self> {
        record.validate()?;
        if arm > ARM_SPECULATIVE {
            bail!("checkpoint arm {arm} is not dense or speculative");
        }
        Ok(Self {
            package,
            rank: record.domain_digest,
            chain: chain_head(record.page_tokens, package, &record.tokens)?,
            span_tokens: u64::try_from(record.tokens.len())
                .context("checkpoint token count overflows u64")?,
            page_tokens: record.page_tokens,
            arm,
        })
    }

    /// The file name under the key's namespace. The span is fixed-width
    /// hexadecimal and the chain is 32 hexadecimal digits, so one
    /// `(span, chain)` has one name; the name carries no per-rank fact.
    pub(crate) fn file_name(&self) -> String {
        format!("{:016x}-{}.ckpt", self.span_tokens, hex::encode(self.chain))
    }

    /// The directory namespace the key belongs to. A package switch or an arm
    /// switch lands in another directory before any file is opened.
    pub(crate) fn namespace(&self) -> String {
        format!("{}-{:02x}", hex::encode(&self.package[..8]), self.arm)
    }

    /// The full path of this key's checkpoint below `root`.
    pub(crate) fn path(&self, root: &Path) -> PathBuf {
        root.join(self.namespace()).join(self.file_name())
    }

    /// Whether `record` is the checkpoint this key names: the record's domain
    /// is this rank's, the span and page width agree, and the record's tokens
    /// rebuild this chain head from the world package.
    fn matches_record(&self, record: &SessionRecord) -> Result<()> {
        if self.rank != record.domain_digest {
            bail!("checkpoint rank domain does not match the record");
        }
        if self.span_tokens != u64::try_from(record.tokens.len()).unwrap_or(u64::MAX) {
            bail!("checkpoint span does not match the record's token count");
        }
        if self.page_tokens != record.page_tokens {
            bail!("checkpoint page width does not match the record");
        }
        let chain = chain_head(record.page_tokens, self.package, &record.tokens)?;
        if self.chain != chain {
            bail!("checkpoint chain does not match the record's tokens");
        }
        Ok(())
    }
}

/// Write one checkpoint to `path`, keyed by `key`.
///
/// The record is validated and matched against the key before any byte is
/// written. The file is created under a temporary name with mode `0600` and
/// `O_NOFOLLOW`, synced, then renamed over `path`; a failed write removes the
/// temporary file and leaves the destination untouched.
pub(crate) fn write(path: &Path, key: &CheckpointKey, record: &SessionRecord) -> Result<()> {
    record.validate()?;
    key.matches_record(record)?;
    let parent = path
        .parent()
        .ok_or_else(|| anyhow!("checkpoint path has no parent directory"))?;
    fs::create_dir_all(parent)
        .with_context(|| format!("creating checkpoint directory {}", parent.display()))?;
    let temp = temp_path(path)?;
    if let Err(error) = write_file(&temp, key, record) {
        let _ = fs::remove_file(&temp);
        return Err(error);
    }
    if let Err(error) = fs::rename(&temp, path) {
        let _ = fs::remove_file(&temp);
        return Err(error).with_context(|| format!("publishing checkpoint {}", path.display()));
    }
    Ok(())
}

/// Read one checkpoint from `path` and return its record.
///
/// Every check is all-or-nothing: the header key must equal `expected`, the
/// file must be exactly one header plus one payload, the payload digest must
/// match, the record's geometry must validate, and the record's own domain,
/// span, page width and chain must agree with `expected` (the chain is rebuilt
/// from the world package). A mismatch returns an error; no partial record is
/// ever returned.
pub(crate) fn read(path: &Path, expected: &CheckpointKey) -> Result<SessionRecord> {
    let mut file =
        File::open(path).with_context(|| format!("opening checkpoint {}", path.display()))?;
    let file_len = file
        .metadata()
        .with_context(|| format!("statting checkpoint {}", path.display()))?
        .len();
    let mut header = [0u8; HEADER_BYTES];
    file.read_exact(&mut header)
        .with_context(|| format!("reading checkpoint header {}", path.display()))?;
    let (key, payload_len, digest) = decode_header(&header)?;
    if &key != expected {
        bail!("checkpoint key does not match the expected key");
    }
    if payload_len == 0 || payload_len > MAX_RECORD_BYTES {
        bail!("checkpoint payload length {payload_len} is outside the bound");
    }
    let want = (HEADER_BYTES as u64)
        .checked_add(payload_len)
        .ok_or_else(|| anyhow!("checkpoint file length overflows"))?;
    if file_len != want {
        bail!("checkpoint file is {file_len} byte(s), header and payload say {want}");
    }
    let payload_len =
        usize::try_from(payload_len).context("checkpoint payload does not fit memory")?;
    let mut payload = vec![0u8; payload_len];
    file.read_exact(&mut payload)
        .with_context(|| format!("reading checkpoint payload {}", path.display()))?;
    if xxh3_128(&payload).to_le_bytes() != digest {
        bail!("checkpoint payload digest does not match");
    }
    let record = SessionRecord::decode(&payload)?;
    expected.matches_record(&record)?;
    Ok(record)
}

/// The last cumulative chain step for `tokens` at `page_tokens`, seeded with
/// the world `package` domain.
fn chain_head(page_tokens: u32, package: [u8; 32], tokens: &[u32]) -> Result<[u8; 16]> {
    if page_tokens == 0 {
        bail!("checkpoint page width is zero");
    }
    let chain = BlockChain::new(page_tokens as usize, package, tokens);
    chain
        .hashes()
        .last()
        .copied()
        .ok_or_else(|| anyhow!("checkpoint span has no whole page"))
}

fn write_file(path: &Path, key: &CheckpointKey, record: &SessionRecord) -> Result<()> {
    let payload_len = record.encoded_len();
    if payload_len == 0 || payload_len > MAX_RECORD_BYTES {
        bail!("checkpoint payload length {payload_len} is outside the bound");
    }
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
        .with_context(|| format!("creating checkpoint temporary {}", path.display()))?;
    let mut out = BufWriter::with_capacity(1 << 20, file);
    let mut header = [0u8; HEADER_BYTES];
    encode_header(&mut header, key, payload_len, &[0u8; 16]);
    out.write_all(&header)?;
    let mut hasher = Xxh3::new();
    let digest = {
        let mut writer = HashingWriter {
            inner: &mut out,
            hasher: &mut hasher,
            written: 0,
        };
        record.encode_into(&mut writer)?;
        if writer.written != payload_len {
            bail!(
                "checkpoint encoded {} byte(s), geometry says {payload_len}",
                writer.written
            );
        }
        hasher.digest128()
    };
    out.flush()?;
    let mut file = out
        .into_inner()
        .map_err(|error| error.into_error())
        .context("flushing checkpoint temporary")?;
    file.seek(SeekFrom::Start(DIGEST_OFFSET as u64))?;
    file.write_all(&digest.to_le_bytes())?;
    file.sync_all()?;
    Ok(())
}

fn encode_header(
    out: &mut [u8; HEADER_BYTES],
    key: &CheckpointKey,
    payload_len: u64,
    digest: &[u8; 16],
) {
    out.fill(0);
    out[..16].copy_from_slice(MAGIC);
    out[16..20].copy_from_slice(&VERSION.to_le_bytes());
    out[20..24].copy_from_slice(&(HEADER_BYTES as u32).to_le_bytes());
    out[32..64].copy_from_slice(&key.package);
    out[64..96].copy_from_slice(&key.rank);
    out[96..112].copy_from_slice(&key.chain);
    out[112..120].copy_from_slice(&key.span_tokens.to_le_bytes());
    out[120..124].copy_from_slice(&key.page_tokens.to_le_bytes());
    out[124] = key.arm;
    out[128..136].copy_from_slice(&payload_len.to_le_bytes());
    out[DIGEST_OFFSET..DIGEST_OFFSET + 16].copy_from_slice(digest);
}

fn decode_header(header: &[u8; HEADER_BYTES]) -> Result<(CheckpointKey, u64, [u8; 16])> {
    if &header[..16] != MAGIC {
        bail!("checkpoint header magic is not EMBER-CKPT");
    }
    let version = u32::from_le_bytes(header[16..20].try_into().expect("four bytes"));
    if version != VERSION {
        bail!("checkpoint format version {version} is not {VERSION}");
    }
    let header_bytes = u32::from_le_bytes(header[20..24].try_into().expect("four bytes"));
    if header_bytes as usize != HEADER_BYTES {
        bail!("checkpoint header is {header_bytes} byte(s), not {HEADER_BYTES}");
    }
    let flags = u64::from_le_bytes(header[24..32].try_into().expect("eight bytes"));
    if flags != 0 {
        bail!("checkpoint header flags {flags:#x} are not supported");
    }
    let arm = header[124];
    if arm > ARM_SPECULATIVE {
        bail!("checkpoint arm {arm} is not dense or speculative");
    }
    let page_tokens = u32::from_le_bytes(header[120..124].try_into().expect("four bytes"));
    if page_tokens == 0 {
        bail!("checkpoint page width is zero");
    }
    let key = CheckpointKey {
        package: header[32..64].try_into().expect("32 bytes"),
        rank: header[64..96].try_into().expect("32 bytes"),
        chain: header[96..112].try_into().expect("16 bytes"),
        span_tokens: u64::from_le_bytes(header[112..120].try_into().expect("eight bytes")),
        page_tokens,
        arm,
    };
    let payload_len = u64::from_le_bytes(header[128..136].try_into().expect("eight bytes"));
    let digest: [u8; 16] = header[DIGEST_OFFSET..DIGEST_OFFSET + 16]
        .try_into()
        .expect("16 bytes");
    Ok((key, payload_len, digest))
}

fn temp_path(path: &Path) -> Result<PathBuf> {
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| anyhow!("checkpoint path has no file name"))?;
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let serial = NEXT.fetch_add(1, Ordering::Relaxed);
    Ok(path.with_file_name(format!(".{name}.{}.{}.tmp", std::process::id(), serial)))
}

struct HashingWriter<'a, W: Write> {
    inner: &'a mut W,
    hasher: &'a mut Xxh3,
    written: u64,
}

impl<W: Write> Write for HashingWriter<'_, W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let written = self.inner.write(buf)?;
        self.hasher.update(&buf[..written]);
        self.written = self.written.saturating_add(written as u64);
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "ember-checkpoint-file-{}-{}-{tag}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&path).expect("create test directory");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    const PACKAGE: [u8; 32] = [0x5a; 32];

    fn record() -> SessionRecord {
        let page_tokens = 128u32;
        let pages = 2usize;
        let tokens = (0..page_tokens as usize * pages)
            .map(|token| token as u32)
            .collect();
        let plane_widths = vec![16u64, 32u64];
        let planes = plane_widths
            .iter()
            .map(|width| {
                (0..width * pages as u64)
                    .map(|offset| (offset % 251) as u8)
                    .collect()
            })
            .collect();
        let row = (0..crate::warm_restart::STATE_ROW_BYTES as usize)
            .map(|offset| (offset % 253) as u8)
            .collect();
        SessionRecord {
            tokens,
            page_tokens,
            render_style: 1,
            thinking: false,
            images: Vec::new(),
            page_count: pages as u32,
            last_used: 7,
            domain_digest: [0x11; 32],
            plane_widths,
            planes,
            row,
        }
    }

    #[test]
    fn one_checkpoint_round_trips_bit_identically() {
        let dir = TempDir::new("round-trip");
        let record = record();
        let key = CheckpointKey::for_record(&record, PACKAGE, ARM_DENSE).expect("key");
        let path = key.path(dir.path());
        write(&path, &key, &record).expect("write");
        let file = fs::read(&path).expect("read file");
        assert_eq!(
            &file[HEADER_BYTES..],
            record.encode().expect("encode").as_slice(),
            "the payload must be the in-memory record's exact bytes"
        );
        let restored = read(&path, &key).expect("read");
        assert_eq!(restored, record);
        assert_eq!(restored.tokens, record.tokens);
        assert_eq!(restored.planes, record.planes);
        assert_eq!(restored.row, record.row);
    }

    #[test]
    fn the_key_carries_the_prefix_chain_head() {
        let record = record();
        let key = CheckpointKey::for_record(&record, PACKAGE, ARM_SPECULATIVE).expect("key");
        let chain = BlockChain::new(record.page_tokens as usize, PACKAGE, &record.tokens);
        assert_eq!(key.chain, *chain.hashes().last().expect("chain head"));
        assert_eq!(key.package, PACKAGE);
        assert_eq!(key.rank, record.domain_digest);
        assert_eq!(key.span_tokens, 256);
        assert_eq!(key.arm, ARM_SPECULATIVE);
        assert_eq!(
            key.file_name(),
            format!("{:016x}-{}.ckpt", 256, hex::encode(key.chain))
        );
    }

    #[test]
    fn the_name_is_shared_across_rank_domains() {
        let mut peer = record();
        peer.domain_digest = [0x22; 32];
        let key = CheckpointKey::for_record(&record(), PACKAGE, ARM_DENSE).expect("key");
        let peer_key = CheckpointKey::for_record(&peer, PACKAGE, ARM_DENSE).expect("peer key");
        assert_eq!(key.file_name(), peer_key.file_name());
        assert_eq!(key.namespace(), peer_key.namespace());
        assert_ne!(key.rank, peer_key.rank);
    }

    #[test]
    fn another_package_cannot_read_the_file() {
        let dir = TempDir::new("package");
        let record = record();
        let key = CheckpointKey::for_record(&record, PACKAGE, ARM_DENSE).expect("key");
        let path = key.path(dir.path());
        write(&path, &key, &record).expect("write");
        let mut other = key;
        other.package = [0x22; 32];
        assert!(read(&path, &other).is_err());
    }

    #[test]
    fn a_peer_ranks_shard_cannot_read_the_file() {
        let dir = TempDir::new("rank");
        let record = record();
        let key = CheckpointKey::for_record(&record, PACKAGE, ARM_DENSE).expect("key");
        let path = key.path(dir.path());
        write(&path, &key, &record).expect("write");
        let mut other = key;
        other.rank = [0x22; 32];
        assert!(read(&path, &other).is_err());

        let forged_dir = TempDir::new("rank-forged");
        let forged = CheckpointKey {
            rank: [0x33; 32],
            ..key
        };
        let forged_path = forged.path(forged_dir.path());
        assert!(write(&forged_path, &forged, &record).is_err());
        assert!(!forged_path.exists());
    }

    #[test]
    fn a_header_rank_that_hides_a_peer_record_is_refused() {
        let dir = TempDir::new("header-rank");
        let mut peer = record();
        peer.domain_digest = [0x22; 32];
        let key = CheckpointKey::for_record(&peer, PACKAGE, ARM_DENSE).expect("peer key");
        let path = key.path(dir.path());
        write(&path, &key, &peer).expect("write");
        // A writer that stamps this rank's domain into the header cannot make
        // the peer payload restorable: the record's own domain is checked too.
        let mut lying = key;
        lying.rank = record().domain_digest;
        let mut bytes = fs::read(&path).expect("read file");
        bytes[64..96].copy_from_slice(&lying.rank);
        fs::write(&path, &bytes).expect("rewrite header");
        assert!(read(&path, &lying).is_err());
    }

    #[test]
    fn a_flipped_payload_byte_is_refused() {
        let dir = TempDir::new("flip");
        let record = record();
        let key = CheckpointKey::for_record(&record, PACKAGE, ARM_DENSE).expect("key");
        let path = key.path(dir.path());
        write(&path, &key, &record).expect("write");
        let mut bytes = fs::read(&path).expect("read file");
        bytes[HEADER_BYTES + 8] ^= 0xff;
        fs::write(&path, &bytes).expect("write file");
        assert!(read(&path, &key).is_err());
    }

    #[test]
    fn a_header_key_that_disagrees_with_the_record_is_refused() {
        let dir = TempDir::new("forged-header");
        let record = record();
        let key = CheckpointKey::for_record(&record, PACKAGE, ARM_DENSE).expect("key");
        let path = key.path(dir.path());
        write(&path, &key, &record).expect("write");
        let mut bytes = fs::read(&path).expect("read file");
        bytes[96..112].fill(0);
        bytes[112..120].copy_from_slice(&128u64.to_le_bytes());
        fs::write(&path, &bytes).expect("write file");
        let forged = CheckpointKey {
            span_tokens: 128,
            chain: [0; 16],
            ..key
        };
        assert!(read(&path, &forged).is_err());
    }

    #[test]
    fn a_truncated_or_trailing_file_is_refused() {
        let dir = TempDir::new("length");
        let record = record();
        let key = CheckpointKey::for_record(&record, PACKAGE, ARM_DENSE).expect("key");
        let path = key.path(dir.path());
        write(&path, &key, &record).expect("write");
        let bytes = fs::read(&path).expect("read file");
        fs::write(&path, &bytes[..bytes.len() - 1]).expect("truncate");
        assert!(read(&path, &key).is_err());
        let mut trailing = bytes;
        trailing.push(0);
        fs::write(&path, &trailing).expect("append");
        assert!(read(&path, &key).is_err());
    }

    #[test]
    fn write_refuses_a_record_that_does_not_match_the_key() {
        let dir = TempDir::new("write-mismatch");
        let record = record();
        let key = CheckpointKey::for_record(&record, PACKAGE, ARM_DENSE).expect("key");
        let forged = CheckpointKey {
            span_tokens: 128,
            ..key
        };
        let path = forged.path(dir.path());
        assert!(write(&path, &forged, &record).is_err());
        assert!(!path.exists());
    }
}
