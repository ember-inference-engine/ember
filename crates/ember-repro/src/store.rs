//! Content-addressed store for packages and kernels.
//!
//! Layout under the store root:
//!
//! ```text
//! blobs/sha256/<aa>/<bb>/<64-hex>      the committed bytes
//! meta/sha256/<aa>/<bb>/<64-hex>.json  kind, size, origin name
//! tmp/                                 same-filesystem rename landing zone
//! ```
//!
//! `aa`/`bb` are the first two bytes of the digest, so a store with many
//! entries stays filesystem-friendly. The content id is
//! `sha256:<64-hex>`; a receipt references that string instead of a host path.
//! `put` is idempotent and `get` re-hashes the bytes, so a truncated or
//! modified blob is refused rather than returned.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::Error;

const CHUNK: usize = 1 << 20;

/// The only store layout version.
pub const SCHEMA: &str = "flare.cas.meta.v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Package,
    Kernel,
    Recipe,
    Receipt,
}

impl Kind {
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Package => "package",
            Kind::Kernel => "kernel",
            Kind::Recipe => "recipe",
            Kind::Receipt => "receipt",
        }
    }

    pub fn parse(text: &str) -> Result<Self, Error> {
        match text {
            "package" => Ok(Kind::Package),
            "kernel" => Ok(Kind::Kernel),
            "recipe" => Ok(Kind::Recipe),
            "receipt" => Ok(Kind::Receipt),
            other => Err(Error::Store(format!(
                "unknown kind {other:?}; expected package, kernel, recipe or receipt"
            ))),
        }
    }
}

/// A validated `sha256:<hex>` content id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ContentId([u8; 32]);

impl ContentId {
    pub fn parse(text: &str) -> Result<Self, Error> {
        let hex = text
            .strip_prefix("sha256:")
            .ok_or_else(|| Error::Store(format!("content id {text:?} must start with sha256:")))?;
        if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(Error::Store(format!(
                "content id {text:?} must carry 64 hex characters"
            )));
        }
        let mut bytes = [0u8; 32];
        hex::decode_to_slice(hex, &mut bytes)
            .map_err(|e| Error::Store(format!("content id {text:?}: {e}")))?;
        Ok(Self(bytes))
    }

    pub fn from_digest(digest: [u8; 32]) -> Self {
        Self(digest)
    }

    pub fn digest(self) -> [u8; 32] {
        self.0
    }

    pub fn hex(self) -> String {
        hex::encode(self.0)
    }

    pub fn uri(self) -> String {
        format!("sha256:{}", self.hex())
    }

    fn shard(self) -> (String, String) {
        let h = self.hex();
        (h[0..2].to_string(), h[2..4].to_string())
    }
}

impl std::fmt::Display for ContentId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.uri())
    }
}

/// One stored blob's metadata.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StoredBlob {
    pub schema: String,
    pub content_id: String,
    pub kind: Kind,
    pub bytes: u64,
    pub sha256: String,
    /// The origin filename, for humans. Never used to locate the blob.
    pub name: String,
}

#[derive(Debug, Clone)]
pub struct Store {
    root: PathBuf,
}

impl Store {
    pub fn open(root: impl Into<PathBuf>) -> Result<Self, Error> {
        let root = root.into();
        fs::create_dir_all(root.join("blobs/sha256"))?;
        fs::create_dir_all(root.join("meta/sha256"))?;
        fs::create_dir_all(root.join("tmp"))?;
        Ok(Self { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn blob_path(&self, id: ContentId) -> PathBuf {
        let (a, b) = id.shard();
        self.root
            .join("blobs/sha256")
            .join(a)
            .join(b)
            .join(id.hex())
    }

    pub fn meta_path(&self, id: ContentId) -> PathBuf {
        let (a, b) = id.shard();
        self.root
            .join("meta/sha256")
            .join(a)
            .join(b)
            .join(format!("{}.json", id.hex()))
    }

    /// Copy `source` into the store, hashing as it copies. Returns the
    /// content id; the metadata records the origin filename but never the
    /// origin path.
    pub fn put_file(&self, kind: Kind, source: &Path) -> Result<StoredBlob, Error> {
        let name = source
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("blob")
            .to_string();
        let tmp = self.tmp_path("put");
        let (digest, bytes): ([u8; 32], u64) = {
            let mut src = File::open(source)
                .map_err(|e| Error::Store(format!("{}: {e}", source.display())))?;
            let mut dst = File::create(&tmp)?;
            let mut hasher = Sha256::new();
            let mut buf = vec![0u8; CHUNK];
            let mut total = 0u64;
            loop {
                let n = src.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
                dst.write_all(&buf[..n])?;
                total += n as u64;
            }
            dst.sync_all()?;
            (hasher.finalize().into(), total)
        };
        self.land(kind, digest, bytes, name, &tmp)
    }

    /// Store an in-memory blob.
    pub fn put_bytes(&self, kind: Kind, bytes: &[u8], name: &str) -> Result<StoredBlob, Error> {
        let tmp = self.tmp_path("put");
        {
            let mut dst = File::create(&tmp)?;
            dst.write_all(bytes)?;
            dst.sync_all()?;
        }
        let digest = Sha256::digest(bytes).into();
        self.land(kind, digest, bytes.len() as u64, name.to_string(), &tmp)
    }

    fn land(
        &self,
        kind: Kind,
        digest: [u8; 32],
        bytes: u64,
        name: String,
        tmp: &Path,
    ) -> Result<StoredBlob, Error> {
        let id = ContentId::from_digest(digest);
        let blob = self.blob_path(id);
        if let Some(parent) = blob.parent() {
            fs::create_dir_all(parent)?;
        }
        if blob.is_file() {
            // A same-length blob can still be corrupt. Re-hash it; replace it
            // with the freshly verified copy if it does not match the address.
            if digest_file(&blob)? == id.digest() {
                let _ = fs::remove_file(tmp);
            } else {
                fs::rename(tmp, &blob)?;
            }
        } else {
            fs::rename(tmp, &blob)?;
        }
        let meta = StoredBlob {
            schema: SCHEMA.to_string(),
            content_id: id.uri(),
            kind,
            bytes,
            sha256: id.hex(),
            name,
        };
        let meta_path = self.meta_path(id);
        if let Some(parent) = meta_path.parent() {
            fs::create_dir_all(parent)?;
        }
        if !meta_path.is_file() {
            let tmp_meta = self.tmp_path("meta");
            fs::write(&tmp_meta, serde_json::to_vec_pretty(&meta)?)?;
            fs::rename(&tmp_meta, &meta_path)?;
        }
        // A second put of the same bytes may name a different kind/origin.
        // Return what is actually persisted, not the unpersisted candidate.
        self.meta(id)
    }

    /// Verify and copy a blob to `out`.
    ///
    /// The temporary file is written next to `out`, not inside the store, so
    /// `get` works when the store and the destination are on different
    /// filesystems (the final rename is then same-filesystem).
    pub fn get(&self, id: ContentId, out: &Path) -> Result<StoredBlob, Error> {
        let blob = self.blob_path(id);
        if let Some(parent) = out.parent() {
            fs::create_dir_all(parent)?;
        }
        let name = out.file_name().and_then(|n| n.to_str()).unwrap_or("blob");
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp = out.with_file_name(format!(".{name}.ember-get-{}-{nanos}", std::process::id()));
        let (digest, bytes): ([u8; 32], u64) = {
            let mut src = File::open(&blob)
                .map_err(|e| Error::Store(format!("content {}: {e}", id.uri())))?;
            let mut dst = File::create(&tmp)?;
            let mut hasher = Sha256::new();
            let mut buf = vec![0u8; CHUNK];
            let mut total = 0u64;
            loop {
                let n = src.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
                dst.write_all(&buf[..n])?;
                total += n as u64;
            }
            dst.sync_all()?;
            (hasher.finalize().into(), total)
        };
        if digest != id.digest() {
            let _ = fs::remove_file(&tmp);
            return Err(Error::Store(format!(
                "content {} is corrupt: bytes hash to {}, not the id",
                id.uri(),
                hex::encode(digest)
            )));
        }
        if let Err(e) = fs::rename(&tmp, out) {
            let _ = fs::remove_file(&tmp);
            return Err(Error::Store(format!(
                "content {}: cannot land {}: {e}",
                id.uri(),
                out.display()
            )));
        }
        let meta = self.meta(id)?;
        if meta.bytes != bytes {
            return Err(Error::Store(format!(
                "content {} metadata says {} B but the blob is {bytes} B",
                id.uri(),
                meta.bytes
            )));
        }
        Ok(meta)
    }

    /// Read a blob after verifying its digest.
    pub fn read(&self, id: ContentId) -> Result<Vec<u8>, Error> {
        let mut file = File::open(self.blob_path(id))
            .map_err(|e| Error::Store(format!("content {}: {e}", id.uri())))?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        let digest: [u8; 32] = Sha256::digest(&bytes).into();
        if digest != id.digest() {
            return Err(Error::Store(format!(
                "content {} is corrupt: bytes hash to {}",
                id.uri(),
                hex::encode(digest)
            )));
        }
        Ok(bytes)
    }

    pub fn meta(&self, id: ContentId) -> Result<StoredBlob, Error> {
        let path = self.meta_path(id);
        let raw = fs::read(&path)
            .map_err(|e| Error::Store(format!("content {} has no metadata: {e}", id.uri())))?;
        let meta: StoredBlob = serde_json::from_slice(&raw)?;
        if meta.schema != SCHEMA || meta.content_id != id.uri() {
            return Err(Error::Store(format!(
                "content {} metadata disagrees with the id",
                id.uri()
            )));
        }
        Ok(meta)
    }

    pub fn has(&self, id: ContentId) -> bool {
        self.blob_path(id).is_file()
    }

    /// Every metadata record in the store, sorted by content id.
    pub fn list(&self) -> Result<Vec<StoredBlob>, Error> {
        let mut out = Vec::new();
        let root = self.root.join("meta/sha256");
        let mut stack = vec![root];
        while let Some(dir) = stack.pop() {
            for entry in fs::read_dir(&dir)? {
                let entry = entry?;
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().and_then(|e| e.to_str()) == Some("json") {
                    let raw = fs::read(&path)?;
                    if let Ok(meta) = serde_json::from_slice::<StoredBlob>(&raw) {
                        out.push(meta);
                    }
                }
            }
        }
        out.sort_by(|a, b| a.content_id.cmp(&b.content_id));
        Ok(out)
    }

    fn tmp_path(&self, what: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        self.root
            .join("tmp")
            .join(format!("{what}-{}-{nanos}", std::process::id()))
    }
}

impl StoredBlob {
    pub fn content_id(&self) -> Result<ContentId, Error> {
        ContentId::parse(&self.content_id)
    }
}

fn digest_file(path: &Path) -> Result<[u8; 32], Error> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; CHUNK];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "ember-repro-store-{tag}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    #[test]
    fn put_get_is_content_addressed_and_idempotent() {
        let root = temp_root("roundtrip");
        let store = Store::open(&root).unwrap();
        let meta = store
            .put_bytes(Kind::Package, b"package bytes", "pkg.bin")
            .unwrap();
        assert_eq!(
            meta.content_id,
            format!("sha256:{}", hex::encode(Sha256::digest(b"package bytes")))
        );
        assert_eq!(meta.kind, Kind::Package);
        assert!(store.has(meta.content_id().unwrap()));
        let again = store
            .put_bytes(Kind::Package, b"package bytes", "other.bin")
            .unwrap();
        assert_eq!(again.content_id, meta.content_id);
        // The persisted record wins: the second put must not claim a new name.
        assert_eq!(again.name, "pkg.bin");
        assert_eq!(store.meta(meta.content_id().unwrap()).unwrap(), again);
        let out = root.join("out.bin");
        let fetched = store.get(meta.content_id().unwrap(), &out).unwrap();
        assert_eq!(fetched.content_id, meta.content_id);
        assert_eq!(fs::read(out).unwrap(), b"package bytes");
        assert_eq!(store.list().unwrap().len(), 1);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn get_lands_in_a_nested_destination() {
        let root = temp_root("nested");
        let store = Store::open(&root).unwrap();
        let meta = store
            .put_bytes(Kind::Package, b"nested destination", "pkg.bin")
            .unwrap();
        let out = root.join("a/b/c/out.bin");
        store.get(meta.content_id().unwrap(), &out).unwrap();
        assert_eq!(fs::read(&out).unwrap(), b"nested destination");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn put_repairs_a_same_length_corrupt_blob() {
        let root = temp_root("repair");
        let store = Store::open(&root).unwrap();
        let meta = store.put_bytes(Kind::Kernel, b"four", "k.cubin").unwrap();
        let id = meta.content_id().unwrap();
        fs::write(store.blob_path(id), b"evil").unwrap();
        let again = store.put_bytes(Kind::Kernel, b"four", "k.cubin").unwrap();
        assert_eq!(again.content_id, meta.content_id);
        assert_eq!(store.read(id).unwrap(), b"four");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn corrupt_blob_is_refused_on_get() {
        let root = temp_root("corrupt");
        let store = Store::open(&root).unwrap();
        let meta = store.put_bytes(Kind::Kernel, b"kernel", "k.cubin").unwrap();
        let id = meta.content_id().unwrap();
        fs::write(store.blob_path(id), b"tampered").unwrap();
        let err = store.get(id, &root.join("out")).unwrap_err().to_string();
        assert!(err.contains("is corrupt"), "{err}");
        assert!(!root.join("out").exists());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn content_id_requires_sha256_prefix_and_64_hex() {
        assert!(ContentId::parse("sha256:abc").is_err());
        assert!(ContentId::parse(&"a".repeat(64)).is_err());
        let id = ContentId::from_digest([3u8; 32]);
        assert_eq!(ContentId::parse(&id.uri()).unwrap(), id);
    }

    #[test]
    fn meta_never_records_a_host_path() {
        let root = temp_root("nopath");
        let store = Store::open(&root).unwrap();
        let src = root.join("some/host/file.bin");
        fs::create_dir_all(src.parent().unwrap()).unwrap();
        fs::write(&src, b"x").unwrap();
        let meta = store.put_file(Kind::Package, &src).unwrap();
        assert_eq!(meta.name, "file.bin");
        let raw = fs::read_to_string(store.meta_path(meta.content_id().unwrap())).unwrap();
        assert!(!raw.contains(&root.display().to_string()));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn put_file_streams_a_large_blob() {
        let root = temp_root("stream");
        let store = Store::open(&root).unwrap();
        let src = root.join("large.bin");
        let data = vec![0x5a; 3 * CHUNK + 7];
        fs::write(&src, &data).unwrap();
        let meta = store.put_file(Kind::Kernel, &src).unwrap();
        assert_eq!(meta.bytes, data.len() as u64);
        assert_eq!(store.read(meta.content_id().unwrap()).unwrap(), data);
        fs::remove_dir_all(root).unwrap();
    }
}
