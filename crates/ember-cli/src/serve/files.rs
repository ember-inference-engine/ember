//! The Anthropic Files API's bounded in-memory store, its multipart reader and
//! the Messages-block resolution that inlines an uploaded document.
//!
//! chat-demo uploads an attachment once and then sends a `document` (or
//! `image`) block whose `source` names the returned `file_id`. Nothing on that
//! path needs a device: an upload is bytes, and a text document becomes one
//! more text block before tokenization. Files live for the life of the process,
//! are scoped to the credential that uploaded them, and are bounded by count
//! and total bytes so a browser cannot grow the process without limit. Every
//! rank keeps its own copy under the same content-derived id (`upload_id`), so
//! the world front's body comparison sees one answer.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::protocols::ProtocolError;

/// At most this many files are held at once.
pub(super) const MAX_FILES: usize = 64;
/// All stored bytes together. Two maximum-size uploads fit; a text-document
/// workload fits many more.
pub(super) const MAX_STORE_BYTES: usize = 64 * 1024 * 1024;
/// The most document text one request may expand to, summed over every
/// reference.
///
/// A reference costs tens of bytes of JSON and can name a multi-megabyte
/// upload, so without a bound the resolved request is unbounded even though
/// the body is not: one request naming a 32 MiB upload a hundred thousand
/// times would ask for terabytes. The bound is the request-body bound, which
/// makes the expansion no more expensive than the largest body the front
/// accepts, and it is checked while the request is rewritten, before the
/// Messages parser and tokenizer see it.
pub(super) const MAX_RESOLVED_DOCUMENTS: usize = super::MAX_REQUEST_BODY_BYTES;
/// RFC 2046 bounds a boundary line at 70 characters.
const MAX_BOUNDARY_BYTES: usize = 70;
/// Parts in one multipart body. chat-demo sends exactly one `file` field.
const MAX_PARTS: usize = 32;

/// One rank's store. `Serving` owns one instance; the lock is never held
/// across a device operation.
///
/// Every rank of a world gets the same upload (the world front forwards a
/// non-generation request to all of them), so an id must not depend on what
/// that rank happened to hold or on its clock: it is a content address
/// ([`upload_id`]), and every rank mints the same one and stores the same bytes.
pub(super) struct FileStore {
    inner: Mutex<StoreInner>,
    empty: AtomicBool,
}

impl Default for FileStore {
    fn default() -> Self {
        Self {
            inner: Mutex::new(StoreInner::default()),
            empty: AtomicBool::new(true),
        }
    }
}

#[derive(Default)]
struct StoreInner {
    files: BTreeMap<String, StoredFile>,
    bytes: usize,
}

/// The id of one upload: a content address over the credential scope, the
/// filename and the bytes.
///
/// A per-rank counter or wall clock cannot be part of it. Two ranks compare
/// their 200 bodies, and `docs/348` §3 forbids a rank-local clock in an id; a
/// rank whose history differed would mint a different id, the world front would
/// read the two bodies as a disagreement and abort the world, and the id the
/// client received would exist on one rank only.
fn upload_id(scope: &str, filename: &str, bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(scope.as_bytes());
    hasher.update([0]);
    hasher.update(filename.as_bytes());
    hasher.update([0]);
    hasher.update(bytes);
    // chat-demo extracts a failed id with `/file-api-[\w-]+/`, so the prefix
    // lets it reset exactly the attachment that went stale.
    format!("file-api-{}", &hex::encode(hasher.finalize())[..32])
}

#[derive(Clone, Debug)]
struct StoredFile {
    filename: String,
    media_type: String,
    bytes: Arc<[u8]>,
    scope: String,
}

impl FileStore {
    fn lock(&self) -> std::sync::MutexGuard<'_, StoreInner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.empty.load(Ordering::Acquire)
    }

    /// Store one uploaded file. A full store refuses the upload rather than
    /// evicting a file a live request may still name.
    fn insert(
        &self,
        scope: &str,
        filename: String,
        media_type: String,
        bytes: Vec<u8>,
    ) -> Result<Value, ProtocolError> {
        // Hash up to 32 MiB of upload bytes before taking the store mutex so
        // concurrent `/v1/messages` lookups do not block behind SHA-256.
        let id = upload_id(scope, &filename, &bytes);
        let created_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|elapsed| elapsed.as_secs())
            .unwrap_or(0);
        let size = bytes.len();
        let mut inner = self.lock();
        // The same scope, name and bytes are the same file: a retried upload
        // replaces its metadata and keeps its slot instead of failing at the
        // count bound with its own copy.
        if let Some(existing) = inner.files.get_mut(&id) {
            existing.filename = filename.clone();
            existing.media_type = media_type.clone();
            existing.scope = scope.to_string();
            return Ok(file_json(&id, &filename, &media_type, size, created_at));
        }
        if inner.files.len() >= MAX_FILES {
            // chat-demo recognises this wording on a 400 and shows its file
            // count-limit toast with this number.
            return Err(ProtocolError::bad_request(format!(
                "User file count limit exceeded: this server holds at most limit {MAX_FILES} files"
            )));
        }
        if inner.bytes.saturating_add(size) > MAX_STORE_BYTES {
            return Err(too_large(format!(
                "file store is full ({} of {MAX_STORE_BYTES} bytes); delete a file and retry",
                inner.bytes
            )));
        }
        inner.bytes = inner.bytes.saturating_add(size);
        inner.files.insert(
            id.clone(),
            StoredFile {
                filename: filename.clone(),
                media_type: media_type.clone(),
                bytes: Arc::from(bytes),
                scope: scope.to_string(),
            },
        );
        self.empty.store(false, Ordering::Release);
        Ok(file_json(&id, &filename, &media_type, size, created_at))
    }

    fn lookup(&self, id: &str, scope: &str) -> Result<StoredFile, ProtocolError> {
        let inner = self.lock();
        match inner.files.get(id) {
            Some(file) if file.scope == scope => Ok(file.clone()),
            _ => Err(missing_reference(id)),
        }
    }

    fn check_exists(&self, id: &str, scope: &str) -> Result<(), ProtocolError> {
        let inner = self.lock();
        match inner.files.get(id) {
            Some(file) if file.scope == scope => Ok(()),
            _ => Err(missing_reference(id)),
        }
    }

    fn delete(&self, id: &str, scope: &str) -> Result<Value, ProtocolError> {
        let mut inner = self.lock();
        match inner.files.get(id) {
            Some(file) if file.scope == scope => {}
            _ => return Err(not_found(id)),
        }
        let file = inner
            .files
            .remove(id)
            .expect("the checked file is present under the same lock");
        inner.bytes = inner.bytes.saturating_sub(file.bytes.len());
        if inner.files.is_empty() {
            self.empty.store(true, Ordering::Release);
        }
        Ok(json!({"id": id, "type": "file_deleted"}))
    }
}

/// A Messages reference to an id this server cannot resolve. The wording is
/// the one chat-demo matches (400 `fileIdMissing`): it clears that attachment's
/// server id and re-uploads the local original before retrying.
fn missing_reference(id: &str) -> ProtocolError {
    ProtocolError::bad_request(format!(
        "file_ids do not exist or are not created under your account: {id}"
    ))
}

/// A delete of an id this server does not hold — or one uploaded by another
/// credential. Anthropic reports an unknown file as 404.
fn not_found(id: &str) -> ProtocolError {
    ProtocolError {
        status: 404,
        message: format!("file {id} was not found"),
        code: None,
    }
}

fn too_large(message: String) -> ProtocolError {
    ProtocolError {
        status: 413,
        message,
        code: Some("request_too_large"),
    }
}

fn file_json(id: &str, filename: &str, media_type: &str, size: usize, created_at: u64) -> Value {
    let created = UNIX_EPOCH + std::time::Duration::from_secs(created_at);
    json!({
        "id": id,
        "type": "file",
        "filename": filename,
        "mime_type": media_type,
        "size_bytes": size,
        "created_at": crate::protocols::ollama_created_at(created),
        "downloadable": false,
    })
}

/// SHA-256 hex digest of the empty credential (`""`), shared when auth is off
/// and neither `x-api-key` nor `Authorization` presents a key.
const EMPTY_SCOPE_HEX: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

/// The scope an upload or a file reference belongs to: the SHA-256 hash of the
/// presented credential. Messages auth reads `Authorization: Bearer <key>` and
/// `x-api-key: <key>` as the same credential, so both spellings of one key
/// resolve to one scope. With auth off and neither header present every client
/// hashes the empty credential and therefore shares one scope, so the isolation
/// exists only when a credential is present.
pub(super) fn scope(headers: &str) -> Cow<'static, str> {
    scope_cow_from_values(
        super::header_value(headers, "x-api-key"),
        super::header_value(headers, "authorization"),
    )
}

pub(super) fn scope_from_values(api_key: Option<&str>, authorization: Option<&str>) -> String {
    scope_cow_from_values(api_key, authorization).into_owned()
}

fn scope_cow_from_values(api_key: Option<&str>, authorization: Option<&str>) -> Cow<'static, str> {
    let credential = api_key
        .filter(|value| !value.is_empty())
        .or_else(|| {
            // `authorize` accepts exactly this scheme, so the scope strips the
            // same prefix; a bare or other-scheme value is hashed as sent.
            authorization.map(|value| value.strip_prefix("Bearer ").unwrap_or(value))
        })
        .unwrap_or("");
    if credential.is_empty() {
        return Cow::Borrowed(EMPTY_SCOPE_HEX);
    }
    Cow::Owned(hex::encode(Sha256::digest(credential.as_bytes())))
}

/// `POST /v1/files`: read the `purpose` and `file` parts of a multipart body
/// and store the file. The response is the Anthropic file object chat-demo
/// keeps as `file_id`.
pub(super) fn upload(
    store: &FileStore,
    body: &[u8],
    headers: &str,
    scope: &str,
) -> Result<Value, ProtocolError> {
    let boundary = multipart_boundary(headers)?;
    let form = multipart_form(body, &boundary)?;
    if form.purpose.as_deref() == Some("rich_layout_recognition") {
        // chat-demo sends this purpose for PDF, Word and PowerPoint, whose
        // bytes it expects the server to parse into layout. This build links
        // no such parser, and the wording makes chat-demo show its localized
        // "could not parse the file" card (its `/Failed to recognize the
        // file/i` match) instead of a generic upload failure.
        return Err(ProtocolError::bad_request(
            "Failed to recognize the file: this build links no PDF, Word or PowerPoint \
             layout parser; upload text, Markdown, code, CSV or JSON",
        ));
    }
    let media_type = media_type_for(&form.filename, form.content_type.as_deref());
    store.insert(scope, form.filename, media_type, form.bytes)
}

/// `DELETE /v1/files/{id}`. A file the caller's credential did not upload is
/// reported exactly like an unknown id.
pub(super) fn delete(store: &FileStore, id: &str, scope: &str) -> Result<Value, ProtocolError> {
    if id.is_empty() || id.contains('/') {
        return Err(not_found(id));
    }
    store.delete(id, scope)
}

/// Replace every resolved `document` block with the text block the encoder
/// renders, and validate `image` blocks that name a file. Called after the
/// request JSON is parsed and before the Messages parser, so the existing
/// refusal for images and the existing text rendering stay one implementation.
#[cfg(test)]
pub(super) fn resolve_message_blocks(
    body: &mut Value,
    store: &FileStore,
    scope: &str,
) -> Result<(), ProtocolError> {
    resolve_message_blocks_with_limit(body, store, scope, MAX_RESOLVED_DOCUMENTS)
}

/// Like [`resolve_message_blocks`], resolving the credential scope lazily from
/// `headers` only when a `document` or `image` block actually names a `file`
/// source so ordinary text/tool `/v1/messages` turns avoid header scanning and
/// SHA-256 hashing.
pub(super) fn resolve_message_blocks_for_headers(
    body: &mut Value,
    store: &FileStore,
    headers: &str,
) -> Result<(), ProtocolError> {
    let mut scope_source = ScopeSource::LazyHeaders {
        headers,
        cached: None,
    };
    resolve_message_blocks_inner(body, store, &mut scope_source, MAX_RESOLVED_DOCUMENTS)
}

enum ScopeSource<'a> {
    #[cfg(test)]
    Fixed(&'a str),
    LazyHeaders {
        headers: &'a str,
        cached: Option<Cow<'static, str>>,
    },
}

impl ScopeSource<'_> {
    fn resolve(&mut self) -> &str {
        match self {
            #[cfg(test)]
            Self::Fixed(scope) => scope,
            Self::LazyHeaders { headers, cached } => {
                if cached.is_none() {
                    *cached = Some(scope(headers));
                }
                cached.as_deref().expect("scope was just populated")
            }
        }
    }
}

enum BlockKind {
    Document,
    Image,
}

struct ValidatedDocument {
    filename: String,
    bytes: Arc<[u8]>,
    formatted_len: usize,
}

impl ValidatedDocument {
    fn format_text(&self) -> String {
        let utf8 =
            std::str::from_utf8(&self.bytes).expect("validated document bytes remain valid UTF-8");
        if self.filename.is_empty() {
            utf8.to_owned()
        } else {
            // The model needs to know which attachment it is reading when a
            // turn carries more than one. The marker is ordinary text, not a
            // protocol block, so every chat template renders it.
            let mut out = String::with_capacity(self.formatted_len);
            out.push_str("[document: ");
            out.push_str(&self.filename);
            out.push_str("]\n");
            out.push_str(utf8);
            out
        }
    }
}

fn expansion_limit_error(expanded: usize, limit: usize) -> ProtocolError {
    ProtocolError::bad_request(format!(
        "document attachments exceed the per-request limit: this request \
         would inline {expanded} bytes of document text and the limit is \
         {limit}"
    ))
}

fn validate_text_media_type(media_type: &str) -> Result<(), ProtocolError> {
    if !is_text_media_type(media_type) {
        if media_type.eq_ignore_ascii_case("application/pdf") {
            return Err(ProtocolError::bad_request(
                "PDF documents are not supported: this build links no text extractor; \
                 upload the extracted text or a text-like file",
            ));
        }
        return Err(ProtocolError::bad_request(format!(
            "document media type {media_type} is not supported: send text, Markdown, code, \
             CSV or JSON"
        )));
    }
    Ok(())
}

/// [`resolve_message_blocks`] with the expansion bound as an argument, so a
/// test can drive a small bound through the same code the handler runs.
#[cfg(test)]
fn resolve_message_blocks_with_limit(
    body: &mut Value,
    store: &FileStore,
    scope: &str,
    limit: usize,
) -> Result<(), ProtocolError> {
    let mut scope_source = ScopeSource::Fixed(scope);
    resolve_message_blocks_inner(body, store, &mut scope_source, limit)
}

fn resolve_message_blocks_inner(
    body: &mut Value,
    store: &FileStore,
    scope_source: &mut ScopeSource<'_>,
    limit: usize,
) -> Result<(), ProtocolError> {
    let Some(turns) = body.get_mut("messages").and_then(Value::as_array_mut) else {
        return Ok(());
    };
    // One lookup and UTF-8 validation per id, however many blocks name it,
    // without cloning multi-MiB bytes into a side cache for single-use files.
    let mut resolved: HashMap<String, ValidatedDocument> = HashMap::new();
    let mut expanded = 0usize;
    for turn in turns {
        let Some(blocks) = turn.get_mut("content").and_then(Value::as_array_mut) else {
            continue;
        };
        for block in blocks {
            let kind = match block.get("type").and_then(Value::as_str) {
                Some("document") => BlockKind::Document,
                Some("image") => BlockKind::Image,
                _ => continue,
            };
            match kind {
                BlockKind::Document => {
                    if block
                        .get("cache_control")
                        .is_some_and(|value| !value.is_null())
                    {
                        // The text and system surfaces refuse this field, and
                        // the rewrite would drop it silently.
                        return Err(ProtocolError::bad_request(
                            "cache_control is not supported: this runtime does not cache \
                             prompt prefixes for clients",
                        ));
                    }
                    let source =
                        block
                            .get("source")
                            .and_then(Value::as_object)
                            .ok_or_else(|| {
                                ProtocolError::bad_request("a document block needs a source")
                            })?;
                    let source_kind =
                        source.get("type").and_then(Value::as_str).ok_or_else(|| {
                            ProtocolError::bad_request("a document source needs a type")
                        })?;
                    let text = match source_kind {
                        "file" => {
                            let id = file_id(block)?;
                            if let Some(doc) = resolved.get(id) {
                                let next_expanded = expanded.saturating_add(doc.formatted_len);
                                if next_expanded > limit {
                                    return Err(expansion_limit_error(next_expanded, limit));
                                }
                                expanded = next_expanded;
                                doc.format_text()
                            } else {
                                let file = store.lookup(id, scope_source.resolve())?;
                                validate_text_media_type(&file.media_type)?;
                                let utf8 = std::str::from_utf8(&file.bytes).map_err(|_| {
                                    ProtocolError::bad_request(
                                        "document bytes are not UTF-8; only text-like documents \
                                         can be inlined",
                                    )
                                })?;
                                let formatted_len = if file.filename.is_empty() {
                                    utf8.len()
                                } else {
                                    "[document: "
                                        .len()
                                        .saturating_add(file.filename.len())
                                        .saturating_add("]\n".len())
                                        .saturating_add(utf8.len())
                                };
                                let next_expanded = expanded.saturating_add(formatted_len);
                                if next_expanded > limit {
                                    return Err(expansion_limit_error(next_expanded, limit));
                                }
                                expanded = next_expanded;
                                let doc = ValidatedDocument {
                                    filename: file.filename,
                                    bytes: file.bytes,
                                    formatted_len,
                                };
                                let text = doc.format_text();
                                resolved.insert(id.to_owned(), doc);
                                text
                            }
                        }
                        "text" => {
                            let data = source
                                .get("data")
                                .or_else(|| source.get("text"))
                                .and_then(Value::as_str)
                                .ok_or_else(|| {
                                    ProtocolError::bad_request(
                                        "a text document source needs its data",
                                    )
                                })?;
                            let media_type = source
                                .get("media_type")
                                .and_then(Value::as_str)
                                .unwrap_or("text/plain");
                            validate_text_media_type(media_type)?;
                            let next_expanded = expanded.saturating_add(data.len());
                            if next_expanded > limit {
                                return Err(expansion_limit_error(next_expanded, limit));
                            }
                            expanded = next_expanded;
                            data.to_owned()
                        }
                        other => {
                            return Err(ProtocolError::bad_request(format!(
                                "document source type {other} is not supported: upload the bytes \
                                 with POST /v1/files and send a source of type file"
                            )));
                        }
                    };
                    *block = json!({"type": "text", "text": text});
                }
                BlockKind::Image => {
                    // The Messages surface refuses images (the vision lanes
                    // are the chat routes). Still resolve a file source so a
                    // stale id is reported as a missing file, not as a
                    // misleading image-capability error.
                    if block
                        .get("source")
                        .and_then(|source| source.get("type"))
                        .and_then(Value::as_str)
                        == Some("file")
                    {
                        let id = file_id(block)?;
                        store.check_exists(id, scope_source.resolve())?;
                    }
                }
            }
        }
    }
    Ok(())
}

fn file_id(block: &Value) -> Result<&str, ProtocolError> {
    block
        .get("source")
        .and_then(|source| source.get("file_id"))
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
        .ok_or_else(|| {
            ProtocolError::bad_request("a file source needs a nonempty file_id from POST /v1/files")
        })
}

/// The media types this build can turn into one text block. Any `text/*` is
/// accepted; the short list covers the application-typed formats a browser
/// file picker reports for the source-code cases chat-demo attaches.
fn is_text_media_type(media_type: &str) -> bool {
    media_type
        .get(..5)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("text/"))
        || [
            "application/json",
            "application/xml",
            "application/yaml",
            "application/x-yaml",
            "application/toml",
            "application/javascript",
            "application/x-javascript",
            "application/x-sh",
            "application/x-python",
            "application/sql",
        ]
        .iter()
        .any(|allowed| media_type.eq_ignore_ascii_case(allowed))
}

/// A declared part type wins unless it is empty or the generic
/// `application/octet-stream`; those two fall back to the filename extension, so
/// a browser part that declares octet-stream for `notes.md` is stored as
/// Markdown and the document path can inline it. An unknown extension stays
/// `application/octet-stream`, so it is refused by name rather than guessed to
/// be text.
fn media_type_for(filename: &str, declared: Option<&str>) -> String {
    if let Some(declared) = declared {
        let media_type = declared.split(';').next().unwrap_or("").trim();
        if !media_type.is_empty() && !media_type.eq_ignore_ascii_case("application/octet-stream") {
            return media_type.to_ascii_lowercase();
        }
    }
    let extension = filename
        .rsplit_once('.')
        .map(|(_, extension)| extension.to_ascii_lowercase())
        .unwrap_or_default();
    match extension.as_str() {
        "txt" | "log" => "text/plain",
        "md" | "markdown" => "text/markdown",
        "csv" => "text/csv",
        "json" => "application/json",
        "yaml" | "yml" => "application/x-yaml",
        "toml" => "application/toml",
        "xml" => "application/xml",
        "html" | "htm" => "text/html",
        "css" => "text/css",
        "js" | "mjs" => "application/javascript",
        "ts" => "text/x-typescript",
        "py" => "application/x-python",
        "sh" | "bash" => "application/x-sh",
        "sql" => "application/sql",
        "rs" | "c" | "h" | "cc" | "cpp" | "hpp" | "go" | "java" | "kt" | "rb" | "php" | "lua"
        | "swift" | "scala" | "zig" => "text/plain",
        "pdf" => "application/pdf",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        _ => "application/octet-stream",
    }
    .to_string()
}

fn multipart_boundary(headers: &str) -> Result<String, ProtocolError> {
    let content_type = super::header_value(headers, "content-type").ok_or_else(|| {
        ProtocolError::bad_request(
            "POST /v1/files needs a multipart/form-data body with one file field",
        )
    })?;
    let mut pieces = content_type.split(';');
    if !pieces
        .next()
        .unwrap_or("")
        .trim()
        .eq_ignore_ascii_case("multipart/form-data")
    {
        return Err(ProtocolError::bad_request(
            "POST /v1/files needs a multipart/form-data body with one file field",
        ));
    }
    let mut boundary = None;
    for piece in pieces {
        let Some((name, value)) = piece.split_once('=') else {
            continue;
        };
        if name.trim().eq_ignore_ascii_case("boundary") {
            boundary = Some(value.trim().trim_matches('"').to_string());
        }
    }
    let boundary = boundary
        .filter(|boundary| !boundary.is_empty())
        .ok_or_else(|| ProtocolError::bad_request("multipart body has no boundary"))?;
    if boundary.len() > MAX_BOUNDARY_BYTES {
        return Err(ProtocolError::bad_request(
            "multipart boundary is longer than 70 bytes",
        ));
    }
    Ok(boundary)
}

/// The one upload body. chat-demo sends `purpose` before `file`; the scanner
/// reads every part anyway, so a client that orders them the other way still
/// works.
#[derive(Debug)]
struct MultipartForm {
    purpose: Option<String>,
    filename: String,
    content_type: Option<String>,
    bytes: Vec<u8>,
}

/// Read the `purpose` field and the first part named `file`. Other fields are
/// ignored, as the Files API has no use for them here.
fn multipart_form(body: &[u8], boundary: &str) -> Result<MultipartForm, ProtocolError> {
    let closing = format!("\r\n--{boundary}");
    let closing = closing.as_bytes();
    let delimiter = &closing[2..];
    let mut at = find(body, delimiter)
        .ok_or_else(|| ProtocolError::bad_request("multipart body has no opening boundary"))?;
    let mut purpose = None;
    let mut file: Option<(String, Option<String>, Vec<u8>)> = None;
    for _ in 0..MAX_PARTS {
        at += delimiter.len();
        let rest = &body[at..];
        if rest.starts_with(b"--") {
            break;
        }
        if !rest.starts_with(b"\r\n") {
            return Err(ProtocolError::bad_request(
                "multipart boundary is not followed by CRLF",
            ));
        }
        at += 2;
        let header_end = find(&body[at..], b"\r\n\r\n")
            .map(|offset| at + offset)
            .ok_or_else(|| ProtocolError::bad_request("multipart part has no header terminator"))?;
        let header_text = std::str::from_utf8(&body[at..header_end])
            .map_err(|_| ProtocolError::bad_request("multipart part headers are not UTF-8"))?;
        let headers = part_headers(header_text)?;
        let data_at = header_end + 4;
        let next = find(&body[data_at..], closing)
            .map(|offset| data_at + offset)
            .ok_or_else(|| ProtocolError::bad_request("multipart part has no closing boundary"))?;
        match headers.name.as_deref() {
            Some("purpose") => {
                purpose = Some(
                    String::from_utf8_lossy(&body[data_at..next])
                        .trim()
                        .to_string(),
                );
            }
            Some("file") if file.is_none() => {
                let filename = sanitize_filename(headers.filename.as_deref());
                file = Some((filename, headers.content_type, body[data_at..next].to_vec()));
            }
            _ => {}
        }
        at = next + 2;
    }
    match file {
        Some((filename, content_type, bytes)) => Ok(MultipartForm {
            purpose,
            filename,
            content_type,
            bytes,
        }),
        None => Err(ProtocolError::bad_request(
            "multipart body has no file field",
        )),
    }
}

struct PartHeaders {
    name: Option<String>,
    filename: Option<String>,
    content_type: Option<String>,
}

fn part_headers(text: &str) -> Result<PartHeaders, ProtocolError> {
    let mut headers = PartHeaders {
        name: None,
        filename: None,
        content_type: None,
    };
    for line in text.split("\r\n") {
        let Some((name, value)) = line.split_once(':') else {
            return Err(ProtocolError::bad_request(
                "multipart part header has no colon",
            ));
        };
        match name.trim().to_ascii_lowercase().as_str() {
            "content-disposition" => {
                let (disposition_name, filename) = disposition_attributes(value);
                headers.name = disposition_name;
                headers.filename = filename;
            }
            "content-type" => headers.content_type = Some(value.trim().to_string()),
            _ => {}
        }
    }
    Ok(headers)
}

/// `form-data; name="file"; filename="notes.md"`. Only the two attributes the
/// Files API consumes are decoded; a quoted value may escape `"` and `\`, and a
/// `;` inside quotes belongs to the value rather than separating attributes.
fn disposition_attributes(value: &str) -> (Option<String>, Option<String>) {
    let mut name = None;
    let mut filename = None;
    for piece in split_quoted(value, ';').into_iter().skip(1) {
        let Some((key, raw)) = piece.split_once('=') else {
            continue;
        };
        let decoded = unquote(raw.trim());
        match key.trim().to_ascii_lowercase().as_str() {
            "name" => name = Some(decoded),
            "filename" => filename = Some(decoded),
            _ => {}
        }
    }
    (name, filename)
}

/// Split on `separator` only outside a quoted string, keeping quotes and
/// escapes intact for `unquote`. A backslash escapes the next character inside
/// quotes; an unterminated quote swallows the remaining separators.
fn split_quoted(value: &str, separator: char) -> Vec<&str> {
    let mut pieces = Vec::new();
    let mut start = 0;
    let mut quoted = false;
    let mut escaped = false;
    for (at, ch) in value.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if quoted && ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == '"' {
            quoted = !quoted;
        } else if ch == separator && !quoted {
            pieces.push(&value[start..at]);
            start = at + ch.len_utf8();
        }
    }
    pieces.push(&value[start..]);
    pieces
}

fn unquote(value: &str) -> String {
    let value = value.strip_prefix('"').unwrap_or(value);
    let value = value.strip_suffix('"').unwrap_or(value);
    let mut out = String::with_capacity(value.len());
    let mut chars = value.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            if let Some(next) = chars.next() {
                out.push(next);
                continue;
            }
        }
        out.push(ch);
    }
    out
}

/// Keep only the basename: a browser may send a path, and the file is never
/// opened by name. An empty or dot-only name becomes `file`.
fn sanitize_filename(filename: Option<&str>) -> String {
    let filename = filename
        .unwrap_or("file")
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or("file")
        .trim();
    let filename = if filename.is_empty() || filename == "." || filename == ".." {
        "file"
    } else {
        filename
    };
    filename.chars().take(255).collect()
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let nlen = needle.len();
    if nlen == 0 || haystack.len() < nlen {
        return None;
    }
    let last = needle[nlen - 1];
    let prefix = &needle[..nlen - 1];
    let mut offset = nlen - 1;
    while offset < haystack.len() {
        let search_len = haystack.len() - offset;
        // SAFETY: `haystack.as_ptr().add(offset)` is valid for reads of
        // `search_len` bytes because `offset < haystack.len()` and
        // `offset + search_len == haystack.len()`.
        let found = unsafe {
            libc::memchr(
                haystack.as_ptr().add(offset).cast::<libc::c_void>(),
                i32::from(last),
                search_len,
            )
        };
        if found.is_null() {
            return None;
        }
        // SAFETY: `memchr` returned a non-null pointer within
        // `haystack.as_ptr().add(offset)..haystack.as_ptr().add(haystack.len())`.
        let end_pos = unsafe { found.cast::<u8>().offset_from(haystack.as_ptr()) as usize };
        let start = end_pos + 1 - nlen;
        if &haystack[start..end_pos] == prefix {
            return Some(start);
        }
        offset = end_pos + 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn multipart(boundary: &str, filename: &str, media_type: &str, data: &[u8]) -> Vec<u8> {
        multipart_parts(boundary, None, filename, media_type, data)
    }

    fn multipart_parts(
        boundary: &str,
        purpose: Option<&str>,
        filename: &str,
        media_type: &str,
        data: &[u8],
    ) -> Vec<u8> {
        let mut body = Vec::new();
        if let Some(purpose) = purpose {
            body.extend_from_slice(
                format!(
                    "--{boundary}\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\n\
                     {purpose}\r\n"
                )
                .as_bytes(),
            );
        }
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; \
                 filename=\"{filename}\"\r\nContent-Type: {media_type}\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(data);
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        body
    }

    fn headers(boundary: &str) -> String {
        format!(
            "Content-Type: multipart/form-data; boundary={boundary}\r\n\
             anthropic-beta: files-api-2025-04-14\r\n"
        )
    }

    #[test]
    fn a_multipart_body_round_trips_its_file_part() {
        let body = multipart("XYZ", "notes.md", "text/markdown", b"# Notes\nbody\n");
        let form = multipart_form(&body, "XYZ").expect("one file");
        assert_eq!(form.filename, "notes.md");
        assert_eq!(form.content_type.as_deref(), Some("text/markdown"));
        assert_eq!(form.bytes, b"# Notes\nbody\n");
        assert_eq!(form.purpose, None);

        // A binary payload that contains the boundary prefix without a CRLF is
        // data, not a delimiter.
        let mut tricky = multipart("XYZ", "a.bin", "application/octet-stream", b"");
        let at = tricky.len() - "\r\n--XYZ--\r\n".len();
        tricky.splice(at..at, b"--XYZ".iter().copied());
        let form = multipart_form(&tricky, "XYZ").expect("binary body");
        assert_eq!(form.bytes, b"--XYZ");
    }

    #[test]
    fn the_first_file_field_wins_and_other_fields_are_ignored() {
        let body = b"--B\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nchat\r\n\
                     --B\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.txt\"\r\n\
                     \r\nhello\r\n--B--\r\n";
        let form = multipart_form(body, "B").expect("file field");
        assert_eq!(form.filename, "a.txt");
        assert_eq!(form.content_type, None);
        assert_eq!(form.bytes, b"hello");
        assert_eq!(form.purpose.as_deref(), Some("chat"));
    }

    #[test]
    fn a_missing_file_field_or_boundary_is_a_400() {
        let error = multipart_form(
            b"--B\r\nContent-Disposition: form-data; name=\"x\"\r\n\r\ny\r\n--B--\r\n",
            "B",
        )
        .expect_err("no file part");
        assert_eq!(error.status, 400);
        assert!(error.message.contains("no file field"), "{}", error.message);
        assert_eq!(
            multipart_boundary("Content-Type: application/json")
                .unwrap_err()
                .status,
            400
        );
        assert_eq!(
            multipart_boundary("Content-Type: multipart/form-data")
                .unwrap_err()
                .status,
            400
        );
    }

    #[test]
    fn uploads_are_bounded_scoped_and_deletable() {
        let store = FileStore::default();
        let body = multipart("B", "notes.md", "text/markdown", b"hello");
        let response = upload(&store, &body, &headers("B"), "alpha").expect("upload");
        let id = response["id"].as_str().expect("id").to_string();
        assert!(id.starts_with("file-api-"));
        assert_eq!(response["filename"], "notes.md");
        assert_eq!(response["mime_type"], "text/markdown");
        assert_eq!(response["size_bytes"], 5);
        assert_eq!(response["downloadable"], false);

        let refused = store.lookup(&id, "beta").unwrap_err();
        assert_eq!(refused.status, 400);
        assert!(
            refused.message.contains("file_ids do not exist"),
            "{}",
            refused.message
        );
        assert_eq!(delete(&store, &id, "beta").unwrap_err().status, 404);
        assert_eq!(
            store.lookup(&id, "alpha").expect("own file").bytes.as_ref(),
            b"hello"
        );
        assert_eq!(
            delete(&store, &id, "alpha").expect("delete")["type"],
            "file_deleted"
        );
        assert_eq!(store.lookup(&id, "alpha").unwrap_err().status, 400);
    }

    /// One upload has one id on every rank. The world front forwards a
    /// non-generation request to all ranks and compares their 200 bodies, so a
    /// rank-local counter or wall clock in the id made the same upload disagree
    /// — the world aborted, and the id the client received existed on one rank
    /// only. The clock is normalised by the comparator; the id is not.
    #[test]
    fn two_ranks_mint_one_id_for_the_same_upload() {
        let first = FileStore::default();
        let second = FileStore::default();
        // A different history on the second rank: one earlier upload.
        second
            .insert(
                "alpha",
                "other.txt".into(),
                "text/plain".into(),
                b"other".to_vec(),
            )
            .expect("the second rank's history differs");
        let one = first
            .insert(
                "alpha",
                "notes.md".into(),
                "text/markdown".into(),
                b"# Title".to_vec(),
            )
            .expect("the upload on rank 0");
        let two = second
            .insert(
                "alpha",
                "notes.md".into(),
                "text/markdown".into(),
                b"# Title".to_vec(),
            )
            .expect("the same upload on rank 1");
        assert_eq!(one["id"], two["id"], "{one} vs {two}");
        assert!(
            crate::world_proxy::bodies_agree(
                one.to_string().as_bytes(),
                two.to_string().as_bytes()
            ),
            "the world front must read one answer: {one} vs {two}"
        );
        // A wall-clock second in `created_at` alone is already agreed.
        let early = file_json("file-api-a", "notes.md", "text/markdown", 7, 10);
        let late = file_json("file-api-a", "notes.md", "text/markdown", 7, 11);
        assert!(
            crate::world_proxy::bodies_agree(
                early.to_string().as_bytes(),
                late.to_string().as_bytes()
            ),
            "{early} vs {late}"
        );
    }

    /// The id is a content address, so a retried upload is the same file: it
    /// refreshes the entry instead of taking a second slot or failing at the
    /// count bound with its own copy.
    #[test]
    fn an_upload_replaces_its_own_file_instead_of_filling_the_store() {
        let store = FileStore::default();
        let body = multipart("B", "notes.md", "text/markdown", b"hello");
        let first = upload(&store, &body, &headers("B"), "alpha").expect("upload");
        let second =
            upload(&store, &body, &headers("B"), "alpha").expect("the retry is the same file");
        assert_eq!(first["id"], second["id"]);
        assert_eq!(store.lock().files.len(), 1, "one slot for one file");
        assert_eq!(store.lock().bytes, 5, "the bytes are counted once");
    }

    /// A reference is tens of bytes and can name a multi-megabyte upload, so
    /// resolution is bounded: the same file named again and again is cut off
    /// once the summed document text passes the limit, before the Messages
    /// parser or the tokenizer sees the request. Without the bound a 32 MiB
    /// upload named a hundred thousand times would resolve to terabytes.
    #[test]
    fn one_request_cannot_expand_documents_past_the_limit() {
        let store = FileStore::default();
        let body = multipart("B", "notes.md", "text/markdown", b"0123456789");
        let id = upload(&store, &body, &headers("B"), "alpha").expect("upload")["id"]
            .as_str()
            .expect("id")
            .to_string();
        let one = json!({"type": "document", "source": {"type": "file", "file_id": id}});
        // `[document: notes.md]\n0123456789` is 31 bytes; two are under 80.
        let mut request = json!({
            "messages": [{"role": "user", "content": [one.clone(), one.clone()]}]
        });
        resolve_message_blocks_with_limit(&mut request, &store, "alpha", 80).expect("two fit");
        assert_eq!(request["messages"][0]["content"][1]["type"], "text");

        let mut request = json!({
            "messages": [{"role": "user", "content": [one.clone(), one.clone(), one]}]
        });
        let error = resolve_message_blocks_with_limit(&mut request, &store, "alpha", 80)
            .expect_err("three do not fit");
        assert_eq!(error.status, 400);
        assert!(
            error.message.contains("document attachments exceed"),
            "{}",
            error.message
        );
        assert!(error.message.contains("limit is 80"), "{}", error.message);
    }

    /// The text and system surfaces refuse `cache_control`; a document block
    /// is no different, and the rewrite must not drop the field silently.
    #[test]
    fn a_document_block_with_cache_control_is_refused_like_a_text_block() {
        let store = FileStore::default();
        let mut request = json!({
            "messages": [{"role": "user", "content": [{
                "type": "document",
                "source": {"type": "text", "media_type": "text/plain", "data": "hi"},
                "cache_control": {"type": "ephemeral"}
            }]}]
        });
        let error =
            resolve_message_blocks(&mut request, &store, "alpha").expect_err("cache_control");
        assert_eq!(error.status, 400);
        assert!(
            error.message.contains("cache_control is not supported"),
            "{}",
            error.message
        );
    }

    #[test]
    fn the_store_refuses_new_files_after_its_count_bound() {
        let store = FileStore::default();
        for index in 0..MAX_FILES {
            let body = multipart("B", "a.txt", "text/plain", format!("{index}").as_bytes());
            upload(&store, &body, &headers("B"), "alpha").expect("within the bound");
        }
        let body = multipart("B", "a.txt", "text/plain", b"one too many");
        let error = upload(&store, &body, &headers("B"), "alpha").expect_err("full store");
        assert_eq!(error.status, 400);
        assert!(
            error.message.contains("User file count limit exceeded"),
            "{}",
            error.message
        );
        assert!(error.message.contains("limit 64"), "{}", error.message);
    }

    #[test]
    fn a_document_block_inlines_a_text_file_and_refuses_a_pdf() {
        let store = FileStore::default();
        let body = multipart("B", "notes.md", "text/markdown", b"# Title\nbody");
        let id = upload(&store, &body, &headers("B"), "alpha").expect("upload")["id"]
            .as_str()
            .expect("id")
            .to_string();
        let mut request = json!({
            "messages": [{
                "role": "user",
                "content": [{"type": "document", "source": {"type": "file", "file_id": id}}]
            }]
        });
        resolve_message_blocks(&mut request, &store, "alpha").expect("resolve");
        assert_eq!(
            request["messages"][0]["content"][0],
            json!({"type": "text", "text": "[document: notes.md]\n# Title\nbody"})
        );

        let pdf = multipart("B", "paper.pdf", "application/pdf", b"%PDF-1.7");
        let id = upload(&store, &pdf, &headers("B"), "alpha").expect("upload")["id"]
            .as_str()
            .expect("id")
            .to_string();
        let mut request = json!({
            "messages": [{
                "role": "user",
                "content": [{"type": "document", "source": {"type": "file", "file_id": id}}]
            }]
        });
        let error = resolve_message_blocks(&mut request, &store, "alpha").expect_err("PDF");
        assert!(
            error.message.contains("PDF documents are not supported"),
            "{}",
            error.message
        );
    }

    #[test]
    fn a_rich_layout_upload_is_refused_with_chat_demos_parse_failure_wording() {
        let store = FileStore::default();
        let body = multipart_parts(
            "B",
            Some("rich_layout_recognition"),
            "paper.pdf",
            "application/pdf",
            b"%PDF-1.7",
        );
        let error = upload(&store, &body, &headers("B"), "alpha").expect_err("layout parser");
        assert_eq!(error.status, 400);
        assert!(
            error.message.contains("Failed to recognize the file"),
            "{}",
            error.message
        );
        assert_eq!(store.lock().files.len(), 0, "nothing was stored");
    }

    #[test]
    fn an_image_file_reference_is_validated_then_left_for_the_surface_refusal() {
        let store = FileStore::default();
        let body = multipart("B", "a.png", "image/png", b"\x89PNG");
        let id = upload(&store, &body, &headers("B"), "alpha").expect("upload")["id"]
            .as_str()
            .expect("id")
            .to_string();
        let mut request = json!({
            "messages": [{
                "role": "user",
                "content": [{"type": "image", "source": {"type": "file", "file_id": id}}]
            }]
        });
        resolve_message_blocks(&mut request, &store, "alpha").expect("known file");
        assert_eq!(request["messages"][0]["content"][0]["type"], "image");

        let mut missing = json!({
            "messages": [{
                "role": "user",
                "content": [{"type": "image", "source": {"type": "file", "file_id": "file_nope"}}]
            }]
        });
        let error = resolve_message_blocks(&mut missing, &store, "alpha").expect_err("missing");
        assert_eq!(error.status, 400);
        assert!(
            error.message.contains("file_ids do not exist"),
            "{}",
            error.message
        );
    }

    #[test]
    fn both_credential_spellings_hash_to_one_scope() {
        assert_eq!(
            scope("x-api-key: secret\r\n"),
            scope("Authorization: Bearer secret\r\n")
        );
        assert_ne!(
            scope("x-api-key: secret\r\n"),
            scope("x-api-key: other\r\n")
        );
        // With auth off and no header there is one shared scope.
        assert_eq!(scope(""), scope("x-api-key: \r\n"));
    }

    #[test]
    fn the_store_refuses_new_files_after_its_byte_bound() {
        let store = FileStore::default();
        let response = store
            .insert(
                "alpha",
                "big.txt".into(),
                "text/plain".into(),
                vec![b'x'; MAX_STORE_BYTES],
            )
            .expect("within the byte bound");
        let id = response["id"].as_str().expect("id").to_string();
        let error = store
            .insert("alpha", "one.txt".into(), "text/plain".into(), vec![b'y'])
            .expect_err("full store");
        assert_eq!(error.status, 413);
        assert!(
            error.message.contains("file store is full"),
            "{}",
            error.message
        );
        delete(&store, &id, "alpha").expect("delete the big file");
        store
            .insert("alpha", "one.txt".into(), "text/plain".into(), vec![b'y'])
            .expect("space again");
    }

    #[test]
    fn a_quoted_filename_keeps_its_semicolon() {
        let (name, filename) =
            disposition_attributes("form-data; name=\"file\"; filename=\"a;b.txt\"");
        assert_eq!(name.as_deref(), Some("file"));
        assert_eq!(filename.as_deref(), Some("a;b.txt"));

        // A quoted escape still decodes.
        let (_, filename) = disposition_attributes("form-data; filename=\"q\\\"uote.txt\"");
        assert_eq!(filename.as_deref(), Some("q\"uote.txt"));
    }

    #[test]
    fn an_octet_stream_part_takes_its_media_type_from_the_filename() {
        let store = FileStore::default();
        let body = multipart(
            "B",
            "notes.md",
            "application/octet-stream",
            b"# Title\nbody",
        );
        let response = upload(&store, &body, &headers("B"), "alpha").expect("upload");
        assert_eq!(response["mime_type"], "text/markdown");
        let id = response["id"].as_str().expect("id").to_string();
        let mut request = json!({
            "messages": [{
                "role": "user",
                "content": [{"type": "document", "source": {"type": "file", "file_id": id}}]
            }]
        });
        resolve_message_blocks(&mut request, &store, "alpha").expect("resolve");
        assert_eq!(
            request["messages"][0]["content"][0],
            json!({"type": "text", "text": "[document: notes.md]\n# Title\nbody"})
        );
    }

    #[test]
    fn find_memchr_last_byte_handles_edge_cases_and_crlf_heavy_bodies() {
        assert_eq!(find(b"", b"a"), None);
        assert_eq!(find(b"abc", b""), None);
        assert_eq!(find(b"ab", b"abc"), None);
        assert_eq!(find(b"a", b"a"), Some(0));
        assert_eq!(find(b"zzzzabczz", b"abc"), Some(4));
        assert_eq!(find(b"aaabaac", b"aac"), Some(4));
        assert_eq!(find(b"\r\n\r\n", b"\r\n\r\n"), Some(0));
        assert_eq!(find(b"x\r\n--\r\n--B\r\n", b"\r\n--B"), Some(5));

        let boundary = "----EmberTestBoundary99";
        let payload = b"line1\r\n--not-the-boundary\r\nline3\r\n".repeat(128);
        let body = multipart(boundary, "crlf.txt", "text/plain", &payload);
        let form = multipart_form(&body, boundary).expect("multipart");
        assert_eq!(form.filename, "crlf.txt");
        assert_eq!(form.bytes, payload);
    }

    #[test]
    fn empty_scope_fast_path_matches_sha256_and_borrows_statically() {
        assert_eq!(EMPTY_SCOPE_HEX, hex::encode(Sha256::digest(b"")));
        assert!(matches!(scope(""), Cow::Borrowed(EMPTY_SCOPE_HEX)));
        assert!(matches!(
            scope("x-api-key: \r\n"),
            Cow::Borrowed(EMPTY_SCOPE_HEX)
        ));
        assert!(matches!(
            scope("Authorization: \r\n"),
            Cow::Borrowed(EMPTY_SCOPE_HEX)
        ));
        assert!(matches!(
            scope_cow_from_values(None, Some("Bearer ")),
            Cow::Borrowed(EMPTY_SCOPE_HEX)
        ));
        let owned = scope("Authorization: Bearer top-secret\r\n");
        assert!(matches!(owned, Cow::Owned(_)));
        assert_eq!(
            owned.as_ref(),
            scope_from_values(None, Some("Bearer top-secret"))
        );
    }

    #[test]
    fn file_store_atomic_is_empty_and_zero_copy_lookup_stay_exact() {
        let store = FileStore::default();
        assert!(store.is_empty());

        let first = upload(
            &store,
            &multipart("B", "one.txt", "text/plain", b"first"),
            &headers("B"),
            "alpha",
        )
        .expect("upload first");
        let id1 = first["id"].as_str().expect("id1").to_string();
        assert!(!store.is_empty());

        // Lookup clones the Arc<[u8]> handle without duplicating payload bytes.
        let a = store.lookup(&id1, "alpha").expect("lookup a");
        let b = store.lookup(&id1, "alpha").expect("lookup b");
        assert!(Arc::ptr_eq(&a.bytes, &b.bytes));
        assert!(store.check_exists(&id1, "alpha").is_ok());
        assert_eq!(store.check_exists(&id1, "beta").unwrap_err().status, 400);

        let second = upload(
            &store,
            &multipart("B", "two.txt", "text/plain", b"second"),
            &headers("B"),
            "alpha",
        )
        .expect("upload second");
        let id2 = second["id"].as_str().expect("id2").to_string();
        assert!(!store.is_empty());

        assert_eq!(delete(&store, &id1, "beta").unwrap_err().status, 404);
        assert!(!store.is_empty());

        delete(&store, &id1, "alpha").expect("delete first");
        assert!(!store.is_empty());

        delete(&store, &id2, "alpha").expect("delete second");
        assert!(store.is_empty());
    }

    #[test]
    fn resolve_message_blocks_for_headers_handles_lazy_scope_inline_text_and_limits() {
        let store = FileStore::default();
        let auth_hdr = "Authorization: Bearer team-key\r\n";
        let alt_hdr = "x-api-key: team-key\r\n";
        let wrong_hdr = "x-api-key: other-key\r\n";
        let owner_scope = scope(auth_hdr);

        // Ordinary text/tool blocks pass untouched without needing any files.
        let mut plain = json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "hello"},
                    {"type": "tool_result", "tool_use_id": "t1", "content": "ok"}
                ]
            }]
        });
        resolve_message_blocks_for_headers(&mut plain, &store, wrong_hdr).expect("plain ok");
        assert_eq!(plain["messages"][0]["content"][0]["text"], "hello");

        // Inline text documents support case-insensitive text/JSON media types
        // and refuse uppercase PDF or over-limit expansions before allocating.
        let mut inline_ok = json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "document", "source": {"type": "text", "media_type": "TEXT/PLAIN", "data": "abc"}},
                    {"type": "document", "source": {"type": "text", "media_type": "APPLICATION/JSON", "data": "{}"}}
                ]
            }]
        });
        resolve_message_blocks_for_headers(&mut inline_ok, &store, "").expect("inline ok");
        assert_eq!(inline_ok["messages"][0]["content"][0]["text"], "abc");
        assert_eq!(inline_ok["messages"][0]["content"][1]["text"], "{}");

        let mut inline_pdf = json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "document", "source": {"type": "text", "media_type": "APPLICATION/PDF", "data": "x"}}
                ]
            }]
        });
        let pdf_err =
            resolve_message_blocks_for_headers(&mut inline_pdf, &store, "").expect_err("pdf");
        assert!(pdf_err.message.contains("PDF documents are not supported"));

        let mut inline_too_big = json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "0123456789"}}
                ]
            }]
        });
        let big_err =
            resolve_message_blocks_with_limit(&mut inline_too_big, &store, &owner_scope, 5)
                .expect_err("inline over limit");
        assert!(big_err.message.contains("would inline 10 bytes"));

        // Uploaded document & image sources resolve lazily via equivalent auth
        // header spellings and refuse mismatched scopes or single-file over-limit.
        let doc_id = upload(
            &store,
            &multipart("B", "note.txt", "text/plain", b"payload-123"),
            &headers("B"),
            &owner_scope,
        )
        .expect("upload doc")["id"]
            .as_str()
            .expect("doc id")
            .to_string();
        let img_id = upload(
            &store,
            &multipart("B", "pic.png", "image/png", b"\x89PNG"),
            &headers("B"),
            &owner_scope,
        )
        .expect("upload img")["id"]
            .as_str()
            .expect("img id")
            .to_string();

        let mut by_alt_header = json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "document", "source": {"type": "file", "file_id": doc_id}},
                    {"type": "image", "source": {"type": "file", "file_id": img_id}}
                ]
            }]
        });
        resolve_message_blocks_for_headers(&mut by_alt_header, &store, alt_hdr)
            .expect("equivalent x-api-key scope resolves both blocks");
        assert_eq!(
            by_alt_header["messages"][0]["content"][0]["text"],
            "[document: note.txt]\npayload-123"
        );
        assert_eq!(by_alt_header["messages"][0]["content"][1]["type"], "image");

        let mut wrong_scope_req = json!({
            "messages": [{
                "role": "user",
                "content": [{"type": "document", "source": {"type": "file", "file_id": doc_id}}]
            }]
        });
        assert_eq!(
            resolve_message_blocks_for_headers(&mut wrong_scope_req, &store, wrong_hdr)
                .unwrap_err()
                .status,
            400
        );

        let mut single_over_limit = json!({
            "messages": [{
                "role": "user",
                "content": [{"type": "document", "source": {"type": "file", "file_id": doc_id}}]
            }]
        });
        let single_err =
            resolve_message_blocks_with_limit(&mut single_over_limit, &store, &owner_scope, 10)
                .expect_err("single file exceeds limit");
        assert!(single_err.message.contains("would inline 32 bytes"));
        // Block was not rewritten when refused.
        assert_eq!(
            single_over_limit["messages"][0]["content"][0]["type"],
            "document"
        );
    }
}
