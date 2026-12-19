//! Request-body transfer decoding for Ember's HTTP front.
//!
//! A request carries at most one content coding, named by the first
//! `Content-Encoding` field (RFC 9110 §8.4.1). Ember's contract is:
//!
//! * no field, an empty value, or `identity` — the body is already plain;
//! * `gzip` — RFC 1952, including concatenated members, whose payloads are
//!   joined in order;
//! * `deflate` — the zlib wrapper of RFC 1950;
//! * `br` — RFC 7932;
//! * `zstd` — RFC 8878, refusing a frame whose `Window_Descriptor` declares a
//!   window log above 25 (a 32 MiB window), so a stream cannot make the
//!   decoder reserve unbounded history.
//!
//! Tokens are ASCII case-insensitive. An unknown coding is `415 Unsupported
//! Media Type`; a stream that cannot be decoded is `400 Bad Request`; a
//! decoded body larger than `serve::MAX_REQUEST_BODY_BYTES` is `413 Payload
//! Too Large`. The caller owns the encoded-body bound and the protocol-shaped
//! error envelope.
//!
//! Reading stops at `limit + 1` decoded bytes whatever a stream declares, so
//! a compression bomb cannot produce more than the limit plus one byte.

use std::borrow::Cow;
use std::io::Read;

/// One body-decoding failure, with its HTTP status and message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeError {
    /// The `Content-Encoding` value names no supported coding.
    Unsupported,
    /// The compressed stream cannot be decoded.
    Invalid(String),
    /// The decoded bytes exceed the body limit.
    TooLarge,
}

impl DecodeError {
    pub fn status(&self) -> u16 {
        match self {
            Self::Unsupported => 415,
            Self::Invalid(_) => 400,
            Self::TooLarge => 413,
        }
    }

    pub fn message(&self) -> String {
        match self {
            Self::Unsupported => "unsupported Content-Encoding".to_string(),
            Self::Invalid(error) => format!("invalid compressed request: {error}"),
            Self::TooLarge => "decoded request exceeds body limit".to_string(),
        }
    }
}

/// The first `Content-Encoding` field's trimmed value, or `identity`.
///
/// A header line is `name ':' value`. Names are case-insensitive and the first
/// matching line wins; a missing field means the body is not coded.
fn content_encoding(headers: &str) -> &str {
    headers
        .lines()
        .find_map(|line| {
            let (field, value) = line.split_once(':')?;
            field
                .trim()
                .eq_ignore_ascii_case("content-encoding")
                .then(|| value.trim())
        })
        .unwrap_or("identity")
}

/// Finish a bounded decode. Do not grow the output just to probe for EOF.
fn read_bounded(
    mut reader: impl Read,
    mut decoded: Vec<u8>,
    limit: usize,
) -> Result<Vec<u8>, DecodeError> {
    let cap = limit.saturating_add(1);
    let mut buffer = [0u8; 32 * 1024];
    while decoded.len() < cap {
        let want = (cap - decoded.len()).min(buffer.len());
        match reader.read(&mut buffer[..want]) {
            Ok(0) => break,
            Ok(read) => decoded.extend_from_slice(&buffer[..read]),
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(DecodeError::Invalid(error.to_string())),
        }
    }
    if decoded.len() > limit {
        Err(DecodeError::TooLarge)
    } else {
        Ok(decoded)
    }
}

/// Inflate into the output allocation first. A larger contiguous write lets
/// DEFLATE resolve backreferences there instead of across short reads.
fn read_flate(
    mut reader: impl Read,
    initial_cap: usize,
    limit: usize,
) -> Result<Vec<u8>, DecodeError> {
    let mut decoded = vec![0; initial_cap];
    let mut used = 0;
    while used < decoded.len() {
        match reader.read(&mut decoded[used..]) {
            Ok(0) => {
                decoded.truncate(used);
                return Ok(decoded);
            }
            Ok(n) => used += n,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(DecodeError::Invalid(error.to_string())),
        }
    }
    read_bounded(reader, decoded, limit)
}

pub(crate) fn decode_compressed(
    body: &[u8],
    encoding: &str,
    limit: usize,
) -> Result<Vec<u8>, DecodeError> {
    let invalid = |error: std::io::Error| DecodeError::Invalid(error.to_string());
    let initial_cap = body.len().saturating_mul(2).min(limit).min(1024 * 1024);
    if encoding.eq_ignore_ascii_case("gzip") {
        read_flate(
            flate2::bufread::MultiGzDecoder::new(body),
            initial_cap,
            limit,
        )
    } else if encoding.eq_ignore_ascii_case("deflate") {
        read_flate(flate2::bufread::ZlibDecoder::new(body), initial_cap, limit)
    } else if encoding.eq_ignore_ascii_case("br") {
        read_bounded(
            brotli::Decompressor::new(body, 16 * 1024),
            Vec::with_capacity(initial_cap),
            limit,
        )
    } else if encoding.eq_ignore_ascii_case("zstd") {
        let mut reader = zstd::stream::read::Decoder::with_buffer(body).map_err(invalid)?;
        // A frame declares its history window in the `Window_Descriptor`.
        // Refuse one above 25 bits (32 MiB) so decompression history stays
        // bounded.
        reader.window_log_max(25).map_err(invalid)?;
        read_bounded(reader, Vec::with_capacity(initial_cap), limit)
    } else {
        Err(DecodeError::Unsupported)
    }
}

/// Decode `body` according to the request's `Content-Encoding`, borrowing
/// uncompressed (`identity` / absent header) payloads with zero copies.
pub fn decode_cow<'a>(
    body: &'a [u8],
    headers: &str,
    limit: usize,
) -> Result<Cow<'a, [u8]>, DecodeError> {
    let encoding = content_encoding(headers);
    if encoding.is_empty() || encoding.eq_ignore_ascii_case("identity") {
        if body.len() > limit {
            return Err(DecodeError::TooLarge);
        }
        return Ok(Cow::Borrowed(body));
    }
    decode_compressed(body, encoding, limit).map(Cow::Owned)
}

/// Decode an owned `body` buffer in place: uncompressed (`identity` / absent
/// header) requests return the original `Vec<u8>` with zero copies.
pub fn decode_owned(body: Vec<u8>, headers: &str, limit: usize) -> Result<Vec<u8>, DecodeError> {
    let encoding = content_encoding(headers);
    if encoding.is_empty() || encoding.eq_ignore_ascii_case("identity") {
        if body.len() > limit {
            return Err(DecodeError::TooLarge);
        }
        return Ok(body);
    }
    decode_compressed(&body, encoding, limit)
}

/// Decode `body` according to the request's `Content-Encoding`.
///
/// `limit` bounds the decoded body; the caller has already bounded `body`
/// itself. A decoded size exactly equal to `limit` is accepted.
#[cfg(test)]
pub fn decode(body: &[u8], headers: &str, limit: usize) -> Result<Vec<u8>, DecodeError> {
    decode_cow(body, headers, limit).map(Cow::into_owned)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    const CODINGS: [&str; 5] = ["identity", "gzip", "deflate", "br", "zstd"];

    fn encode(coding: &str, body: &[u8]) -> Vec<u8> {
        match coding {
            "identity" => body.to_vec(),
            "gzip" => gzip(body),
            "deflate" => deflate(body),
            "br" => brotli(body),
            "zstd" => zstd(body),
            other => panic!("unknown test coding {other}"),
        }
    }

    fn header(coding: &str) -> String {
        format!("Content-Encoding: {coding}\r\n")
    }

    fn gzip(body: &[u8]) -> Vec<u8> {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(body).unwrap();
        encoder.finish().unwrap()
    }

    fn deflate(body: &[u8]) -> Vec<u8> {
        let mut encoder =
            flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(body).unwrap();
        encoder.finish().unwrap()
    }

    fn brotli(body: &[u8]) -> Vec<u8> {
        let mut compressed = Vec::new();
        {
            let mut writer = brotli::CompressorWriter::new(&mut compressed, 4096, 5, 22);
            writer.write_all(body).unwrap();
        }
        compressed
    }

    fn zstd(body: &[u8]) -> Vec<u8> {
        zstd::stream::encode_all(body, 1).unwrap()
    }

    /// A deterministic xorshift64 generator, so the payloads below are fixed
    /// across runs and machines.
    struct XorShift64(u64);

    impl XorShift64 {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn bytes(&mut self, length: usize) -> Vec<u8> {
            let mut bytes = Vec::with_capacity(length);
            while bytes.len() < length {
                bytes.extend_from_slice(&self.next().to_le_bytes());
            }
            bytes.truncate(length);
            bytes
        }
    }

    /// Pinned contract: the five codings decode and share one decoded limit,
    /// and the coding token is case-insensitive. `serde_json` validates the
    /// payload, not this layer: the caller parses the returned bytes and
    /// reports its own `invalid JSON request` 400.
    #[test]
    fn every_official_encoding_decodes_and_shares_the_decoded_limit() {
        let body = br#"{"messages":[{"role":"user","content":"hello"}]}"#;
        let headers = |encoding: &str| format!("Content-Encoding: {encoding}\r\n");
        for (encoding, encoded) in [
            ("identity", body.to_vec()),
            ("gzip", gzip(body)),
            ("deflate", deflate(body)),
            ("br", brotli(body)),
            ("zstd", zstd(body)),
        ] {
            assert_eq!(
                decode(&encoded, &headers(encoding), 1024).unwrap(),
                body,
                "{encoding}"
            );
            assert_eq!(
                decode(&encoded, &headers(encoding), 10).unwrap_err(),
                DecodeError::TooLarge,
                "{encoding} must share the decoded limit"
            );
        }
        assert!(
            matches!(
                decode(body, "Content-Encoding: GZIP\r\n", 1024).unwrap_err(),
                DecodeError::Invalid(_)
            ),
            "the token is case-insensitive; non-gzip bytes are a 400"
        );
    }

    /// Pinned contract: an unknown coding is 415, a corrupt stream is 400, and
    /// both are decided before JSON parsing.
    #[test]
    fn unknown_and_corrupt_encodings_have_the_official_statuses() {
        assert_eq!(
            decode(b"{}", "Content-Encoding: snappy\r\n", 1024).unwrap_err(),
            DecodeError::Unsupported
        );
        assert_eq!(
            decode(b"not gzip", "Content-Encoding: gzip\r\n", 1024)
                .unwrap_err()
                .status(),
            400
        );
        assert_eq!(
            decode(b"not zstd", "Content-Encoding: zstd\r\n", 1024)
                .unwrap_err()
                .status(),
            400
        );
        assert_eq!(
            decode(b"not brotli", "Content-Encoding: br\r\n", 1024)
                .unwrap_err()
                .status(),
            400
        );
        assert_eq!(
            decode(b"{}", "Content-Encoding: identity\r\n", 1).unwrap_err(),
            DecodeError::TooLarge
        );
        assert_eq!(decode(b"{}", "", 1024).unwrap(), b"{}");
    }

    /// Every coding must reproduce the generated payload byte for byte, accept
    /// a decoded size exactly equal to the limit, and reject one byte less.
    /// A rewrite that drops the bound, mis-sizes the bounded read, or breaks a
    /// coder fails here.
    #[test]
    fn a_deterministic_payload_round_trips_at_the_exact_limit() {
        let mut rng = XorShift64::new(0x9E37_79B9_7F4A_7C15);
        for length in [0usize, 1, 2, 17, 1023, 4096, 65536] {
            let payload = rng.bytes(length);
            for coding in CODINGS {
                let wire = encode(coding, &payload);
                let headers = header(coding);
                assert_eq!(
                    decode(&wire, &headers, length).unwrap(),
                    payload,
                    "{coding} at {length}"
                );
                if length > 0 {
                    assert_eq!(
                        decode(&wire, &headers, length - 1).unwrap_err(),
                        DecodeError::TooLarge,
                        "{coding} at {length} must be bounded"
                    );
                }
            }
        }
    }

    /// RFC 1952 allows a gzip stream to hold several members. Ember joins
    /// their payloads in order, and the joined size is the bounded size.
    #[test]
    fn concatenated_gzip_members_decode_to_the_concatenation() {
        let first = b"first member; ";
        let second = b"second member";
        let mut wire = gzip(first);
        wire.extend_from_slice(&gzip(second));
        let mut joined = first.to_vec();
        joined.extend_from_slice(second);
        let headers = header("gzip");
        assert_eq!(decode(&wire, &headers, joined.len()).unwrap(), joined);
        assert_eq!(
            decode(&wire, &headers, joined.len() - 1).unwrap_err(),
            DecodeError::TooLarge
        );
    }

    /// Dropping the last four bytes leaves an incomplete stream. A coder that
    /// silently accepts a short stream fails here.
    #[test]
    fn truncated_streams_are_invalid() {
        let payload = b"the quick brown fox jumps over 13 lazy dogs";
        for coding in ["gzip", "deflate", "zstd"] {
            let wire = encode(coding, payload);
            assert!(wire.len() > 4, "{coding}");
            let truncated = &wire[..wire.len() - 4];
            match decode(truncated, &header(coding), payload.len()) {
                Err(DecodeError::Invalid(_)) => {}
                other => panic!("{coding} accepted a truncated stream: {other:?}"),
            }
        }
    }

    /// Header parsing rules: the first `Content-Encoding` field wins, names are
    /// ASCII case-insensitive, the value is trimmed, CRLF is accepted, and a
    /// missing/empty/`identity` value means plain bytes. A comma-separated
    /// value is not a single token.
    #[test]
    fn content_encoding_header_variants() {
        let body = b"header variants";
        let wire = gzip(body);
        for headers in [
            "Content-Encoding:gzip",
            "content-ENCODING: GzIp",
            "Content-Encoding: gzip",
            "Host: example\r\nContent-Length: 15\r\nContent-Encoding: gzip\r\nX: y",
        ] {
            assert_eq!(
                decode(&wire, headers, body.len()).unwrap(),
                body,
                "{headers}"
            );
        }
        for headers in ["Content-Encoding:\r\n", "Content-Encoding: identity\r\n"] {
            assert_eq!(decode(body, headers, body.len()).unwrap(), body);
        }
        assert_eq!(
            decode(&wire, "Content-Encoding: identity, gzip\r\n", 1024).unwrap_err(),
            DecodeError::Unsupported
        );
        assert_eq!(
            decode(
                &wire,
                "Content-Encoding: identity\r\nContent-Encoding: gzip\r\n",
                1024
            )
            .unwrap(),
            wire,
            "the first field wins"
        );
        assert_eq!(
            decode(
                &wire,
                "Content-Encoding: gzip\r\nContent-Encoding: identity\r\n",
                1024
            )
            .unwrap(),
            body,
            "the first field wins"
        );
    }

    /// The bounded read must stop one byte past the limit; a stream that
    /// decodes to 1 MiB is refused at a 1 KiB limit, not expanded.
    #[test]
    fn compression_bombs_hit_the_decoded_limit() {
        let zeros = vec![0u8; 1 << 20];
        for coding in ["gzip", "zstd"] {
            let wire = encode(coding, &zeros);
            assert_eq!(
                decode(&wire, &header(coding), 1024).unwrap_err(),
                DecodeError::TooLarge,
                "{coding}"
            );
        }
    }

    /// A zero limit accepts only an empty body.
    #[test]
    fn zero_limit_admits_only_an_empty_body() {
        assert_eq!(
            decode(b"", "Content-Encoding: identity\r\n", 0).unwrap(),
            Vec::<u8>::new()
        );
        assert_eq!(decode(b"", "", 0).unwrap(), Vec::<u8>::new());
        assert_eq!(
            decode(b"x", "Content-Encoding: identity\r\n", 0).unwrap_err(),
            DecodeError::TooLarge
        );
    }

    #[test]
    fn decode_cow_and_decode_owned_borrow_identity_without_copying() {
        let body = b"{\"messages\":[{\"role\":\"user\",\"content\":\"zero-copy\"}]}".to_vec();
        let ptr = body.as_ptr();
        for headers in [
            "",
            "Content-Encoding: identity\r\n",
            "Content-Encoding: \r\n",
        ] {
            let cow = decode_cow(&body, headers, body.len()).unwrap();
            assert!(
                matches!(cow, Cow::Borrowed(_)),
                "expected Borrowed for {headers:?}"
            );
            assert_eq!(cow.as_ptr(), ptr);
        }
        let owned = decode_owned(body, "", 1024).unwrap();
        assert_eq!(
            owned.as_ptr(),
            ptr,
            "identity decode_owned must reuse the input Vec"
        );

        let gz = gzip(b"compressed payload");
        let cow = decode_cow(&gz, "Content-Encoding: gzip\r\n", 1024).unwrap();
        assert!(matches!(cow, Cow::Owned(_)));
        assert_eq!(&*cow, b"compressed payload");
    }
}
