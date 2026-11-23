//! Portions derived from NVIDIA hyperflare-inference (Apache-2.0), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES and Flare contributors; modified.
//!
//! Request-body transfer decoding for the HTTP front.
//!
//! The official router reads a body through `axum::body::to_bytes` and then
//! decodes one `Content-Encoding` with a decoded-size limit
//! (`helios/src/server/http.rs:70-107,155-163`). Its table is identity, gzip,
//! deflate, brotli and zstd; an unknown coding is `415 Unsupported Media Type`,
//! a corrupt stream is `400 Bad Request`, and a decoded body over the 32 MiB
//! limit is `413 Payload Too Large` (`helios/src/server.rs:427`).
//!
//! This module is pure: the caller owns the body bound and the protocol-shaped
//! error envelope. The encoded body has already been bounded by the front
//! (`serve::MAX_REQUEST_BODY_BYTES`), so the reader's `take(limit + 1)` is the
//! only allocation a compression bomb can force.

use std::io::Read;

/// One body-decoding failure, with the official status and message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeError {
    /// The `Content-Encoding` token is not in the official table.
    Unsupported,
    /// The encoded stream cannot be read.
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

/// Decode one request body exactly as the official `decode_body` table does.
/// `limit` is both the encoded and decoded bound; the caller has already
/// enforced the encoded half.
pub fn decode(body: &[u8], headers: &str, limit: usize) -> Result<Vec<u8>, DecodeError> {
    let encoding = content_encoding(headers);
    let invalid = |error: std::io::Error| DecodeError::Invalid(error.to_string());
    let reader: Box<dyn Read + '_> = match encoding.to_ascii_lowercase().as_str() {
        "" | "identity" => Box::new(body),
        "gzip" => Box::new(flate2::read::MultiGzDecoder::new(body)),
        "deflate" => Box::new(flate2::read::ZlibDecoder::new(body)),
        "br" => Box::new(brotli::Decompressor::new(body, 4096)),
        "zstd" => {
            let mut reader = zstd::stream::read::Decoder::new(body).map_err(invalid)?;
            // `window_log_max(25)` caps the frame window log at 25, i.e. a
            // 32 MiB window (2^25 bytes). A larger frame is a valid zstd stream
            // but not one this server will allocate for.
            reader.window_log_max(25).map_err(invalid)?;
            Box::new(reader)
        }
        _ => return Err(DecodeError::Unsupported),
    };
    let mut decoded = Vec::new();
    reader
        .take(limit as u64 + 1)
        .read_to_end(&mut decoded)
        .map_err(invalid)?;
    if decoded.len() > limit {
        return Err(DecodeError::TooLarge);
    }
    Ok(decoded)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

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

    /// Expected values: `helios/src/server/http.rs:70-107` (the five-way table
    /// and the `limit + 1` decoded read). `serde_json` validates the payload,
    /// not this layer: the caller parses the returned bytes and reports its own
    /// `invalid JSON request` 400.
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

    /// Expected values: `helios/src/server/http.rs:91-107` — an unknown coding
    /// is 415, a corrupt stream is 400, and both are before JSON parsing.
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
}
