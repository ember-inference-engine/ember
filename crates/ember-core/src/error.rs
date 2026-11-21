//! Errors shared by the crate.

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("protobuf: {0}")]
    Protobuf(String),
    #[error("container: {0}")]
    Container(String),
    #[error("manifest: {0}")]
    Manifest(String),
    #[error("execution: {0}")]
    Execution(String),
    #[error("graph: {0}")]
    Graph(String),
    #[error("frame: {0}")]
    Frame(String),
    #[error("format: {0}")]
    Format(String),
    #[error("{what}: line {line}: {detail}")]
    Parse {
        what: &'static str,
        line: usize,
        detail: String,
    },
    /// An audio upload whose AC energy is below the no-speech floor. Typed so
    /// the HTTP seam can answer 400 `invalid_request` with the measured metric
    /// instead of reducing it to a generic container error.
    #[error(transparent)]
    NoSpeech(#[from] crate::audio::NoSpeech),
    #[error("crypto: {0}")]
    Crypto(String),
    /// A payload admission decision: a deferred verification failed after the
    /// package was admitted, or a read reached a world whose admission was
    /// poisoned. Typed so a serving surface can refuse the whole world instead
    /// of presenting the failure as a damaged weight.
    #[error("admission: {0}")]
    Admission(String),
    #[error("trust: {0}")]
    Trust(String),
    /// A structurally valid package that asks for something this build does
    /// not implement. `feature` is a stable key so callers and tests can match
    /// on the capability rather than the prose.
    #[error("unsupported package feature ({feature}): {detail}")]
    Unsupported {
        feature: &'static str,
        detail: String,
    },
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, Error>;
