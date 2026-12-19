//! ABI-4 speculative record binding: the five records flarepack #41 emits.
//!
//! The serving path before this module could only validate the *graph surface*
//! of a speculative package (`docs/92` §2–§3): the fifteen staged inputs, the
//! two page views, the signed widths and the completion table. The package side
//! (flarepack #41) also emits the records that tie those declarations to the
//! draft model and to the accepted-token transport:
//!
//! 1. **draft graph** — the graph that proposes `width - 1` drafts;
//! 2. **verify graph** — the graph that verifies them;
//! 3. **accepted-token bindings** — the buffer/source/indexing rows through
//!    which the draft and verify graphs exchange accepted ids and counters;
//! 4. **draft page table** — the cache view the draft reads, with the page size
//!    it was built for;
//! 5. **completion writes** — the ABI-4 completion table and the 24 fields the
//!    launch writes.
//!
//! A missing record, a duplicate binding, a width/dtype that disagrees with the
//! declaration, or a draft page table whose page size disagrees with the
//! package's cache page size is a **refusal naming the record**. Nothing here
//! executes a graph or touches CUDA: [`Abi4::from_package`] is the last
//! host-side check before the first device allocation. It reads the signed
//! declarations but does not verify the package signature; that gate stays in
//! the session/directory path and is never replaced by this binder.
//!
//! # Wire layout
//!
//! This build reads the records as one JSON sidecar named [`RECORD_FILE`],
//! declared in the format-4 directory file table and stored in the package
//! payload. The directory row is signed; its bytes are not digest-covered in
//! format 4, so this binder is not an integrity boundary for the sidecar. The
//! schema is deliberately flat and self-describing;
//! `fixtures/abi4-speculative.json` is the pinned positive contract. flarepack
//! #41 is external to this account, so a package that emits a different field
//! set is refused rather than guessed:
//!
//! ```json
//! {
//!   "version": 1,
//!   "draft_graph": { "record": "draft_graph", "graph": "draft1",
//!                    "width": 6, "dtype": "bfloat16", "element_width": 2 },
//!   "accepted_token_bindings": [
//!     { "record": "accepted_token_ids", "graph": "draft1",
//!       "buffer": "copy_token_ids", "source": 31, "indexing": 3,
//!       "offset": 0, "dtype": "int64", "width": 8 }
//!   ],
//!   "draft_page_table": { "record": "draft_page_table", "graph": "draft1",
//!                         "buffer": "draft_page_tables", "page_offset": 1,
//!                         "page_tokens": 64, "dtype": "int32", "width": 4 },
//!   "completion_writes": { "record": "completion_writes", "graph": "verify1",
//!                          "buffer": "completion_records", "offset": 0,
//!                          "dtype": "int64", "width": 8,
//!                          "shape": [2, 16, 24],
//!                          "fields": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
//!                                     12, 13, 14, 15, 16, 17, 18, 19, 20,
//!                                     21, 22, 23] }
//! }
//! ```
//!
//! A positive fixture is `fixtures/abi4-speculative.json`; the tests parse it,
//! bind it to a synthetic package, and round-trip the exact record set through
//! [`Abi4::encode`].
//!
//! # What is checked where
//!
//! [`Abi4::parse`] checks the record set on its own: required records, unique
//! record names, unique `(graph, buffer)` and `(graph, source)` bindings, known
//! dtypes with the declared element width, the ABI-4 completion row (24 words,
//! int64, all 0..=23 fields present), and the two graph widths agreeing and
//! living in `1..=8`.
//!
//! [`Abi4::from_package`] adds the package-bound checks: the graphs exist and
//! carry operations 10/11, their state-row count is one, every binding is
//! declared by the graph it names, the draft page view is declared with the same
//! `page_offset`, the draft page size equals the cache contract's `page_tokens`,
//! the target view is distinct and bound by the verify graph, and the completion
//! table matches the load plan's dtype/shape/capacity.
//!
//! Unknown JSON records are refused rather than ignored: the sidecar is a
//! declared package surface, and silently dropping a record is how a runtime
//! serves an ABI it does not implement.

use std::collections::BTreeSet;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::contract::{kind_name, GraphContract, ServingContract};
use crate::payload::{Metadata, Package};
use crate::plan::LoadPlan;
use crate::ModelContract;

/// The format-4 directory file that carries the ABI-4 record set.
pub const RECORD_FILE: &str = "abi4_records.json";

/// Largest sidecar this reader will allocate. A record set is a handful of
/// fixed-size records; a directory row claiming more is corrupt or hostile, and
/// must be refused before `read_file` allocates it.
pub const MAX_RECORD_BYTES: u64 = 4 << 20;

/// The record-layout version this build reads. A newer layout is refused; a
/// missing version is a missing record.
pub const VERSION: u64 = 1;

/// Words in one ABI-4 completion record.
pub const COMPLETION_WORDS: u64 = 24;

/// The widest speculative verification ABI 4 permits.
pub const MAX_WIDTH: u64 = 8;

/// `GraphOperation.PROPOSAL`: the draft graph's operation.
pub const DRAFT_OPERATION: u64 = 10;

/// `GraphOperation.VERIFICATION`: the verify graph's operation.
pub const VERIFY_OPERATION: u64 = 11;

/// The ABI-4 completion fields a speculative launch must write. Fields 0..=7
/// are the header, 8..=15 the speculative counters/cursor/width, and 16..=23
/// the emitted ids. A width-one launch writes fewer *values*, never fewer
/// *words*: the id slots are padded with `-1`, so a package that never writes
/// them in the 24-word row is refused.
pub const REQUIRED_COMPLETION_FIELDS: std::ops::RangeInclusive<u64> = 0..=23;

/// Why an ABI-4 record set or its binding to a package is refused.
///
/// Every variant carries the record name, and `Display` leads with it, so a
/// boot log names the thing the packager must fix rather than a generic
/// "unsupported speculative package".
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Abi4Refusal {
    /// A required record is absent.
    Missing { record: String },
    /// The record is malformed or carries a value outside its domain.
    Malformed { record: String, detail: String },
    /// Two records claim the same name.
    DuplicateRecord { record: String },
    /// Two accepted-token bindings claim the same graph/buffer or graph/source.
    DuplicateBinding { record: String, binding: String },
    /// The declared element width disagrees with the dtype or the ABI.
    WrongWidth {
        record: String,
        field: &'static str,
        declared: u64,
        expected: String,
    },
    /// The declared dtype is outside the ABI or disagrees with the package.
    WrongDtype {
        record: String,
        field: &'static str,
        declared: String,
        expected: String,
    },
    /// The draft page table was built for a different cache page size.
    DraftPageSize {
        record: String,
        declared: u64,
        cache: u64,
    },
    /// A record names a graph the package does not declare.
    UnknownGraph { record: String, graph: String },
    /// A record names a page-table view the package does not declare.
    UnknownView { record: String, buffer: String },
    /// A record is not bound by the graph it names, or lacks one of its
    /// package-side prerequisites.
    Unbound { record: String, detail: String },
    /// The package sidecar or one of its package-level declarations could not
    /// be read. Kept separate from a bad record so a damaged file is not
    /// reported as a packager schema error.
    Unreadable { record: String, detail: String },
}

impl std::fmt::Display for Abi4Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Abi4Refusal::Missing { record } => write!(f, "{record}: missing record"),
            Abi4Refusal::Malformed { record, detail } => write!(f, "{record}: {detail}"),
            Abi4Refusal::DuplicateRecord { record } => {
                write!(f, "{record}: duplicate record")
            }
            Abi4Refusal::DuplicateBinding { record, binding } => {
                write!(f, "{record}: duplicate binding {binding}")
            }
            Abi4Refusal::WrongWidth {
                record,
                field,
                declared,
                expected,
            } => write!(
                f,
                "{record}: {field} {declared} is the wrong width (expected {expected})"
            ),
            Abi4Refusal::WrongDtype {
                record,
                field,
                declared,
                expected,
            } => write!(
                f,
                "{record}: {field} {declared:?} is the wrong dtype (expected {expected})"
            ),
            Abi4Refusal::DraftPageSize {
                record,
                declared,
                cache,
            } => write!(
                f,
                "{record}: draft page table declares {declared} tokens per page; \
                 the cache page size is {cache}"
            ),
            Abi4Refusal::UnknownGraph { record, graph } => write!(
                f,
                "{record}: graph {graph:?} is not declared by the package"
            ),
            Abi4Refusal::UnknownView { record, buffer } => write!(
                f,
                "{record}: page table {buffer:?} is not a declared cache view"
            ),
            Abi4Refusal::Unbound { record, detail } => {
                write!(f, "{record}: not bound: {detail}")
            }
            Abi4Refusal::Unreadable { record, detail } => {
                write!(f, "{record}: unreadable: {detail}")
            }
        }
    }
}

impl std::error::Error for Abi4Refusal {}

fn malformed(record: &str, detail: impl Into<String>) -> Abi4Refusal {
    Abi4Refusal::Malformed {
        record: record.to_string(),
        detail: detail.into(),
    }
}

fn unbound(record: &str, detail: impl Into<String>) -> Abi4Refusal {
    Abi4Refusal::Unbound {
        record: record.to_string(),
        detail: detail.into(),
    }
}

/// One graph record: the draft or verify graph, its verification width and the
/// element type of its weights.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GraphRecord {
    /// The record name in the layout (`draft_graph` / `verify_graph`).
    #[serde(default)]
    pub record: String,
    /// The graph name the package's model contract declares.
    pub graph: String,
    /// Verification width including the pending input (`1..=8`). The draft and
    /// verify graphs must agree; a mismatch is [`Abi4Refusal::WrongWidth`].
    pub width: u64,
    /// Weight element type, e.g. `bfloat16`.
    pub dtype: String,
    /// Weight element width in bytes. Must match [`dtype`](Self::dtype).
    pub element_width: u64,
}

/// One accepted-token binding: where a graph reads an accepted id or counter,
/// and from which runtime source.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AcceptedTokenBinding {
    /// The record name, unique within the layout.
    #[serde(default)]
    pub record: String,
    /// The graph that declares this input.
    pub graph: String,
    /// The declared buffer name.
    pub buffer: String,
    /// `ValueSource` enum value (`CopyTokenIds` = 31, `CopyTokenCount` = 32,
    /// `CopyConsumedTokens` = 33, `CopyGeneration` = 34, `CopyGrammarMask` = 35,
    /// `CopyGrammarCount` = 36).
    pub source: u64,
    /// `InputIndexing` enum value.
    pub indexing: u64,
    /// Shift inside the row; ABI-4 accepted-token bindings use zero.
    pub offset: u64,
    /// Element dtype as the graph declares it.
    pub dtype: String,
    /// Element width in bytes; must match the dtype.
    pub width: u64,
}

/// The draft cache view and the page size the draft page table was built for.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DraftPageTable {
    /// The record name (`draft_page_table`).
    #[serde(default)]
    pub record: String,
    /// The graph that binds this view.
    pub graph: String,
    /// The declared page-table view name.
    pub buffer: String,
    /// The view's page offset in the cache contract.
    pub page_offset: u64,
    /// Tokens one page holds. Must equal the cache contract's page size.
    pub page_tokens: u64,
    /// Page-table element dtype (`int32` or `uint32`).
    pub dtype: String,
    /// Element width in bytes (4 for ABI-4 page tables).
    pub width: u64,
}

/// The ABI-4 completion table and the fields the launch writes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompletionWrites {
    /// The record name (`completion_writes`).
    #[serde(default)]
    pub record: String,
    /// The graph that writes the table.
    pub graph: String,
    /// The declared completion-record buffer.
    pub buffer: String,
    /// Byte offset inside that buffer.
    pub offset: u64,
    /// Element dtype; ABI 4 writes int64.
    pub dtype: String,
    /// Element width in bytes; must be 8 for ABI 4.
    pub width: u64,
    /// The declared table shape: `[24]`, `[lanes, 24]` or
    /// `[frames, lanes, 24]`.
    pub shape: Vec<u64>,
    /// Completion words written by the launch. Must include all fields
    /// `0..=23`; the id slots are padded with `-1`, not omitted.
    pub fields: Vec<u64>,
}

/// The validated ABI-4 record set flarepack #41 emits.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Abi4 {
    /// Layout version (currently 1).
    pub version: u64,
    /// The draft (proposal) graph.
    pub draft_graph: GraphRecord,
    /// The verify graph.
    pub verify_graph: GraphRecord,
    /// Accepted-token bindings, in layout order.
    pub accepted_token_bindings: Vec<AcceptedTokenBinding>,
    /// The draft page table and its page size.
    pub draft_page_table: DraftPageTable,
    /// The completion table and its written fields.
    pub completion_writes: CompletionWrites,
}

impl Abi4 {
    /// Parse the ABI-4 record layout. This is the package-independent check:
    /// every record is present, named, internally consistent and deduplicated.
    /// [`Abi4::from_package`] adds the checks that need the package's signed
    /// model contract and load plan.
    pub fn parse(bytes: &[u8]) -> Result<Self, Abi4Refusal> {
        let root: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| Abi4Refusal::Malformed {
                record: RECORD_FILE.to_string(),
                detail: format!("not an ABI-4 record layout: {e}"),
            })?;
        let object = root
            .as_object()
            .ok_or_else(|| malformed(RECORD_FILE, "the ABI-4 record layout must be an object"))?;
        for key in object.keys() {
            if !matches!(
                key.as_str(),
                "version"
                    | "draft_graph"
                    | "verify_graph"
                    | "accepted_token_bindings"
                    | "draft_page_table"
                    | "completion_writes"
            ) {
                return Err(malformed(key, "unknown record in the ABI-4 layout"));
            }
        }

        let version = match object.get("version") {
            Some(value) => value.as_u64().ok_or_else(|| {
                malformed("version", "the layout version must be an unsigned integer")
            })?,
            None => {
                return Err(Abi4Refusal::Missing {
                    record: "version".to_string(),
                })
            }
        };
        if version != VERSION {
            return Err(malformed(
                "version",
                format!("layout version {version} is not supported (this build reads {VERSION})"),
            ));
        }

        let mut draft_graph: GraphRecord = group(object, "draft_graph")?;
        let mut verify_graph: GraphRecord = group(object, "verify_graph")?;
        let mut accepted_token_bindings: Vec<AcceptedTokenBinding> =
            group(object, "accepted_token_bindings")?;
        let mut draft_page_table: DraftPageTable = group(object, "draft_page_table")?;
        let mut completion_writes: CompletionWrites = group(object, "completion_writes")?;

        fill_record(&mut draft_graph.record, "draft_graph");
        fill_record(&mut verify_graph.record, "verify_graph");
        for (index, binding) in accepted_token_bindings.iter_mut().enumerate() {
            fill_record(
                &mut binding.record,
                &format!("accepted_token_bindings[{index}]"),
            );
        }
        fill_record(&mut draft_page_table.record, "draft_page_table");
        fill_record(&mut completion_writes.record, "completion_writes");

        let abi = Self {
            version,
            draft_graph,
            verify_graph,
            accepted_token_bindings,
            draft_page_table,
            completion_writes,
        };
        abi.validate_records()?;
        Ok(abi)
    }

    /// Bind a parsed layout to the package's signed declarations.
    ///
    /// `serving` is optional because an older package may carry no serving
    /// widths; when it does, the ABI-4 width must be one of them.
    pub fn bind(
        &self,
        model: &ModelContract,
        plan: &LoadPlan,
        serving: Option<&ServingContract>,
    ) -> Result<(), Abi4Refusal> {
        if !plan.violations.is_empty() {
            return Err(unbound(
                "load_plan",
                format!(
                    "the load plan has violations: {}",
                    plan.violations.join("; ")
                ),
            ));
        }

        let draft = declared_graph(
            model,
            &self.draft_graph.record,
            &self.draft_graph.graph,
            DRAFT_OPERATION,
        )?;
        let verify = declared_graph(
            model,
            &self.verify_graph.record,
            &self.verify_graph.graph,
            VERIFY_OPERATION,
        )?;
        if draft.state_rows_per_request != 1 {
            return Err(unbound(
                &self.draft_graph.record,
                format!(
                    "the draft graph declares {} state row(s) per request; ABI-4 speculative \
                     rows are one",
                    draft.state_rows_per_request
                ),
            ));
        }
        if verify.state_rows_per_request != 1 {
            return Err(unbound(
                &self.verify_graph.record,
                format!(
                    "the verify graph declares {} state row(s) per request; ABI-4 speculative \
                     rows are one",
                    verify.state_rows_per_request
                ),
            ));
        }
        if let Some(serving) = serving {
            if !serving.speculative_widths.is_empty()
                && !serving.speculative_widths.contains(&self.draft_graph.width)
            {
                return Err(Abi4Refusal::WrongWidth {
                    record: self.draft_graph.record.clone(),
                    field: "width",
                    declared: self.draft_graph.width,
                    expected: format!("one of {:?}", serving.speculative_widths),
                });
            }
        }

        for binding in &self.accepted_token_bindings {
            let graph = if binding.graph == self.draft_graph.graph {
                draft
            } else if binding.graph == self.verify_graph.graph {
                verify
            } else {
                return Err(Abi4Refusal::UnknownGraph {
                    record: binding.record.clone(),
                    graph: binding.graph.clone(),
                });
            };
            let input = graph
                .inputs
                .iter()
                .find(|input| input.name == binding.buffer)
                .ok_or_else(|| {
                    unbound(
                        &binding.record,
                        format!("{} declares no input {:?}", binding.graph, binding.buffer),
                    )
                })?;
            let offset = i64::try_from(binding.offset).map_err(|_| {
                malformed(
                    &binding.record,
                    format!("offset {} does not fit a signed row shift", binding.offset),
                )
            })?;
            if input.source != binding.source
                || input.indexing != binding.indexing
                || input.value_offset != offset
                || input.tensor.is_some()
            {
                return Err(unbound(
                    &binding.record,
                    format!(
                        "{} binds {:?} as source={} indexing={} offset={} tensor={:?}; \
                         the layout declares source={} indexing={} offset={}",
                        binding.graph,
                        binding.buffer,
                        input.source,
                        input.indexing,
                        input.value_offset,
                        input.tensor,
                        binding.source,
                        binding.indexing,
                        binding.offset
                    ),
                ));
            }
            check_plan_buffer(
                &binding.record,
                plan,
                &binding.buffer,
                &binding.dtype,
                binding.width,
            )?;
        }

        self.bind_draft_page_table(model, plan, draft, verify)?;

        let completion = &self.completion_writes;
        if completion.graph != self.verify_graph.graph {
            return Err(unbound(
                &completion.record,
                format!(
                    "completion writes name graph {:?}, not the verify graph {:?}",
                    completion.graph, self.verify_graph.graph
                ),
            ));
        }
        let buffer = plan
            .buffers
            .iter()
            .find(|buffer| buffer.name == completion.buffer)
            .ok_or_else(|| {
                unbound(
                    &completion.record,
                    format!("the load plan declares no buffer {:?}", completion.buffer),
                )
            })?;
        if buffer.dtype != completion.dtype {
            return Err(Abi4Refusal::WrongDtype {
                record: completion.record.clone(),
                field: "dtype",
                declared: completion.dtype.clone(),
                expected: format!(
                    "{:?}, as the load plan declares for {}",
                    buffer.dtype, completion.buffer
                ),
            });
        }
        check_plan_width(&completion.record, &buffer.dtype, completion.width)?;
        if buffer.shape != completion.shape {
            return Err(malformed(
                &completion.record,
                format!(
                    "declares shape {:?}; the load plan declares {:?}",
                    completion.shape, buffer.shape
                ),
            ));
        }
        let table_bytes = completion
            .shape
            .iter()
            .try_fold(8u64, |bytes, &axis| bytes.checked_mul(axis))
            .ok_or_else(|| malformed(&completion.record, "completion table size overflows u64"))?;
        let end = completion.offset.checked_add(table_bytes).ok_or_else(|| {
            malformed(&completion.record, "completion table offset overflows u64")
        })?;
        if end > buffer.capacity {
            return Err(malformed(
                &completion.record,
                format!(
                    "completion table ends at {end} B but {} is {} B",
                    completion.buffer, buffer.capacity
                ),
            ));
        }
        Ok(())
    }

    /// Read the declared sidecar and bind it to the package. No device work:
    /// this is the last host-side check before the first CUDA allocation.
    pub fn from_package(package: &mut Package) -> Result<Self, Abi4Refusal> {
        let raw = package.manifest_raw.clone();
        let payload_len = package.payload_len().map_err(|e| Abi4Refusal::Unreadable {
            record: "package".to_string(),
            detail: e.to_string(),
        })?;
        let metadata = Metadata::parse(&raw, payload_len).map_err(|e| Abi4Refusal::Unreadable {
            record: "package".to_string(),
            detail: e.to_string(),
        })?;
        let model = metadata
            .model_contract()
            .map_err(|e| Abi4Refusal::Unreadable {
                record: "model_contract".to_string(),
                detail: e.to_string(),
            })?;
        let directory = metadata.directory().map_err(|e| Abi4Refusal::Unreadable {
            record: "directory".to_string(),
            detail: e.to_string(),
        })?;
        let record_file = directory
            .files
            .iter()
            .find(|file| file.name == RECORD_FILE)
            .ok_or_else(|| Abi4Refusal::Missing {
                record: RECORD_FILE.to_string(),
            })?;
        let end = record_file
            .offset
            .checked_add(record_file.size)
            .ok_or_else(|| Abi4Refusal::Unreadable {
                record: RECORD_FILE.to_string(),
                detail: "the directory row's offset/length overflows u64".to_string(),
            })?;
        if end > payload_len {
            return Err(Abi4Refusal::Unreadable {
                record: RECORD_FILE.to_string(),
                detail: format!(
                    "the directory row ends at {end} B but the payload is {payload_len} B"
                ),
            });
        }
        if record_file.size > MAX_RECORD_BYTES {
            return Err(Abi4Refusal::Unreadable {
                record: RECORD_FILE.to_string(),
                detail: format!(
                    "the directory row declares {} B; the reader's limit is {MAX_RECORD_BYTES} B",
                    record_file.size
                ),
            });
        }
        if usize::try_from(record_file.size).is_err() {
            return Err(Abi4Refusal::Unreadable {
                record: RECORD_FILE.to_string(),
                detail: "the directory row's length does not fit usize".to_string(),
            });
        }
        let plan = LoadPlan::build(&directory).map_err(|e| Abi4Refusal::Unreadable {
            record: "load_plan".to_string(),
            detail: e.to_string(),
        })?;
        let serving = metadata.serving_contract().ok();
        let bytes =
            package
                .read_file(&directory, RECORD_FILE)
                .map_err(|e| Abi4Refusal::Unreadable {
                    record: RECORD_FILE.to_string(),
                    detail: e.to_string(),
                })?;
        Self::from_layout(&model, &plan, serving.as_ref(), &bytes)
    }

    /// Parse and bind without a container. Kept public so a caller with an
    /// already-parsed metadata/plan pair (the boot path) does not reopen the
    /// package; `from_package` is the convenience wrapper.
    pub fn from_layout(
        model: &ModelContract,
        plan: &LoadPlan,
        serving: Option<&ServingContract>,
        bytes: &[u8],
    ) -> Result<Self, Abi4Refusal> {
        let abi = Self::parse(bytes)?;
        abi.bind(model, plan, serving)?;
        Ok(abi)
    }

    /// The canonical JSON for this record set. Parsing the result produces an
    /// equal `Abi4`; the positive fixture test asserts that round-trip.
    #[must_use]
    pub fn encode(&self) -> String {
        serde_json::to_string_pretty(self).expect("Abi4 is a plain serializable record set")
    }

    /// The record names in layout order, for diagnostics and receipts.
    #[must_use]
    pub fn record_names(&self) -> Vec<&str> {
        let mut names = vec![
            self.draft_graph.record.as_str(),
            self.verify_graph.record.as_str(),
        ];
        names.extend(
            self.accepted_token_bindings
                .iter()
                .map(|binding| binding.record.as_str()),
        );
        names.push(self.draft_page_table.record.as_str());
        names.push(self.completion_writes.record.as_str());
        names
    }

    fn validate_records(&self) -> Result<(), Abi4Refusal> {
        check_graph_record(&self.draft_graph)?;
        check_graph_record(&self.verify_graph)?;
        if self.draft_graph.graph == self.verify_graph.graph {
            return Err(malformed(
                &self.verify_graph.record,
                format!(
                    "the verify graph must differ from the draft graph {:?}",
                    self.draft_graph.graph
                ),
            ));
        }
        if self.draft_graph.width != self.verify_graph.width {
            return Err(Abi4Refusal::WrongWidth {
                record: self.verify_graph.record.clone(),
                field: "width",
                declared: self.verify_graph.width,
                expected: format!("the draft width {}", self.draft_graph.width),
            });
        }

        if self.accepted_token_bindings.is_empty() {
            return Err(Abi4Refusal::Missing {
                record: "accepted_token_bindings".to_string(),
            });
        }
        let mut buffers = BTreeSet::new();
        let mut sources = BTreeSet::new();
        let mut has_ids = false;
        for binding in &self.accepted_token_bindings {
            if binding.graph.is_empty() || binding.buffer.is_empty() {
                return Err(malformed(
                    &binding.record,
                    "an accepted-token binding needs a graph and a buffer",
                ));
            }
            check_dtype_width(&binding.record, &binding.dtype, binding.width)?;
            if !is_integer_dtype(&binding.dtype) {
                return Err(Abi4Refusal::WrongDtype {
                    record: binding.record.clone(),
                    field: "dtype",
                    declared: binding.dtype.clone(),
                    expected: "an integer dtype for accepted token ids and counters".to_string(),
                });
            }
            if !(31..=36).contains(&binding.source) {
                return Err(malformed(
                    &binding.record,
                    format!(
                        "source {} is not an accepted-token source (CopyTokenIds..CopyGrammarCount \
                         are 31..=36)",
                        binding.source
                    ),
                ));
            }
            has_ids |= binding.source == 31;
            if !buffers.insert((binding.graph.clone(), binding.buffer.clone())) {
                return Err(Abi4Refusal::DuplicateBinding {
                    record: binding.record.clone(),
                    binding: format!("{} on {}", binding.buffer, binding.graph),
                });
            }
            if !sources.insert((binding.graph.clone(), binding.source)) {
                return Err(Abi4Refusal::DuplicateBinding {
                    record: binding.record.clone(),
                    binding: format!("source {} on {}", binding.source, binding.graph),
                });
            }
        }
        if !has_ids {
            return Err(malformed(
                "accepted_token_bindings",
                "the record set has no CopyTokenIds (source 31) binding for accepted ids",
            ));
        }
        let mut records = BTreeSet::new();
        for name in self.record_names() {
            if !records.insert(name) {
                return Err(Abi4Refusal::DuplicateRecord {
                    record: name.to_string(),
                });
            }
        }

        check_page_record(&self.draft_page_table)?;
        check_completion_record(&self.completion_writes)?;
        Ok(())
    }

    /// Draft page view checks that need the package. The target-view
    /// comparison keeps a draft table from aliasing the target.
    fn bind_draft_page_table(
        &self,
        model: &ModelContract,
        plan: &LoadPlan,
        draft: &GraphContract,
        verify: &GraphContract,
    ) -> Result<(), Abi4Refusal> {
        let page = &self.draft_page_table;
        if page.graph != self.draft_graph.graph {
            return Err(unbound(
                &page.record,
                format!(
                    "the draft page table names graph {:?}, not the draft graph {:?}",
                    page.graph, self.draft_graph.graph
                ),
            ));
        }
        let view = model
            .cache
            .page_tables
            .iter()
            .find(|view| view.buffer == page.buffer)
            .ok_or_else(|| Abi4Refusal::UnknownView {
                record: page.record.clone(),
                buffer: page.buffer.clone(),
            })?;
        if view.page_offset != page.page_offset {
            return Err(unbound(
                &page.record,
                format!(
                    "declares page offset {} but the cache view {:?} is at {}",
                    page.page_offset, page.buffer, view.page_offset
                ),
            ));
        }
        if !page.buffer.to_ascii_lowercase().contains("draft") {
            return Err(Abi4Refusal::UnknownView {
                record: page.record.clone(),
                buffer: format!("{} (not the draft view)", page.buffer),
            });
        }
        if page.page_tokens != model.cache.page_tokens {
            return Err(Abi4Refusal::DraftPageSize {
                record: page.record.clone(),
                declared: page.page_tokens,
                cache: model.cache.page_tokens,
            });
        }
        let bound = draft
            .inputs
            .iter()
            .find(|input| input.name == page.buffer)
            .ok_or_else(|| {
                unbound(
                    &page.record,
                    format!(
                        "the draft graph {:?} does not bind {:?}",
                        draft.name, page.buffer
                    ),
                )
            })?;
        if bound.source != 14
            || bound.indexing != 3
            || bound.value_offset != 0
            || bound.tensor.is_some()
        {
            return Err(unbound(
                &page.record,
                format!(
                    "the draft graph binds {:?} as source={} indexing={} offset={} tensor={:?}; \
                     a draft page table must be PageTable/RequestRow/0/None",
                    page.buffer, bound.source, bound.indexing, bound.value_offset, bound.tensor
                ),
            ));
        }
        check_plan_buffer(&page.record, plan, &page.buffer, &page.dtype, page.width)?;

        let target = model
            .cache
            .page_tables
            .iter()
            .find(|candidate| {
                candidate.page_offset != view.page_offset
                    && verify.inputs.iter().any(|input| {
                        input.name == candidate.buffer
                            && input.source == 14
                            && input.indexing == 3
                            && input.value_offset == 0
                            && input.tensor.is_none()
                    })
            })
            .ok_or_else(|| {
                unbound(
                    &page.record,
                    "the verify graph binds no target page table distinct from the draft view",
                )
            })?;
        check_target_page_table(&page.record, plan, &target.buffer)?;
        Ok(())
    }
}

fn group<T: DeserializeOwned>(
    object: &serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Result<T, Abi4Refusal> {
    let value = object.get(key).ok_or_else(|| Abi4Refusal::Missing {
        record: key.to_string(),
    })?;
    serde_json::from_value(value.clone()).map_err(|e| Abi4Refusal::Malformed {
        record: key.to_string(),
        detail: e.to_string(),
    })
}

fn fill_record(record: &mut String, fallback: &str) {
    if record.trim().is_empty() {
        *record = fallback.to_string();
    }
}

/// The element width a known dtype implies. Unlike `plan::dtype_width`, an
/// unknown dtype returns `None`: this module's job is to refuse the record, not
/// to guess one byte.
fn dtype_width(dtype: &str) -> Option<u64> {
    match dtype.to_ascii_lowercase().as_str() {
        "int64" | "uint64" | "float64" | "f64" => Some(8),
        "int32" | "uint32" | "float32" | "f32" => Some(4),
        "int16" | "uint16" | "float16" | "bfloat16" | "bf16" | "f16" => Some(2),
        "int8" | "uint8" | "float8" | "f8" => Some(1),
        _ => None,
    }
}

fn is_integer_dtype(dtype: &str) -> bool {
    matches!(
        dtype.to_ascii_lowercase().as_str(),
        "int64" | "uint64" | "int32" | "uint32" | "int16" | "uint16" | "int8" | "uint8"
    )
}

fn check_dtype_width(record: &str, dtype: &str, width: u64) -> Result<(), Abi4Refusal> {
    let expected = dtype_width(dtype).ok_or_else(|| Abi4Refusal::WrongDtype {
        record: record.to_string(),
        field: "dtype",
        declared: dtype.to_string(),
        expected: "a known element dtype".to_string(),
    })?;
    if width != expected {
        return Err(Abi4Refusal::WrongWidth {
            record: record.to_string(),
            field: "width",
            declared: width,
            expected: format!("{expected} B for dtype {dtype}"),
        });
    }
    Ok(())
}

fn check_plan_width(record: &str, dtype: &str, width: u64) -> Result<(), Abi4Refusal> {
    let expected = dtype_width(dtype).ok_or_else(|| Abi4Refusal::WrongDtype {
        record: record.to_string(),
        field: "dtype",
        declared: dtype.to_string(),
        expected: "a known element dtype".to_string(),
    })?;
    if width != expected {
        return Err(Abi4Refusal::WrongWidth {
            record: record.to_string(),
            field: "width",
            declared: width,
            expected: format!("{expected} B for the load plan's dtype {dtype}"),
        });
    }
    Ok(())
}

fn check_plan_buffer(
    record: &str,
    plan: &LoadPlan,
    buffer: &str,
    dtype: &str,
    width: u64,
) -> Result<(), Abi4Refusal> {
    let plan_buffer = plan
        .buffers
        .iter()
        .find(|candidate| candidate.name == buffer)
        .ok_or_else(|| {
            unbound(
                record,
                format!("the load plan declares no buffer {buffer:?}"),
            )
        })?;
    if plan_buffer.dtype != dtype {
        return Err(Abi4Refusal::WrongDtype {
            record: record.to_string(),
            field: "dtype",
            declared: dtype.to_string(),
            expected: format!(
                "{:?}, as the load plan declares for {buffer}",
                plan_buffer.dtype
            ),
        });
    }
    check_plan_width(record, &plan_buffer.dtype, width)
}

/// The target page table has no record of its own; it is the declared cache
/// view the verify graph binds. Its plan buffer must be an ABI-4 page table:
/// int32 or uint32 entries, four bytes wide.
fn check_target_page_table(record: &str, plan: &LoadPlan, buffer: &str) -> Result<(), Abi4Refusal> {
    let plan_buffer = plan
        .buffers
        .iter()
        .find(|candidate| candidate.name == buffer)
        .ok_or_else(|| {
            unbound(
                record,
                format!("the load plan declares no target page-table buffer {buffer:?}"),
            )
        })?;
    if !matches!(
        plan_buffer.dtype.to_ascii_lowercase().as_str(),
        "int32" | "uint32"
    ) {
        return Err(Abi4Refusal::WrongDtype {
            record: record.to_string(),
            field: "dtype",
            declared: plan_buffer.dtype.clone(),
            expected: "int32 or uint32 for an ABI-4 page table".to_string(),
        });
    }
    check_plan_width(record, &plan_buffer.dtype, 4)
}

fn check_graph_record(record: &GraphRecord) -> Result<(), Abi4Refusal> {
    if record.graph.trim().is_empty() {
        return Err(malformed(&record.record, "the graph record names no graph"));
    }
    if !(1..=MAX_WIDTH).contains(&record.width) {
        return Err(Abi4Refusal::WrongWidth {
            record: record.record.clone(),
            field: "width",
            declared: record.width,
            expected: format!("1..={MAX_WIDTH}"),
        });
    }
    check_dtype_width(&record.record, &record.dtype, record.element_width)?;
    if !matches!(
        record.dtype.to_ascii_lowercase().as_str(),
        "float16" | "bfloat16" | "bf16" | "f16" | "float32" | "f32"
    ) {
        return Err(Abi4Refusal::WrongDtype {
            record: record.record.clone(),
            field: "dtype",
            declared: record.dtype.clone(),
            expected: "a graph weight dtype (float16, bfloat16 or float32)".to_string(),
        });
    }
    Ok(())
}

fn check_page_record(record: &DraftPageTable) -> Result<(), Abi4Refusal> {
    if record.graph.trim().is_empty() || record.buffer.trim().is_empty() {
        return Err(malformed(
            &record.record,
            "the draft page table needs a graph and a buffer",
        ));
    }
    if record.page_tokens == 0 {
        return Err(malformed(
            &record.record,
            "the draft page table declares zero tokens per page",
        ));
    }
    check_dtype_width(&record.record, &record.dtype, record.width)?;
    if !matches!(
        record.dtype.to_ascii_lowercase().as_str(),
        "int32" | "uint32"
    ) {
        return Err(Abi4Refusal::WrongDtype {
            record: record.record.clone(),
            field: "dtype",
            declared: record.dtype.clone(),
            expected: "int32 (ABI-4 page tables are int32 entries)".to_string(),
        });
    }
    Ok(())
}

fn check_completion_record(record: &CompletionWrites) -> Result<(), Abi4Refusal> {
    if record.graph.trim().is_empty() || record.buffer.trim().is_empty() {
        return Err(malformed(
            &record.record,
            "the completion writes record needs a graph and a buffer",
        ));
    }
    if !record.dtype.eq_ignore_ascii_case("int64") {
        return Err(Abi4Refusal::WrongDtype {
            record: record.record.clone(),
            field: "dtype",
            declared: record.dtype.clone(),
            expected: "int64 (ABI 4 writes 64-bit completion words)".to_string(),
        });
    }
    check_dtype_width(&record.record, &record.dtype, record.width)?;
    if record.width != 8 {
        return Err(Abi4Refusal::WrongWidth {
            record: record.record.clone(),
            field: "width",
            declared: record.width,
            expected: "8 B for an ABI-4 completion word".to_string(),
        });
    }
    if !matches!(record.shape.len(), 1..=3) {
        return Err(malformed(
            &record.record,
            format!(
                "completion shape {:?} is not [24], [lanes, 24] or [frames, lanes, 24]",
                record.shape
            ),
        ));
    }
    if record.shape.contains(&0) {
        return Err(malformed(
            &record.record,
            format!("completion shape {:?} has a zero axis", record.shape),
        ));
    }
    let words = *record.shape.last().unwrap_or(&0);
    if words != COMPLETION_WORDS {
        return Err(Abi4Refusal::WrongWidth {
            record: record.record.clone(),
            field: "shape[last]",
            declared: words,
            expected: format!("{COMPLETION_WORDS} words per ABI-4 row"),
        });
    }
    if !record.offset.is_multiple_of(8) {
        return Err(malformed(
            &record.record,
            format!("completion offset {} is not 8-byte aligned", record.offset),
        ));
    }
    let mut fields = BTreeSet::new();
    for &field in &record.fields {
        if field >= COMPLETION_WORDS {
            return Err(malformed(
                &record.record,
                format!("completion field {field} is outside 0..{COMPLETION_WORDS}"),
            ));
        }
        if !fields.insert(field) {
            return Err(Abi4Refusal::DuplicateBinding {
                record: record.record.clone(),
                binding: format!("completion field {field}"),
            });
        }
    }
    for field in REQUIRED_COMPLETION_FIELDS {
        if !fields.contains(&field) {
            return Err(malformed(
                &record.record,
                format!("completion record does not write required field {field}"),
            ));
        }
    }
    Ok(())
}

/// Find a graph the layout names and require the ABI operation.
fn declared_graph<'a>(
    model: &'a ModelContract,
    record: &str,
    graph: &str,
    operation: u64,
) -> Result<&'a GraphContract, Abi4Refusal> {
    let contract = model
        .graphs
        .iter()
        .find(|contract| contract.name == graph)
        .ok_or_else(|| Abi4Refusal::UnknownGraph {
            record: record.to_string(),
            graph: graph.to_string(),
        })?;
    if contract.kind != operation {
        return Err(unbound(
            record,
            format!(
                "{graph:?} declares operation {} ({}); the ABI-4 record requires {} ({})",
                contract.kind,
                kind_name(contract.kind),
                operation,
                kind_name(operation)
            ),
        ));
    }
    Ok(contract)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pb::{put_bytes, put_msg, put_str, put_u64, put_varint};
    use crate::plan::BufferBinding;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const FIXTURE: &str = include_str!("../../../../fixtures/abi4-speculative.json");

    fn fixture() -> serde_json::Value {
        serde_json::from_str(FIXTURE).expect("fixture JSON")
    }

    fn fixture_bytes(value: &serde_json::Value) -> Vec<u8> {
        serde_json::to_vec_pretty(value).expect("fixture serializes")
    }

    fn parse_value(value: &serde_json::Value) -> Result<Abi4, Abi4Refusal> {
        Abi4::parse(&fixture_bytes(value))
    }

    // ---- synthetic package ------------------------------------------------

    fn put_packed(out: &mut Vec<u8>, num: u32, values: &[u64]) {
        let mut body = Vec::new();
        for &value in values {
            put_varint(&mut body, value);
        }
        put_bytes(out, num, &body);
    }

    fn input(name: &str, source: u64, indexing: u64) -> Vec<u8> {
        let mut body = Vec::new();
        put_str(&mut body, 1, name);
        put_u64(&mut body, 2, source);
        put_u64(&mut body, 3, indexing);
        put_u64(&mut body, 5, 0);
        body
    }

    fn graph(name: &str, operation: u64, inputs: &[Vec<u8>]) -> Vec<u8> {
        let mut body = Vec::new();
        put_str(&mut body, 1, name);
        for input in inputs {
            put_msg(&mut body, 2, input);
        }
        put_u64(&mut body, 4, 1);
        put_u64(&mut body, 8, operation);
        body
    }

    fn model_contract() -> Vec<u8> {
        let draft = graph(
            "draft1",
            DRAFT_OPERATION,
            &[
                input("copy_token_ids", 31, 3),
                input("copy_token_count", 32, 3),
                input("copy_generation", 34, 3),
                input("draft_page_tables", 14, 3),
            ],
        );
        let verify = graph("verify1", VERIFY_OPERATION, &[input("page_tables", 14, 3)]);

        let mut cache = Vec::new();
        put_u64(&mut cache, 1, 64); // cache page_tokens
        put_bytes(&mut cache, 2, &[0x08, 0x01]); // one region (a valid nested record)
        for (buffer, page_offset) in [("page_tables", 0), ("draft_page_tables", 1)] {
            let mut view = Vec::new();
            put_str(&mut view, 1, buffer);
            put_u64(&mut view, 2, page_offset);
            put_msg(&mut cache, 3, &view);
        }

        let mut contract = Vec::new();
        put_u64(&mut contract, 1, 4); // model contract version
        put_u64(&mut contract, 2, 128); // vocabulary
        put_msg(&mut contract, 5, &cache);
        put_msg(&mut contract, 6, &draft);
        put_msg(&mut contract, 6, &verify);
        contract
    }

    fn serving_contract() -> Vec<u8> {
        let mut body = Vec::new();
        put_str(&mut body, 1, "fixture-base");
        put_str(&mut body, 2, "fixture-commit");
        put_msg(&mut body, 3, &model_contract());
        put_u64(&mut body, 4, 4096);
        put_u64(&mut body, 5, 128);
        put_u64(&mut body, 6, 16);
        put_u64(&mut body, 9, 64);
        put_packed(&mut body, 11, &[6]);
        put_str(&mut body, 14, "mtp");
        put_u64(&mut body, 16, 1);
        body
    }

    fn scheduler() -> Vec<u8> {
        let mut layout = Vec::new();
        put_u64(&mut layout, 1, 3);
        put_u64(&mut layout, 2, 1);
        let buffers = [
            ("page_tables", 262_144u64, "int32", vec![16, 4096]),
            ("draft_page_tables", 262_144, "int32", vec![16, 4096]),
            ("completion_records", 6144, "int64", vec![2, 16, 24]),
            ("copy_token_ids", 896, "int64", vec![16, 7]),
            ("copy_token_count", 64, "int32", vec![16]),
            ("copy_generation", 128, "int64", vec![16]),
        ];
        for (name, capacity, dtype, shape) in buffers {
            let mut buffer = Vec::new();
            put_str(&mut buffer, 1, name);
            put_u64(&mut buffer, 2, capacity);
            put_str(&mut buffer, 3, dtype);
            put_packed(&mut buffer, 4, &shape);
            put_msg(&mut layout, 4, &buffer);
        }
        layout
    }

    fn section(id: u64, payload: &[u8]) -> Vec<u8> {
        let mut record = Vec::new();
        put_u64(&mut record, 1, id);
        put_bytes(&mut record, 2, payload);
        record
    }

    fn manifest(file: Option<(u64, u64)>) -> Vec<u8> {
        let mut info = Vec::new();
        put_u64(&mut info, 1, 4);
        put_msg(&mut info, 10, &serving_contract());
        let mut section1 = Vec::new();
        put_msg(&mut section1, 1, &info);

        let mut bundle = Vec::new();
        // Current main's BundleIndex reader requires a CUDA context record
        // (field 8); the empty message is flags 0, cache 0, no limits.
        put_msg(&mut bundle, 8, &[]);
        put_msg(&mut bundle, 7, &scheduler());
        if let Some((offset, len)) = file {
            let mut location = Vec::new();
            put_u64(&mut location, 1, offset);
            put_u64(&mut location, 2, len);
            let mut row = Vec::new();
            put_str(&mut row, 1, RECORD_FILE);
            put_msg(&mut row, 2, &location);
            put_msg(&mut bundle, 9, &row);
        }
        let mut directory = Vec::new();
        put_msg(&mut directory, 2, &bundle);

        let mut raw = Vec::new();
        put_u64(&mut raw, 1, 4);
        put_bytes(&mut raw, 2, &[0x11; 32]);
        put_bytes(&mut raw, 3, &[0x22; 32]);
        for (id, payload) in [
            (1u64, section1.as_slice()),
            (2, &[][..]),
            (3, &[][..]),
            (4, directory.as_slice()),
        ] {
            put_msg(&mut raw, 4, &section(id, payload));
        }
        raw
    }

    struct TempPackage {
        path: PathBuf,
        directory: PathBuf,
    }

    impl Drop for TempPackage {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.directory);
        }
    }

    fn package_with(layout: Option<&[u8]>) -> (TempPackage, Package) {
        package_with_row(layout, layout.map(|bytes| (0, bytes.len() as u64)))
    }

    fn package_with_row(layout: Option<&[u8]>, row: Option<(u64, u64)>) -> (TempPackage, Package) {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let directory = std::env::temp_dir().join(format!(
            "ember-abi4-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&directory).expect("temp directory");
        let payload = layout.unwrap_or(&[]);
        let metadata = manifest(row);
        let header = serde_json::json!({
            "__metadata__": {"format": "flare"},
            "flare.payload": {
                "dtype": "U8", "shape": [payload.len()],
                "data_offsets": [0, payload.len()],
            },
            "flare.metadata": {
                "dtype": "U8", "shape": [metadata.len()],
                "data_offsets": [payload.len(), payload.len() + metadata.len()],
            },
        });
        let header = serde_json::to_vec(&header).expect("container header");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(payload);
        bytes.extend_from_slice(&metadata);
        let path = directory.join("pkg.safetensors");
        std::fs::write(&path, bytes).expect("write package");
        let package = Package::open(&path).expect("package opens");
        (
            TempPackage {
                path: path.clone(),
                directory,
            },
            package,
        )
    }

    // ---- positives --------------------------------------------------------

    #[test]
    fn the_positive_fixture_round_trips_to_the_same_record_set() {
        let parsed = Abi4::parse(FIXTURE.as_bytes()).expect("the fixture parses");
        let encoded = parsed.encode();
        let reparsed = Abi4::parse(encoded.as_bytes()).expect("the encoding parses");
        assert_eq!(reparsed, parsed);
        assert_eq!(reparsed.record_names(), parsed.record_names());
        assert_eq!(
            parsed.record_names(),
            vec![
                "draft_graph",
                "verify_graph",
                "accepted_token_ids",
                "accepted_token_count",
                "accepted_generation",
                "draft_page_table",
                "completion_writes",
            ]
        );
        assert_eq!(parsed.draft_graph.width, 6);
        assert_eq!(parsed.completion_writes.shape, vec![2, 16, 24]);
    }

    #[test]
    fn the_positive_fixture_binds_to_its_package() {
        let (temp, mut package) = package_with(Some(FIXTURE.as_bytes()));
        let abi = Abi4::from_package(&mut package).expect("the fixture binds");
        assert_eq!(abi.draft_graph.graph, "draft1");
        assert_eq!(abi.verify_graph.graph, "verify1");
        assert_eq!(abi.accepted_token_bindings.len(), 3);
        assert_eq!(abi.draft_page_table.page_tokens, 64);
        assert_eq!(abi.record_names().len(), 7);
        assert!(temp.path.exists());
    }

    // ---- negatives, each naming its record -------------------------------

    #[test]
    fn a_missing_completion_record_is_named() {
        let mut value = fixture();
        value.as_object_mut().unwrap().remove("completion_writes");
        let err = parse_value(&value).unwrap_err();
        assert_eq!(
            err,
            Abi4Refusal::Missing {
                record: "completion_writes".to_string()
            }
        );
        assert!(err.to_string().contains("completion_writes"));
    }

    #[test]
    fn a_missing_draft_graph_is_named() {
        let mut value = fixture();
        value.as_object_mut().unwrap().remove("draft_graph");
        let err = parse_value(&value).unwrap_err();
        assert_eq!(
            err,
            Abi4Refusal::Missing {
                record: "draft_graph".to_string()
            }
        );
        assert!(err.to_string().contains("draft_graph"));
    }

    #[test]
    fn a_draft_verify_width_disagreement_is_named() {
        let mut value = fixture();
        value["verify_graph"]["width"] = serde_json::json!(4);
        let err = parse_value(&value).unwrap_err();
        match &err {
            Abi4Refusal::WrongWidth { record, .. } => assert_eq!(record, "verify_graph"),
            other => panic!("expected WrongWidth, got {other:?}"),
        }
        assert!(err.to_string().contains("verify_graph"));
    }

    #[test]
    fn a_wrong_graph_dtype_is_named() {
        let mut value = fixture();
        value["draft_graph"]["dtype"] = serde_json::json!("int64");
        value["draft_graph"]["element_width"] = serde_json::json!(8);
        let err = parse_value(&value).unwrap_err();
        match &err {
            Abi4Refusal::WrongDtype { record, .. } => assert_eq!(record, "draft_graph"),
            other => panic!("expected WrongDtype, got {other:?}"),
        }
        assert!(err.to_string().contains("draft_graph"));
    }

    #[test]
    fn a_one_axis_completion_table_is_a_valid_layout() {
        let mut value = fixture();
        value["completion_writes"]["shape"] = serde_json::json!([24]);
        let parsed = parse_value(&value).expect("a single 24-word row is a layout");
        assert_eq!(parsed.completion_writes.shape, vec![24]);
        assert_eq!(Abi4::parse(parsed.encode().as_bytes()).unwrap(), parsed);
    }

    #[test]
    fn a_non_copy_accepted_source_is_named() {
        let mut value = fixture();
        value["accepted_token_bindings"][0]["source"] = serde_json::json!(14);
        let err = parse_value(&value).unwrap_err();
        assert!(
            matches!(&err, Abi4Refusal::Malformed { record, .. } if record == "accepted_token_ids"),
            "{err:?}"
        );
        assert!(err.to_string().contains("accepted_token_ids"));
    }

    #[test]
    fn a_missing_copy_token_ids_binding_is_named() {
        let mut value = fixture();
        value["accepted_token_bindings"][0]["source"] = serde_json::json!(33);
        let err = parse_value(&value).unwrap_err();
        assert!(
            matches!(&err, Abi4Refusal::Malformed { record, .. } if record == "accepted_token_bindings"),
            "{err:?}"
        );
        assert!(err.to_string().contains("accepted_token_bindings"));
    }

    #[test]
    fn a_draft_page_offset_mismatch_is_named() {
        let mut value = fixture();
        value["draft_page_table"]["page_offset"] = serde_json::json!(0);
        let (temp, mut package) = package_with(Some(&fixture_bytes(&value)));
        let err = Abi4::from_package(&mut package).unwrap_err();
        assert!(
            matches!(&err, Abi4Refusal::Unbound { record, .. } if record == "draft_page_table"),
            "{err:?}"
        );
        assert!(err.to_string().contains("draft_page_table"));
        drop(temp);
    }

    #[test]
    fn a_non_draft_page_view_is_named() {
        let mut value = fixture();
        value["draft_page_table"]["buffer"] = serde_json::json!("page_tables");
        value["draft_page_table"]["page_offset"] = serde_json::json!(0);
        let (temp, mut package) = package_with(Some(&fixture_bytes(&value)));
        let err = Abi4::from_package(&mut package).unwrap_err();
        assert!(
            matches!(&err, Abi4Refusal::UnknownView { record, .. } if record == "draft_page_table"),
            "{err:?}"
        );
        assert!(err.to_string().contains("draft_page_table"));
        drop(temp);
    }

    #[test]
    fn a_completion_shape_must_match_the_plan() {
        let mut value = fixture();
        value["completion_writes"]["shape"] = serde_json::json!([1, 16, 24]);
        let (temp, mut package) = package_with(Some(&fixture_bytes(&value)));
        let err = Abi4::from_package(&mut package).unwrap_err();
        assert!(
            matches!(&err, Abi4Refusal::Malformed { record, .. } if record == "completion_writes"),
            "{err:?}"
        );
        assert!(err.to_string().contains("completion_writes"));
        drop(temp);
    }

    #[test]
    fn a_duplicate_accepted_binding_is_named() {
        let mut value = fixture();
        let duplicate = value["accepted_token_bindings"][0].clone();
        value["accepted_token_bindings"]
            .as_array_mut()
            .unwrap()
            .push(duplicate);
        let err = parse_value(&value).unwrap_err();
        match &err {
            Abi4Refusal::DuplicateBinding { record, .. } => {
                assert_eq!(record, "accepted_token_ids")
            }
            other => panic!("expected DuplicateBinding, got {other:?}"),
        }
        assert!(err.to_string().contains("accepted_token_ids"));
    }

    #[test]
    fn a_wrong_binding_width_is_named() {
        let mut value = fixture();
        value["accepted_token_bindings"][0]["width"] = serde_json::json!(4);
        let err = parse_value(&value).unwrap_err();
        match &err {
            Abi4Refusal::WrongWidth {
                record,
                declared,
                expected,
                ..
            } => {
                assert_eq!(record, "accepted_token_ids");
                assert_eq!(*declared, 4);
                assert!(expected.contains("8"));
            }
            other => panic!("expected WrongWidth, got {other:?}"),
        }
        assert!(err.to_string().contains("accepted_token_ids"));
    }

    #[test]
    fn a_wrong_binding_dtype_is_named() {
        let mut value = fixture();
        value["accepted_token_bindings"][0]["dtype"] = serde_json::json!("float32");
        value["accepted_token_bindings"][0]["width"] = serde_json::json!(4);
        let err = parse_value(&value).unwrap_err();
        match &err {
            Abi4Refusal::WrongDtype { record, .. } => {
                assert_eq!(record, "accepted_token_ids")
            }
            other => panic!("expected WrongDtype, got {other:?}"),
        }
        assert!(err.to_string().contains("accepted_token_ids"));
    }

    #[test]
    fn a_wrong_completion_row_width_is_named() {
        let mut value = fixture();
        value["completion_writes"]["shape"] = serde_json::json!([2, 16, 8]);
        let err = parse_value(&value).unwrap_err();
        match &err {
            Abi4Refusal::WrongWidth { record, .. } => assert_eq!(record, "completion_writes"),
            other => panic!("expected WrongWidth, got {other:?}"),
        }
        assert!(err.to_string().contains("completion_writes"));
    }

    #[test]
    fn a_missing_completion_field_is_named() {
        let mut value = fixture();
        value["completion_writes"]["fields"] = serde_json::json!([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        let err = parse_value(&value).unwrap_err();
        assert!(
            matches!(&err, Abi4Refusal::Malformed { record, .. } if record == "completion_writes"),
            "{err:?}"
        );
        assert!(err.to_string().contains("completion_writes"));
    }

    #[test]
    fn a_draft_page_table_page_size_mismatch_is_named() {
        let mut value = fixture();
        value["draft_page_table"]["page_tokens"] = serde_json::json!(128);
        let (temp, mut package) = package_with(Some(&fixture_bytes(&value)));
        let err = Abi4::from_package(&mut package).unwrap_err();
        assert_eq!(
            err,
            Abi4Refusal::DraftPageSize {
                record: "draft_page_table".to_string(),
                declared: 128,
                cache: 64,
            }
        );
        assert!(err.to_string().contains("draft_page_table"));
        drop(temp);
    }

    #[test]
    fn an_unknown_graph_is_named() {
        let mut value = fixture();
        value["verify_graph"]["graph"] = serde_json::json!("verify-missing");
        let (temp, mut package) = package_with(Some(&fixture_bytes(&value)));
        let err = Abi4::from_package(&mut package).unwrap_err();
        match &err {
            Abi4Refusal::UnknownGraph { record, graph } => {
                assert_eq!(record, "verify_graph");
                assert_eq!(graph, "verify-missing");
            }
            other => panic!("expected UnknownGraph, got {other:?}"),
        }
        assert!(err.to_string().contains("verify_graph"));
        drop(temp);
    }

    #[test]
    fn a_sidecar_row_outside_the_payload_is_refused_by_name() {
        let (temp, mut package) = package_with_row(Some(FIXTURE.as_bytes()), Some((0, 1 << 30)));
        let err = Abi4::from_package(&mut package).unwrap_err();
        assert!(
            matches!(&err, Abi4Refusal::Unreadable { record, .. } if record == RECORD_FILE),
            "{err:?}"
        );
        assert!(err.to_string().contains(RECORD_FILE));
        drop(temp);
    }

    #[test]
    fn a_package_without_the_record_file_is_refused_by_name() {
        let (temp, mut package) = package_with(None);
        let err = Abi4::from_package(&mut package).unwrap_err();
        assert_eq!(
            err,
            Abi4Refusal::Missing {
                record: RECORD_FILE.to_string()
            }
        );
        assert!(err.to_string().contains(RECORD_FILE));
        drop(temp);
    }

    #[test]
    fn an_unbound_accepted_binding_is_named() {
        let mut value = fixture();
        value["accepted_token_bindings"][0]["buffer"] = serde_json::json!("not_bound");
        value["accepted_token_bindings"][0]["source"] = serde_json::json!(31);
        let (temp, mut package) = package_with(Some(&fixture_bytes(&value)));
        let err = Abi4::from_package(&mut package).unwrap_err();
        assert!(
            matches!(&err, Abi4Refusal::Unbound { record, .. } if record == "accepted_token_ids"),
            "{err:?}"
        );
        assert!(err.to_string().contains("accepted_token_ids"));
        drop(temp);
    }

    #[test]
    fn a_plan_buffer_dtype_mismatch_is_named() {
        let mut value = fixture();
        value["accepted_token_bindings"][1]["dtype"] = serde_json::json!("int64");
        value["accepted_token_bindings"][1]["width"] = serde_json::json!(8);
        let (temp, mut package) = package_with(Some(&fixture_bytes(&value)));
        let err = Abi4::from_package(&mut package).unwrap_err();
        match &err {
            Abi4Refusal::WrongDtype { record, .. } => {
                assert_eq!(record, "accepted_token_count")
            }
            other => panic!("expected WrongDtype, got {other:?}"),
        }
        assert!(err.to_string().contains("accepted_token_count"));
        drop(temp);
    }

    #[test]
    fn a_duplicate_completion_field_is_named() {
        let mut value = fixture();
        let fields = value["completion_writes"]["fields"]
            .as_array_mut()
            .expect("fields");
        fields.push(serde_json::json!(7));
        let err = parse_value(&value).unwrap_err();
        assert!(
            matches!(&err, Abi4Refusal::DuplicateBinding { record, .. } if record == "completion_writes"),
            "{err:?}"
        );
        assert!(err.to_string().contains("completion_writes"));
    }

    // Keep this test's BufferBinding import exercised in the module's test
    // surface: the synthetic scheduler and LoadPlan use the same type the
    // serving path reads.
    #[test]
    fn plan_buffers_expose_the_completion_table() {
        let (temp, package) = package_with(Some(FIXTURE.as_bytes()));
        let raw = package.manifest_raw.clone();
        let metadata = Metadata::parse(&raw, package.payload_len().unwrap()).unwrap();
        let plan = LoadPlan::build(&metadata.directory().unwrap()).unwrap();
        let completion: &BufferBinding = plan
            .buffers
            .iter()
            .find(|buffer| buffer.name == "completion_records")
            .expect("completion table");
        assert_eq!(completion.dtype, "int64");
        assert_eq!(completion.shape, vec![2, 16, 24]);
        assert!(completion.capacity >= 2 * 16 * 24 * 8);
        drop(temp);
    }
}
