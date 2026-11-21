//! The grammar engine bridge: the package's own `tokenizer.json` in, packed
//! per-request vocabulary masks out.
//!
//! Design:, implementation record
//! . Every store package declares a
//! `sampling_grammar_mask` int32 row of `vocab/32` words per request slot that
//! its device sampler applies; what was missing is the compiler from a schema to
//! those bits. `llguidance` is that compiler: it builds its token trie from a HF
//! `tokenizer.json` — the exact bytes the package carries — so engine token ids
//! are the package's ids by construction. This module owns the bridge; the
//! per-request state, admission enable and per-lane staging arms are the
//! following slices.

use std::sync::Arc;

use anyhow::{bail, Context, Result};
use llguidance::api::{StopReason, TopLevelGrammar};
use llguidance::{token_bytes_from_tokenizer_json, ParserFactory, TokenParser};
use toktrie::{
    ApproximateTokEnv, InferenceCapabilities, TokEnv, TokRxInfo, TokTrie, INVALID_TOKEN,
};

/// What one step of a constrained request allows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GrammarStep {
    /// At least one token is allowed: the sampler must choose from this packed
    /// row. At an accepting state the row is never empty, because the package's
    /// stop ids are force-allowed there.
    Tokens(Vec<u32>),
    /// The grammar admits no further token. This is **normal completion**, the
    /// same end a sampled stop id produces — not an error, and never a 500. The
    /// serve loop ends the lane with `finish_reason: "stop"`.
    Complete,
}

/// One package's grammar environment: its tokenizer turned into a mask factory.
pub struct GrammarEngine {
    factory: ParserFactory,
    vocab_size: usize,
    /// Words in the packed int32 mask row the package's graphs read
    /// (`[slots, ceil(vocab/32)]`, one bit per token id, 32 tokens per word).
    mask_words: usize,
    /// The package's declared stop ids that exist in the engine's vocabulary,
    /// in declaration order. llguidance force-allows all of them at accepting
    /// states and gives them end-of-generation semantics in `consume_token`.
    eos_ids: Vec<u32>,
    /// Declared stop ids the tokenizer vocabulary does not contain (the
    /// tokenizer gap between the tokenizer file and the model's declared
    /// vocabulary). They are never truncated into range; a request that needs
    /// them would end by grammar completion instead.
    skipped_stop_ids: Vec<u32>,
}

impl GrammarEngine {
    /// Build the engine from the package's stored `tokenizer.json` bytes and one
    /// stop id. The token ids llguidance computes masks over are the package's
    /// own: both read the same file.
    ///
    /// `eos` is passed to llguidance unchanged and must exist in the tokenizer
    /// vocabulary: the native API has no range guard, and an out-of-range id
    /// either panics inside the dependency at the first mask or force-allows a
    /// bit no sampler can emit (the upstream C API refuses it: `ffi.rs`
    /// `ensure!(id < vocab_size, "EOS token ID {id} is out of range")`). Prefer
    /// [`GrammarEngine::from_package`] when the stop ids come from a package.
    pub fn from_tokenizer_json(bytes: &[u8], eos: u32, declared_words: usize) -> Result<Self> {
        let token_bytes = token_bytes(bytes)?;
        Self::from_token_bytes(token_bytes, &[eos], Vec::new(), declared_words)
    }

    /// Build the engine from a package's own `tokenizer.json` bytes and its
    /// declared stop set (`FrontendSettings::eos_token_ids`).
    ///
    /// Every declared stop id inside the tokenizer vocabulary becomes an eos for
    /// llguidance, so the sampler may end a completed grammar through any of them;
    /// they stay masked mid-grammar (a stop token is not part of a JSON schema).
    /// Declared ids in the tokenizer gap are reported in
    /// [`GrammarEngine::skipped_stop_ids`] rather than truncated; a stop set with
    /// no representable id is refused, because a grammar request on that package
    /// could not terminate through the sampler's stop path.
    pub fn from_package(bytes: &[u8], stop_ids: &[u32], declared_words: usize) -> Result<Self> {
        let token_bytes = token_bytes(bytes)?;
        let vocab = token_bytes.len();
        let mut eos_ids = Vec::new();
        let mut skipped = Vec::new();
        for &id in stop_ids {
            if (id as usize) < vocab {
                eos_ids.push(id);
            } else {
                skipped.push(id);
            }
        }
        if eos_ids.is_empty() {
            bail!(
                "the package declares stop ids {stop_ids:?}, but none of them is inside \
                 the grammar engine's tokenizer vocabulary of {vocab} ids: a grammar \
                 request cannot be terminated through a stop token this tokenizer does \
                 not contain"
            );
        }
        if !skipped.is_empty() && std::env::var_os("EMBER_TRACE_GRAMMAR").is_some() {
            // A stop id in the tokenizer gap cannot end a grammar. The engine
            // exposes the set on `skipped_stop_ids()`; this diagnostic is opt-in
            // (`EMBER_TRACE_GRAMMAR`) so library construction stays quiet. The
            // serve boot can log the vector unconditionally once it owns the
            // engine.
            crate::log::line(
                crate::log::Stream::Err,
                format_args!(
                    "grammar: package declares stop id(s) {skipped:?} outside the tokenizer \
                     vocabulary of {vocab} ids; they cannot terminate a grammar and are \
                     skipped (wired eos: {eos_ids:?})"
                ),
            );
        }
        Self::from_token_bytes(token_bytes, &eos_ids, skipped, declared_words)
    }

    fn from_token_bytes(
        token_bytes: Vec<Vec<u8>>,
        eos_ids: &[u32],
        skipped_stop_ids: Vec<u32>,
        declared_words: usize,
    ) -> Result<Self> {
        let vocab_size = token_bytes.len();
        for &eos in eos_ids {
            if eos as usize >= vocab_size {
                bail!(
                    "eos id {eos} is outside the tokenizer vocabulary of {vocab_size} ids: \
                     llguidance would force-allow a bit the sampler cannot emit"
                );
            }
        }
        // A test-only no-eos engine (empty set) uses llguidance's explicit
        // INVALID_TOKEN sentinel so the exhaustion path stays reachable; every
        // production constructor above supplies at least one checked id.
        let info = TokRxInfo::new(
            vocab_size as u32,
            eos_ids.first().copied().unwrap_or(INVALID_TOKEN),
        );
        let mut trie = TokTrie::from(&info, &token_bytes);
        if !eos_ids.is_empty() {
            // `with_eos_tokens` asserts in-range ids; the loop above already
            // refused every id that would trip it.
            trie = trie.with_eos_tokens(eos_ids);
        }
        let env: TokEnv = Arc::new(ApproximateTokEnv::new(trie));
        let factory = ParserFactory::new(&env, InferenceCapabilities::default(), &[])
            .context("building the grammar parser factory")?;
        // The package's declared row is the authority, not the tokenizer file:
        // the model can carry ids the tokenizer.json does not list (a 248,320-bit
        // declared row against a 248,070-id tokenizer vocabulary on the store
        // qwen package). Those ids are unreachable for the grammar and are
        // masked off (zero words) when the row is padded; an engine vocabulary
        // WIDER than the declared row is refused, because a token outside the
        // row cannot be constrained and the runtime's shape check would reject
        // the frame anyway.
        let engine_words = vocab_size.div_ceil(32);
        if engine_words > declared_words {
            bail!(
                "the grammar engine covers {} tokens ({} words), wider than the \
                 package's declared sampling_grammar_mask row of {} words",
                vocab_size,
                engine_words,
                declared_words
            );
        }
        Ok(Self {
            factory,
            vocab_size,
            mask_words: declared_words,
            eos_ids: eos_ids.to_vec(),
            skipped_stop_ids,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// The int32 width of one mask row: exactly what the package's
    /// `sampling_grammar_mask` plan row declares, so a mismatch is caught here
    /// rather than by the runtime's "invalid shape or dtype" refusal.
    pub fn mask_words(&self) -> usize {
        self.mask_words
    }

    /// The declared stop ids handed to llguidance as eos, in declaration order.
    pub fn eos_ids(&self) -> &[u32] {
        &self.eos_ids
    }

    /// Declared stop ids the tokenizer vocabulary cannot represent. Empty on all
    /// ten latest store packages.
    pub fn skipped_stop_ids(&self) -> &[u32] {
        &self.skipped_stop_ids
    }

    /// Start a constrained request from a JSON Schema. The first mask's packed
    /// row follows; advance with [`GrammarRequest::consume`].
    pub fn request(&self, schema: serde_json::Value) -> Result<GrammarRequest> {
        let mut parser = self
            .factory
            .create_parser(TopLevelGrammar::from_json_schema(schema))?;
        parser.start_without_prompt();
        Ok(GrammarRequest {
            parser,
            pad_words: self.mask_words,
            complete: false,
        })
    }
}

/// One live constrained request. Masks are the packed rows the graphs read.
pub struct GrammarRequest {
    parser: TokenParser,
    /// The declared row width this request's masks pad out to.
    pad_words: usize,
    /// The grammar already ended (a sampled stop id, or no extension left).
    complete: bool,
}

impl GrammarRequest {
    /// The next step's packed int32 row, or [`GrammarStep::Complete`] when the
    /// grammar can no longer extend.
    ///
    /// llguidance reports "nothing can extend this state" as an `Err` with
    /// `StopReason::NoExtensionBias` (`tokenparser.rs:545-548`); that is how a
    /// grammar whose last output token is already consumed ends. Treating it as
    /// an error is the A10 defect — the serve loop must finish the lane normally.
    pub fn step(&mut self) -> Result<GrammarStep> {
        if self.complete {
            return Ok(GrammarStep::Complete);
        }
        // The parser only enters its stopped state here: consuming a stop id
        // marks it pending, and `check_stop` turns "accepting and cannot
        // advance" into `NoExtension`/`EndOfSentence`. Both are completion.
        if self.parser.check_stop()? {
            self.complete = true;
            return Ok(GrammarStep::Complete);
        }
        match self.parser.compute_mask() {
            Ok(vob) => {
                let mut row = pack_vob(&vob);
                // Ids the engine does not know (between its vocabulary and the
                // declared row) stay masked off: zero words, never all-ones.
                row.resize(self.pad_words, 0);
                Ok(GrammarStep::Tokens(row))
            }
            Err(_) if self.parser.stop_reason() == StopReason::NoExtensionBias => {
                self.complete = true;
                Ok(GrammarStep::Complete)
            }
            Err(e) => Err(e),
        }
    }

    /// Whether the grammar accepts the text produced so far. An accepting state
    /// may still allow extensions (optional properties, further array items);
    /// [`GrammarRequest::step`] decides whether any remain.
    pub fn is_accepting(&mut self) -> bool {
        self.parser.is_accepting()
    }

    /// Whether the grammar has ended: a sampled stop id or no extension left.
    pub fn is_complete(&self) -> bool {
        self.complete
    }

    /// Advance the grammar with the token the sampler chose. Consuming one of
    /// the engine's eos ids ends the request ([`GrammarRequest::step`] then
    /// reports `Complete`).
    pub fn consume(&mut self, token: u32) -> Result<()> {
        if self.complete {
            bail!("the grammar is complete: no token may be consumed");
        }
        self.parser.consume_token(token)?;
        if self.parser.check_stop()? {
            self.complete = true;
        }
        Ok(())
    }
}

/// Pack llguidance's bit-per-token mask into the int32 row shape the package
/// reads: word `w`, bit `b` = token `32*w + b`; the last word pads with zeros.
///
/// The bit order is an untested assumption against the device until a
/// non-uniform reference row or the GPU probe settles it (earlier finding R2,
/// every row the device has been fed is all-ones, which cannot
/// distinguish LSB-first from MSB-first.
fn pack_vob(vob: &toktrie::SimpleVob) -> Vec<u32> {
    let words = vob.len().div_ceil(32);
    let mut row = vec![0u32; words];
    vob.iter_set_entries(|t| {
        if let Some(word) = row.get_mut(t / 32) {
            *word |= 1u32 << (t % 32);
        }
    });
    row
}

fn token_bytes(bytes: &[u8]) -> Result<Vec<Vec<u8>>> {
    let json: serde_json::Value =
        serde_json::from_slice(bytes).context("tokenizer.json does not parse")?;
    token_bytes_from_tokenizer_json(&json).context("llguidance cannot read this tokenizer.json")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal ByteLevel tokenizer.json — the shape llguidance reads and the
    /// shape Qwen packages carry — small enough to reason about bit-for-bit.
    /// Vocab: ids 0..8 are the pieces `a`,`b`,`c`,`ab`,`ba`,`{"`,`"`,`:``,`}` and
    /// id 9 is the special end token.
    const TOKENIZER: &str = r#"{
        "decoder": {"type": "ByteLevel"},
        "model": {"vocab": {
            "a": 0, "b": 1, "c": 2, "ab": 3, "ba": 4,
            "{": 5, "\"": 6, ":": 7, "}": 8
        }},
        "added_tokens": [{"id": 9, "content": "<|end|>", "special": true}]
    }"#;

    fn engine() -> GrammarEngine {
        GrammarEngine::from_tokenizer_json(TOKENIZER.as_bytes(), 9, 1).expect("fixture engine")
    }

    /// The one row a request must be offered; `Complete` here is a test failure,
    /// not a value.
    fn row(req: &mut GrammarRequest) -> Vec<u32> {
        match req.step().expect("a mask step") {
            GrammarStep::Tokens(row) => row,
            GrammarStep::Complete => panic!("the grammar completed where a row was expected"),
        }
    }

    #[test]
    fn the_mask_row_width_is_the_declared_one_not_the_tokenizer_s() {
        // The declared row is the authority (R1): the model can carry ids the
        // tokenizer.json does not list, so the engine takes the package's
        // declared word count and pads, never derives and claim self-consistency.
        let e = GrammarEngine::from_tokenizer_json(TOKENIZER.as_bytes(), 9, 2)
            .expect("a wider declared row is legal");
        assert_eq!(e.vocab_size(), 10);
        assert_eq!(
            e.mask_words(),
            2,
            "the declared width wins over ceil(10/32)=1"
        );
        // A declared row narrower than the tokenizer vocabulary is refused: a
        // token outside the row could not be constrained.
        assert!(
            GrammarEngine::from_tokenizer_json(TOKENIZER.as_bytes(), 9, 0).is_err(),
            "engine vocab (1 word) wider than the declared row (0 words) is refused"
        );
    }

    #[test]
    fn rows_pad_to_the_declared_width_with_unknown_ids_masked_off() {
        let e = GrammarEngine::from_tokenizer_json(TOKENIZER.as_bytes(), 9, 2)
            .expect("engine with a two-word declared row");
        let mut req = e
            .request(serde_json::json!({"enum": ["c"]}))
            .expect("schema compiles");
        assert_eq!(
            row(&mut req),
            vec![1 << 6, 0],
            "engine word 0 carries the mask; the padded second word is zero - ids the engine does not know stay forbidden"
        );
    }

    /// An object schema whose only key is "a" makes the first allowed token `{`
    /// and nothing else: the mask row is exactly bit 5.
    #[test]
    fn a_json_object_schema_masks_to_its_opening_brace() {
        let e = engine();
        let mut req = e
            .request(serde_json::json!({
                "type": "object",
                "properties": {"a": {"type": "string"}},
                "required": ["a"],
                "additionalProperties": false
            }))
            .expect("schema compiles");
        assert_eq!(row(&mut req), vec![1 << 5], "only `{{` may open the object");
    }

    /// Advancing with the chosen token narrows the grammar: after `{`, only a
    /// property name may follow, so the free-text letters are masked off.
    #[test]
    fn consuming_the_opening_brace_narrows_to_property_names() {
        let e = engine();
        let mut req = e
            .request(serde_json::json!({
                "type": "object",
                "properties": {"ab": {"type": "number"}},
                "required": ["ab"],
                "additionalProperties": false
            }))
            .expect("schema compiles");
        req.consume(5).expect("`{` consumed");
        // Only `"` (6) can start the property name; ids 0-5 and 7-9 masked off.
        assert_eq!(
            row(&mut req),
            vec![1 << 6],
            "property names are quoted: only `\"` follows"
        );
        req.consume(6).expect("`\"` consumed");
        // The property is `ab`: `a` (0) or the piece `ab` (3) may be written.
        assert_eq!(
            row(&mut req),
            vec![(1 << 0) | (1 << 3)],
            "only `a` or the piece `ab`"
        );
    }

    /// A schema narrower than a full word still packs one row. An enum's value
    /// is a JSON string, so the mask opens with the quote token, then the
    /// spelling, then the closing quote - the engine quoting is part of what
    /// makes the mask correct, not a wrapper added outside it.
    #[test]
    fn packing_matches_the_packed_word_layout() {
        let e = engine();
        let mut req = e
            .request(serde_json::json!({"enum": ["c"]}))
            .expect("enum schema");
        assert_eq!(row(&mut req), vec![1 << 6], "the string opens with `\"`");
        req.consume(6).expect("quote consumed");
        assert_eq!(row(&mut req), vec![1 << 2], "then the spelling `c`");
        req.consume(2).expect("`c` consumed");
        assert_eq!(row(&mut req), vec![1 << 6], "then the closing `\"`");
        req.consume(6).expect("closing quote consumed");
        assert!(req.is_accepting(), "the grammar is complete");
        // The enum has no extension after the closing quote, so completion is
        // reported directly - there is no further row to sample from.
        assert_eq!(req.step().unwrap(), GrammarStep::Complete);
    }

    /// A completed grammar reports completion, not an error: the serve loop must
    /// end the lane with `stop`, never a 500 (matrix A10).
    ///
    /// The reachable path is `check_stop` (called by `consume` and `step`), which
    /// turns "accepting and cannot advance" into a stop. `step`'s
    /// `Err(NoExtensionBias)` arm is defence in depth for a parser state
    /// `check_stop` did not classify; the next test reaches the dependency's
    /// error directly and documents that condition. Built with llguidance's
    /// no-eos sentinel, which no production constructor can produce.
    #[test]
    fn a_completed_grammar_reports_completion_not_an_error() {
        let e = GrammarEngine::from_token_bytes(
            token_bytes(TOKENIZER.as_bytes()).expect("fixture tokenizer"),
            &[],
            Vec::new(),
            1,
        )
        .expect("an engine with no eos");
        let mut req = e
            .request(serde_json::json!({"enum": ["c"]}))
            .expect("enum schema");
        req.consume(6).unwrap();
        req.consume(2).unwrap();
        req.consume(6).unwrap();
        assert!(
            req.is_accepting(),
            "the enum is complete after the closing quote"
        );
        assert_eq!(
            req.step().unwrap(),
            GrammarStep::Complete,
            "a completed grammar is completion, not a 500"
        );
        assert!(req.is_complete());
        assert_eq!(
            req.step().unwrap(),
            GrammarStep::Complete,
            "completion is idempotent: a serve loop may ask again"
        );
        assert!(
            req.consume(2).is_err(),
            "a complete grammar accepts no token"
        );
    }

    /// The dependency's exhaustion signal, reached without `check_stop`: with no
    /// eos to force, computing a mask at a grammar's end returns `Err` with
    /// `StopReason::NoExtensionBias`. This is what `step`'s error arm guards; it
    /// is a backstop because the public `consume` path runs `check_stop` first
    /// and completes before a mask is computed.
    #[test]
    fn the_parser_reports_exhaustion_as_no_extension_bias() {
        let e = GrammarEngine::from_token_bytes(
            token_bytes(TOKENIZER.as_bytes()).expect("fixture tokenizer"),
            &[],
            Vec::new(),
            1,
        )
        .expect("an engine with no eos");
        let mut req = e
            .request(serde_json::json!({"enum": ["c"]}))
            .expect("enum schema");
        // Advance the raw parser: `consume` would run `check_stop` and stop first.
        for token in [6u32, 2, 6] {
            req.parser.consume_token(token).expect("a grammar byte");
        }
        assert!(req.parser.is_accepting(), "the enum is complete");
        req.parser
            .compute_mask()
            .expect_err("nothing can extend the grammar");
        assert_eq!(
            req.parser.stop_reason(),
            StopReason::NoExtensionBias,
            "the dependency's exhaustion signal is NoExtensionBias"
        );
        assert_eq!(
            req.step().unwrap(),
            GrammarStep::Complete,
            "step classifies that state as completion"
        );
    }

    /// The native API has no eos range guard, so an out-of-range id is refused
    /// here instead of panicking inside llguidance or force-allowing a bit the
    /// sampler cannot emit (earlier finding on EOS bounds; upstream C API does
    /// the same).
    #[test]
    fn an_out_of_range_eos_is_refused_before_it_reaches_the_engine() {
        for eos in [10u32, u32::MAX] {
            let err = GrammarEngine::from_tokenizer_json(TOKENIZER.as_bytes(), eos, 1)
                .err()
                .expect("an eos outside the vocabulary is refused");
            assert!(
                format!("{err:#}").contains("outside the tokenizer vocabulary"),
                "the refusal names the bounds: {err:#}"
            );
        }
    }

    /// A package's stop set becomes the engine's eos set: every declared id
    /// inside the tokenizer vocabulary is force-allowed at accepting states that
    /// can still advance, and an id in the tokenizer gap is reported, never
    /// truncated into range.
    #[test]
    fn a_package_stop_set_wires_in_range_ids_and_names_the_gap_ids() {
        // 10 is outside this fixture's 10-id vocabulary; 9 and 8 are inside.
        let e = GrammarEngine::from_package(TOKENIZER.as_bytes(), &[10, 9, 8], 1)
            .expect("the in-range stop ids are enough to build the engine");
        assert_eq!(e.vocab_size(), 10);
        assert_eq!(e.eos_ids(), &[9, 8], "declaration order, gap id dropped");
        assert_eq!(
            e.skipped_stop_ids(),
            &[10],
            "the gap id is named, not hidden"
        );
        // A number is accepting after `1` and can still advance, so this is the
        // state where the sampler chooses between continuing and a stop id.
        let e = GrammarEngine::from_package(NUMBER.as_bytes(), &[9, 8], 1)
            .expect("number tokenizer engine");
        let mut req = e
            .request(serde_json::json!({"type": "number"}))
            .expect("number schema");
        req.consume(0).expect("`1` consumed");
        assert!(req.is_accepting(), "`1` is a complete number");
        let mask = row(&mut req);
        assert_eq!(
            mask[0] & ((1 << 9) | (1 << 8)),
            (1 << 9) | (1 << 8),
            "every wired stop id may end an accepting grammar: {mask:?}"
        );
        req.consume(9)
            .expect("the first wired stop id ends the request");
        assert!(req.is_complete());
        assert_eq!(req.step().unwrap(), GrammarStep::Complete);
        // A package whose whole stop set lies in the gap cannot terminate a
        // grammar through the sampler: refused, not silently unconstrained.
        let err = GrammarEngine::from_package(TOKENIZER.as_bytes(), &[10, 11], 1)
            .err()
            .expect("no representable stop id");
        assert!(
            format!("{err:#}").contains("none of them is inside"),
            "the refusal explains the gap: {err:#}"
        );
    }

    /// A number tokenizer with the pieces `1`,`2`,`3`,`.`,`e`,`+`,`-`,`}` and id
    /// 8 filler, plus the special stop at 9: a number is accepting after `1` and
    /// can still advance, which is the state where an eos is offered.
    const NUMBER: &str = r#"{
        "decoder": {"type": "ByteLevel"},
        "model": {"vocab": {
            "1": 0, "2": 1, "3": 2, ".": 3, "e": 4, "+": 5, "-": 6, "}": 7, "a": 8
        }},
        "added_tokens": [{"id": 9, "content": "<|end|>", "special": true}]
    }"#;

    /// The real-store check: the
    /// engine built from a package's own tokenizer.json and its declared stop
    /// set must declare exactly the mask width the package's graphs read -
    /// `ceil(vocab/32)` int32 words - and every declared stop id must exist in
    /// the tokenizer vocabulary. Hermetic by default; point EMBER_STORE_PACKAGE
    /// at a package path to run it (receipt mode).
    #[test]
    #[ignore]
    fn a_store_packages_mask_width_matches_its_vocab() {
        use std::io::{Read, Seek, SeekFrom};

        let path = std::env::var("EMBER_STORE_PACKAGE")
            .expect("set EMBER_STORE_PACKAGE to a package path for this check");
        let mut pkg = crate::Package::open(std::path::Path::new(&path)).expect("package opens");
        let tok = pkg
            .read_blob("tokenizer")
            .expect("the package carries its tokenizer blob");
        // The package's declared stop set, from the same manifest tail the
        // server reads (`contract_stage::frontend_settings`).
        let mut f = std::fs::File::open(&path).expect("package file");
        let size = f.metadata().expect("metadata").len();
        let tail = size.min(8 << 20);
        f.seek(SeekFrom::Start(size - tail)).expect("seek");
        let mut buf = vec![0u8; tail as usize];
        f.read_exact(&mut buf).expect("read tail");
        let stop_ids = crate::parse_frontend_settings(&buf)
            .expect("frontend settings parse")
            .eos_token_ids;
        assert!(
            !stop_ids.is_empty(),
            "{path}: the package declares no stop ids"
        );
        // The real declared indexing, read from the same contract the stager
        // walks: admission mask/flag are ActiveRow (one row per active lane),
        // the sampling mask is RequestRow (one row per request slot). The ladder
        // refuses any other binding before it builds a frame
        // (`contract_stage::check_grammar_indexing`); this sweep proves the store
        // packages are the accepted shape.
        let model = crate::parse_model_contract(&buf).expect("the contract parses");
        let mut grammar_inputs = 0;
        for graph in &model.graphs {
            for input in &graph.inputs {
                let want = match input.name.as_str() {
                    "admission_grammar_mask" | "admission_grammar_enabled" => {
                        Some(crate::stage_contract::indexing::ACTIVE_ROW)
                    }
                    "sampling_grammar_mask" => Some(crate::stage_contract::indexing::REQUEST_ROW),
                    _ => None,
                };
                if let Some(want) = want {
                    assert_eq!(
                        input.indexing, want,
                        "{path}: {} declares {} at indexing {}",
                        graph.name, input.name, input.indexing
                    );
                    grammar_inputs += 1;
                }
            }
        }
        assert!(
            grammar_inputs > 0,
            "{path}: the contract binds no grammar input"
        );
        // R1: the package's DECLARED row is the authority. Read it from the
        // package's own plan (the same buffers its graphs bind), not from the
        // tokenizer file, so this compares two independent sources.
        let man_raw = pkg.manifest_raw.clone();
        let meta = crate::payload::Metadata::parse(&man_raw, pkg.payload_len().unwrap())
            .expect("manifest parses");
        let dir = meta.directory().expect("directory parses");
        let plan = crate::plan::LoadPlan::build(&dir).expect("plan builds");
        let declared = plan
            .buffers
            .iter()
            .find(|b| b.name == "sampling_grammar_mask")
            .and_then(|b| b.shape.get(1).copied())
            .expect("the plan declares sampling_grammar_mask");
        let engine = GrammarEngine::from_package(&tok, &stop_ids, declared as usize)
            .expect("engine builds from the package's own tokenizer and stop set");
        // The independent comparison: the tokenizer-derived vocabulary (read
        // from the tokenizer blob) must fit the row the plan declares (read from
        // the manifest. `mask_words() == declared` is definitional - the engine
        // stores the declared width - so it is not evidence; this fits-check and
        // the row-length check below are.
        assert!(
            engine.vocab_size().div_ceil(32) <= declared as usize,
            "tokenizer vocab {} words fits the plan-declared {declared}-word row",
            engine.vocab_size().div_ceil(32)
        );
        assert_eq!(
            engine.eos_ids(),
            stop_ids.as_slice(),
            "every declared stop id is in this tokenizer's vocabulary"
        );
        assert!(
            engine.skipped_stop_ids().is_empty(),
            "no declared stop id falls in the tokenizer gap on a store package"
        );
        // A real schema compiles to a full declared-width row on the real vocab.
        let mut req = engine
            .request(serde_json::json!({"type": "object"}))
            .expect("schema compiles on the real tokenizer");
        let row = row(&mut req);
        assert_eq!(row.len(), engine.mask_words());
        println!(
            "grammar store sweep: {path} vocab={} declared_words={declared} eos={:?} skipped={:?}",
            engine.vocab_size(),
            engine.eos_ids(),
            engine.skipped_stop_ids()
        );
    }
}
