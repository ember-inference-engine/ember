//! Embedded Jinja-compatible execution of a package's own chat template.
//!
//! The template is the publisher's own source, executed by the embedded
//! minijinja engine with the small set of Python-isms a package's Qwen or GLM
//! templates rely on: `raise_exception`, a Python-faithful `tojson`, and the
//! string/mapping methods those templates call. Nothing is approximated and no
//! system preamble is written here: every byte of the prompt, including the
//! template's `reasoning_instructions` and its native tool block, comes from
//! the template itself.
//!
//! Whitespace matches Hugging Face's loader (`trim_blocks` and `lstrip_blocks`
//! enabled, trailing newline of the source dropped), and `tojson` uses the
//! loader's JSON policy rather than Jinja2's HTML-safe default: `ensure_ascii`
//! is false, `sort_keys` is false, declaration order and literal UTF-8 are
//! preserved, and `<`, `>`, `&` and `'` are not rewritten.

use std::fmt::Write as _;

use minijinja::value::{Kwargs, Rest, Value, ValueKind};
use minijinja::{Environment, Error as MjError, ErrorKind, State};
use serde_json::Value as Json;

use crate::chat::{Message, RenderOptions};
use crate::{Error, Result};

/// A package template asset larger than this cannot be compiled. Shipped chat
/// templates are tens of KiB; the bound keeps a hostile package from handing
/// the parser an unbounded source.
pub const MAX_TEMPLATE_BYTES: usize = 1024 * 1024;
/// Per-render output bound. One prompt either fits this or is refused before an
/// unbounded string is built. The same bound applies to every `tojson`
/// intermediate: the serialized value is written through a bounded sink from
/// its first byte, never built first and checked afterwards.
pub const MAX_RENDER_OUTPUT_BYTES: usize = 8 * 1024 * 1024;
/// The largest `tojson(indent=...)` the renderer accepts: an integer is a
/// literal-space width and a string is its literal byte length. Both are
/// checked before the indentation string is allocated. A prompt indentation
/// wider than this is not a chat template; it is an amplification attack.
pub const MAX_TOJSON_INDENT_BYTES: usize = 64;
/// The largest byte length of either `tojson(separators=...)` element. The
/// separators are checked before either string is copied into the formatter.
pub const MAX_TOJSON_SEPARATOR_BYTES: usize = 64;
/// The deepest value `tojson` will serialize. The bound is checked on the
/// template value before conversion and again while writing the JSON, so a
/// hostile nested structure gets a typed refusal instead of a stack overflow
/// or an indentation-amplified allocation.
pub const MAX_TOJSON_NESTING: usize = 128;
/// Per-render instruction budget. The Qwen/GLM templates use a few
/// thousand instructions; 2M instructions is generous for ordinary history and
/// still stops the 100000x100000 nested-loop DoS immediately.
pub const RENDER_FUEL: u64 = 2_000_000;
/// The VM recursion bound. Templates are prompt renderers, not programs.
pub const MAX_RENDER_RECURSION: usize = 128;
/// The largest number of values a materialising filter will collect. This is a
/// memory bound, not a Jinja bound: one `Value` is several machine words, so a
/// 268,435,456-entry list would still be gigabytes. No shipped chat template
/// materialises more than a few dozen values; a package template that asks for
/// more is refused before the collection starts when its length is declared,
/// and while it is collected when the length is not.
pub const MAX_MATERIALIZED_ELEMENTS: usize = 1 << 18;
/// The largest number of format fields or indentation columns a string filter
/// will request. A printf width or `indent` width is a direct allocation size,
/// so it is checked before the built-in filter sees it.
pub const MAX_FILTER_FIELD_BYTES: usize = 1 << 20;
/// The deepest compound value a string-producing filter will walk while
/// proving that its stringified form fits the render budget. The check is
/// iterative, so a hostile template gets a typed refusal instead of a stack
/// overflow while the formatter is still deciding what to allocate.
pub const MAX_VALUE_NESTING: usize = MAX_TOJSON_NESTING;
/// The largest number of elements a string-producing filter's content budget
/// will examine. This is the same materialisation cap, but applied to nested
/// content so 1,000 elements each holding an 8 MiB string cannot pass on the
/// top-level element count alone.
pub const MAX_VALUE_ELEMENTS: usize = MAX_MATERIALIZED_ELEMENTS;

/// The template families whose native tool syntax we can name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatFamily {
    /// Qwen 3.8's `<tools>` block with `<function=...>` / `<parameter=...>`.
    Qwen38,
    /// GLM 5.3's `<arg_key>` / `<arg_value>` arguments and `<|observation|>`.
    Glm53,
    /// DeepSeek V4.1's DSML markers (`<｜Assistant｜>` and friends).
    DeepSeekV41,
}

impl ChatFamily {
    /// Detect the family only from the template text.
    ///
    /// The markers below are the ones each publisher writes into its own
    /// template; a template that carries none of them is unknown rather than
    /// guessed at.
    #[must_use]
    pub fn detect(template: &str) -> Option<Self> {
        if template.contains("[gMASK]<sop>") && template.contains("<arg_key>") {
            return Some(ChatFamily::Glm53);
        }
        if template.contains("<function=example_function_name>") {
            return Some(ChatFamily::Qwen38);
        }
        if template.contains("DSML") || template.contains("<｜Assistant｜>") {
            return Some(ChatFamily::DeepSeekV41);
        }
        None
    }
}

/// A package's chat template, compiled once.
pub struct JinjaChatTemplate {
    env: Environment<'static>,
    family: Option<ChatFamily>,
}

impl JinjaChatTemplate {
    /// Compile `source` as the template `chat`.
    ///
    /// The source size is bounded here, before the template is parsed; the
    /// per-render fuel, recursion and output bounds live in [`Self::render`].
    pub fn compile(source: &str) -> Result<Self> {
        if source.len() > MAX_TEMPLATE_BYTES {
            return Err(Error::Container(format!(
                "chat template: template source is {} bytes, over the {MAX_TEMPLATE_BYTES}-byte limit",
                source.len()
            )));
        }
        let mut env = environment();
        env.add_template_owned("chat", source.to_string())
            .map_err(compile_error)?;
        Ok(JinjaChatTemplate {
            env,
            family: ChatFamily::detect(source),
        })
    }

    /// Render the template for one request.
    pub fn render(
        &self,
        messages: &[Message],
        tools: Option<&[Json]>,
        opts: &RenderOptions,
    ) -> Result<String> {
        let context = context(messages, tools, opts, self.family)?;
        let template = self
            .env
            .get_template("chat")
            .map_err(|e| Error::Container(format!("chat template: {e}")))?;
        let mut output = LimitedOutput::new(MAX_RENDER_OUTPUT_BYTES);
        let result = template.render_captured_to(&context, &mut output);
        if output.exceeded {
            return Err(Error::Container(format!(
                "chat template: rendered output exceeds the {MAX_RENDER_OUTPUT_BYTES}-byte limit"
            )));
        }
        result.map_err(render_error)?;
        String::from_utf8(output.bytes).map_err(|error| {
            Error::Container(format!(
                "chat template: rendered output is not UTF-8: {error}"
            ))
        })
    }
}

/// Compile and render a template in one call.
pub fn render_chat_template(
    source: &str,
    messages: &[Message],
    tools: Option<&[Json]>,
    opts: &RenderOptions,
) -> Result<String> {
    JinjaChatTemplate::compile(source)?.render(messages, tools, opts)
}

/// A byte-bounded sink for the VM. The writer fails as soon as the render would
/// cross the output limit, so a hostile template cannot allocate an unbounded
/// prompt before the check.
struct LimitedOutput {
    bytes: Vec<u8>,
    limit: usize,
    exceeded: bool,
}

impl LimitedOutput {
    fn new(limit: usize) -> Self {
        Self {
            bytes: Vec::new(),
            limit,
            exceeded: false,
        }
    }

    fn write_bytes(&mut self, bytes: &[u8]) -> std::result::Result<(), MjError> {
        match std::io::Write::write_all(self, bytes) {
            Ok(()) => Ok(()),
            Err(_) => Err(self.limit_error()),
        }
    }

    fn write_str(&mut self, text: &str) -> std::result::Result<(), MjError> {
        self.write_bytes(text.as_bytes())
    }

    fn limit_error(&self) -> MjError {
        MjError::new(
            ErrorKind::InvalidOperation,
            format!(
                "tojson: serialized value exceeds the {}-byte render limit",
                self.limit
            ),
        )
    }

    fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

impl std::io::Write for LimitedOutput {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let next = self.bytes.len().saturating_add(buf.len());
        if next > self.limit {
            self.exceeded = true;
            return Err(std::io::Error::other(format!(
                "chat template output exceeds the {}-byte limit",
                self.limit
            )));
        }
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// A `fmt::Write` sink for the one registered builtin that formats values
/// directly instead of going through `ArgType`: the `debug` global. It streams
/// the Rust `Debug` spelling into a byte-bounded buffer, so `debug(compound)`
/// cannot build an unbounded intermediate before the renderer's output sink
/// sees it. This is a sink, not a post-format length check.
struct BoundedText {
    text: String,
    limit: usize,
    exceeded: bool,
}

impl BoundedText {
    fn new(limit: usize) -> Self {
        Self {
            text: String::new(),
            limit,
            exceeded: false,
        }
    }
}

impl std::fmt::Write for BoundedText {
    fn write_str(&mut self, text: &str) -> std::fmt::Result {
        let next = self.text.len().saturating_add(text.len());
        if next > self.limit {
            self.exceeded = true;
            return Err(std::fmt::Error);
        }
        self.text.push_str(text);
        Ok(())
    }
}

fn environment() -> Environment<'static> {
    let mut env = Environment::new();
    // Hugging Face loads templates with trim_blocks and lstrip_blocks on, and
    // keeps Jinja2's default of dropping the source's final newline.
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
    env.set_keep_trailing_newline(false);
    env.set_fuel(Some(RENDER_FUEL));
    env.set_recursion_limit(MAX_RENDER_RECURSION);
    env.add_function("raise_exception", raise_exception);
    env.add_function("debug", bounded_debug);
    env.add_filter("tojson", tojson);
    install_bounded_filters(&mut env);
    env.set_unknown_method_callback(unknown_method);
    env
}

/// Replace every built-in filter that can materialise an iterable or build a
/// template-sized string with a bounded implementation. The audit table in
///  names each path; the short
/// version is that declared lengths are refused before `Vec::with_capacity`,
/// unknown lengths are stopped while they are collected, and string output is
/// checked before it is produced.
fn install_bounded_filters(env: &mut Environment<'static>) {
    // Eager iterable filters: collect through the shared budget first, then
    // call the stock implementation on the already-bounded value so ordinary
    // semantics (keys, attributes, kwarg handling) are unchanged.
    env.add_filter("list", bounded_list);
    env.add_filter("join", bounded_join);
    env.add_filter("sort", bounded_sort);
    env.add_filter("unique", bounded_unique);
    env.add_filter("map", bounded_map);
    env.add_filter("batch", bounded_batch);
    env.add_filter("slice", bounded_slice);
    env.add_filter("reverse", bounded_reverse);
    env.add_filter("last", bounded_last);
    env.add_filter("sum", bounded_sum);
    env.add_filter("min", bounded_min);
    env.add_filter("max", bounded_max);
    env.add_filter("groupby", bounded_groupby);
    env.add_filter("dictsort", bounded_dictsort);
    env.add_filter("items", bounded_items);
    env.add_filter("select", bounded_select);
    env.add_filter("reject", bounded_reject);
    env.add_filter("selectattr", bounded_selectattr);
    env.add_filter("rejectattr", bounded_rejectattr);
    env.add_filter("split", bounded_split);
    env.add_filter("lines", bounded_lines);
    // String production paths whose argument is a length.
    env.add_filter("string", bounded_string);
    env.add_filter("replace", bounded_replace);
    env.add_filter("upper", bounded_upper);
    env.add_filter("lower", bounded_lower);
    env.add_filter("title", bounded_title);
    env.add_filter("capitalize", bounded_capitalize);
    env.add_filter("trim", bounded_trim);
    env.add_filter("indent", bounded_indent);
    env.add_filter("format", bounded_format);
    env.add_filter("pprint", bounded_pprint);
    env.add_filter("escape", bounded_escape);
    env.add_filter("e", bounded_escape);
    // `safe` stringifies its argument during argument conversion in the stock
    // filter, before the function body can check the result.
    env.add_filter("safe", bounded_safe);
}

fn filter_resource_error(filter: &str, detail: impl std::fmt::Display) -> MjError {
    MjError::new(ErrorKind::InvalidOperation, format!("{filter}: {detail}"))
}

/// Refuse a value whose *declared* length is already over the materialisation
/// budget. This runs before any iterator is created or any `Vec` is reserved,
/// which is what makes `([1] * 10^12) | list` a refusal instead of a 24 TB
/// request. For strings the byte length is checked separately because
/// `Value::len` counts characters.
fn check_materialized_len(
    value: &Value,
    filter: &str,
) -> std::result::Result<Option<usize>, MjError> {
    if let Some(text) = value.as_str() {
        if text.len() > MAX_RENDER_OUTPUT_BYTES {
            return Err(filter_resource_error(
                filter,
                format!(
                    "string is {} bytes, over the {MAX_RENDER_OUTPUT_BYTES}-byte filter limit",
                    text.len()
                ),
            ));
        }
    }
    let Some(len) = value.len() else {
        return Ok(None);
    };
    if len > MAX_MATERIALIZED_ELEMENTS {
        return Err(filter_resource_error(
            filter,
            format!(
                "value declares {len} elements, over the {MAX_MATERIALIZED_ELEMENTS}-element materialization limit"
            ),
        ));
    }
    Ok(Some(len))
}

/// How a value will be rendered. `Display` is the `Value::to_string`/
/// `StringInput` spelling (a root string is copied raw, strings nested inside a
/// compound use Rust `Debug` escaping). `Pretty` is `pprint`'s `{:#?}` spelling,
/// which also pays for newlines and indentation at every level.
#[derive(Clone, Copy, PartialEq, Eq)]
enum StringifyMode {
    Display,
    Pretty,
}

/// A running byte/structure budget for one string-producing operation. It
/// never formats a value: it walks the compound, charges the escaped string
/// bytes and one structural charge per element, and refuses as soon as the
/// result cannot fit. This is what makes the checks run *before* `to_string`,
/// `state.format`, `StringInput`, stock `pprint`/`escape` or concatenation,
/// instead of after a formatter has already built an unbounded `String`.
struct ContentBudget {
    limit: usize,
    used: usize,
    elements: usize,
}

impl ContentBudget {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            used: 0,
            elements: 0,
        }
    }

    fn charge(&mut self, amount: usize, filter: &str) -> std::result::Result<(), MjError> {
        let used = self.used.checked_add(amount).ok_or_else(|| {
            filter_resource_error(filter, "stringification byte count overflowed")
        })?;
        if used > self.limit {
            return Err(filter_resource_error(
                filter,
                format!(
                    "stringified value exceeds the {}-byte stringification limit",
                    self.limit
                ),
            ));
        }
        self.used = used;
        Ok(())
    }

    fn charge_string(
        &mut self,
        text: &str,
        escaped: bool,
        filter: &str,
    ) -> std::result::Result<(), MjError> {
        if escaped {
            // Debug escaping never shortens a string and always adds two
            // quotes. Refuse on that lower bound before walking an 8 MiB hostile
            // string character by character.
            let lower = text.len().checked_add(2).ok_or_else(|| {
                filter_resource_error(filter, "escaped string length overflowed the byte budget")
            })?;
            if lower > self.limit.saturating_sub(self.used) {
                return Err(filter_resource_error(
                    filter,
                    format!(
                        "stringified value exceeds the {}-byte stringification limit",
                        self.limit
                    ),
                ));
            }
            let amount = debug_string_len(text).ok_or_else(|| {
                filter_resource_error(filter, "escaped string length overflowed the byte budget")
            })?;
            self.charge(amount, filter)
        } else {
            self.charge(text.len(), filter)
        }
    }

    fn count_element(&mut self, filter: &str) -> std::result::Result<(), MjError> {
        self.elements = self.elements.checked_add(1).ok_or_else(|| {
            filter_resource_error(filter, "stringification element count overflowed")
        })?;
        if self.elements > MAX_VALUE_ELEMENTS {
            return Err(filter_resource_error(
                filter,
                format!("value exceeds the {MAX_VALUE_ELEMENTS}-element materialization limit"),
            ));
        }
        Ok(())
    }

    /// Charge the worst-case stringified size of `value` and every value it
    /// contains, without allocating the intermediate string. The walk uses an
    /// explicit stack and a nesting cap so a self-referential or pathologically
    /// deep value cannot recursively overflow the formatter later.
    fn charge_value(
        &mut self,
        value: &Value,
        mode: StringifyMode,
        filter: &str,
    ) -> std::result::Result<(), MjError> {
        let mut stack = vec![(value.clone(), 0usize, true)];
        while let Some((value, depth, is_root)) = stack.pop() {
            if depth > MAX_VALUE_NESTING {
                return Err(filter_resource_error(
                    filter,
                    format!(
                        "value nesting is deeper than the {MAX_VALUE_NESTING}-level stringification limit"
                    ),
                ));
            }
            match value.kind() {
                ValueKind::String => {
                    let text = value.as_str().unwrap_or_default();
                    self.charge_string(text, mode == StringifyMode::Pretty || !is_root, filter)?;
                }
                ValueKind::Bytes => {
                    // A root byte string is rendered with lossy UTF-8 in
                    // `Display`, but `pprint` uses Debug and pays the escaped
                    // `escape_ascii` spelling even at the root.
                    let amount = if mode == StringifyMode::Pretty || !is_root {
                        debug_bytes_len(&value)
                    } else {
                        display_bytes_len(&value)
                    }
                    .ok_or_else(|| {
                        filter_resource_error(
                            filter,
                            "byte-string length overflowed the byte budget",
                        )
                    })?;
                    self.charge(amount, filter)?;
                }
                ValueKind::Seq | ValueKind::Iterable => {
                    if let Some(len) = value.len() {
                        if len > MAX_VALUE_ELEMENTS {
                            return Err(filter_resource_error(
                                filter,
                                format!(
                                    "sequence declares {len} elements, over the {MAX_VALUE_ELEMENTS}-element materialization limit"
                                ),
                            ));
                        }
                        // Refuse a declared structure that cannot fit even
                        // before an iterator exists. Actual items are charged
                        // below, so this is a fast path, not a double charge.
                        let minimum = len.checked_mul(VALUE_STRUCTURE_BYTES).ok_or_else(|| {
                            filter_resource_error(
                                filter,
                                "sequence structure length overflowed the byte budget",
                            )
                        })?;
                        if minimum > self.limit.saturating_sub(self.used) {
                            return Err(filter_resource_error(
                                filter,
                                format!(
                                    "sequence structure is larger than the {}-byte stringification limit",
                                    self.limit
                                ),
                            ));
                        }
                    }
                    // Opening and closing delimiters.
                    self.charge(2, filter)?;
                    let mut seen = 0usize;
                    for item in value
                        .try_iter()
                        .map_err(|error| filter_resource_error(filter, error))?
                    {
                        seen = seen.saturating_add(1);
                        if seen > MAX_VALUE_ELEMENTS {
                            return Err(filter_resource_error(
                                filter,
                                format!(
                                    "value exceeds the {MAX_VALUE_ELEMENTS}-element materialization limit"
                                ),
                            ));
                        }
                        self.count_element(filter)?;
                        let structure = VALUE_STRUCTURE_BYTES
                            .checked_add(if mode == StringifyMode::Pretty {
                                pretty_indent_charge(depth)
                            } else {
                                0
                            })
                            .ok_or_else(|| {
                                filter_resource_error(
                                    filter,
                                    "structure length overflowed the byte budget",
                                )
                            })?;
                        self.charge(structure, filter)?;
                        match item.kind() {
                            ValueKind::String => {
                                self.charge_string(
                                    item.as_str().unwrap_or_default(),
                                    true,
                                    filter,
                                )?;
                            }
                            ValueKind::Bytes => {
                                let amount = debug_bytes_len(&item).ok_or_else(|| {
                                    filter_resource_error(
                                        filter,
                                        "byte-string length overflowed the byte budget",
                                    )
                                })?;
                                self.charge(amount, filter)?;
                            }
                            ValueKind::Seq | ValueKind::Iterable | ValueKind::Map => {
                                stack.push((item, depth + 1, false));
                            }
                            _ => self.charge(1, filter)?,
                        }
                    }
                }
                ValueKind::Map => {
                    if let Some(len) = value.len() {
                        if len > MAX_VALUE_ELEMENTS {
                            return Err(filter_resource_error(
                                filter,
                                format!(
                                    "map declares {len} entries, over the {MAX_VALUE_ELEMENTS}-element materialization limit"
                                ),
                            ));
                        }
                        let minimum = len.checked_mul(VALUE_STRUCTURE_BYTES).ok_or_else(|| {
                            filter_resource_error(
                                filter,
                                "map structure length overflowed the byte budget",
                            )
                        })?;
                        if minimum > self.limit.saturating_sub(self.used) {
                            return Err(filter_resource_error(
                                filter,
                                format!(
                                    "map structure is larger than the {}-byte stringification limit",
                                    self.limit
                                ),
                            ));
                        }
                    }
                    self.charge(2, filter)?;
                    let mut seen = 0usize;
                    for key in value
                        .try_iter()
                        .map_err(|error| filter_resource_error(filter, error))?
                    {
                        seen = seen.saturating_add(1);
                        if seen > MAX_VALUE_ELEMENTS {
                            return Err(filter_resource_error(
                                filter,
                                format!(
                                    "map exceeds the {MAX_VALUE_ELEMENTS}-element materialization limit"
                                ),
                            ));
                        }
                        self.count_element(filter)?;
                        let structure = VALUE_STRUCTURE_BYTES
                            .checked_add(if mode == StringifyMode::Pretty {
                                pretty_indent_charge(depth)
                            } else {
                                0
                            })
                            .ok_or_else(|| {
                                filter_resource_error(
                                    filter,
                                    "structure length overflowed the byte budget",
                                )
                            })?;
                        self.charge(structure, filter)?;
                        match key.kind() {
                            ValueKind::String => {
                                self.charge_string(key.as_str().unwrap_or_default(), true, filter)?;
                            }
                            ValueKind::Bytes => {
                                let amount = debug_bytes_len(&key).ok_or_else(|| {
                                    filter_resource_error(
                                        filter,
                                        "byte-string length overflowed the byte budget",
                                    )
                                })?;
                                self.charge(amount, filter)?;
                            }
                            // Jinja accepts compound map keys (`{[1]: 2}`);
                            // recurse into the key at depth+1 instead of
                            // charging a flat 32 bytes before `get_item` sees
                            // it.
                            ValueKind::Seq | ValueKind::Iterable | ValueKind::Map => {
                                stack.push((key.clone(), depth + 1, false));
                            }
                            _ => self.charge(32, filter)?,
                        }
                        let item = value
                            .get_item(&key)
                            .map_err(|error| filter_resource_error(filter, error))?;
                        self.charge(structure, filter)?;
                        match item.kind() {
                            ValueKind::String => {
                                self.charge_string(
                                    item.as_str().unwrap_or_default(),
                                    true,
                                    filter,
                                )?;
                            }
                            ValueKind::Bytes => {
                                let amount = debug_bytes_len(&item).ok_or_else(|| {
                                    filter_resource_error(
                                        filter,
                                        "byte-string length overflowed the byte budget",
                                    )
                                })?;
                                self.charge(amount, filter)?;
                            }
                            ValueKind::Seq | ValueKind::Iterable | ValueKind::Map => {
                                stack.push((item, depth + 1, false));
                            }
                            _ => self.charge(1, filter)?,
                        }
                    }
                }
                _ => self.charge(32, filter)?,
            }
        }
        Ok(())
    }
}

/// One `Value` is several machine words, so the structure of a materialised
/// list is itself part of the allocation budget. The fixed charge is also enough
/// to cover the punctuation and separators around a scalar in a compound.
const VALUE_STRUCTURE_BYTES: usize = std::mem::size_of::<Value>();

/// The extra bytes pretty-debug output spends on a newline and the four-space
/// indentation of one nested level.
fn pretty_indent_charge(depth: usize) -> usize {
    depth.saturating_mul(4).saturating_add(1)
}

/// The byte length of Rust's `Debug` spelling of a string, without building it.
/// `Debug for str` quotes the value and escapes control characters, quotes and
/// backslashes; `char::escape_debug` is the same escape spelling. Counting its
/// iterator is allocation-free even for an 8 MiB string.
fn debug_string_len(text: &str) -> Option<usize> {
    let mut total = 2usize;
    for character in text.chars() {
        for escaped in character.escape_debug() {
            total = total.checked_add(escaped.len_utf8())?;
        }
    }
    Some(total)
}

/// The byte length of Rust's actual `Debug` spelling of a `Bytes` value:
/// `b'...'` with each byte rendered by `u8::escape_ascii` (one byte for
/// printable ASCII, two for `\t`/`\n`/`\r`/`\'`/`\\`, four for every other
/// byte). Counting the iterator is allocation-free even for an 8 MiB buffer,
/// and a printable byte string is charged its true Display length rather than
/// the four-byte worst case.
fn debug_bytes_len(value: &Value) -> Option<usize> {
    let bytes = value.as_bytes().unwrap_or_default();
    let mut total = 3usize; // opening `b'` and closing `'`
    for &byte in bytes {
        // `Debug for Value` prints a double quote literally instead of the two
        // bytes `u8::escape_ascii` would produce for it.
        if byte == b'"' {
            total = total.checked_add(1)?;
            continue;
        }
        for _ in byte.escape_ascii() {
            total = total.checked_add(1)?;
        }
    }
    Some(total)
}

/// A root byte string uses `String::from_utf8_lossy` in `Display`: valid UTF-8
/// keeps its length, and an invalid sequence becomes at most one three-byte
/// replacement character. This is the Display charge; nested Bytes (and a root
/// under `pprint`'s Debug) use their actual escaped Debug spelling instead.
fn display_bytes_len(value: &Value) -> Option<usize> {
    let bytes = value.as_bytes().unwrap_or_default();
    if std::str::from_utf8(bytes).is_ok() {
        Some(bytes.len())
    } else {
        bytes.len().checked_mul(3)
    }
}

/// `tojson` converts Bytes to a `serde_json::Value` array of numbers before
/// the bounded output sink sees them. Charge both the number-array text and
/// the intermediate `serde_json::Value` element (which is far larger than one
/// byte) so a byte string cannot expand after this estimate.
fn json_bytes_len(value: &Value) -> Option<usize> {
    let len = value.as_bytes().map_or(0, |bytes| bytes.len());
    let per_byte = 4usize.checked_add(std::mem::size_of::<Json>())?;
    len.checked_mul(per_byte)
        .and_then(|bytes| bytes.checked_add(2))
}

fn check_value_content_bounds(
    value: &Value,
    mode: StringifyMode,
    filter: &str,
) -> std::result::Result<(), MjError> {
    ContentBudget::new(MAX_RENDER_OUTPUT_BYTES).charge_value(value, mode, filter)
}

fn check_value_content_bounds_with_limit(
    value: &Value,
    mode: StringifyMode,
    filter: &str,
    limit: usize,
) -> std::result::Result<(), MjError> {
    ContentBudget::new(limit).charge_value(value, mode, filter)
}

fn collect_materialized(value: &Value, filter: &str) -> std::result::Result<Vec<Value>, MjError> {
    let declared = check_materialized_len(value, filter)?;
    check_value_content_bounds(value, StringifyMode::Display, filter)?;
    let mut items = Vec::with_capacity(declared.unwrap_or(0));
    for item in value
        .try_iter()
        .map_err(|error| filter_resource_error(filter, error))?
    {
        if items.len() >= MAX_MATERIALIZED_ELEMENTS {
            return Err(filter_resource_error(
                filter,
                format!(
                    "value exceeds the {MAX_MATERIALIZED_ELEMENTS}-element materialization limit"
                ),
            ));
        }
        items.push(item);
    }
    Ok(items)
}

fn push_bounded(out: &mut String, text: &str, filter: &str) -> std::result::Result<(), MjError> {
    if out.len().saturating_add(text.len()) > MAX_RENDER_OUTPUT_BYTES {
        return Err(filter_resource_error(
            filter,
            format!("string output exceeds the {MAX_RENDER_OUTPUT_BYTES}-byte filter limit"),
        ));
    }
    out.push_str(text);
    Ok(())
}

fn bounded_list(_state: &State, value: Value) -> std::result::Result<Value, MjError> {
    Ok(Value::from(collect_materialized(&value, "list")?))
}

fn bounded_join(
    _state: &State,
    value: &Value,
    joiner: Option<Value>,
) -> std::result::Result<Value, MjError> {
    // `Option<String>` would stringify a compound separator during argument
    // conversion, before this function could check it. Keep the raw Value and
    // prove its content fits first.
    let joiner = match joiner {
        Some(joiner) if !joiner.is_none() && !joiner.is_undefined() => {
            check_value_content_bounds(&joiner, StringifyMode::Display, "join")?;
            joiner.to_string()
        }
        _ => String::new(),
    };
    if joiner.len() > MAX_RENDER_OUTPUT_BYTES {
        return Err(filter_resource_error(
            "join",
            format!(
                "separator is {} bytes, over the {MAX_RENDER_OUTPUT_BYTES}-byte filter limit",
                joiner.len()
            ),
        ));
    }
    check_materialized_len(value, "join")?;
    check_value_content_bounds(value, StringifyMode::Display, "join")?;
    let mut out = String::new();
    for (count, item) in value
        .try_iter()
        .map_err(|error| filter_resource_error("join", error))?
        .enumerate()
    {
        if count >= MAX_MATERIALIZED_ELEMENTS {
            return Err(filter_resource_error(
                "join",
                format!(
                    "value exceeds the {MAX_MATERIALIZED_ELEMENTS}-element materialization limit"
                ),
            ));
        }
        if count != 0 {
            push_bounded(&mut out, &joiner, "join")?;
        }
        if let Some(text) = item.as_str() {
            push_bounded(&mut out, text, "join")?;
        } else {
            push_bounded(&mut out, &item.to_string(), "join")?;
        }
    }
    Ok(Value::from(out))
}

fn bounded_sort(
    state: &State,
    value: Value,
    kwargs: Kwargs,
) -> std::result::Result<Value, MjError> {
    let items = collect_materialized(&value, "sort")?;
    minijinja::filters::sort(state, Value::from(items), kwargs)
}

fn bounded_unique(
    state: &State,
    value: Value,
    kwargs: Kwargs,
) -> std::result::Result<Value, MjError> {
    let items = collect_materialized(&value, "unique")?;
    minijinja::filters::unique(state, Value::from(items), kwargs)
}

fn add_output_weight(
    budget: &mut ContentBudget,
    value: &Value,
    filter: &str,
) -> std::result::Result<(), MjError> {
    check_materialized_len(value, filter)?;
    budget.charge_value(value, StringifyMode::Display, filter)
}

fn bounded_map(
    state: &State,
    value: Value,
    args: Rest<Value>,
) -> std::result::Result<Value, MjError> {
    // The stock filter maps every item and only then returns the Vec. A filter
    // invoked by `map` can create a large string for every item, so this path
    // keeps the stock attribute mapping but charges each filter result to the
    // running output budget before the next item runs.
    let items = collect_materialized(&value, "map")?;
    let has_attribute = {
        let (_, kwargs): (&[Value], Kwargs) = minijinja::value::from_args(&args)
            .map_err(|error| filter_resource_error("map", error))?;
        kwargs.has("attribute")
    };
    if has_attribute {
        return minijinja::filters::map(state, Value::from(items), args).map(Value::from);
    }

    let (positional, _kwargs): (&[Value], Kwargs) =
        minijinja::value::from_args(&args).map_err(|error| filter_resource_error("map", error))?;
    let filter_name = positional
        .first()
        .ok_or_else(|| filter_resource_error("map", "filter name is required"))?;
    let filter_name = filter_name
        .as_str()
        .ok_or_else(|| filter_resource_error("map", "filter name must be a string"))?;
    let mut rv = Vec::with_capacity(items.len());
    let mut output_weight = ContentBudget::new(MAX_RENDER_OUTPUT_BYTES);
    for item in items {
        let mut new_args = Vec::with_capacity(positional.len());
        new_args.push(item);
        new_args.extend(positional.iter().skip(1).cloned());
        let mapped = state
            .apply_filter(filter_name, &new_args)
            .map_err(|error| filter_resource_error("map", error))?;
        add_output_weight(&mut output_weight, &mapped, "map")?;
        rv.push(mapped);
    }
    Ok(Value::from(rv))
}

fn bounded_batch(
    state: &State,
    value: Value,
    count: usize,
    fill_with: Option<Value>,
) -> std::result::Result<Value, MjError> {
    if count > MAX_MATERIALIZED_ELEMENTS {
        return Err(filter_resource_error(
            "batch",
            format!(
                "batch size {count} is over the {MAX_MATERIALIZED_ELEMENTS}-element filter limit"
            ),
        ));
    }
    let items = collect_materialized(&value, "batch")?;
    minijinja::filters::batch(state, Value::from(items), count, fill_with)
}

fn bounded_slice(
    state: &State,
    value: Value,
    count: usize,
    fill_with: Option<Value>,
) -> std::result::Result<Value, MjError> {
    if count > MAX_MATERIALIZED_ELEMENTS {
        return Err(filter_resource_error(
            "slice",
            format!(
                "slice count {count} is over the {MAX_MATERIALIZED_ELEMENTS}-element filter limit"
            ),
        ));
    }
    let items = collect_materialized(&value, "slice")?;
    minijinja::filters::slice(state, Value::from(items), count, fill_with)
}

fn bounded_reverse(_state: &State, value: &Value) -> std::result::Result<Value, MjError> {
    if let Some(text) = value.as_str() {
        if text.len() > MAX_RENDER_OUTPUT_BYTES {
            return Err(filter_resource_error(
                "reverse",
                format!(
                    "string is {} bytes, over the {MAX_RENDER_OUTPUT_BYTES}-byte filter limit",
                    text.len()
                ),
            ));
        }
        let reversed: String = text.chars().rev().collect();
        return Ok(if value.is_safe() {
            Value::from_safe_string(reversed)
        } else {
            Value::from(reversed)
        });
    }
    let mut items = collect_materialized(value, "reverse")?;
    items.reverse();
    Ok(Value::from(items))
}

fn bounded_last(_state: &State, value: Value) -> std::result::Result<Value, MjError> {
    if let Some(text) = value.as_str() {
        return Ok(text
            .chars()
            .next_back()
            .map_or(Value::UNDEFINED, Value::from));
    }
    let items = collect_materialized(&value, "last")?;
    Ok(items.last().cloned().unwrap_or(Value::UNDEFINED))
}

fn bounded_sum(state: &State, value: Value) -> std::result::Result<Value, MjError> {
    let items = collect_materialized(&value, "sum")?;
    minijinja::filters::sum(state, Value::from(items))
}

fn bounded_min(state: &State, value: Value) -> std::result::Result<Value, MjError> {
    let items = collect_materialized(&value, "min")?;
    minijinja::filters::min(state, Value::from(items))
}

fn bounded_max(state: &State, value: Value) -> std::result::Result<Value, MjError> {
    let items = collect_materialized(&value, "max")?;
    minijinja::filters::max(state, Value::from(items))
}

fn bounded_groupby(
    value: Value,
    attribute: Option<&str>,
    kwargs: Kwargs,
) -> std::result::Result<Value, MjError> {
    let items = collect_materialized(&value, "groupby")?;
    minijinja::filters::groupby(Value::from(items), attribute, kwargs)
}

fn bounded_dictsort(value: &Value, kwargs: Kwargs) -> std::result::Result<Value, MjError> {
    check_materialized_len(value, "dictsort")?;
    check_value_content_bounds(value, StringifyMode::Display, "dictsort")?;
    minijinja::filters::dictsort(value, kwargs)
}

fn bounded_items(value: &Value) -> std::result::Result<Value, MjError> {
    check_materialized_len(value, "items")?;
    check_value_content_bounds(value, StringifyMode::Display, "items")?;
    minijinja::filters::items(value)
}

fn bounded_select(
    state: &State,
    value: Value,
    test_name: Option<String>,
    args: Rest<Value>,
) -> std::result::Result<Value, MjError> {
    let items = collect_materialized(&value, "select")?;
    minijinja::filters::select(state, Value::from(items), test_name.map(Into::into), args)
        .map(Value::from)
}

fn bounded_reject(
    state: &State,
    value: Value,
    test_name: Option<String>,
    args: Rest<Value>,
) -> std::result::Result<Value, MjError> {
    let items = collect_materialized(&value, "reject")?;
    minijinja::filters::reject(state, Value::from(items), test_name.map(Into::into), args)
        .map(Value::from)
}

fn bounded_selectattr(
    state: &State,
    value: Value,
    attr: String,
    test_name: Option<String>,
    args: Rest<Value>,
) -> std::result::Result<Value, MjError> {
    let items = collect_materialized(&value, "selectattr")?;
    minijinja::filters::selectattr(
        state,
        Value::from(items),
        attr.into(),
        test_name.map(Into::into),
        args,
    )
    .map(Value::from)
}

fn bounded_rejectattr(
    state: &State,
    value: Value,
    attr: String,
    test_name: Option<String>,
    args: Rest<Value>,
) -> std::result::Result<Value, MjError> {
    let items = collect_materialized(&value, "rejectattr")?;
    minijinja::filters::rejectattr(
        state,
        Value::from(items),
        attr.into(),
        test_name.map(Into::into),
        args,
    )
    .map(Value::from)
}

fn bounded_split(
    value: &Value,
    split: Option<Value>,
    maxsplits: Option<i64>,
) -> std::result::Result<Value, MjError> {
    // A compound separator would be stringified by argument conversion in the
    // stock filter. Budget it while it is still a Value.
    let split = match split {
        Some(split) if !split.is_none() && !split.is_undefined() => {
            check_value_content_bounds(&split, StringifyMode::Display, "split")?;
            Some(split.to_string())
        }
        _ => None,
    };
    let text = value
        .as_str()
        .ok_or_else(|| filter_resource_error("split", "expected a string"))?;
    if text.len() > MAX_RENDER_OUTPUT_BYTES {
        return Err(filter_resource_error(
            "split",
            format!(
                "string is {} bytes, over the {MAX_RENDER_OUTPUT_BYTES}-byte filter limit",
                text.len()
            ),
        ));
    }
    let limit = maxsplits.and_then(|x| if x >= 0 { Some(x as usize + 1) } else { None });
    let mut out = Vec::new();
    let mut bytes = 0usize;
    let mut push = |part: &str| -> std::result::Result<(), MjError> {
        if out.len() >= MAX_MATERIALIZED_ELEMENTS {
            return Err(filter_resource_error(
                "split",
                format!(
                    "value exceeds the {MAX_MATERIALIZED_ELEMENTS}-element materialization limit"
                ),
            ));
        }
        bytes = bytes.saturating_add(part.len());
        if bytes > MAX_RENDER_OUTPUT_BYTES {
            return Err(filter_resource_error(
                "split",
                format!("parts exceed the {MAX_RENDER_OUTPUT_BYTES}-byte filter limit"),
            ));
        }
        out.push(if value.is_safe() {
            Value::from_safe_string(part.to_string())
        } else {
            Value::from(part)
        });
        Ok(())
    };
    match (split.as_deref(), limit) {
        (None, None) => {
            for part in text.split_whitespace() {
                push(part)?;
            }
        }
        (Some(sep), None) => {
            for part in text.split(sep) {
                push(part)?;
            }
        }
        (None, Some(limit)) => {
            for part in splitn_whitespace(text, limit) {
                push(part)?;
            }
        }
        (Some(sep), Some(limit)) => {
            for part in text.splitn(limit, sep) {
                push(part)?;
            }
        }
    }
    Ok(Value::from(out))
}

/// The whitespace `splitn` used by the stock filter: at most `maxsplits`
/// fields, with leading/trailing whitespace skipped and no empty fields.
fn splitn_whitespace(text: &str, maxsplits: usize) -> Vec<&str> {
    // This is the stock minijinja `splitn_whitespace` iterator, collected into
    // a bounded Vec by the caller.
    let mut out = Vec::new();
    let mut splits = 1;
    let mut skip_ws = true;
    let mut split_start = None;
    let mut last_split_end = 0;
    for (idx, character) in text.char_indices() {
        if splits >= maxsplits && !skip_ws {
            continue;
        } else if character.is_whitespace() {
            if let Some(old) = split_start {
                out.push(&text[old..idx]);
                split_start = None;
                last_split_end = idx;
                splits += 1;
                skip_ws = true;
            }
        } else {
            skip_ws = false;
            if split_start.is_none() {
                split_start = Some(idx);
                last_split_end = idx;
            }
        }
    }
    let rest = &text[last_split_end..];
    if !rest.is_empty() {
        out.push(rest);
    }
    out
}

fn bounded_lines(value: &Value) -> std::result::Result<Value, MjError> {
    let text = value
        .as_str()
        .ok_or_else(|| filter_resource_error("lines", "expected a string"))?;
    if text.len() > MAX_RENDER_OUTPUT_BYTES {
        return Err(filter_resource_error(
            "lines",
            format!(
                "string is {} bytes, over the {MAX_RENDER_OUTPUT_BYTES}-byte filter limit",
                text.len()
            ),
        ));
    }
    let mut out = Vec::new();
    for line in text.lines() {
        if out.len() >= MAX_MATERIALIZED_ELEMENTS {
            return Err(filter_resource_error(
                "lines",
                format!(
                    "value exceeds the {MAX_MATERIALIZED_ELEMENTS}-element materialization limit"
                ),
            ));
        }
        out.push(if value.is_safe() {
            Value::from_safe_string(line.to_string())
        } else {
            Value::from(line)
        });
    }
    Ok(Value::from(out))
}

fn bounded_string(state: &State, value: &Value) -> std::result::Result<Value, MjError> {
    if value.kind() == ValueKind::String {
        return Ok(value.clone());
    }
    check_materialized_len(value, "string")?;
    // `state.format` builds the whole Display string before returning it. Walk
    // the compound first so 1,000 elements each holding an 8 MiB string are a
    // typed refusal, not a 1 GiB allocation.
    check_value_content_bounds(value, StringifyMode::Display, "string")?;
    let text = state
        .format(value.clone())
        .map_err(|error| filter_resource_error("string", error))?;
    if text.len() > MAX_RENDER_OUTPUT_BYTES {
        return Err(filter_resource_error(
            "string",
            format!("string output exceeds the {MAX_RENDER_OUTPUT_BYTES}-byte filter limit"),
        ));
    }
    Ok(Value::from(text))
}

fn bounded_safe(state: &State, value: Value) -> std::result::Result<Value, MjError> {
    // The stock `safe` filter takes a String, so argument conversion would
    // stringify a compound before the function body. This is the only remaining
    // stock string-producing filter not otherwise overridden.
    if value.kind() != ValueKind::String {
        check_value_content_bounds(&value, StringifyMode::Display, "safe")?;
    }
    // StringInput keeps the stock argument semantics (including undefined
    // behavior); the content budget above already bounds its allocation.
    let text = string_input(state, &value)?.as_str().to_string();
    if text.len() > MAX_RENDER_OUTPUT_BYTES {
        return Err(filter_resource_error(
            "safe",
            format!("string output exceeds the {MAX_RENDER_OUTPUT_BYTES}-byte filter limit"),
        ));
    }
    Ok(Value::from_safe_string(text))
}

fn string_input<'a>(
    state: &State,
    value: &'a Value,
) -> std::result::Result<minijinja::value::StringInput<'a>, MjError> {
    minijinja::value::StringInput::new(state, value)
        .map_err(|error| filter_resource_error("string", error))
}

fn bounded_replace(
    state: &State,
    value: &Value,
    from: &Value,
    to: &Value,
) -> std::result::Result<Value, MjError> {
    // StringInput stringifies a compound receiver/argument. Charge all three
    // against one budget before any of those conversions can allocate.
    let mut budget = ContentBudget::new(MAX_RENDER_OUTPUT_BYTES);
    for part in [value, from, to] {
        budget.charge_value(part, StringifyMode::Display, "replace")?;
    }
    let value = string_input(state, value)?;
    let from = string_input(state, from)?;
    let to = string_input(state, to)?;
    let text = value.as_str();
    let old = from.as_str();
    let new = to.as_str();
    let occurrences = if old.is_empty() {
        text.chars().count() + 1
    } else {
        text.matches(old).count()
    };
    let estimated = text
        .len()
        .saturating_sub(occurrences.saturating_mul(old.len()))
        .saturating_add(occurrences.saturating_mul(new.len()));
    if estimated > MAX_RENDER_OUTPUT_BYTES {
        return Err(filter_resource_error(
            "replace",
            format!("estimated output is {estimated} bytes, over the {MAX_RENDER_OUTPUT_BYTES}-byte filter limit"),
        ));
    }
    minijinja::filters::replace(state, value, from, to)
}

fn case_filter(
    value: &Value,
    filter: &str,
    transform: impl FnOnce(&str) -> String,
) -> std::result::Result<Value, MjError> {
    let text = value
        .as_str()
        .ok_or_else(|| filter_resource_error(filter, "expected a string"))?;
    if text.len() > MAX_RENDER_OUTPUT_BYTES {
        return Err(filter_resource_error(
            filter,
            format!(
                "string is {} bytes, over the {MAX_RENDER_OUTPUT_BYTES}-byte filter limit",
                text.len()
            ),
        ));
    }
    let output = transform(text);
    if output.len() > MAX_RENDER_OUTPUT_BYTES {
        return Err(filter_resource_error(
            filter,
            format!("output exceeds the {MAX_RENDER_OUTPUT_BYTES}-byte filter limit"),
        ));
    }
    Ok(if value.is_safe() {
        Value::from_safe_string(output)
    } else {
        Value::from(output)
    })
}

fn bounded_upper(_state: &State, value: &Value) -> std::result::Result<Value, MjError> {
    case_filter(value, "upper", str::to_uppercase)
}

fn bounded_lower(_state: &State, value: &Value) -> std::result::Result<Value, MjError> {
    case_filter(value, "lower", str::to_lowercase)
}

fn bounded_title(_state: &State, value: &Value) -> std::result::Result<Value, MjError> {
    case_filter(value, "title", |text| {
        let mut out = String::with_capacity(text.len());
        let mut capitalize = true;
        for character in text.chars() {
            if character.is_ascii_punctuation() || character.is_whitespace() {
                out.push(character);
                capitalize = true;
            } else if capitalize {
                out.extend(character.to_uppercase());
                capitalize = false;
            } else {
                out.extend(character.to_lowercase());
            }
        }
        out
    })
}

fn bounded_capitalize(_state: &State, value: &Value) -> std::result::Result<Value, MjError> {
    case_filter(value, "capitalize", |text| {
        let mut chars = text.chars();
        match chars.next() {
            None => String::new(),
            Some(first) => {
                first.to_uppercase().collect::<String>() + &chars.as_str().to_lowercase()
            }
        }
    })
}

fn bounded_trim(
    _state: &State,
    value: &Value,
    chars: Option<Value>,
) -> std::result::Result<Value, MjError> {
    let chars = match chars {
        Some(chars) if !chars.is_none() && !chars.is_undefined() => {
            check_value_content_bounds(&chars, StringifyMode::Display, "trim")?;
            Some(chars.to_string())
        }
        _ => None,
    };
    let text = value
        .as_str()
        .ok_or_else(|| filter_resource_error("trim", "expected a string"))?;
    if text.len() > MAX_RENDER_OUTPUT_BYTES {
        return Err(filter_resource_error(
            "trim",
            format!(
                "string is {} bytes, over the {MAX_RENDER_OUTPUT_BYTES}-byte filter limit",
                text.len()
            ),
        ));
    }
    let output = match chars {
        Some(chars) => {
            let chars: Vec<char> = chars.chars().collect();
            text.trim_matches(&chars[..]).to_string()
        }
        None => text.trim().to_string(),
    };
    Ok(if value.is_safe() {
        Value::from_safe_string(output)
    } else {
        Value::from(output)
    })
}

fn strip_trailing_newline(mut input: &str) -> &str {
    if let Some(stripped) = input.strip_suffix('\n') {
        input = stripped;
    }
    if let Some(stripped) = input.strip_suffix('\r') {
        input = stripped;
    }
    input
}

fn bounded_indent(
    value: &Value,
    width: Option<usize>,
    indent_first_line: Option<bool>,
    indent_blank_lines: Option<bool>,
    kwargs: Kwargs,
) -> std::result::Result<Value, MjError> {
    let width = match width {
        Some(width) => width,
        None => kwargs.get::<Option<usize>>("width")?.unwrap_or(4),
    };
    let indent_first_line = match indent_first_line {
        Some(value) => value,
        None => kwargs.get::<Option<bool>>("first")?.unwrap_or(false),
    };
    let indent_blank_lines = match indent_blank_lines {
        Some(value) => value,
        None => kwargs.get::<Option<bool>>("blank")?.unwrap_or(false),
    };
    kwargs.assert_all_used()?;
    let text = value
        .as_str()
        .ok_or_else(|| filter_resource_error("indent", "expected a string"))?;
    if width > MAX_FILTER_FIELD_BYTES {
        return Err(filter_resource_error(
            "indent",
            format!("indent width {width} is over the {MAX_FILTER_FIELD_BYTES}-byte filter limit"),
        ));
    }
    let text = strip_trailing_newline(text);
    let line_count = text.matches('\n').count().saturating_add(1);
    let estimated = text.len().saturating_add(line_count.saturating_mul(width));
    if estimated > MAX_RENDER_OUTPUT_BYTES {
        return Err(filter_resource_error(
            "indent",
            format!("estimated output is {estimated} bytes, over the {MAX_RENDER_OUTPUT_BYTES}-byte filter limit"),
        ));
    }
    let indent = " ".repeat(width);
    let mut output = String::with_capacity(estimated);
    let mut iterator = text.split('\n');
    if !indent_first_line {
        if let Some(first) = iterator.next() {
            push_bounded(&mut output, first, "indent")?;
            push_bounded(&mut output, "\n", "indent")?;
        }
    }
    for line in iterator {
        if line.is_empty() {
            if indent_blank_lines {
                push_bounded(&mut output, &indent, "indent")?;
            }
        } else {
            push_bounded(&mut output, &indent, "indent")?;
            push_bounded(&mut output, line, "indent")?;
        }
        push_bounded(&mut output, "\n", "indent")?;
    }
    let output_len = strip_trailing_newline(&output).len();
    output.truncate(output_len);
    Ok(if value.is_safe() {
        Value::from_safe_string(output)
    } else {
        Value::from(output)
    })
}

fn bounded_format(
    state: &State,
    format_str: &Value,
    format_args: Rest<Value>,
) -> std::result::Result<Value, MjError> {
    let format = format_str
        .as_str()
        .ok_or_else(|| filter_resource_error("format", "value is not a string"))?;
    if format.len() > MAX_RENDER_OUTPUT_BYTES {
        return Err(filter_resource_error(
            "format",
            format!(
                "format string is {} bytes, over the {MAX_RENDER_OUTPUT_BYTES}-byte filter limit",
                format.len()
            ),
        ));
    }
    if format_args.0.len() > MAX_MATERIALIZED_ELEMENTS {
        return Err(filter_resource_error(
            "format",
            format!(
                "{} arguments, over the {MAX_MATERIALIZED_ELEMENTS}-element filter limit",
                format_args.0.len()
            ),
        ));
    }
    let mut largest_width = 0usize;
    let mut fields = 0usize;
    let mut chars = format.char_indices().peekable();
    while let Some((index, character)) = chars.next() {
        if character != '%' {
            continue;
        }
        if chars.peek().is_some_and(|(_, next)| *next == '%') {
            chars.next();
            continue;
        }
        fields += 1;
        let mut width = 0usize;
        let mut precision = 0usize;
        let mut seen_dot = false;
        let mut position = index + 1;
        // Skip printf flags before the width. `0` is also a digit, so it is
        // handled by the width loop below rather than consumed as a flag.
        while let Some((_, next)) = chars.peek().copied() {
            if matches!(next, '#' | '-' | '+' | ' ') {
                chars.next();
                position = position.saturating_add(1);
            } else {
                break;
            }
        }
        while let Some((_, next)) = chars.peek().copied() {
            if next.is_ascii_digit() {
                let digit = next.to_digit(10).unwrap_or(0) as usize;
                if seen_dot {
                    precision = precision.saturating_mul(10).saturating_add(digit);
                } else {
                    width = width.saturating_mul(10).saturating_add(digit);
                }
                chars.next();
            } else if next == '.' && !seen_dot {
                seen_dot = true;
                chars.next();
            } else if matches!(next, '*' | '$') {
                return Err(filter_resource_error(
                    "format",
                    "variable width/precision is not accepted by the bounded formatter",
                ));
            } else {
                break;
            }
            position = position.saturating_add(1);
        }
        if width > MAX_FILTER_FIELD_BYTES || precision > MAX_FILTER_FIELD_BYTES {
            return Err(filter_resource_error(
                "format",
                format!(
                    "field width/precision is over the {MAX_FILTER_FIELD_BYTES}-byte filter limit"
                ),
            ));
        }
        largest_width = largest_width.max(width).max(precision);
        let _ = position;
    }
    // The stock formatter stringifies every non-numeric argument. A safe
    // format string additionally HTML-escapes arguments (up to 6x), so charge
    // compound content in Display mode before the stock filter runs.
    let safe_format = format_str.is_safe();
    let argument_limit = if safe_format {
        MAX_RENDER_OUTPUT_BYTES / 6
    } else {
        MAX_RENDER_OUTPUT_BYTES
    };
    let mut argument_budget = ContentBudget::new(argument_limit);
    for argument in &format_args.0 {
        argument_budget.charge_value(argument, StringifyMode::Display, "format")?;
    }
    let argument_bytes = if safe_format {
        argument_budget.used.saturating_mul(6)
    } else {
        argument_budget.used
    };
    let estimate = format
        .len()
        .saturating_add(argument_bytes)
        .saturating_add(fields.saturating_mul(largest_width));
    if estimate > MAX_RENDER_OUTPUT_BYTES {
        return Err(filter_resource_error(
            "format",
            format!("estimated output is {estimate} bytes, over the {MAX_RENDER_OUTPUT_BYTES}-byte filter limit"),
        ));
    }
    minijinja::filters::format(state, format_str, format_args)
}

fn bounded_pprint(_state: &State, value: &Value) -> std::result::Result<Value, MjError> {
    check_materialized_len(value, "pprint")?;
    // `pprint` is `format!("{value:#?}")`: it walks the whole compound and adds
    // Debug escaping, newlines and four-space indentation per level. Budget
    // that pretty spelling before the stock formatter builds it.
    check_value_content_bounds(value, StringifyMode::Pretty, "pprint")?;
    let output = minijinja::filters::pprint(value);
    if output.len() > MAX_RENDER_OUTPUT_BYTES {
        return Err(filter_resource_error(
            "pprint",
            format!("output exceeds the {MAX_RENDER_OUTPUT_BYTES}-byte filter limit"),
        ));
    }
    Ok(Value::from(output))
}

fn bounded_escape(state: &State, value: &Value) -> std::result::Result<Value, MjError> {
    if value.is_safe() {
        return Ok(value.clone());
    }
    // HTML escaping expands a byte to at most six (`&quot;`). For a compound,
    // stock `escape` first Debug-stringifies it and then escapes the result, so
    // the preflight must cover both passes. The /6 limit keeps that worst case
    // under the render bound without checking a finished allocation.
    check_value_content_bounds_with_limit(
        value,
        StringifyMode::Display,
        "escape",
        MAX_RENDER_OUTPUT_BYTES / 6,
    )?;
    let output = minijinja::filters::escape(state, value)
        .map_err(|error| filter_resource_error("escape", error))?;
    if output
        .as_str()
        .is_some_and(|text| text.len() > MAX_RENDER_OUTPUT_BYTES)
    {
        return Err(filter_resource_error(
            "escape",
            format!("output exceeds the {MAX_RENDER_OUTPUT_BYTES}-byte filter limit"),
        ));
    }
    Ok(output)
}

fn compile_error(e: MjError) -> Error {
    Error::Container(format!("chat template: {e}"))
}

fn render_error(e: MjError) -> Error {
    match e.kind() {
        // `raise_exception` and the compatibility methods put the message the
        // template asked for in the detail.
        ErrorKind::InvalidOperation => {
            Error::Container(e.detail().unwrap_or("chat template error").to_string())
        }
        _ => Error::Container(format!("chat template: {e}")),
    }
}

/// Jinja's `raise_exception` global. It always fails.
fn raise_exception(message: String) -> std::result::Result<String, MjError> {
    Err(MjError::new(ErrorKind::InvalidOperation, message))
}

/// The `debug` global with the stock output behaviour, written through a
/// byte-bounded `fmt::Write` sink. `debug(value)` used to run `format!` on the
/// whole compound before returning it; the sink refuses at the render bound
/// while the Debug formatter is still streaming, so no pre-budget string exists.
fn bounded_debug(state: &State, args: Rest<Value>) -> std::result::Result<String, MjError> {
    let mut output = BoundedText::new(MAX_RENDER_OUTPUT_BYTES);
    let result = if args.0.is_empty() {
        write!(output, "{state:#?}")
    } else if args.0.len() == 1 {
        write!(output, "{:#?}", args.0[0])
    } else {
        write!(output, "{:#?}", &args.0[..])
    };
    if result.is_err() || output.exceeded {
        return Err(filter_resource_error(
            "debug",
            format!("output exceeds the {MAX_RENDER_OUTPUT_BYTES}-byte filter limit"),
        ));
    }
    Ok(output.text)
}

// ---------------------------------------------------------------------------
// Python-compatible `tojson`
// ---------------------------------------------------------------------------

/// `tojson` as the official runtime and Hugging Face loader define it.
///
/// The defaults are `ensure_ascii=false`, `sort_keys=false`, Python's
/// `(", ", ": ")` separators, and no HTML escaping. An object keeps the
/// declaration's insertion order and a string keeps literal UTF-8 and
/// `<`, `>`, `&`, `'`. A template may override `ensure_ascii`, `sort_keys`,
/// `indent` (a width or a literal string) and `separators`; an unknown keyword
/// is an error instead of being silently ignored.
fn tojson(value: Value, kwargs: Kwargs) -> std::result::Result<String, MjError> {
    let indent = match kwargs.get::<Option<Value>>("indent")? {
        None => None,
        Some(value) if matches!(value.kind(), ValueKind::None) => None,
        Some(value) => {
            if let Some(text) = value.as_str() {
                if text.len() > MAX_TOJSON_INDENT_BYTES {
                    return Err(tojson_error(format!(
                        "indent string is {} bytes, over the {MAX_TOJSON_INDENT_BYTES}-byte limit",
                        text.len()
                    )));
                }
                // The length is checked while the template string is still
                // borrowed; only an accepted indentation is copied.
                Some(text.to_owned())
            } else {
                let width = value
                    .as_i64()
                    .ok_or_else(|| tojson_error("indent must be an integer or string"))?;
                let width = usize::try_from(width.max(0))
                    .map_err(|_| tojson_error("indent is too large"))?;
                if width > MAX_TOJSON_INDENT_BYTES {
                    return Err(tojson_error(format!(
                        "indent width {width} is over the {MAX_TOJSON_INDENT_BYTES}-byte limit"
                    )));
                }
                // Width is bounded first, so this repeat can never be the
                // unbounded allocation that i64::MAX used to request.
                Some(" ".repeat(width))
            }
        }
    };
    let separators = tojson_separators(&kwargs)?;
    let ensure_ascii = kwargs.get::<Option<bool>>("ensure_ascii")?.unwrap_or(false);
    let sort_keys = kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
    kwargs.assert_all_used()?;
    // Check the template value before the serde conversion: conversion itself
    // is recursive and clones every string, so an unbounded value could abort
    // here before the formatter ever sees a byte.
    check_tojson_value_bounds(&value)?;
    let (item_separator, key_separator) = match separators {
        Some((item, key)) => (item, key),
        None => (
            if indent.is_some() {
                ",".into()
            } else {
                ", ".into()
            },
            ": ".into(),
        ),
    };
    let json = serde_json::to_value(&value)
        .map_err(|e| tojson_error(format!("cannot serialize value as JSON: {e}")))?;
    format_json_value(
        &json,
        &JsonFormatting {
            ensure_ascii,
            indent,
            item_separator,
            key_separator,
            sort_keys,
        },
    )
}

fn tojson_error(message: impl Into<String>) -> MjError {
    MjError::new(ErrorKind::InvalidOperation, message.into())
}

/// Read `separators` without deserializing (and therefore copying) the strings
/// first. Lengths are checked against [`MAX_TOJSON_SEPARATOR_BYTES`] while the
/// template value still owns the bytes.
fn tojson_separators(kwargs: &Kwargs) -> std::result::Result<Option<(String, String)>, MjError> {
    let Some(value) = kwargs.get::<Option<Value>>("separators")? else {
        return Ok(None);
    };
    if matches!(value.kind(), ValueKind::None) {
        return Ok(None);
    }
    let bad_shape = || tojson_error("separators must be a two-element sequence of strings");
    if !matches!(value.kind(), ValueKind::Seq | ValueKind::Iterable) {
        return Err(bad_shape());
    }
    let mut items = value.try_iter().map_err(|_| bad_shape())?;
    let item = items.next().ok_or_else(bad_shape)?;
    let key = items.next().ok_or_else(bad_shape)?;
    if items.next().is_some() {
        return Err(bad_shape());
    }
    let item = item.as_str().ok_or_else(bad_shape)?;
    let key = key.as_str().ok_or_else(bad_shape)?;
    for separator in [item, key] {
        if separator.len() > MAX_TOJSON_SEPARATOR_BYTES {
            return Err(tojson_error(format!(
                "separator is {} bytes, over the {MAX_TOJSON_SEPARATOR_BYTES}-byte limit",
                separator.len()
            )));
        }
    }
    Ok(Some((item.to_owned(), key.to_owned())))
}

/// Refuse an oversized or over-deep template value before `serde_json::to_value`
/// can clone it or recurse through it. The size estimate is a lower bound on
/// the serialized bytes, so it never refuses ordinary loader values; the exact
/// output bound is enforced again by the formatter's sink.
fn check_tojson_value_bounds(value: &Value) -> std::result::Result<(), MjError> {
    let mut stack = vec![(value.clone(), 0usize)];
    let mut estimated = 0usize;
    while let Some((value, depth)) = stack.pop() {
        if depth > MAX_TOJSON_NESTING {
            return Err(tojson_error(format!(
                "value nesting is deeper than the {MAX_TOJSON_NESTING}-level limit"
            )));
        }
        match value.kind() {
            ValueKind::String => {
                estimated =
                    estimated.saturating_add(value.as_str().map_or(0, str::len).saturating_add(2));
            }
            ValueKind::Bytes => {
                // serde_json renders a byte string as an array of decimal
                // numbers; charge the worst case before `to_value` clones it.
                estimated = estimated.saturating_add(json_bytes_len(&value).unwrap_or(usize::MAX));
            }
            ValueKind::Seq | ValueKind::Iterable => {
                // A repeated sequence is lazy: it declares the full length but
                // has allocated nothing. Check that declaration before asking
                // for an iterator, and charge the minimum serialized size of
                // every element before the length can reach serde_json.
                if let Some(len) = value.len() {
                    if len > MAX_MATERIALIZED_ELEMENTS {
                        return Err(tojson_error(format!(
                            "sequence declares {len} elements, over the {MAX_MATERIALIZED_ELEMENTS}-element materialization limit"
                        )));
                    }
                    estimated = estimated.saturating_add(2).saturating_add(len);
                    if estimated > MAX_RENDER_OUTPUT_BYTES {
                        return Err(tojson_error(format!(
                            "value is larger than the {MAX_RENDER_OUTPUT_BYTES}-byte render limit"
                        )));
                    }
                } else {
                    estimated = estimated.saturating_add(2);
                }
                let mut seen = 0usize;
                for item in value.try_iter()? {
                    seen = seen.saturating_add(1);
                    if seen > MAX_MATERIALIZED_ELEMENTS {
                        return Err(tojson_error(format!(
                            "sequence exceeds the {MAX_MATERIALIZED_ELEMENTS}-element materialization limit"
                        )));
                    }
                    estimated = estimated.saturating_add(2);
                    match item.kind() {
                        // Charge a leaf immediately instead of stacking every
                        // element first: a lazy producer of large strings must
                        // be stopped on the first oversized element, not after
                        // it has materialised the whole sequence.
                        ValueKind::String => {
                            estimated = estimated.saturating_add(
                                item.as_str().map_or(0, str::len).saturating_add(2),
                            );
                        }
                        ValueKind::Bytes => {
                            estimated = estimated
                                .saturating_add(json_bytes_len(&item).unwrap_or(usize::MAX));
                        }
                        ValueKind::Seq | ValueKind::Iterable | ValueKind::Map => {
                            if let Some(len) = item.len() {
                                if len > MAX_MATERIALIZED_ELEMENTS {
                                    return Err(tojson_error(format!(
                                        "nested value declares {len} elements, over the {MAX_MATERIALIZED_ELEMENTS}-element materialization limit"
                                    )));
                                }
                            }
                            stack.push((item, depth + 1));
                        }
                        _ => estimated = estimated.saturating_add(1),
                    }
                    if estimated > MAX_RENDER_OUTPUT_BYTES {
                        return Err(tojson_error(format!(
                            "value is larger than the {MAX_RENDER_OUTPUT_BYTES}-byte render limit"
                        )));
                    }
                }
            }
            ValueKind::Map => {
                if let Some(len) = value.len() {
                    if len > MAX_MATERIALIZED_ELEMENTS {
                        return Err(tojson_error(format!(
                            "map declares {len} entries, over the {MAX_MATERIALIZED_ELEMENTS}-element materialization limit"
                        )));
                    }
                }
                estimated = estimated.saturating_add(2);
                let mut seen = 0usize;
                for key in value.try_iter()? {
                    seen = seen.saturating_add(1);
                    if seen > MAX_MATERIALIZED_ELEMENTS {
                        return Err(tojson_error(format!(
                            "map exceeds the {MAX_MATERIALIZED_ELEMENTS}-element materialization limit"
                        )));
                    }
                    estimated = estimated
                        .saturating_add(key.as_str().map_or(0, str::len).saturating_add(4));
                    if estimated > MAX_RENDER_OUTPUT_BYTES {
                        return Err(tojson_error(format!(
                            "value is larger than the {MAX_RENDER_OUTPUT_BYTES}-byte render limit"
                        )));
                    }
                    match key.kind() {
                        ValueKind::String => {}
                        ValueKind::Bytes => {
                            estimated = estimated
                                .saturating_add(json_bytes_len(&key).unwrap_or(usize::MAX));
                        }
                        ValueKind::Seq | ValueKind::Iterable | ValueKind::Map => {
                            stack.push((key.clone(), depth + 1));
                        }
                        _ => {}
                    }
                    let item = value.get_item(&key)?;
                    stack.push((item, depth + 1));
                }
            }
            _ => estimated = estimated.saturating_add(1),
        }
        if estimated > MAX_RENDER_OUTPUT_BYTES {
            return Err(tojson_error(format!(
                "value is larger than the {MAX_RENDER_OUTPUT_BYTES}-byte render limit"
            )));
        }
    }
    Ok(())
}

/// The JSON spelling selected by a template's `tojson` keywords.
struct JsonFormatting {
    ensure_ascii: bool,
    indent: Option<String>,
    item_separator: String,
    key_separator: String,
    sort_keys: bool,
}

impl Default for JsonFormatting {
    fn default() -> Self {
        Self {
            ensure_ascii: false,
            indent: None,
            item_separator: ", ".into(),
            key_separator: ": ".into(),
            sort_keys: false,
        }
    }
}

/// `json.dumps` with the loader's escaping, separators and object order.
///
/// The result is written through a byte-bounded sink from the first byte, so
/// indentation, separators, strings and nested values all count against
/// [`MAX_RENDER_OUTPUT_BYTES`] while they are produced.
fn format_json_value(
    value: &Json,
    formatting: &JsonFormatting,
) -> std::result::Result<String, MjError> {
    format_json_value_with_limit(value, formatting, MAX_RENDER_OUTPUT_BYTES)
}

/// `json.dumps(ensure_ascii=False)` over a plain JSON value: `", "` between
/// items, `": "` after keys, insertion order kept, output byte-bounded.
///
/// The DSML encoder's tool schemas must byte-match the reference encoder's
/// output, and that reference builds every schema with exactly this call.
pub(crate) fn python_dumps(value: &Json) -> Result<String> {
    format_json_value(value, &JsonFormatting::default())
        .map_err(|error| Error::Container(format!("dsml to_json: {error}")))
}

fn format_json_value_with_limit(
    value: &Json,
    formatting: &JsonFormatting,
    limit: usize,
) -> std::result::Result<String, MjError> {
    let mut out = LimitedOutput::new(limit);
    write_json(value, formatting, 0, &mut out)?;
    String::from_utf8(out.into_bytes())
        .map_err(|error| tojson_error(format!("serialized value is not UTF-8: {error}")))
}

fn write_json(
    value: &Json,
    formatting: &JsonFormatting,
    level: usize,
    out: &mut LimitedOutput,
) -> std::result::Result<(), MjError> {
    if level > MAX_TOJSON_NESTING {
        return Err(tojson_error(format!(
            "value nesting is deeper than the {MAX_TOJSON_NESTING}-level limit"
        )));
    }
    match value {
        Json::Null => out.write_str("null"),
        Json::Bool(true) => out.write_str("true"),
        Json::Bool(false) => out.write_str("false"),
        Json::Number(n) => {
            // Python prints an integral float with a trailing `.0`, and chooses
            // scientific notation at its own thresholds (1e16, 1e-05). A JSON
            // integer stays an integer: only a non-integer token is a float.
            if let Some(f) = n.as_f64() {
                let is_integer_text = n.as_i64().is_some() || n.as_u64().is_some();
                if !is_integer_text {
                    return out.write_str(&python_float_repr(f));
                }
            }
            out.write_str(&n.to_string())
        }
        Json::String(s) => write_json_string(s, formatting.ensure_ascii, out),
        Json::Array(items) => {
            out.write_str("[")?;
            for (index, item) in items.iter().enumerate() {
                if index != 0 {
                    out.write_str(&formatting.item_separator)?;
                }
                write_newline(formatting, level + 1, out)?;
                write_json(item, formatting, level + 1, out)?;
            }
            if !items.is_empty() {
                write_newline(formatting, level, out)?;
            }
            out.write_str("]")
        }
        Json::Object(map) => {
            out.write_str("{")?;
            let mut entries: Vec<_> = map.iter().collect();
            if formatting.sort_keys {
                entries.sort_by(|left, right| left.0.cmp(right.0));
            }
            for (index, (key, item)) in entries.into_iter().enumerate() {
                if index != 0 {
                    out.write_str(&formatting.item_separator)?;
                }
                write_newline(formatting, level + 1, out)?;
                write_json_string(key, formatting.ensure_ascii, out)?;
                out.write_str(&formatting.key_separator)?;
                write_json(item, formatting, level + 1, out)?;
            }
            if !map.is_empty() {
                write_newline(formatting, level, out)?;
            }
            out.write_str("}")
        }
    }
}

fn write_newline(
    formatting: &JsonFormatting,
    level: usize,
    out: &mut LimitedOutput,
) -> std::result::Result<(), MjError> {
    if let Some(indent) = &formatting.indent {
        out.write_str("\n")?;
        for _ in 0..level {
            out.write_str(indent)?;
        }
    }
    Ok(())
}

/// Python 3's `repr(float)` / `json.dumps(float)` formatting.
///
/// CPython uses David Gay's shortest-round-trip conversion: among the decimal
/// strings with the fewest digits that parse back to the same f64, it picks
/// the one nearest the exact binary value and breaks an exact tie toward an
/// even final digit. Rust's `Debug` is also shortest but breaks the
/// `1238722067160939.25` tie upward (`.3`), so it cannot supply the digits.
/// `serde_json`'s float serializer uses the same round-nearest/ties-to-even
/// shortest conversion as CPython; only its notation thresholds and exponent
/// spelling differ, so use it for the digits and reformat below.
fn python_float_repr(value: f64) -> String {
    if value.is_nan() {
        return "NaN".to_string();
    }
    if value.is_infinite() {
        return if value.is_sign_negative() {
            "-Infinity".to_string()
        } else {
            "Infinity".to_string()
        };
    }
    let negative = value.is_sign_negative();
    let magnitude = value.abs();
    if magnitude == 0.0 {
        return if negative {
            "-0.0".into()
        } else {
            "0.0".into()
        };
    }
    // Shortest Python-compatible significant digits. The fallback can only be
    // reached if f64 serialization itself fails, which serde_json does not do;
    // keeping it avoids an `unwrap` in the render path.
    let raw = serde_json::to_string(&magnitude).unwrap_or_else(|_| format!("{magnitude:?}"));
    let (mantissa, exponent) = raw
        .split_once(['e', 'E'])
        .map_or((raw.as_str(), 0i32), |(m, e)| {
            (m, e.parse::<i32>().unwrap_or(0))
        });
    let int_len = mantissa.find('.').unwrap_or(mantissa.len());
    let mut digits: String = mantissa.chars().filter(|ch| *ch != '.').collect();
    let mut decimal_pos = int_len as i32 + exponent;
    let leading = digits.chars().take_while(|ch| *ch == '0').count();
    if leading > 0 {
        digits.drain(..leading);
        decimal_pos -= leading as i32;
    }
    while digits.len() > 1 && digits.ends_with('0') {
        digits.pop();
    }
    let exp10 = decimal_pos - 1;
    let mut out = String::new();
    if negative {
        out.push('-');
    }
    if !(-4..16).contains(&exp10) {
        let mut chars = digits.chars();
        if let Some(first) = chars.next() {
            out.push(first);
            let rest: String = chars.collect();
            if !rest.is_empty() {
                out.push('.');
                out.push_str(&rest);
            }
        }
        let sign = if exp10 < 0 { '-' } else { '+' };
        let magnitude = exp10.unsigned_abs();
        let _ = write!(out, "e{sign}{magnitude:02}");
    } else if decimal_pos <= 0 {
        out.push_str("0.");
        for _ in 0..(-decimal_pos) {
            out.push('0');
        }
        out.push_str(&digits);
    } else {
        let pos = decimal_pos as usize;
        if pos >= digits.len() {
            out.push_str(&digits);
            for _ in 0..(pos - digits.len()) {
                out.push('0');
            }
            out.push_str(".0");
        } else {
            out.push_str(&digits[..pos]);
            out.push('.');
            out.push_str(&digits[pos..]);
        }
    }
    out
}

fn write_json_string(
    s: &str,
    ensure_ascii: bool,
    out: &mut LimitedOutput,
) -> std::result::Result<(), MjError> {
    // This is serde_json's escaping table (quote, reverse solidus, the five
    // short control escapes, and \u00xx for the rest of C0), plus the loader's
    // optional ASCII pass. `<`, `>`, `&` and `'` are ordinary characters and
    // are never rewritten. Escaping writes directly to the bounded sink, so a
    // large input string never produces an unbounded second copy.
    out.write_str("\"")?;
    let mut run_start = 0usize;
    for (index, character) in s.char_indices() {
        let short_escape = match character {
            '"' => Some(b'"'),
            '\\' => Some(b'\\'),
            '\u{08}' => Some(b'b'),
            '\t' => Some(b't'),
            '\n' => Some(b'n'),
            '\u{0c}' => Some(b'f'),
            '\r' => Some(b'r'),
            _ => None,
        };
        let unicode_escape =
            (character as u32) < 0x20 || (ensure_ascii && (character as u32) > 0x7e);
        if short_escape.is_none() && !unicode_escape {
            continue;
        }
        out.write_str(&s[run_start..index])?;
        if let Some(short) = short_escape {
            out.write_bytes(&[b'\\', short])?;
        } else if (character as u32) < 0x20 {
            write_u16_escape(character as u16, out)?;
        } else {
            for unit in character.encode_utf16(&mut [0; 2]) {
                write_u16_escape(*unit, out)?;
            }
        }
        run_start = index + character.len_utf8();
    }
    out.write_str(&s[run_start..])?;
    out.write_str("\"")
}

fn write_u16_escape(unit: u16, out: &mut LimitedOutput) -> std::result::Result<(), MjError> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let bytes = [
        b'\\',
        b'u',
        HEX[((unit >> 12) & 0xf) as usize],
        HEX[((unit >> 8) & 0xf) as usize],
        HEX[((unit >> 4) & 0xf) as usize],
        HEX[(unit & 0xf) as usize],
    ];
    out.write_bytes(&bytes)
}

// ---------------------------------------------------------------------------
// Python string/mapping methods
// ---------------------------------------------------------------------------

fn method_error(method: &str, detail: &str) -> MjError {
    MjError::new(ErrorKind::InvalidOperation, format!("{method}: {detail}"))
}

fn method_string<'a>(value: &'a Value, method: &str) -> std::result::Result<&'a str, MjError> {
    value
        .as_str()
        .ok_or_else(|| method_error(method, "expected a string"))
}

fn arg_str<'a>(
    args: &'a [Value],
    index: usize,
    method: &str,
) -> std::result::Result<&'a str, MjError> {
    args.get(index)
        .and_then(Value::as_str)
        .ok_or_else(|| method_error(method, "expected a string argument"))
}

/// Python's whitespace definition for `strip()` with no argument.
fn is_python_space(c: char) -> bool {
    c.is_whitespace()
}

fn unknown_method(
    state: &State,
    value: &Value,
    method: &str,
    args: &[Value],
) -> std::result::Result<Value, MjError> {
    match method {
        "startswith" => {
            let prefix = arg_str(args, 0, method)?;
            return Ok(Value::from(
                method_string(value, method)?.starts_with(prefix),
            ));
        }
        "endswith" => {
            let suffix = arg_str(args, 0, method)?;
            return Ok(Value::from(method_string(value, method)?.ends_with(suffix)));
        }
        "split" => {
            let split = if args.is_empty() {
                None
            } else {
                Some(arg_str(args, 0, method)?.to_string())
            };
            return bounded_split(value, split.map(Value::from), None);
        }
        "strip" | "lstrip" | "rstrip" => {
            let text = method_string(value, method)?;
            let trimmed = if args.is_empty() {
                match method {
                    "strip" => text.trim_matches(is_python_space),
                    "lstrip" => text.trim_start_matches(is_python_space),
                    _ => text.trim_end_matches(is_python_space),
                }
            } else {
                let chars = arg_str(args, 0, method)?;
                let set = |c: char| chars.contains(c);
                match method {
                    "strip" => text.trim_matches(set),
                    "lstrip" => text.trim_start_matches(set),
                    _ => text.trim_end_matches(set),
                }
            };
            return Ok(Value::from(trimmed));
        }
        "replace" => {
            let old = arg_str(args, 0, method)?;
            let new = arg_str(args, 1, method)?;
            return bounded_replace(state, value, &Value::from(old), &Value::from(new));
        }
        "lower" => return bounded_lower(state, value),
        "upper" => return bounded_upper(state, value),
        "items" => {
            if value.kind() == ValueKind::Map {
                return state.apply_filter("items", std::slice::from_ref(value));
            }
        }
        "keys" => {
            if value.kind() == ValueKind::Map {
                check_materialized_len(value, method)?;
                let mut keys = Vec::with_capacity(value.len().unwrap_or(0));
                for key in value.try_iter()? {
                    if keys.len() >= MAX_MATERIALIZED_ELEMENTS {
                        return Err(filter_resource_error(
                            method,
                            format!(
                                "value exceeds the {MAX_MATERIALIZED_ELEMENTS}-element materialization limit"
                            ),
                        ));
                    }
                    keys.push(key);
                }
                return Ok(Value::from(keys));
            }
        }
        "values" => {
            if value.kind() == ValueKind::Map {
                check_materialized_len(value, method)?;
                let mut values = Vec::with_capacity(value.len().unwrap_or(0));
                for key in value.try_iter()? {
                    if values.len() >= MAX_MATERIALIZED_ELEMENTS {
                        return Err(filter_resource_error(
                            method,
                            format!(
                                "value exceeds the {MAX_MATERIALIZED_ELEMENTS}-element materialization limit"
                            ),
                        ));
                    }
                    values.push(value.get_item(&key)?);
                }
                return Ok(Value::from(values));
            }
        }
        "get" => {
            if value.kind() == ValueKind::Map {
                let key = args
                    .first()
                    .ok_or_else(|| method_error(method, "expected a key"))?;
                let found = value.get_item(key)?;
                if found.kind() != ValueKind::Undefined {
                    return Ok(found);
                }
                return Ok(args.get(1).cloned().unwrap_or_else(|| Value::from(())));
            }
        }
        _ => {}
    }
    Err(MjError::new(
        ErrorKind::UnknownMethod,
        format!("unknown method {method:?} on {}", value.kind()),
    ))
}

// ---------------------------------------------------------------------------
// Context
// ---------------------------------------------------------------------------

fn context(
    messages: &[Message],
    tools: Option<&[Json]>,
    opts: &RenderOptions,
    family: Option<ChatFamily>,
) -> Result<Json> {
    let mut root = serde_json::Map::new();
    let mut rendered = Vec::with_capacity(messages.len());
    for message in messages {
        rendered.push(message_json(message)?);
    }
    root.insert("messages".into(), Json::Array(rendered));
    if let Some(tools) = tools {
        root.insert("tools".into(), Json::Array(tools.to_vec()));
    }
    root.insert(
        "add_generation_prompt".into(),
        Json::Bool(opts.add_generation_prompt),
    );
    if let Some(enable_thinking) = opts.enable_thinking {
        root.insert("enable_thinking".into(), Json::Bool(enable_thinking));
    }
    if let Some(effort) = &opts.reasoning_effort {
        root.insert("reasoning_effort".into(), Json::String(effort.clone()));
    }
    if let Some(preserve) = opts.preserve_thinking {
        root.insert("preserve_thinking".into(), Json::Bool(preserve));
    }
    if family == Some(ChatFamily::Glm53) {
        root.insert("clear_thinking".into(), Json::Bool(false));
    }
    Ok(Json::Object(root))
}

fn message_json(message: &Message) -> Result<Json> {
    let mut map = serde_json::Map::new();
    map.insert("role".into(), Json::String(message.role.clone()));
    map.insert("content".into(), Json::String(message.content.clone()));
    if let Some(reasoning) = &message.reasoning {
        map.insert("reasoning_content".into(), Json::String(reasoning.clone()));
    }
    if !message.tool_calls.is_empty() {
        let mut calls = Vec::with_capacity(message.tool_calls.len());
        for call in &message.tool_calls {
            calls.push(tool_call_json(call)?);
        }
        map.insert("tool_calls".into(), Json::Array(calls));
    }
    if let Some(id) = &message.tool_call_id {
        map.insert("tool_call_id".into(), Json::String(id.clone()));
    }
    Ok(Json::Object(map))
}

fn tool_call_json(call: &crate::chat::ToolCallMessage) -> Result<Json> {
    let arguments = function_arguments(&call.name, &call.arguments)?;
    let mut function = serde_json::Map::new();
    function.insert("name".into(), Json::String(call.name.clone()));
    function.insert("arguments".into(), arguments);
    let mut map = serde_json::Map::new();
    if let Some(id) = &call.id {
        map.insert("id".into(), Json::String(id.clone()));
    }
    map.insert("type".into(), Json::String("function".into()));
    map.insert("function".into(), Json::Object(function));
    Ok(Json::Object(map))
}

/// The templates call `.items()` on the arguments, so the renderer needs a JSON
/// object. A client may carry them as a JSON string; parse that, and refuse
/// anything that is not an object by name instead of emitting a string the
/// template would stringify differently.
fn function_arguments(name: &str, arguments: &Json) -> Result<Json> {
    let parsed = match arguments {
        Json::Object(map) => return Ok(Json::Object(map.clone())),
        Json::String(text) => serde_json::from_str::<Json>(text).map_err(|e| {
            Error::Container(format!(
                "tool call arguments for {name} are not a JSON object ({e}): {text}"
            ))
        })?,
        other => other.clone(),
    };
    match parsed {
        Json::Object(map) => Ok(Json::Object(map)),
        _ => Err(Error::Container(format!(
            "tool call arguments for {name} are not a JSON object: {arguments}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn plain() -> Vec<Message> {
        vec![Message::user("Hello there!")]
    }

    #[test]
    fn tojson_defaults_to_the_official_loader_policy() {
        // Helios's own format_json regression value, rendered through the same
        // `tojson` filter the templates use. Insertion order is `z`, then `a`.
        let value = json!({"z": "<é>😀&'", "a": [1e-6, false, null]});
        let got = render_chat_template(
            "{{ tools[0] | tojson }}",
            &plain(),
            Some(&[value]),
            &RenderOptions::default(),
        )
        .unwrap();
        assert_eq!(got, "{\"z\": \"<é>😀&'\", \"a\": [1e-06, false, null]}");
        for escaped in ["\\u003c", "\\u003e", "\\u0026", "\\u0027", "\\u00e9"] {
            assert!(!got.contains(escaped), "HTML/ASCII rewrite: {got}");
        }
    }

    #[test]
    fn tojson_honors_ensure_ascii_sort_keys_separators_and_indent() {
        let value = json!({"z": "<é>😀&'", "a": [1e-6, false, null]});
        let ascii = render_chat_template(
            "{{ tools[0] | tojson(ensure_ascii=true, sort_keys=true, separators=[',', ':']) }}",
            &plain(),
            Some(std::slice::from_ref(&value)),
            &RenderOptions::default(),
        )
        .unwrap();
        assert_eq!(
            ascii,
            "{\"a\":[1e-06,false,null],\"z\":\"<\\u00e9>\\ud83d\\ude00&'\"}"
        );

        let indented = render_chat_template(
            "{{ tools[0] | tojson(indent=2) }}",
            &plain(),
            Some(&[json!({"x": 2})]),
            &RenderOptions::default(),
        )
        .unwrap();
        assert_eq!(indented, "{\n  \"x\": 2\n}");

        let string_indent = render_chat_template(
            "{{ tools[0] | tojson(indent='\t') }}",
            &plain(),
            Some(&[json!({"x": 2})]),
            &RenderOptions::default(),
        )
        .unwrap();
        assert_eq!(string_indent, "{\n\t\"x\": 2\n}");
    }

    #[test]
    fn tojson_refuses_an_unknown_keyword_instead_of_silently_ignoring_it() {
        let error = render_chat_template(
            "{{ tools[0] | tojson(bogus=true) }}",
            &plain(),
            Some(&[json!({"z": 1, "a": 2})]),
            &RenderOptions::default(),
        )
        .expect_err("unknown tojson keyword must be refused");
        assert!(error.to_string().contains("bogus"), "{error}");
    }

    #[test]
    fn tojson_refuses_oversized_integer_indent_before_allocation() {
        // Both of these used to ask `" ".repeat(width)` for a
        // gigabyte or more. The declared width bound is checked first.
        for width in [i64::MAX, 1_000_000_000_i64] {
            let template = format!("{{{{ tools[0] | tojson(indent={width}) }}}}");
            let started = std::time::Instant::now();
            let error = render_chat_template(
                &template,
                &plain(),
                Some(&[json!({"x": 1})]),
                &RenderOptions::default(),
            )
            .expect_err("oversized indent must be refused");
            assert!(error.to_string().contains("indent"), "{width}: {error}");
            assert!(
                started.elapsed() < std::time::Duration::from_secs(2),
                "indent {width} did not fail quickly"
            );
        }
    }

    #[test]
    fn tojson_bounds_indent_string_and_separator_lengths() {
        let value = json!({"x": 1});
        let render = |template: &str| {
            render_chat_template(
                template,
                &plain(),
                Some(std::slice::from_ref(&value)),
                &RenderOptions::default(),
            )
        };

        // An integer indent at the declared width is ordinary loader output.
        let at_limit = format!("{{{{ tools[0] | tojson(indent={MAX_TOJSON_INDENT_BYTES}) }}}}");
        assert!(render(&at_limit).is_ok());
        let over_limit = format!(
            "{{{{ tools[0] | tojson(indent={}) }}}}",
            MAX_TOJSON_INDENT_BYTES + 1
        );
        let error = render(&over_limit).expect_err("indent width over the limit");
        assert!(error.to_string().contains("indent width"), "{error}");

        // A literal string indent is length-checked while it is still borrowed.
        let indent = "x".repeat(100_000);
        let template = format!("{{{{ tools[0] | tojson(indent='{indent}') }}}}");
        let started = std::time::Instant::now();
        let error = render(&template).expect_err("huge string indent");
        assert!(error.to_string().contains("indent string"), "{error}");
        assert!(
            started.elapsed() < std::time::Duration::from_secs(2),
            "huge string indent did not fail quickly"
        );

        // Both separators are bounded before either is copied.
        let separator = "s".repeat(100_000);
        let template = format!("{{{{ tools[0] | tojson(separators=['{separator}', ':']) }}}}");
        let started = std::time::Instant::now();
        let error = render(&template).expect_err("huge separator");
        assert!(error.to_string().contains("separator"), "{error}");
        assert!(
            started.elapsed() < std::time::Duration::from_secs(2),
            "huge separator did not fail quickly"
        );

        let at_limit = format!(
            "{{{{ tools[0] | tojson(separators=['{}', ':']) }}}}",
            "s".repeat(MAX_TOJSON_SEPARATOR_BYTES)
        );
        assert!(render(&at_limit).is_ok());
        let over_limit = format!(
            "{{{{ tools[0] | tojson(separators=['{}', ':']) }}}}",
            "s".repeat(MAX_TOJSON_SEPARATOR_BYTES + 1)
        );
        let error = render(&over_limit).expect_err("separator over the limit");
        assert!(error.to_string().contains("separator"), "{error}");
    }

    #[test]
    fn tojson_refuses_deeply_nested_values_quickly() {
        // Building the nested value is ordinary template work; serializing it
        // is not. The depth is checked iteratively before `to_value`, so this
        // does not recurse through the nested Rust frames.
        let depth = 1_000usize;
        let template = format!(
            "{{% set ns = namespace(x=[]) %}}{{% for i in range({depth}) %}}{{% set ns.x = [ns.x] %}}{{% endfor %}}{{{{ ns.x | tojson }}}}"
        );
        let started = std::time::Instant::now();
        let error = render_chat_template(
            &template,
            &plain(),
            Some(&[json!({"x": 1})]),
            &RenderOptions::default(),
        )
        .expect_err("deep nesting must be refused");
        assert!(error.to_string().contains("nesting"), "{error}");
        assert!(
            started.elapsed() < std::time::Duration::from_secs(5),
            "deep nesting did not fail quickly"
        );
    }

    #[test]
    fn tojson_string_escaping_matches_serde_json_and_the_ascii_pass() {
        // The formatter now escapes straight into the bounded sink instead of
        // building a quoted copy first. Keep that byte-for-byte identical to
        // serde_json plus the loader's optional ASCII pass.
        use std::fmt::Write as _;

        let mut sample: String = (0u32..0x20)
            .map(|code| char::from_u32(code).expect("control character"))
            .collect();
        sample.push_str("\"\\/<> &'~\u{7f}é天😀\u{10ffff}");

        for ensure_ascii in [false, true] {
            let formatting = JsonFormatting {
                ensure_ascii,
                ..JsonFormatting::default()
            };
            let got = format_json_value(&json!(sample), &formatting).unwrap();
            let quoted = serde_json::to_string(&sample).unwrap();
            let expected = if ensure_ascii {
                let mut expected = String::new();
                for character in quoted.chars() {
                    if character <= '\u{7e}' {
                        expected.push(character);
                    } else {
                        for unit in character.encode_utf16(&mut [0; 2]) {
                            let _ = write!(expected, "\\u{unit:04x}");
                        }
                    }
                }
                expected
            } else {
                quoted
            };
            assert_eq!(got, expected, "ensure_ascii={ensure_ascii}");
        }
    }

    #[test]
    fn json_formatter_enforces_the_render_bound_from_the_first_byte() {
        let formatting = JsonFormatting::default();
        // `"abcd"` is exactly six bytes; one more byte is refused.
        assert_eq!(
            format_json_value_with_limit(&json!("abcd"), &formatting, 6).unwrap(),
            "\"abcd\""
        );
        let error = format_json_value_with_limit(&json!("abcde"), &formatting, 6)
            .expect_err("six-byte sink cannot hold a seven-byte string");
        assert!(error.to_string().contains("render limit"), "{error}");

        // Indentation and separators are charged to the same sink, not to a
        // buffer that is checked only after the whole value exists.
        let indented = JsonFormatting {
            indent: Some("  ".into()),
            ..JsonFormatting::default()
        };
        let value = json!({"a": [1, 2]});
        let exact = format_json_value(&value, &indented).unwrap().len();
        assert!(format_json_value_with_limit(&value, &indented, exact).is_ok());
        assert!(format_json_value_with_limit(&value, &indented, exact - 1).is_err());
    }

    #[test]
    fn tojson_value_size_is_checked_before_serde_conversion() {
        // The value itself already exists; the point is that the renderer must
        // not clone it into a second unbounded `serde_json::Value` first.
        let oversized = Value::from("x".repeat(MAX_RENDER_OUTPUT_BYTES + 1));
        let started = std::time::Instant::now();
        let error = check_tojson_value_bounds(&oversized)
            .expect_err("a value over the render bound must be refused");
        assert!(error.to_string().contains("render limit"), "{error}");
        assert!(
            started.elapsed() < std::time::Duration::from_secs(2),
            "oversized value did not fail quickly"
        );

        // Bytes expand to a JSON array of decimal numbers; a 2 MiB byte string
        // is over the 8 MiB lower bound before serde_json sees it.
        let bytes = Value::from_bytes(vec![0u8; MAX_RENDER_OUTPUT_BYTES / 4]);
        let error = check_tojson_value_bounds(&bytes)
            .expect_err("oversized Bytes must be refused before serde conversion");
        assert!(error.to_string().contains("render limit"), "{error}");
        let map = Value::from_object(BytesMap {
            key: bytes,
            value: Value::from(1),
        });
        let error = check_tojson_value_bounds(&map)
            .expect_err("a Bytes map key must be charged before serde conversion");
        assert!(error.to_string().contains("render limit"), "{error}");
    }

    #[test]
    fn tojson_refuses_a_lazy_sequence_while_it_is_iterated() {
        // The value has no declared length, so the only safe rule is a running
        // element count inside the iteration loop. This must return before the
        // stack or serde_json can grow with the sequence.
        let value =
            Value::make_iterable(|| (0..(MAX_MATERIALIZED_ELEMENTS + 64)).map(|_| Value::from("")));
        let started = std::time::Instant::now();
        let error = check_tojson_value_bounds(&value)
            .expect_err("an unbounded lazy sequence must be refused");
        assert!(
            error.to_string().contains("materialization limit"),
            "{error}"
        );
        assert!(
            started.elapsed() < std::time::Duration::from_secs(5),
            "lazy sequence did not fail quickly"
        );
    }

    #[test]
    fn family_detection_is_exact() {
        let qwen = "<|im_start|>assistant\n<function=example_function_name>";
        let glm = "[gMASK]<sop><|assistant|><arg_key>";
        assert_eq!(ChatFamily::detect(qwen), Some(ChatFamily::Qwen38));
        assert_eq!(ChatFamily::detect(glm), Some(ChatFamily::Glm53));
        assert_eq!(
            ChatFamily::detect("<function=example_function_name>"),
            Some(ChatFamily::Qwen38)
        );
        assert_eq!(
            ChatFamily::detect("[gMASK]<sop><arg_key>"),
            Some(ChatFamily::Glm53)
        );
        assert_eq!(
            ChatFamily::detect("<｜Assistant｜>"),
            Some(ChatFamily::DeepSeekV41)
        );
        assert_eq!(
            ChatFamily::detect("<|DSML|tool_calls>"),
            Some(ChatFamily::DeepSeekV41)
        );
        // Half a signature is not a match.
        assert_eq!(ChatFamily::detect("[gMASK]<sop>"), None);
        assert_eq!(ChatFamily::detect("<arg_key>"), None);
        // An arbitrary template is unknown rather than guessed at.
        assert_eq!(ChatFamily::detect("{{ messages }}"), None);
        assert_eq!(ChatFamily::detect(""), None);
        // Qwen and GLM never classify as each other.
        assert_ne!(ChatFamily::detect(qwen), Some(ChatFamily::Glm53));
        assert_ne!(ChatFamily::detect(glm), Some(ChatFamily::Qwen38));
    }

    #[test]
    fn python_float_goldens_match_byte_for_byte() {
        // Generated by CPython 3.11: `json.dumps(v)` has the same float text as
        // `repr(v)` and Jinja's `tojson` (allow_nan defaults to true).
        let goldens: &[(f64, &str)] = &[
            (1e300, "1e+300"),
            (1e-7, "1e-07"),
            (1e20, "1e+20"),
            (1.0, "1.0"),
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (1e-4, "0.0001"),
            (1e-5, "1e-05"),
            (1e-6, "1e-06"),
            (1.5e-5, "1.5e-05"),
            (std::f64::consts::PI, "3.141592653589793"),
            (0.1, "0.1"),
            (1.2345678901234567, "1.2345678901234567"),
            (1.234e16, "1.234e+16"),
            (1234567890123456.0, "1234567890123456.0"),
            (9007199254740992.0, "9007199254740992.0"),
            (5e-324, "5e-324"),
            (1.7976931348623157e308, "1.7976931348623157e+308"),
            (2.2250738585072014e-308, "2.2250738585072014e-308"),
            // The exact binary value is...39.25. CPython's
            // shortest tie break chooses the even final digit, not Rust
            // Debug's upward `.3`.
            (f64::from_bits(0x43119a71d3277dad), "1238722067160939.2"),
        ];
        for (value, expected) in goldens {
            let formatting = JsonFormatting {
                ensure_ascii: true,
                ..JsonFormatting::default()
            };
            assert_eq!(
                format_json_value(&json!(value), &formatting).unwrap(),
                *expected,
                "{value:?}"
            );
        }
        // Python's json.dumps(allow_nan=True) spelling, not a panic or a
        // non-JSON token.
        assert_eq!(python_float_repr(f64::NAN), "NaN");
        assert_eq!(python_float_repr(f64::INFINITY), "Infinity");
        assert_eq!(python_float_repr(f64::NEG_INFINITY), "-Infinity");
    }

    #[test]
    fn python_float_broad_and_targeted_goldens_have_zero_mismatches() {
        use std::io::Read;

        // Generated once by CPython (see fixtures/float-goldens/generate.py). The
        // renderer reads the checked-in goldens; it never invokes Python.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/float-goldens/python-float-goldens.tsv.gz");
        let mut text = String::new();
        flate2::read::GzDecoder::new(
            std::fs::File::open(&path)
                .unwrap_or_else(|error| panic!("open {}: {error}", path.display())),
        )
        .read_to_string(&mut text)
        .expect("gunzip float goldens");

        let mut broad = 0usize;
        let mut targeted = 0usize;
        let mut extra = 0usize;
        let mut mismatches = Vec::new();
        for (line_number, line) in text.lines().enumerate() {
            let mut parts = line.split('\t');
            let tag = parts.next().expect("tag");
            let bits = parts.next().expect("bits");
            let expected = parts.next().expect("repr");
            assert!(
                parts.next().is_none(),
                "line {}: extra column",
                line_number + 1
            );
            match tag {
                "broad" => broad += 1,
                "targeted" => targeted += 1,
                "extra" => extra += 1,
                other => panic!("line {}: unknown tag {other:?}", line_number + 1),
            }
            let bits = u64::from_str_radix(bits, 16)
                .unwrap_or_else(|error| panic!("line {}: bits: {error}", line_number + 1));
            let value = f64::from_bits(bits);
            let observed = python_float_repr(value);
            if observed != expected {
                mismatches.push(format!("{tag} {bits:016x}: {observed:?} != {expected:?}"));
            }
        }

        assert_eq!(broad, 15_028, "broad suite");
        assert_eq!(targeted, 105_530, "targeted .25/.75/.5 suite");
        assert!(extra >= 22, "notation and exact-bit controls: {extra}");
        assert!(
            mismatches.is_empty(),
            "{} CPython float mismatches (first 8): {:#?}",
            mismatches.len(),
            &mismatches[..mismatches.len().min(8)]
        );

        let exact = f64::from_bits(0x43119a71d3277dad);
        assert_eq!(exact.to_bits(), 0x43119a71d3277dad);
        assert_eq!(exact.fract(), 0.25);
        assert_eq!(python_float_repr(exact), "1238722067160939.2");
    }

    #[derive(Debug)]
    struct BytesMap {
        key: Value,
        value: Value,
    }

    impl minijinja::value::Object for BytesMap {
        fn repr(self: &std::sync::Arc<Self>) -> minijinja::value::ObjectRepr {
            minijinja::value::ObjectRepr::Map
        }

        fn get_value(self: &std::sync::Arc<Self>, key: &Value) -> Option<Value> {
            (key == &self.key).then(|| self.value.clone())
        }

        fn enumerate(self: &std::sync::Arc<Self>) -> minijinja::value::Enumerator {
            minijinja::value::Enumerator::Iter(Box::new(std::iter::once(self.key.clone())))
        }

        fn enumerator_len(self: &std::sync::Arc<Self>) -> Option<usize> {
            Some(1)
        }
    }

    #[test]
    fn content_budget_charges_bytes_in_sequences_and_map_keys() {
        // A printable root byte string uses its lossy-UTF-8 Display length, not
        // the Debug spelling used for nested Bytes.
        let printable = Value::from_bytes(vec![b'x'; MAX_RENDER_OUTPUT_BYTES / 2]);
        assert!(
            check_value_content_bounds(&printable, StringifyMode::Display, "bytes").is_ok(),
            "a printable root byte string under the render bound must be accepted"
        );
        let root = Value::from_bytes(vec![b'x'; MAX_RENDER_OUTPUT_BYTES + 1]);
        let error = check_value_content_bounds(&root, StringifyMode::Display, "bytes")
            .expect_err("a root byte string over the Display budget must be refused");
        assert!(
            error.to_string().contains("stringification limit"),
            "root Bytes: {error}"
        );

        // `Display` of a root byte string is lossy UTF-8, but `pprint` uses
        // `{:#?}` and pays the escaped Debug length at the root too.
        let control = Value::from_bytes(vec![0u8; MAX_RENDER_OUTPUT_BYTES / 4]);
        check_value_content_bounds(&control, StringifyMode::Display, "bytes")
            .expect("a 2 MiB NUL byte string has a 2 MiB lossy Display");
        let error = check_value_content_bounds(&control, StringifyMode::Pretty, "bytes")
            .expect_err("pprint must charge the root Bytes escaped length");
        assert!(
            error.to_string().contains("stringification limit"),
            "root Bytes pprint: {error}"
        );

        let bytes = Value::from_bytes(vec![0u8; MAX_RENDER_OUTPUT_BYTES / 4]);
        let nested = Value::from(vec![bytes.clone()]);
        let error = check_value_content_bounds(&nested, StringifyMode::Display, "bytes")
            .expect_err("nested Bytes must be charged by their Debug length");
        assert!(
            error.to_string().contains("stringification limit"),
            "nested Bytes: {error}"
        );

        let map = Value::from_object(BytesMap {
            key: bytes,
            value: Value::from(1),
        });
        let error = check_value_content_bounds(&map, StringifyMode::Display, "bytes")
            .expect_err("a Bytes map key must be charged by its Debug length");
        assert!(
            error.to_string().contains("stringification limit"),
            "Bytes map key: {error}"
        );

        // Printable bytes render one byte per input byte. A 2 MiB
        // printable key is a valid one-entry map (2,097,160 Display bytes),
        // not an 8 MiB Debug worst case.
        let printable_key = Value::from_bytes(vec![b'x'; 2 * 1024 * 1024]);
        let printable_map = Value::from_object(BytesMap {
            key: printable_key.clone(),
            value: Value::from(1),
        });
        let actual = format!("{printable_map}");
        assert_eq!(actual.len(), 2_097_160);
        assert_eq!(
            debug_bytes_len(&printable_key),
            Some(2 * 1024 * 1024 + 3),
            "nested printable Bytes are charged their actual escape_ascii length"
        );
        check_value_content_bounds(&printable_map, StringifyMode::Display, "bytes")
            .expect("a printable Bytes map key under the render bound must be accepted");

        // The installed `string` filter uses `ContentBudget` and `state.format`;
        // its output for the accepted value stays byte-identical to Display.
        let env = environment();
        let rendered = env
            .render_str(
                "{{ value | string }}",
                minijinja::context! { value => printable_map },
            )
            .expect("the installed string filter must accept the printable map");
        assert_eq!(rendered, actual);
    }

    #[test]
    fn debug_bytes_len_matches_the_actual_escape_ascii_spelling() {
        for raw in [
            b"printable ascii".to_vec(),
            (0..=255).collect::<Vec<u8>>(),
            b"\"'\\\t\n\r\x7f\x80".to_vec(),
            vec![b'x'; 2 * 1024 * 1024],
        ] {
            let value = Value::from_bytes(raw);
            assert_eq!(
                debug_bytes_len(&value),
                Some(format!("{value:?}").len()),
                "debug_bytes_len must equal the actual Debug spelling"
            );
        }
    }

    #[test]
    fn hostile_templates_are_resource_bounded() {
        let nested =
            "{% for i in range(100000) %}{% for j in range(100000) %}x{% endfor %}{% endfor %}";
        let compiled = JinjaChatTemplate::compile(nested).expect("the loop template compiles");
        let started = std::time::Instant::now();
        let error = compiled
            .render(&plain(), None, &RenderOptions::default())
            .expect_err("the nested loop must exhaust fuel");
        assert!(
            error.to_string().contains("fuel"),
            "typed resource refusal: {error}"
        );
        assert!(
            started.elapsed() < std::time::Duration::from_secs(5),
            "the fuel bound must fail quickly"
        );

        let oversized = "x".repeat(MAX_TEMPLATE_BYTES + 1);
        let error = match JinjaChatTemplate::compile(&oversized) {
            Ok(_) => panic!("template size bound"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("template source"), "{error}");

        let mut writer = LimitedOutput::new(4);
        assert!(std::io::Write::write_all(&mut writer, b"abcdef").is_err());
        assert!(writer.exceeded);
    }
}
