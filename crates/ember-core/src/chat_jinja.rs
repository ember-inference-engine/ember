//! Embedded Jinja-compatible execution of a package's own chat template.
//!
//! The template is the publisher's own source, executed by the embedded
//! minijinja engine with the small set of Python-isms the shipped Qwen and GLM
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

use std::borrow::Cow;
use std::fmt::Write as _;
use std::sync::Mutex;

use minijinja::value::{ArgType, Kwargs, Rest, Value, ValueKind};
use minijinja::{Environment, Error as MjError, ErrorKind, State};
use serde_json::Value as Json;

use crate::chat::{Message, RenderOptions};
use crate::{Error, Result};

mod context;
pub use context::EncodedToolsKey;
use context::*;
pub(crate) use context::{
    encode_serving_tools_key, match_serving_tools_key, serving_tools_quick_sig,
};
#[rustfmt::skip]
mod filters;
use filters::*;
mod incremental;
mod raw_cache;
pub use raw_cache::{ExactPlainTokenized, JinjaRawLookup, JinjaRawPrefixHit, JinjaRenderHandle};
mod render_cache;
use render_cache::*;

/// Shared output of a Jinja chat render, avoiding full-prompt `String` copies
/// between `JinjaChatTemplate`'s render cache and downstream tokenization
/// caches, plus optional byte-prefix provenance when incremental resume spliced
/// `rendered[..prefix_bytes]` verbatim from a parent render.
pub struct JinjaSharedRender {
    pub rendered: std::sync::Arc<String>,
    pub handle: Option<JinjaRenderHandle>,
    pub proven_prefix: Option<(std::sync::Arc<String>, usize)>,
}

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
/// Per-render instruction budget. The shipped Qwen/GLM templates use a few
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
    incremental: Option<incremental::IncrementalPlan>,
    tools_cache: Mutex<ToolsValueCache>,
    render_cache: Mutex<RenderOutputCache>,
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
        let incremental =
            incremental::IncrementalPlan::analyze(source).filter(|plan| plan.install(&mut env));
        Ok(JinjaChatTemplate {
            env,
            family: ChatFamily::detect(source),
            incremental,
            tools_cache: Mutex::new(ToolsValueCache::new()),
            render_cache: Mutex::new(RenderOutputCache::new()),
        })
    }

    /// Render the template for one request.
    pub fn render(
        &self,
        messages: &[Message],
        tools: Option<&[Json]>,
        opts: &RenderOptions,
    ) -> Result<String> {
        self.render_with_raw_args(messages, None, tools, opts)
            .map(|(rendered, _)| rendered)
    }

    /// Match raw request JSON messages directly against the template's render
    /// cache before full `Message` conversion and tool-argument JSON parsing.
    #[must_use]
    pub fn lookup_raw(
        &self,
        raw_messages: &[Json],
        tools: Option<&[Json]>,
        opts: &RenderOptions,
        cache_id: u64,
    ) -> JinjaRawLookup {
        raw_cache::lookup_raw(&self.render_cache, raw_messages, tools, opts, cache_id)
    }

    /// Render a conversation continuing a verified [`JinjaRawPrefixHit`] by
    /// constructing only `suffix_messages` and reusing the cached prefix
    /// `Value` nodes via O(1) refcount clones.
    pub fn render_with_raw_prefix(
        &self,
        hit: &JinjaRawPrefixHit,
        suffix_messages: &[Message],
        suffix_raw_args: Vec<Vec<Option<Box<str>>>>,
        tools: Option<&[Json]>,
        opts: &RenderOptions,
    ) -> Result<(String, Option<JinjaRenderHandle>)> {
        let out =
            self.render_with_raw_prefix_shared(hit, suffix_messages, suffix_raw_args, tools, opts)?;
        let rendered = std::sync::Arc::try_unwrap(out.rendered).unwrap_or_else(|a| (*a).clone());
        Ok((rendered, out.handle))
    }

    /// Zero-copy shared variant of [`Self::render_with_raw_prefix`] returning
    /// the cached `Arc<String>` directly plus optional `(parent_rendered,
    /// prefix_bytes)` provenance when incremental resume spliced the leading
    /// bytes verbatim from the parent render.
    pub fn render_with_raw_prefix_shared(
        &self,
        hit: &JinjaRawPrefixHit,
        suffix_messages: &[Message],
        suffix_raw_args: Vec<Vec<Option<Box<str>>>>,
        tools: Option<&[Json]>,
        opts: &RenderOptions,
    ) -> Result<JinjaSharedRender> {
        let prefix_len = hit.prefix_len;
        let prefix_msgs = &hit.entry.msgs[..prefix_len];
        let (msgs_fp, msg_fps) =
            raw_cache::extend_fingerprints(&hit.entry.msg_fps[..prefix_len], suffix_messages);
        let est_cap = hit
            .entry
            .rendered
            .len()
            .saturating_add(estimate_render_capacity(suffix_messages, None))
            .min(MAX_RENDER_OUTPUT_BYTES);
        let parent_entry = if hit.replace_parent {
            Some(std::sync::Arc::clone(&hit.entry))
        } else {
            None
        };
        self.render_from_parts(
            prefix_msgs,
            Some(&hit.entry),
            suffix_messages,
            Some(suffix_raw_args),
            msgs_fp,
            msg_fps,
            tools,
            hit.tools_verified,
            hit.verified_tools.clone(),
            opts,
            est_cap,
            parent_entry,
        )
    }

    /// Render the template from converted `messages`, optionally recording each
    /// message's raw JSON tool-argument strings so subsequent turns can match
    /// directly via [`Self::lookup_raw`], and returning a handle to attach
    /// finalized plain tokenization.
    pub fn render_with_raw_args(
        &self,
        messages: &[Message],
        raw_args: Option<Vec<Vec<Option<Box<str>>>>>,
        tools: Option<&[Json]>,
        opts: &RenderOptions,
    ) -> Result<(String, Option<JinjaRenderHandle>)> {
        let out = self.render_with_raw_args_shared(messages, raw_args, tools, opts)?;
        let rendered = std::sync::Arc::try_unwrap(out.rendered).unwrap_or_else(|a| (*a).clone());
        Ok((rendered, out.handle))
    }

    /// Zero-copy shared variant of [`Self::render_with_raw_args`] returning the
    /// cached `Arc<String>` directly plus optional incremental-resume prefix
    /// provenance.
    pub fn render_with_raw_args_shared(
        &self,
        messages: &[Message],
        raw_args: Option<Vec<Vec<Option<Box<str>>>>>,
        tools: Option<&[Json]>,
        opts: &RenderOptions,
    ) -> Result<JinjaSharedRender> {
        let (msgs_fp, msg_fps, prefix_entry, prefix_len, replace_parent) =
            match RenderOutputCache::lookup(&self.render_cache, messages, tools, opts) {
                RenderCacheLookup::Exact(entry) => {
                    let rendered = std::sync::Arc::clone(&entry.rendered);
                    return Ok(JinjaSharedRender {
                        rendered,
                        handle: Some(JinjaRenderHandle(entry)),
                        proven_prefix: None,
                    });
                }
                RenderCacheLookup::Miss {
                    msgs_fp,
                    msg_fps,
                    prefix_entry,
                    prefix_len,
                    replace_parent,
                } => (msgs_fp, msg_fps, prefix_entry, prefix_len, replace_parent),
            };
        let suffix_raw_args = raw_args.map(|mut all| {
            if prefix_len <= all.len() {
                all.split_off(prefix_len)
            } else {
                Vec::new()
            }
        });
        let prefix_msgs = RenderCacheLookup::prefix_slice(&prefix_entry, prefix_len);
        let est_cap = estimate_render_capacity(messages, tools);
        let parent_entry = if replace_parent {
            prefix_entry.clone()
        } else {
            None
        };
        self.render_from_parts(
            prefix_msgs,
            prefix_entry.as_ref(),
            &messages[prefix_len..],
            suffix_raw_args,
            msgs_fp,
            msg_fps,
            tools,
            false,
            None,
            opts,
            est_cap,
            parent_entry,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_from_parts(
        &self,
        prefix_msgs: &[std::sync::Arc<CachedMsg>],
        prefix_entry: Option<&std::sync::Arc<RenderCacheEntry>>,
        suffix_messages: &[Message],
        suffix_raw_args: Option<Vec<Vec<Option<Box<str>>>>>,
        msgs_fp: u64,
        msg_fps: Box<[u64]>,
        tools: Option<&[Json]>,
        tools_verified: bool,
        verified_tools: Option<(u64, std::sync::Arc<[u8]>)>,
        opts: &RenderOptions,
        est_cap: usize,
        parent_entry: Option<std::sync::Arc<RenderCacheEntry>>,
    ) -> Result<JinjaSharedRender> {
        let suffix_tool_args = validate_tool_arguments(suffix_messages)?;
        let (cached_tools, tools_hash, tools_encoded) = if let (true, Some(parent)) =
            (tools_verified, prefix_entry)
        {
            match (
                tools,
                parent.tools_value.as_ref(),
                parent.tools_encoded.as_ref(),
            ) {
                (None, None, None) => (None, 0u64, None),
                (Some(_), Some(val), Some(parent_enc)) => {
                    let (h, enc) = verified_tools
                        .unwrap_or_else(|| (parent.tools_hash, std::sync::Arc::clone(parent_enc)));
                    (Some(val.clone()), h, Some(enc))
                }
                (Some(t), _, _) => {
                    let (val, enc) = ToolsValueCache::get_or_build_with_key(&self.tools_cache, t);
                    let (h, b) = enc.map_or((0u64, None), |(h, b)| (h, Some(b)));
                    (Some(val), h, b)
                }
                (None, _, _) => (None, 0u64, None),
            }
        } else {
            match tools {
                Some(t) => {
                    let (val, enc) = ToolsValueCache::get_or_build_with_key(&self.tools_cache, t);
                    let (h, b) = enc.map_or((0u64, None), |(h, b)| (h, Some(b)));
                    (Some(val), h, b)
                }
                None => (None, 0u64, None),
            }
        };
        let (msgs_arc, msgs_charge) = build_msgs_arc_with_prefix_and_raw(
            prefix_msgs,
            suffix_messages,
            suffix_raw_args,
            &suffix_tool_args,
        );

        let tools_cacheable = tools.is_none() || tools_encoded.is_some();
        let resumed = if tools_cacheable {
            if let (Some(plan), Some(parent)) = (&self.incremental, prefix_entry) {
                let same_tools = tools_verified
                    || same_tools_encoded(
                        parent.tools_hash,
                        &parent.tools_encoded,
                        tools_hash,
                        &tools_encoded,
                    );
                if same_tools
                    && parent.opts.matches(opts)
                    && prefix_msgs.len() == parent.msgs.len()
                    && !suffix_messages.is_empty()
                {
                    if let Some(parent_inc) = parent.incremental.as_ref() {
                        plan.try_resume(
                            &self.env,
                            &parent.rendered,
                            parent_inc,
                            prefix_msgs.len(),
                            &msgs_arc,
                            suffix_messages,
                            cached_tools.clone(),
                            opts,
                            self.family,
                        )
                        .map(|(rendered, inc_data, prefix_end_byte)| {
                            let proven = (prefix_end_byte > 0).then(|| {
                                (std::sync::Arc::clone(&parent.rendered), prefix_end_byte)
                            });
                            (rendered, inc_data, proven)
                        })
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let (rendered_str, inc_data, proven_prefix) = match resumed {
            Some(triple) => triple,
            None => {
                let context = build_render_context_for_msgs(
                    &msgs_arc,
                    cached_tools.clone(),
                    opts,
                    self.family,
                );
                let tracked = if tools_cacheable {
                    if let Some(plan) = &self.incremental {
                        plan.render_tracked(&self.env, context.clone(), msgs_arc.len(), est_cap)
                            .ok()
                    } else {
                        None
                    }
                } else {
                    None
                };
                match tracked {
                    Some((rendered, inc)) => (rendered, inc, None),
                    None => {
                        let template = self
                            .env
                            .get_template("chat")
                            .map_err(|e| Error::Container(format!("chat template: {e}")))?;
                        let mut output =
                            LimitedOutput::with_capacity(est_cap, MAX_RENDER_OUTPUT_BYTES);
                        let result = template.render_captured_to(context, &mut output);
                        if output.exceeded {
                            return Err(Error::Container(format!(
                                "chat template: rendered output exceeds the {MAX_RENDER_OUTPUT_BYTES}-byte limit"
                            )));
                        }
                        result.map_err(render_error)?;
                        let rendered = String::from_utf8(output.bytes).map_err(|error| {
                            Error::Container(format!(
                                "chat template: rendered output is not UTF-8: {error}"
                            ))
                        })?;
                        (rendered, None, None)
                    }
                }
            }
        };

        let mut rendered = std::sync::Arc::new(rendered_str);
        let handle = if tools_cacheable {
            RenderOutputCache::store(
                &self.render_cache,
                msgs_fp,
                msg_fps,
                msgs_arc,
                msgs_charge,
                tools_hash,
                tools_encoded,
                cached_tools,
                opts,
                std::sync::Arc::clone(&rendered),
                inc_data,
                parent_entry,
            )
            .map(|entry| {
                // Share the exact `Arc<String>` retained by the cache (even
                // when deduplicated against a concurrent render of this turn).
                rendered = std::sync::Arc::clone(&entry.rendered);
                JinjaRenderHandle(entry)
            })
        } else {
            None
        };
        Ok(JinjaSharedRender {
            rendered,
            handle,
            proven_prefix,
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
    written: Option<std::rc::Rc<std::cell::Cell<usize>>>,
}

impl LimitedOutput {
    #[cfg(test)]
    fn new(limit: usize) -> Self {
        Self {
            bytes: Vec::new(),
            limit,
            exceeded: false,
            written: None,
        }
    }

    fn with_capacity(capacity: usize, limit: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(capacity.min(limit)),
            limit,
            exceeded: false,
            written: None,
        }
    }

    fn with_capacity_and_counter(
        capacity: usize,
        limit: usize,
        written: std::rc::Rc<std::cell::Cell<usize>>,
    ) -> Self {
        Self {
            bytes: Vec::with_capacity(capacity.min(limit)),
            limit,
            exceeded: false,
            written: Some(written),
        }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.limit.saturating_sub(self.bytes.len())
    }

    #[inline]
    fn write_byte(&mut self, byte: u8) -> std::result::Result<(), MjError> {
        if self.bytes.len() >= self.limit {
            self.exceeded = true;
            return Err(self.limit_error());
        }
        self.bytes.push(byte);
        Ok(())
    }

    #[inline]
    fn write_bytes(&mut self, bytes: &[u8]) -> std::result::Result<(), MjError> {
        let next = self.bytes.len().saturating_add(bytes.len());
        if next > self.limit {
            self.exceeded = true;
            return Err(self.limit_error());
        }
        self.bytes.extend_from_slice(bytes);
        Ok(())
    }

    #[inline]
    fn write_str(&mut self, text: &str) -> std::result::Result<(), MjError> {
        self.write_bytes(text.as_bytes())
    }

    #[cold]
    fn limit_error(&self) -> MjError {
        json_limit_error(self.limit)
    }
}

#[cold]
fn json_limit_error(limit: usize) -> MjError {
    tojson_error(format!(
        "tojson: serialized value exceeds the {limit}-byte render limit"
    ))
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
        if let Some(ref written) = self.written {
            written.set(self.bytes.len());
        }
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
        // Zero-allocation fast paths for cached containers, scalars, and strings.
        if mode == StringifyMode::Display {
            if let Some(bounds) = cached_display_bounds(value) {
                if bounds.max_rel_depth <= MAX_VALUE_NESTING
                    && self.elements.saturating_add(bounds.elements) <= MAX_VALUE_ELEMENTS
                    && self.used.saturating_add(bounds.bytes) <= self.limit
                {
                    self.used += bounds.bytes;
                    self.elements += bounds.elements;
                    return Ok(());
                }
            }
        }
        match value.kind() {
            ValueKind::String => {
                let text = value.as_str().unwrap_or_default();
                return self.charge_string(text, mode == StringifyMode::Pretty, filter);
            }
            ValueKind::Bytes => {
                let amount = if mode == StringifyMode::Pretty {
                    debug_bytes_len(value)
                } else {
                    display_bytes_len(value)
                }
                .ok_or_else(|| {
                    filter_resource_error(filter, "byte-string length overflowed the byte budget")
                })?;
                return self.charge(amount, filter);
            }
            ValueKind::Seq | ValueKind::Iterable | ValueKind::Map => {}
            _ => return self.charge(32, filter),
        }
        let mut stack: Vec<(Value, usize, bool)> = Vec::new();
        let mut current = Some((value.clone(), 0usize, true));
        while let Some((value, depth, is_root)) = current.take().or_else(|| stack.pop()) {
            if depth > MAX_VALUE_NESTING {
                return Err(filter_resource_error(
                    filter,
                    format!(
                        "value nesting is deeper than the {MAX_VALUE_NESTING}-level stringification limit"
                    ),
                ));
            }
            if mode == StringifyMode::Display {
                if let Some(bounds) = cached_display_bounds(&value) {
                    if depth.saturating_add(bounds.max_rel_depth) <= MAX_VALUE_NESTING
                        && self.elements.saturating_add(bounds.elements) <= MAX_VALUE_ELEMENTS
                        && self.used.saturating_add(bounds.bytes) <= self.limit
                    {
                        self.used += bounds.bytes;
                        self.elements += bounds.elements;
                        continue;
                    }
                }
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
                    let mut charge_pair = |key: Value,
                                           item: Value,
                                           stack: &mut Vec<(Value, usize, bool)>|
                     -> std::result::Result<(), MjError> {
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
                                stack.push((key, depth + 1, false));
                            }
                            _ => self.charge(32, filter)?,
                        }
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
                        Ok(())
                    };
                    if let Some(map) = value.downcast_object_ref::<JsonMapObj>() {
                        for (key, item) in &map.entries {
                            charge_pair(key.clone(), item.clone(), &mut stack)?;
                        }
                    } else if let Some(map) = value.downcast_object_ref::<CachedJsonMap>() {
                        for (key, item) in &map.entries {
                            charge_pair(key.clone(), item.clone(), &mut stack)?;
                        }
                    } else if let Some(pairs) = value.as_object().and_then(|o| o.try_iter_pairs()) {
                        for (key, item) in pairs {
                            charge_pair(key, item, &mut stack)?;
                        }
                    } else {
                        for key in value
                            .try_iter()
                            .map_err(|error| filter_resource_error(filter, error))?
                        {
                            let item = value
                                .get_item(&key)
                                .map_err(|error| filter_resource_error(filter, error))?;
                            charge_pair(key, item, &mut stack)?;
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
/// backslashes; `char::escape_debug` is the same escape spelling. Counting via
/// a direct ASCII byte fast path matches `char::escape_debug` byte-for-byte
/// while avoiding per-character iterator overhead on printable ASCII text.
fn debug_string_len(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut total = 2usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if (0x20..=0x7e).contains(&b) {
            let add = if matches!(b, b'"' | b'\\' | b'\'') {
                2usize
            } else {
                1usize
            };
            total = total.checked_add(add)?;
            i += 1;
        } else if matches!(b, b'\t' | b'\r' | b'\n') {
            total = total.checked_add(2)?;
            i += 1;
        } else if b == 0 {
            // `'\0'.escape_debug()` is `\0` (2 bytes).
            total = total.checked_add(2)?;
            i += 1;
        } else if b < 0x80 {
            // Remaining ASCII C0/DEL control bytes escape as `\u{x}` or `\u{xx}`.
            let add = if b < 0x10 { 5usize } else { 6usize };
            total = total.checked_add(add)?;
            i += 1;
        } else {
            let ch = text[i..].chars().next().expect("valid UTF-8 boundary");
            for escaped in ch.escape_debug() {
                total = total.checked_add(escaped.len_utf8())?;
            }
            i += ch.len_utf8();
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
fn tojson(value: Value, args: Rest<Value>) -> std::result::Result<Value, MjError> {
    if args.0.is_empty() {
        if let Some(cached) = cached_default_tojson(&value) {
            return Ok(cached);
        }
        return format_mj_value_to_value(&value, &DEFAULT_JSON_FMT, MAX_RENDER_OUTPUT_BYTES);
    }
    if args.0.len() != 1 {
        return Err(MjError::new(
            ErrorKind::TooManyArguments,
            "too many arguments",
        ));
    }
    let kwargs = Kwargs::from_value(Some(&args.0[0]))
        .map_err(|_| MjError::new(ErrorKind::TooManyArguments, "too many arguments"))?;
    // Fast path for `tojson(ensure_ascii=False)` (hot in GLM 5.3's tool block
    // and tool-call arguments): when the sole kwarg is `ensure_ascii` set to
    // `false` or `None`, the format is identical to `DEFAULT_JSON_FMT`.
    if args.0[0].len() == Some(1) {
        static ENSURE_ASCII_KEY: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
        let key = ENSURE_ASCII_KEY.get_or_init(|| Value::from("ensure_ascii"));
        if let Some(ea) = args.0[0].as_object().and_then(|o| o.get_value(key)) {
            if (ea.kind() == ValueKind::Bool && !ea.is_true()) || ea.kind() == ValueKind::None {
                if let Some(cached) = cached_default_tojson(&value) {
                    return Ok(cached);
                }
                return format_mj_value_to_value(
                    &value,
                    &DEFAULT_JSON_FMT,
                    MAX_RENDER_OUTPUT_BYTES,
                );
            }
        }
    }
    let mut has_indent = false;
    let mut has_separators = false;
    let mut has_ensure_ascii = false;
    let mut has_sort_keys = false;
    let mut seen_str_keys = 0usize;
    for key in kwargs.args() {
        seen_str_keys += 1;
        match key {
            "indent" => has_indent = true,
            "separators" => has_separators = true,
            "ensure_ascii" => has_ensure_ascii = true,
            "sort_keys" => has_sort_keys = true,
            other => {
                return Err(MjError::new(
                    ErrorKind::TooManyArguments,
                    format!("unknown keyword argument '{other}'"),
                ));
            }
        }
    }
    if args.0[0].len().is_some_and(|total| total != seen_str_keys) {
        return Err(MjError::new(
            ErrorKind::InvalidOperation,
            "non string keys passed to kwargs",
        ));
    }
    let indent = if has_indent {
        match kwargs.peek::<Option<Value>>("indent")? {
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
        }
    } else {
        None
    };
    let separators = if has_separators {
        tojson_separators(&kwargs)?
    } else {
        None
    };
    let ensure_ascii = if has_ensure_ascii {
        kwargs
            .peek::<Option<bool>>("ensure_ascii")?
            .unwrap_or(false)
    } else {
        false
    };
    let sort_keys = if has_sort_keys {
        kwargs.peek::<Option<bool>>("sort_keys")?.unwrap_or(false)
    } else {
        false
    };
    let (item_separator, key_separator): (&str, &str) = match separators.as_ref() {
        Some((item, key)) => (item.as_str(), key.as_str()),
        None => (if indent.is_some() { "," } else { ", " }, ": "),
    };
    if !ensure_ascii
        && !sort_keys
        && indent.is_none()
        && item_separator == ", "
        && key_separator == ": "
    {
        if let Some(cached) = cached_default_tojson(&value) {
            return Ok(cached);
        }
    }
    let fmt = JsonFmt {
        ensure_ascii,
        indent: indent.as_deref(),
        item_separator,
        key_separator,
        sort_keys,
    };
    format_mj_value_to_value(&value, &fmt, MAX_RENDER_OUTPUT_BYTES)
}

fn tojson_error(message: impl Into<String>) -> MjError {
    MjError::new(ErrorKind::InvalidOperation, message.into())
}

/// Read `separators` without deserializing (and therefore copying) the strings
/// first. Lengths are checked against [`MAX_TOJSON_SEPARATOR_BYTES`] while the
/// template value still owns the bytes.
fn tojson_separators(kwargs: &Kwargs) -> std::result::Result<Option<(String, String)>, MjError> {
    let Some(value) = kwargs.peek::<Option<Value>>("separators")? else {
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
#[cfg(test)]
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
#[cfg(test)]
struct JsonFormatting {
    ensure_ascii: bool,
    indent: Option<String>,
    item_separator: String,
    key_separator: String,
    sort_keys: bool,
}

#[cfg(test)]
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

/// Borrowed view of [`JsonFormatting`] used inside hot streaming formatters so
/// default `tojson` calls avoid allocating separator strings.
struct JsonFmt<'a> {
    ensure_ascii: bool,
    indent: Option<&'a str>,
    item_separator: &'a str,
    key_separator: &'a str,
    sort_keys: bool,
}

const DEFAULT_JSON_FMT: JsonFmt<'static> = JsonFmt {
    ensure_ascii: false,
    indent: None,
    item_separator: ", ",
    key_separator: ": ",
    sort_keys: false,
};

#[cfg(test)]
impl JsonFormatting {
    fn as_fmt(&self) -> JsonFmt<'_> {
        JsonFmt {
            ensure_ascii: self.ensure_ascii,
            indent: self.indent.as_deref(),
            item_separator: &self.item_separator,
            key_separator: &self.key_separator,
            sort_keys: self.sort_keys,
        }
    }
}

/// `json.dumps` with the loader's escaping, separators and object order.
///
/// The result is written through a byte-bounded sink from the first byte, so
/// indentation, separators, strings and nested values all count against
/// [`MAX_RENDER_OUTPUT_BYTES`] while they are produced.
#[cfg(test)]
fn format_json_value(
    value: &Json,
    formatting: &JsonFormatting,
) -> std::result::Result<String, MjError> {
    format_json_value_with_limit(value, formatting, MAX_RENDER_OUTPUT_BYTES)
}

/// JSON writers only append whole UTF-8 fragments. The VM owns its output;
/// DSML appends to an existing prompt with a fresh byte limit per document.
trait JsonSink {
    fn write_str(&mut self, text: &str) -> std::result::Result<(), MjError>;
}

impl JsonSink for LimitedOutput {
    #[inline]
    fn write_str(&mut self, text: &str) -> std::result::Result<(), MjError> {
        LimitedOutput::write_str(self, text)
    }
}

struct PromptDocument<'a> {
    text: &'a mut String,
    end: usize,
}

impl PromptDocument<'_> {
    #[inline]
    fn write_json_str_fast(&mut self, s: &str) -> std::result::Result<(), MjError> {
        let bytes = s.as_bytes();
        let first_esc = find_next_json_escape(bytes, 0);
        if first_esc == bytes.len() {
            let need = bytes.len().saturating_add(2);
            if need > self.end - self.text.len() {
                return Err(json_limit_error(MAX_RENDER_OUTPUT_BYTES));
            }
            self.text.reserve(need);
            self.text.push('"');
            self.text.push_str(s);
            self.text.push('"');
            return Ok(());
        }
        self.write_str("\"")?;
        let mut run_start = 0usize;
        let mut i = first_esc;
        while i < bytes.len() {
            if run_start < i {
                self.write_str(&s[run_start..i])?;
            }
            let b = bytes[i];
            let esc = JSON_ESCAPE_LUT[b as usize];
            if esc == 1 {
                write_u16_escape(u16::from(b), self)?;
            } else {
                self.write_str(short_json_escape(esc))?;
            }
            run_start = i + 1;
            i = find_next_json_escape(bytes, run_start);
        }
        if run_start < bytes.len() {
            self.write_str(&s[run_start..])?;
        }
        self.write_str("\"")
    }

    #[inline]
    fn write_key_colon_fast(&mut self, first: bool, key: &str) -> std::result::Result<(), MjError> {
        let bytes = key.as_bytes();
        if find_next_json_escape(bytes, 0) == bytes.len() {
            let prefix = if first { "\"" } else { ", \"" };
            let need = prefix.len().saturating_add(bytes.len()).saturating_add(3);
            if need > self.end - self.text.len() {
                return Err(json_limit_error(MAX_RENDER_OUTPUT_BYTES));
            }
            self.text.reserve(need);
            self.text.push_str(prefix);
            self.text.push_str(key);
            self.text.push_str("\": ");
            return Ok(());
        }
        if !first {
            self.write_str(", ")?;
        }
        self.write_json_str_fast(key)?;
        self.write_str(": ")
    }
}

impl JsonSink for PromptDocument<'_> {
    #[inline]
    fn write_str(&mut self, text: &str) -> std::result::Result<(), MjError> {
        if text.len() > self.end - self.text.len() {
            return Err(json_limit_error(MAX_RENDER_OUTPUT_BYTES));
        }
        self.text.push_str(text);
        Ok(())
    }
}

/// Fast specialized serializer for `DEFAULT_JSON_FMT` (`ensure_ascii: false`,
/// `indent: None`, `item_separator: ", "`, `key_separator: ": "`,
/// `sort_keys: false`) writing directly into [`PromptDocument`].
fn write_python_json_default(
    value: &Json,
    level: usize,
    out: &mut PromptDocument<'_>,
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
            if let Some(i) = n.as_i64() {
                return write_i64(i, out);
            }
            if let Some(u) = n.as_u64() {
                return write_u64(u, out);
            }
            if let Some(f) = n.as_f64() {
                return write_python_float(f, out);
            }
            out.write_str(&n.to_string())
        }
        Json::String(s) => out.write_json_str_fast(s),
        Json::Array(items) => {
            out.write_str("[")?;
            for (index, item) in items.iter().enumerate() {
                if index != 0 {
                    out.write_str(", ")?;
                }
                write_python_json_default(item, level + 1, out)?;
            }
            out.write_str("]")
        }
        Json::Object(map) => {
            out.write_str("{")?;
            for (index, (key, item)) in map.iter().enumerate() {
                out.write_key_colon_fast(index == 0, key)?;
                write_python_json_default(item, level + 1, out)?;
            }
            out.write_str("}")
        }
    }
}

fn append_python_document(
    text: &mut String,
    write: impl FnOnce(&mut PromptDocument<'_>) -> std::result::Result<(), MjError>,
) -> Result<()> {
    let end = text.len().saturating_add(MAX_RENDER_OUTPUT_BYTES);
    write(&mut PromptDocument { text, end })
        .map_err(|error| Error::Container(format!("dsml to_json: {error}")))
}

/// `json.dumps(ensure_ascii=False)` over a plain JSON value: `", "` between
/// items, `": "` after keys, insertion order kept, output byte-bounded.
///
/// The DSML encoder's tool schemas must byte-match the reference encoder's
/// output, and that reference builds every schema with exactly this call.
pub(crate) fn python_dumps(value: &Json) -> Result<String> {
    let mut text = String::with_capacity(256);
    append_python_json(&mut text, value)?;
    Ok(text)
}

pub(crate) fn append_python_json(text: &mut String, value: &Json) -> Result<()> {
    append_python_document(text, |out| write_python_json_default(value, 0, out))
}

/// The serving projection has fixed keys and order. The bound includes all
/// three fields and their punctuation, just like serializing one root object.
pub(crate) fn append_python_tool(
    text: &mut String,
    name: &str,
    description: &str,
    parameters: Option<&Json>,
) -> Result<()> {
    append_python_document(text, |out| {
        out.write_str("{\"name\": ")?;
        out.write_json_str_fast(name)?;
        out.write_str(", \"description\": ")?;
        out.write_json_str_fast(description)?;
        out.write_str(", \"parameters\": ")?;
        if let Some(value) = parameters {
            write_python_json_default(value, 1, out)?;
        } else {
            out.write_str("{}")?;
        }
        out.write_str("}")
    })
}

#[cfg(test)]
fn format_json_value_with_limit(
    value: &Json,
    formatting: &JsonFormatting,
    limit: usize,
) -> std::result::Result<String, MjError> {
    let mut out = LimitedOutput::with_capacity(256, limit);
    write_json(value, &formatting.as_fmt(), 0, &mut out)?;
    String::from_utf8(out.bytes)
        .map_err(|error| tojson_error(format!("serialized value is not UTF-8: {error}")))
}

/// Single-pass streaming serializer directly from a `minijinja::Value` into
/// `LimitedOutput`, enforcing nesting, element-materialization, and byte
/// output bounds inline without cloning into an intermediate `serde_json::Value`.
#[cfg(test)]
fn format_mj_value_with_limit(
    value: &Value,
    fmt: &JsonFmt<'_>,
    limit: usize,
) -> std::result::Result<String, MjError> {
    let init_cap = match value.kind() {
        ValueKind::String => value.as_str().map_or(16, |s| s.len().saturating_add(2)),
        ValueKind::Map | ValueKind::Seq | ValueKind::Iterable => 256,
        _ => 32,
    }
    .min(64 * 1024);
    let mut out = LimitedOutput::with_capacity(init_cap, limit);
    write_mj_value(value, fmt, 0, &mut out)?;
    String::from_utf8(out.bytes)
        .map_err(|error| tojson_error(format!("serialized value is not UTF-8: {error}")))
}

/// Same as `format_mj_value_with_limit`, returning a minijinja `Value` directly
/// so scalars and short plain strings format on the stack with zero heap
/// allocations for `LimitedOutput`.
fn format_mj_value_to_value(
    value: &Value,
    fmt: &JsonFmt<'_>,
    limit: usize,
) -> std::result::Result<Value, MjError> {
    match value.kind() {
        ValueKind::None | ValueKind::Undefined | ValueKind::Invalid if limit >= 4 => {
            return Ok(Value::from("null"));
        }
        ValueKind::Bool => {
            let text = if value.is_true() { "true" } else { "false" };
            if limit >= text.len() {
                return Ok(Value::from(text));
            }
        }
        ValueKind::Number => {
            if value.is_integer() {
                if let Ok(v) = i64::try_from(value.clone()) {
                    let mut buf = [0u8; 24];
                    let text = format_i64_stack(v, &mut buf);
                    if limit >= text.len() {
                        return Ok(Value::from(text));
                    }
                } else if let Ok(v) = u64::try_from(value.clone()) {
                    let mut buf = [0u8; 24];
                    let text = format_u64_stack(v, &mut buf);
                    if limit >= text.len() {
                        return Ok(Value::from(text));
                    }
                }
            } else if let Ok(f) = f64::try_from(value.clone()) {
                if f.is_finite() {
                    let mut buf = [0u8; 48];
                    let text = format_python_float_stack(f, &mut buf);
                    if limit >= text.len() {
                        return Ok(Value::from(text));
                    }
                } else if limit >= 4 {
                    return Ok(Value::from("null"));
                }
            }
        }
        ValueKind::String if !fmt.ensure_ascii => {
            if let Some(s) = value.as_str() {
                if s.len() <= 254
                    && s.len() + 2 <= limit
                    && find_next_json_escape(s.as_bytes(), 0) == s.len()
                {
                    let mut buf = [0u8; 256];
                    buf[0] = b'"';
                    buf[1..1 + s.len()].copy_from_slice(s.as_bytes());
                    buf[1 + s.len()] = b'"';
                    let text = std::str::from_utf8(&buf[..s.len() + 2]).expect("valid UTF-8");
                    return Ok(Value::from(text));
                }
            }
        }
        _ => {}
    }
    let init_cap = match value.kind() {
        ValueKind::String => value.as_str().map_or(16, |s| s.len().saturating_add(2)),
        ValueKind::Map | ValueKind::Seq | ValueKind::Iterable => 256,
        _ => 32,
    }
    .min(64 * 1024);
    let mut out = LimitedOutput::with_capacity(init_cap, limit);
    write_mj_value(value, fmt, 0, &mut out)?;
    let text = std::str::from_utf8(&out.bytes)
        .map_err(|error| tojson_error(format!("serialized value is not UTF-8: {error}")))?;
    Ok(Value::from(text))
}

fn write_slice_seq(
    items: &[Value],
    fmt: &JsonFmt<'_>,
    level: usize,
    out: &mut LimitedOutput,
) -> std::result::Result<(), MjError> {
    if level > MAX_TOJSON_NESTING {
        return Err(tojson_error(format!(
            "value nesting is deeper than the {MAX_TOJSON_NESTING}-level limit"
        )));
    }
    let len = items.len();
    if len > MAX_MATERIALIZED_ELEMENTS {
        return Err(tojson_error(format!(
            "sequence declares {len} elements, over the {MAX_MATERIALIZED_ELEMENTS}-element materialization limit"
        )));
    }
    if len.saturating_add(2) > out.remaining() {
        return Err(out.limit_error());
    }
    out.write_byte(b'[')?;
    for (index, item) in items.iter().enumerate() {
        if index != 0 {
            out.write_str(fmt.item_separator)?;
        }
        write_newline(fmt, level + 1, out)?;
        write_mj_value(item, fmt, level + 1, out)?;
    }
    if !items.is_empty() {
        write_newline(fmt, level, out)?;
    }
    out.write_byte(b']')
}

fn write_slice_map(
    entries: &[(Value, Value)],
    fmt: &JsonFmt<'_>,
    level: usize,
    out: &mut LimitedOutput,
) -> std::result::Result<(), MjError> {
    if level > MAX_TOJSON_NESTING {
        return Err(tojson_error(format!(
            "value nesting is deeper than the {MAX_TOJSON_NESTING}-level limit"
        )));
    }
    let len = entries.len();
    if len > MAX_MATERIALIZED_ELEMENTS {
        return Err(tojson_error(format!(
            "map declares {len} entries, over the {MAX_MATERIALIZED_ELEMENTS}-element materialization limit"
        )));
    }
    out.write_byte(b'{')?;
    if fmt.sort_keys {
        let mut sorted: Vec<(&str, &Value)> = Vec::with_capacity(len.min(1024));
        let mut key_bytes = 0usize;
        let rem = out.remaining();
        for (k, v) in entries {
            let ks = k.as_str().ok_or_else(|| {
                tojson_error("cannot serialize value as JSON: key must be a string")
            })?;
            key_bytes = key_bytes.saturating_add(ks.len()).saturating_add(4);
            if key_bytes > rem {
                return Err(out.limit_error());
            }
            sorted.push((ks, v));
        }
        sorted.sort_by(|left, right| left.0.cmp(right.0));
        for (index, (key, item)) in sorted.iter().enumerate() {
            if index != 0 {
                out.write_str(fmt.item_separator)?;
            }
            write_newline(fmt, level + 1, out)?;
            write_json_string(key, fmt.ensure_ascii, out)?;
            out.write_str(fmt.key_separator)?;
            write_mj_value(item, fmt, level + 1, out)?;
        }
        if !sorted.is_empty() {
            write_newline(fmt, level, out)?;
        }
    } else {
        for (index, (k, item)) in entries.iter().enumerate() {
            if index != 0 {
                out.write_str(fmt.item_separator)?;
            }
            write_newline(fmt, level + 1, out)?;
            let ks = k.as_str().ok_or_else(|| {
                tojson_error("cannot serialize value as JSON: key must be a string")
            })?;
            write_json_string(ks, fmt.ensure_ascii, out)?;
            out.write_str(fmt.key_separator)?;
            write_mj_value(item, fmt, level + 1, out)?;
        }
        if !entries.is_empty() {
            write_newline(fmt, level, out)?;
        }
    }
    out.write_byte(b'}')
}

fn write_cached_map(
    map: &CachedJsonMap,
    fmt: &JsonFmt<'_>,
    level: usize,
    out: &mut LimitedOutput,
) -> std::result::Result<(), MjError> {
    write_slice_map(&map.entries, fmt, level, out)
}

fn write_cached_seq(
    seq: &CachedJsonSeq,
    fmt: &JsonFmt<'_>,
    level: usize,
    out: &mut LimitedOutput,
) -> std::result::Result<(), MjError> {
    write_slice_seq(&seq.items, fmt, level, out)
}

fn mj_map_key<'a>(key: &'a Value, remaining: usize) -> std::result::Result<Cow<'a, str>, MjError> {
    match key.kind() {
        ValueKind::String => Ok(Cow::Borrowed(key.as_str().unwrap_or(""))),
        ValueKind::Number if key.is_integer() => {
            if let Ok(v) = i64::try_from(key.clone()) {
                let mut buf = [0u8; 24];
                Ok(Cow::Owned(format_i64_stack(v, &mut buf).to_owned()))
            } else if let Ok(v) = u64::try_from(key.clone()) {
                let mut buf = [0u8; 24];
                Ok(Cow::Owned(format_u64_stack(v, &mut buf).to_owned()))
            } else {
                Err(tojson_error(
                    "cannot serialize value as JSON: key must be a string",
                ))
            }
        }
        ValueKind::Bytes => {
            if json_bytes_len(key).unwrap_or(usize::MAX) > remaining {
                Err(tojson_error(format!(
                    "value is larger than the {MAX_RENDER_OUTPUT_BYTES}-byte render limit"
                )))
            } else {
                Err(tojson_error(
                    "cannot serialize value as JSON: key must be a string",
                ))
            }
        }
        _ => Err(tojson_error(
            "cannot serialize value as JSON: key must be a string",
        )),
    }
}

fn write_mj_value(
    value: &Value,
    fmt: &JsonFmt<'_>,
    level: usize,
    out: &mut LimitedOutput,
) -> std::result::Result<(), MjError> {
    if level > MAX_TOJSON_NESTING {
        return Err(tojson_error(format!(
            "value nesting is deeper than the {MAX_TOJSON_NESTING}-level limit"
        )));
    }
    match value.kind() {
        ValueKind::None | ValueKind::Undefined | ValueKind::Invalid => out.write_bytes(b"null"),
        ValueKind::Bool => out.write_bytes(if value.is_true() { b"true" } else { b"false" }),
        ValueKind::Number => {
            if value.is_integer() {
                if let Ok(v) = i64::try_from(value.clone()) {
                    return write_i64(v, out);
                }
                if let Ok(v) = u64::try_from(value.clone()) {
                    return write_u64(v, out);
                }
                let json = serde_json::to_value(value)
                    .map_err(|e| tojson_error(format!("cannot serialize value as JSON: {e}")))?;
                return write_json(&json, fmt, level, out);
            }
            let f = f64::try_from(value.clone())
                .map_err(|e| tojson_error(format!("cannot serialize value as JSON: {e}")))?;
            if f.is_finite() {
                write_python_float(f, out)
            } else {
                // `serde_json::to_value` maps non-finite f64 to JSON null.
                out.write_bytes(b"null")
            }
        }
        ValueKind::String => write_json_string(value.as_str().unwrap_or(""), fmt.ensure_ascii, out),
        ValueKind::Bytes => {
            if json_bytes_len(value).unwrap_or(usize::MAX) > out.remaining() {
                return Err(out.limit_error());
            }
            let bytes = value.as_bytes().unwrap_or(&[]);
            out.write_byte(b'[')?;
            for (index, &b) in bytes.iter().enumerate() {
                if index != 0 {
                    out.write_str(fmt.item_separator)?;
                }
                write_newline(fmt, level + 1, out)?;
                write_u64(u64::from(b), out)?;
            }
            if !bytes.is_empty() {
                write_newline(fmt, level, out)?;
            }
            out.write_byte(b']')
        }
        ValueKind::Seq | ValueKind::Iterable => {
            if let Some(seq) = value.downcast_object_ref::<CachedJsonSeq>() {
                return write_slice_seq(&seq.items, fmt, level, out);
            }
            if let Some(len) = value.len() {
                if len > MAX_MATERIALIZED_ELEMENTS {
                    return Err(tojson_error(format!(
                        "sequence declares {len} elements, over the {MAX_MATERIALIZED_ELEMENTS}-element materialization limit"
                    )));
                }
                if len.saturating_add(2) > out.remaining() {
                    return Err(out.limit_error());
                }
            }
            out.write_byte(b'[')?;
            let mut seen = 0usize;
            for item in value.try_iter()? {
                seen = seen.saturating_add(1);
                if seen > MAX_MATERIALIZED_ELEMENTS {
                    return Err(tojson_error(format!(
                        "sequence exceeds the {MAX_MATERIALIZED_ELEMENTS}-element materialization limit"
                    )));
                }
                if seen != 1 {
                    out.write_str(fmt.item_separator)?;
                }
                write_newline(fmt, level + 1, out)?;
                write_mj_value(&item, fmt, level + 1, out)?;
            }
            if seen != 0 {
                write_newline(fmt, level, out)?;
            }
            out.write_byte(b']')
        }
        ValueKind::Map => {
            if let Some(map) = value.downcast_object_ref::<CachedJsonMap>() {
                return write_slice_map(&map.entries, fmt, level, out);
            }
            if let Some(map) = value.downcast_object_ref::<JsonMapObj>() {
                return write_slice_map(&map.entries, fmt, level, out);
            }
            if let Some(len) = value.len() {
                if len > MAX_MATERIALIZED_ELEMENTS {
                    return Err(tojson_error(format!(
                        "map declares {len} entries, over the {MAX_MATERIALIZED_ELEMENTS}-element materialization limit"
                    )));
                }
            }
            out.write_byte(b'{')?;
            if fmt.sort_keys {
                let mut entries: Vec<(String, Value)> =
                    Vec::with_capacity(value.len().unwrap_or(0).min(1024));
                let mut key_bytes = 0usize;
                let rem = out.remaining();
                if let Some(pairs) = value.as_object().and_then(|o| o.try_iter_pairs()) {
                    for (k, v) in pairs {
                        if entries.len() >= MAX_MATERIALIZED_ELEMENTS {
                            return Err(tojson_error(format!(
                                "map exceeds the {MAX_MATERIALIZED_ELEMENTS}-element materialization limit"
                            )));
                        }
                        let ks = mj_map_key(&k, rem.saturating_sub(key_bytes))?.into_owned();
                        key_bytes = key_bytes.saturating_add(ks.len()).saturating_add(4);
                        if key_bytes > rem {
                            return Err(out.limit_error());
                        }
                        entries.push((ks, v));
                    }
                } else {
                    for k in value.try_iter()? {
                        if entries.len() >= MAX_MATERIALIZED_ELEMENTS {
                            return Err(tojson_error(format!(
                                "map exceeds the {MAX_MATERIALIZED_ELEMENTS}-element materialization limit"
                            )));
                        }
                        let ks = mj_map_key(&k, rem.saturating_sub(key_bytes))?.into_owned();
                        key_bytes = key_bytes.saturating_add(ks.len()).saturating_add(4);
                        if key_bytes > rem {
                            return Err(out.limit_error());
                        }
                        let v = value.get_item(&k)?;
                        entries.push((ks, v));
                    }
                }
                entries.sort_by(|left, right| left.0.cmp(&right.0));
                let non_empty = !entries.is_empty();
                for (index, (key, item)) in entries.into_iter().enumerate() {
                    if index != 0 {
                        out.write_str(fmt.item_separator)?;
                    }
                    write_newline(fmt, level + 1, out)?;
                    write_json_string(&key, fmt.ensure_ascii, out)?;
                    out.write_str(fmt.key_separator)?;
                    write_mj_value(&item, fmt, level + 1, out)?;
                }
                if non_empty {
                    write_newline(fmt, level, out)?;
                }
            } else {
                let mut seen = 0usize;
                if let Some(pairs) = value.as_object().and_then(|o| o.try_iter_pairs()) {
                    for (k, item) in pairs {
                        seen = seen.saturating_add(1);
                        if seen > MAX_MATERIALIZED_ELEMENTS {
                            return Err(tojson_error(format!(
                                "map exceeds the {MAX_MATERIALIZED_ELEMENTS}-element materialization limit"
                            )));
                        }
                        if seen != 1 {
                            out.write_str(fmt.item_separator)?;
                        }
                        write_newline(fmt, level + 1, out)?;
                        let ks = mj_map_key(&k, out.remaining())?;
                        write_json_string(&ks, fmt.ensure_ascii, out)?;
                        out.write_str(fmt.key_separator)?;
                        write_mj_value(&item, fmt, level + 1, out)?;
                    }
                } else {
                    for k in value.try_iter()? {
                        seen = seen.saturating_add(1);
                        if seen > MAX_MATERIALIZED_ELEMENTS {
                            return Err(tojson_error(format!(
                                "map exceeds the {MAX_MATERIALIZED_ELEMENTS}-element materialization limit"
                            )));
                        }
                        if seen != 1 {
                            out.write_str(fmt.item_separator)?;
                        }
                        write_newline(fmt, level + 1, out)?;
                        let ks = mj_map_key(&k, out.remaining())?;
                        write_json_string(&ks, fmt.ensure_ascii, out)?;
                        out.write_str(fmt.key_separator)?;
                        let item = value.get_item(&k)?;
                        write_mj_value(&item, fmt, level + 1, out)?;
                    }
                }
                if seen != 0 {
                    write_newline(fmt, level, out)?;
                }
            }
            out.write_byte(b'}')
        }
        ValueKind::Plain => {
            let mut text = BoundedText::new(out.remaining());
            if write!(text, "{value}").is_err() || text.exceeded {
                return Err(out.limit_error());
            }
            write_json_string(&text.text, fmt.ensure_ascii, out)
        }
        _ => {
            let json = serde_json::to_value(value)
                .map_err(|e| tojson_error(format!("cannot serialize value as JSON: {e}")))?;
            write_json(&json, fmt, level, out)
        }
    }
}

fn write_json(
    value: &Json,
    formatting: &JsonFmt<'_>,
    level: usize,
    out: &mut impl JsonSink,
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
            if let Some(i) = n.as_i64() {
                return write_i64(i, out);
            }
            if let Some(u) = n.as_u64() {
                return write_u64(u, out);
            }
            if let Some(f) = n.as_f64() {
                return write_python_float(f, out);
            }
            out.write_str(&n.to_string())
        }
        Json::String(s) => write_json_string(s, formatting.ensure_ascii, out),
        Json::Array(items) => {
            out.write_str("[")?;
            for (index, item) in items.iter().enumerate() {
                if index != 0 {
                    out.write_str(formatting.item_separator)?;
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
            if formatting.sort_keys {
                let mut entries: Vec<_> = map.iter().collect();
                entries.sort_by(|left, right| left.0.cmp(right.0));
                for (index, (key, item)) in entries.into_iter().enumerate() {
                    if index != 0 {
                        out.write_str(formatting.item_separator)?;
                    }
                    write_newline(formatting, level + 1, out)?;
                    write_json_string(key, formatting.ensure_ascii, out)?;
                    out.write_str(formatting.key_separator)?;
                    write_json(item, formatting, level + 1, out)?;
                }
            } else {
                for (index, (key, item)) in map.iter().enumerate() {
                    if index != 0 {
                        out.write_str(formatting.item_separator)?;
                    }
                    write_newline(formatting, level + 1, out)?;
                    write_json_string(key, formatting.ensure_ascii, out)?;
                    out.write_str(formatting.key_separator)?;
                    write_json(item, formatting, level + 1, out)?;
                }
            }
            if !map.is_empty() {
                write_newline(formatting, level, out)?;
            }
            out.write_str("}")
        }
    }
}

#[inline]
fn write_newline(
    formatting: &JsonFmt<'_>,
    level: usize,
    out: &mut impl JsonSink,
) -> std::result::Result<(), MjError> {
    if let Some(indent) = formatting.indent {
        out.write_str("\n")?;
        for _ in 0..level {
            out.write_str(indent)?;
        }
    }
    Ok(())
}

const DIGITS_200: &[u8; 200] = b"\
    0001020304050607080910111213141516171819\
    2021222324252627282930313233343536373839\
    4041424344454647484950515253545556575859\
    6061626364656667686970717273747576777879\
    8081828384858687888990919293949596979899";

#[inline]
fn write_u64_digits(mut v: u64, buf: &mut [u8; 24]) -> usize {
    let mut pos = buf.len();
    while v >= 100 {
        let rem = ((v % 100) as usize) * 2;
        v /= 100;
        pos -= 2;
        buf[pos] = DIGITS_200[rem];
        buf[pos + 1] = DIGITS_200[rem + 1];
    }
    if v >= 10 {
        let rem = (v as usize) * 2;
        pos -= 2;
        buf[pos] = DIGITS_200[rem];
        buf[pos + 1] = DIGITS_200[rem + 1];
    } else {
        pos -= 1;
        buf[pos] = b'0' + (v as u8);
    }
    pos
}

#[inline]
fn format_u64_stack(v: u64, buf: &mut [u8; 24]) -> &str {
    let pos = write_u64_digits(v, buf);
    std::str::from_utf8(&buf[pos..]).expect("ASCII digits")
}

#[inline]
fn format_i64_stack(v: i64, buf: &mut [u8; 24]) -> &str {
    let mut pos = write_u64_digits(v.unsigned_abs(), buf);
    if v < 0 {
        pos -= 1;
        buf[pos] = b'-';
    }
    std::str::from_utf8(&buf[pos..]).expect("ASCII digits")
}

#[inline]
fn write_u64(v: u64, out: &mut impl JsonSink) -> std::result::Result<(), MjError> {
    let mut buf = [0u8; 24];
    out.write_str(format_u64_stack(v, &mut buf))
}

#[inline]
fn write_i64(v: i64, out: &mut impl JsonSink) -> std::result::Result<(), MjError> {
    let mut buf = [0u8; 24];
    out.write_str(format_i64_stack(v, &mut buf))
}

struct StackWriter {
    buf: [u8; 48],
    len: usize,
}

impl std::io::Write for StackWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        let avail = self.buf.len().saturating_sub(self.len);
        let take = data.len().min(avail);
        self.buf[self.len..self.len + take].copy_from_slice(&data[..take]);
        self.len += take;
        if take < data.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "stack float buffer full",
            ));
        }
        Ok(take)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Zero-allocation Python 3 `repr(float)` / `json.dumps(float)` formatter into
/// a caller-owned 48-byte stack buffer.
fn format_python_float_stack(value: f64, out: &mut [u8; 48]) -> &str {
    if value.is_nan() {
        return "NaN";
    }
    if value.is_infinite() {
        return if value.is_sign_negative() {
            "-Infinity"
        } else {
            "Infinity"
        };
    }
    let negative = value.is_sign_negative();
    let magnitude = value.abs();
    if magnitude == 0.0 {
        return if negative { "-0.0" } else { "0.0" };
    }
    let mut raw_writer = StackWriter {
        buf: [0u8; 48],
        len: 0,
    };
    let raw_bytes: &[u8] = if serde_json::to_writer(&mut raw_writer, &magnitude).is_ok() {
        &raw_writer.buf[..raw_writer.len]
    } else {
        raw_writer.len = 0;
        let _ = std::io::Write::write_fmt(&mut raw_writer, format_args!("{magnitude:?}"));
        &raw_writer.buf[..raw_writer.len]
    };

    let exp_pos = raw_bytes.iter().position(|&b| b == b'e' || b == b'E');
    let (mantissa, exponent) = match exp_pos {
        Some(pos) => {
            let exp_str = std::str::from_utf8(&raw_bytes[pos + 1..]).unwrap_or("0");
            (&raw_bytes[..pos], exp_str.parse::<i32>().unwrap_or(0))
        }
        None => (raw_bytes, 0i32),
    };

    let mut digits = [0u8; 32];
    let mut dlen = 0usize;
    let mut int_len = mantissa.len();
    for (idx, &b) in mantissa.iter().enumerate() {
        if b == b'.' {
            int_len = idx;
        } else if dlen < digits.len() {
            digits[dlen] = b;
            dlen += 1;
        }
    }
    let mut decimal_pos = int_len as i32 + exponent;
    let mut start = 0usize;
    while start < dlen && digits[start] == b'0' {
        start += 1;
        decimal_pos -= 1;
    }
    let mut end = dlen;
    while end > start + 1 && digits[end - 1] == b'0' {
        end -= 1;
    }
    let dig = &digits[start..end];
    let exp10 = decimal_pos - 1;

    #[inline]
    fn push_byte(buf: &mut [u8; 48], n: &mut usize, b: u8) {
        buf[*n] = b;
        *n += 1;
    }
    #[inline]
    fn push_slice(buf: &mut [u8; 48], n: &mut usize, s: &[u8]) {
        buf[*n..*n + s.len()].copy_from_slice(s);
        *n += s.len();
    }
    let mut n = 0usize;
    if negative {
        push_byte(out, &mut n, b'-');
    }
    if !(-4..16).contains(&exp10) {
        if !dig.is_empty() {
            push_byte(out, &mut n, dig[0]);
            if dig.len() > 1 {
                push_byte(out, &mut n, b'.');
                push_slice(out, &mut n, &dig[1..]);
            }
        }
        push_byte(out, &mut n, b'e');
        push_byte(out, &mut n, if exp10 < 0 { b'-' } else { b'+' });
        let mag = exp10.unsigned_abs();
        if mag >= 100 {
            push_byte(out, &mut n, b'0' + (mag / 100) as u8);
            push_byte(out, &mut n, b'0' + ((mag / 10) % 10) as u8);
            push_byte(out, &mut n, b'0' + (mag % 10) as u8);
        } else {
            push_byte(out, &mut n, b'0' + (mag / 10) as u8);
            push_byte(out, &mut n, b'0' + (mag % 10) as u8);
        }
    } else if decimal_pos <= 0 {
        push_slice(out, &mut n, b"0.");
        for _ in 0..(-decimal_pos) {
            push_byte(out, &mut n, b'0');
        }
        push_slice(out, &mut n, dig);
    } else {
        let pos = decimal_pos as usize;
        if pos >= dig.len() {
            push_slice(out, &mut n, dig);
            for _ in 0..(pos - dig.len()) {
                push_byte(out, &mut n, b'0');
            }
            push_slice(out, &mut n, b".0");
        } else {
            push_slice(out, &mut n, &dig[..pos]);
            push_byte(out, &mut n, b'.');
            push_slice(out, &mut n, &dig[pos..]);
        }
    }
    std::str::from_utf8(&out[..n]).expect("ASCII float")
}

#[inline]
fn write_python_float(value: f64, out: &mut impl JsonSink) -> std::result::Result<(), MjError> {
    let mut buf = [0u8; 48];
    out.write_str(format_python_float_stack(value, &mut buf))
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
/// spelling differ, so use it for the digits and reformat on the stack.
#[cfg(test)]
fn python_float_repr(value: f64) -> String {
    let mut buf = [0u8; 48];
    format_python_float_stack(value, &mut buf).to_owned()
}

/// Escaping classification table for UTF-8 bytes when `ensure_ascii == false`:
/// `0` = copy verbatim, `1` = `\u00xx` control char, otherwise the ASCII
/// letter after `\` (`"`, `\`, `b`, `t`, `n`, `f`, `r`).
const JSON_ESCAPE_LUT: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0usize;
    while i < 0x20 {
        t[i] = 1;
        i += 1;
    }
    t[b'"' as usize] = b'"';
    t[b'\\' as usize] = b'\\';
    t[0x08] = b'b';
    t[b'\t' as usize] = b't';
    t[b'\n' as usize] = b'n';
    t[0x0c] = b'f';
    t[b'\r' as usize] = b'r';
    t
};

/// Cached runtime detection of x86_64 AVX2 (Zen 3+ safe, no AVX-512).
#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    // 0 = uninitialized, 1 = absent, 2 = present
    static AVX2_STATE: AtomicU8 = AtomicU8::new(0);
    match AVX2_STATE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let detected = std::is_x86_feature_detected!("avx2");
            AVX2_STATE.store(if detected { 2 } else { 1 }, Ordering::Relaxed);
            detected
        }
    }
}

/// Branchless 8-byte SWAR predicate: returns `true` iff any byte in `word`
/// satisfies `b < 0x20 || b == b'"' || b == b'\\'` (exact match for nonzero
/// entries of [`JSON_ESCAPE_LUT`], passing UTF-8 bytes `>= 0x80` through).
#[inline]
fn swar_needs_json_escape(word: u64) -> bool {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const CTRL: u64 = 0x2020_2020_2020_2020;
    let ctrl = word.wrapping_sub(CTRL) & !word;
    let q = word ^ 0x2222_2222_2222_2222;
    let quote = q.wrapping_sub(LO) & !q;
    let b = word ^ 0x5c5c_5c5c_5c5c_5c5c;
    let bslash = b.wrapping_sub(LO) & !b;
    ((ctrl | quote | bslash) & HI) != 0
}

/// Branchless 8-byte SWAR predicate for `ensure_ascii == true`: returns `true`
/// iff any byte in `word` satisfies `b < 0x20 || b >= 0x7f || b == b'"' || b == b'\\'`.
#[inline]
fn swar_needs_json_escape_ascii(word: u64) -> bool {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    if (word & HI) != 0 {
        return true;
    }
    // With bit 7 clear in every lane (`0x00..=0x7f`), adding `1` sets bit 7
    // iff that byte is `0x7f` (with zero carry into neighboring lanes).
    if (word.wrapping_add(LO) & HI) != 0 {
        return true;
    }
    swar_needs_json_escape(word)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_next_json_escape_avx2(bytes: &[u8], mut i: usize) -> usize {
    use std::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_min_epu8, _mm256_movemask_epi8,
        _mm256_or_si256, _mm256_set1_epi8,
    };
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let v1f = _mm256_set1_epi8(0x1f);
    let vquote = _mm256_set1_epi8(b'"' as i8);
    let vbslash = _mm256_set1_epi8(b'\\' as i8);
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len`, so `ptr.add(i)` is valid for an unaligned 32-byte read.
        let v = unsafe { _mm256_loadu_si256(ptr.add(i).cast::<__m256i>()) };
        let ctrl = _mm256_cmpeq_epi8(_mm256_min_epu8(v, v1f), v);
        let q = _mm256_cmpeq_epi8(v, vquote);
        let b = _mm256_cmpeq_epi8(v, vbslash);
        let mask = _mm256_movemask_epi8(_mm256_or_si256(_mm256_or_si256(ctrl, q), b)) as u32;
        if mask != 0 {
            return i + mask.trailing_zeros() as usize;
        }
        i += 32;
    }
    i
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_next_json_escape_ascii_avx2(bytes: &[u8], mut i: usize) -> usize {
    use std::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi8, _mm256_cmpgt_epi8, _mm256_loadu_si256, _mm256_movemask_epi8,
        _mm256_or_si256, _mm256_set1_epi8,
    };
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let v20 = _mm256_set1_epi8(0x20);
    let v7f = _mm256_set1_epi8(0x7f);
    let vquote = _mm256_set1_epi8(b'"' as i8);
    let vbslash = _mm256_set1_epi8(b'\\' as i8);
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len`, so `ptr.add(i)` is valid for an unaligned 32-byte read.
        let v = unsafe { _mm256_loadu_si256(ptr.add(i).cast::<__m256i>()) };
        // Signed `i8` compare `0x20 > v` matches BOTH C0 controls (`0x00..=0x1f`)
        // AND non-ASCII bytes (`0x80..=0xff`, negative as `i8`) in one op.
        let ctrl_or_non_ascii = _mm256_cmpgt_epi8(v20, v);
        let del = _mm256_cmpeq_epi8(v, v7f);
        let q = _mm256_cmpeq_epi8(v, vquote);
        let b = _mm256_cmpeq_epi8(v, vbslash);
        let mask = _mm256_movemask_epi8(_mm256_or_si256(
            _mm256_or_si256(ctrl_or_non_ascii, del),
            _mm256_or_si256(q, b),
        )) as u32;
        if mask != 0 {
            return i + mask.trailing_zeros() as usize;
        }
        i += 32;
    }
    i
}

#[inline]
fn find_next_json_escape_swar(bytes: &[u8], mut i: usize) -> usize {
    while i + 8 <= bytes.len() {
        let word = u64::from_le_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        if swar_needs_json_escape(word) {
            break;
        }
        i += 8;
    }
    while i < bytes.len() && JSON_ESCAPE_LUT[bytes[i] as usize] == 0 {
        i += 1;
    }
    i
}

#[inline]
fn find_next_json_escape(bytes: &[u8], mut i: usize) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len().saturating_sub(i) >= 32 && has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support at runtime; `find_next_json_escape_avx2`
            // only reads within `bytes` and returns either an exact match index or the tail start.
            i = unsafe { find_next_json_escape_avx2(bytes, i) };
            if i < bytes.len() && JSON_ESCAPE_LUT[bytes[i] as usize] != 0 {
                return i;
            }
        }
    }
    find_next_json_escape_swar(bytes, i)
}

#[inline]
fn find_next_json_escape_ascii_swar(bytes: &[u8], mut i: usize) -> usize {
    while i + 8 <= bytes.len() {
        let word = u64::from_le_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        if swar_needs_json_escape_ascii(word) {
            break;
        }
        i += 8;
    }
    while i < bytes.len() {
        let b = bytes[i];
        if b >= 0x7f || JSON_ESCAPE_LUT[b as usize] != 0 {
            break;
        }
        i += 1;
    }
    i
}

#[inline]
fn find_next_json_escape_ascii(bytes: &[u8], mut i: usize) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len().saturating_sub(i) >= 32 && has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support at runtime;
            // `find_next_json_escape_ascii_avx2` only reads within `bytes`.
            i = unsafe { find_next_json_escape_ascii_avx2(bytes, i) };
            if i < bytes.len() {
                let b = bytes[i];
                if b >= 0x7f || JSON_ESCAPE_LUT[b as usize] != 0 {
                    return i;
                }
            }
        }
    }
    find_next_json_escape_ascii_swar(bytes, i)
}

fn write_json_string(
    s: &str,
    ensure_ascii: bool,
    out: &mut impl JsonSink,
) -> std::result::Result<(), MjError> {
    // This is serde_json's escaping table (quote, reverse solidus, the five
    // short control escapes, and \u00xx for the rest of C0), plus the loader's
    // optional ASCII pass. `<`, `>`, `&` and `'` are ordinary characters and
    // are never rewritten. Escaping writes directly to the bounded sink, so a
    // large input string never produces an unbounded second copy.
    out.write_str("\"")?;
    let bytes = s.as_bytes();
    let mut run_start = 0usize;
    if !ensure_ascii {
        let mut i = find_next_json_escape(bytes, 0);
        while i < bytes.len() {
            if run_start < i {
                out.write_str(&s[run_start..i])?;
            }
            let b = bytes[i];
            let esc = JSON_ESCAPE_LUT[b as usize];
            if esc == 1 {
                write_u16_escape(u16::from(b), out)?;
            } else {
                out.write_str(short_json_escape(esc))?;
            }
            run_start = i + 1;
            i = find_next_json_escape(bytes, run_start);
        }
    } else {
        let mut i = find_next_json_escape_ascii(bytes, 0);
        while i < bytes.len() {
            if run_start < i {
                out.write_str(&s[run_start..i])?;
            }
            let b = bytes[i];
            if b < 0x7f {
                let esc = JSON_ESCAPE_LUT[b as usize];
                if esc == 1 {
                    write_u16_escape(u16::from(b), out)?;
                } else {
                    out.write_str(short_json_escape(esc))?;
                }
                run_start = i + 1;
            } else {
                let ch = s[i..].chars().next().expect("valid UTF-8 boundary");
                for unit in ch.encode_utf16(&mut [0; 2]) {
                    write_u16_escape(*unit, out)?;
                }
                run_start = i + ch.len_utf8();
            }
            i = find_next_json_escape_ascii(bytes, run_start);
        }
    }
    if run_start < bytes.len() {
        out.write_str(&s[run_start..])?;
    }
    out.write_str("\"")
}

#[inline]
fn short_json_escape(esc: u8) -> &'static str {
    match esc {
        b'"' => "\\\"",
        b'\\' => "\\\\",
        b'b' => "\\b",
        b't' => "\\t",
        b'n' => "\\n",
        b'f' => "\\f",
        b'r' => "\\r",
        _ => unreachable!("unknown short JSON escape"),
    }
}

fn write_u16_escape(unit: u16, out: &mut impl JsonSink) -> std::result::Result<(), MjError> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let bytes = [
        b'\\',
        b'u',
        HEX[((unit >> 12) & 0xf) as usize],
        HEX[((unit >> 8) & 0xf) as usize],
        HEX[((unit >> 4) & 0xf) as usize],
        HEX[(unit & 0xf) as usize],
    ];
    out.write_str(std::str::from_utf8(&bytes).expect("ASCII hex escape"))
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
            if args.is_empty() {
                return bounded_split_str(value, None, None);
            }
            let sep = arg_str(args, 0, method)?;
            if sep.len() > MAX_RENDER_OUTPUT_BYTES {
                check_value_content_bounds(&args[0], StringifyMode::Display, "split")?;
            }
            return bounded_split_str(value, Some(sep), None);
        }
        "strip" | "lstrip" | "rstrip" => {
            let text = method_string(value, method)?;
            let trimmed = if args.is_empty() {
                let bytes = text.as_bytes();
                let no_trim = bytes.is_empty()
                    || match method {
                        "strip" => {
                            (0x21..=0x7f).contains(&bytes[0])
                                && (0x21..=0x7f).contains(&bytes[bytes.len() - 1])
                        }
                        "lstrip" => (0x21..=0x7f).contains(&bytes[0]),
                        _ => (0x21..=0x7f).contains(&bytes[bytes.len() - 1]),
                    };
                if no_trim {
                    if !value.is_safe() {
                        return Ok(value.clone());
                    }
                    return Ok(Value::from(text));
                }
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
            if trimmed.len() == text.len() && !value.is_safe() {
                return Ok(value.clone());
            }
            return Ok(Value::from(trimmed));
        }
        "replace" => {
            let old = arg_str(args, 0, method)?;
            let new = arg_str(args, 1, method)?;
            if !args[0].is_safe() && !args[1].is_safe() {
                return bounded_replace(state, value, &args[0], &args[1]);
            }
            return bounded_replace(state, value, &Value::from(old), &Value::from(new));
        }
        "lower" => return bounded_lower(state, value),
        "upper" => return bounded_upper(state, value),
        "items" => {
            if value.kind() == ValueKind::Map {
                return bounded_items(value);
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
// Borrowing zero-DOM template context
// ---------------------------------------------------------------------------

enum ValidatedToolArgs<'a> {
    Borrowed(&'a Json),
    Owned(Json),
}

impl ValidatedToolArgs<'_> {
    fn as_json(&self) -> &Json {
        match self {
            Self::Borrowed(j) => j,
            Self::Owned(j) => j,
        }
    }
}

/// Pre-validate every tool call's `arguments` before template execution so
/// malformed histories fail with the exact typed error, while borrowing
/// already-object arguments without cloning.
fn validate_tool_arguments(messages: &[Message]) -> Result<Vec<ValidatedToolArgs<'_>>> {
    let total_calls: usize = messages.iter().map(|m| m.tool_calls.len()).sum();
    if total_calls == 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(total_calls);
    for message in messages {
        for call in &message.tool_calls {
            out.push(validate_one_tool_argument(&call.name, &call.arguments)?);
        }
    }
    Ok(out)
}

/// The templates call `.items()` on the arguments, so the renderer needs a JSON
/// object. A client may carry them as a JSON string; parse that, and refuse
/// anything that is not an object by name instead of emitting a string the
/// template would stringify differently.
fn validate_one_tool_argument<'a>(
    name: &str,
    arguments: &'a Json,
) -> Result<ValidatedToolArgs<'a>> {
    match arguments {
        Json::Object(_) => Ok(ValidatedToolArgs::Borrowed(arguments)),
        Json::String(text) => {
            let parsed = serde_json::from_str::<Json>(text).map_err(|e| {
                Error::Container(format!(
                    "tool call arguments for {name} are not a JSON object ({e}): {text}"
                ))
            })?;
            match parsed {
                Json::Object(_) => Ok(ValidatedToolArgs::Owned(parsed)),
                _ => Err(Error::Container(format!(
                    "tool call arguments for {name} are not a JSON object: {arguments}"
                ))),
            }
        }
        _ => Err(Error::Container(format!(
            "tool call arguments for {name} are not a JSON object: {arguments}"
        ))),
    }
}

fn estimate_render_capacity(messages: &[Message], tools: Option<&[Json]>) -> usize {
    let msg_bytes: usize = messages
        .iter()
        .map(|m| {
            m.content
                .len()
                .saturating_add(m.reasoning.as_ref().map_or(0, String::len))
                .saturating_add(64)
        })
        .sum();
    let tool_bytes = tools.map_or(0, |t| t.len().saturating_mul(768));
    msg_bytes
        .saturating_add(tool_bytes)
        .saturating_add(1024)
        .min(256 * 1024)
}

#[cfg(test)]
#[rustfmt::skip]
mod tests;

#[cfg(test)]
mod incremental_tests;

#[cfg(test)]
mod fast_path_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn debug_string_len_matches_char_escape_debug_for_all_ascii_and_unicode() {
        let mut sample = String::new();
        for b in 0u8..=127u8 {
            sample.push(b as char);
        }
        sample.push_str("café 日本語 🚀 \u{0085}\u{2028}\u{2029}\u{10ffff}");
        let expected: usize = 2 + sample
            .chars()
            .flat_map(char::escape_debug)
            .map(char::len_utf8)
            .sum::<usize>();
        assert_eq!(debug_string_len(&sample), Some(expected));
        for b in 0u8..=127u8 {
            let s = (b as char).to_string();
            let want = 2
                + (b as char)
                    .escape_debug()
                    .map(char::len_utf8)
                    .sum::<usize>();
            assert_eq!(debug_string_len(&s), Some(want), "byte {b:#x}");
        }
    }

    #[test]
    fn direct_tojson_matches_serde_json_path_across_types_and_options() {
        let payload = json!({
            "z_str": "hello \"world\" \\ \t\n\r\u{0008}\u{000c}\u{0001} café 日本語",
            "a_int": -9007199254740993i64,
            "b_uint": u64::MAX,
            "c_float": [0.0, -0.0, 1.0, 1e15, 1e16, 1e-4, 1e-5, std::f64::consts::PI],
            "d_bool": [true, false, null],
            "e_nested": {"k2": [1, 2, 3], "k1": {}}
        });
        let mj_val = Value::from_serialize(&payload);
        let cases = [
            JsonFormatting::default(),
            JsonFormatting {
                ensure_ascii: true,
                sort_keys: true,
                indent: Some("  ".into()),
                item_separator: ",".into(),
                key_separator: ": ".into(),
            },
            JsonFormatting {
                ensure_ascii: true,
                sort_keys: false,
                indent: None,
                item_separator: ",".into(),
                key_separator: ":".into(),
            },
        ];
        for fmt in &cases {
            let via_json = format_json_value(&payload, fmt).unwrap();
            let via_mj =
                format_mj_value_with_limit(&mj_val, &fmt.as_fmt(), MAX_RENDER_OUTPUT_BYTES)
                    .unwrap();
            assert_eq!(via_mj, via_json);
        }
        // Bytes serialize as JSON decimal array and enforce output limits.
        let bytes_val = Value::from_bytes(vec![0u8, 7, 42, 255]);
        let via_json =
            format_json_value(&serde_json::to_value(&bytes_val).unwrap(), &cases[0]).unwrap();
        let via_mj =
            format_mj_value_with_limit(&bytes_val, &cases[0].as_fmt(), MAX_RENDER_OUTPUT_BYTES)
                .unwrap();
        assert_eq!(via_mj, via_json);
        assert_eq!(via_mj, "[0, 7, 42, 255]");

        // Non-finite floats serialize as `null`, matching `serde_json::to_value`.
        let nan_val = Value::from(f64::NAN);
        assert_eq!(
            format_mj_value_with_limit(&nan_val, &cases[0].as_fmt(), MAX_RENDER_OUTPUT_BYTES)
                .unwrap(),
            "null"
        );
    }

    #[test]
    fn tools_cache_preserves_key_order_number_spelling_lru_and_concurrency() {
        let tmpl = JinjaChatTemplate::compile("{{ tools[0] | tojson }}").unwrap();
        let msgs = [Message::user("hi")];
        let opts = RenderOptions::default();

        // Key insertion order must never alias in the tools cache.
        let za: Vec<Json> = vec![serde_json::from_str(r#"{"z": 1, "a": 2}"#).unwrap()];
        let az: Vec<Json> = vec![serde_json::from_str(r#"{"a": 2, "z": 1}"#).unwrap()];
        assert_eq!(
            tmpl.render(&msgs, Some(&za), &opts).unwrap(),
            r#"{"z": 1, "a": 2}"#
        );
        assert_eq!(
            tmpl.render(&msgs, Some(&az), &opts).unwrap(),
            r#"{"a": 2, "z": 1}"#
        );
        assert_eq!(
            tmpl.render(&msgs, Some(&za), &opts).unwrap(),
            r#"{"z": 1, "a": 2}"#
        );
        assert_eq!(tmpl.tools_cache.lock().unwrap().len(), 2);

        // Integer vs float vs signed-zero spellings must never alias.
        let num_cases = [
            (r#"{"v": 1}"#, r#"{"v": 1}"#),
            (r#"{"v": 1.0}"#, r#"{"v": 1.0}"#),
            (r#"{"v": 0.0}"#, r#"{"v": 0.0}"#),
            (r#"{"v": -0.0}"#, r#"{"v": -0.0}"#),
            (r#"{"v": -1}"#, r#"{"v": -1}"#),
        ];
        for (raw, want) in num_cases {
            let t: Vec<Json> = vec![serde_json::from_str(raw).unwrap()];
            assert_eq!(tmpl.render(&msgs, Some(&t), &opts).unwrap(), want);
        }
        assert_eq!(tmpl.tools_cache.lock().unwrap().len(), 7);

        // LRU eviction bounds memory to `TOOLS_CACHE_CAPACITY`.
        for i in 0..(TOOLS_CACHE_CAPACITY + 8) {
            let t = vec![json!({"id": i, "name": format!("tool_{i}")})];
            let rendered = tmpl.render(&msgs, Some(&t), &opts).unwrap();
            assert_eq!(rendered, format!(r#"{{"id": {i}, "name": "tool_{i}"}}"#));
        }
        assert_eq!(tmpl.tools_cache.lock().unwrap().len(), TOOLS_CACHE_CAPACITY);

        // Concurrent threads sharing one compiled template produce identical output.
        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/chat_templates");
        let glm_src = std::fs::read_to_string(format!("{base}/glm53.jinja")).unwrap();
        let shared = std::sync::Arc::new(JinjaChatTemplate::compile(&glm_src).unwrap());
        let tools_a = vec![json!({
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up a record",
                "parameters": {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}
            }
        })];
        let tools_b = vec![json!({
            "type": "function",
            "function": {
                "name": "search",
                "description": "Search records",
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}
            }
        })];
        let want_a = shared.render(&msgs, Some(&tools_a), &opts).unwrap();
        let want_b = shared.render(&msgs, Some(&tools_b), &opts).unwrap();
        let handles: Vec<_> = (0..8)
            .map(|tid| {
                let tmpl = std::sync::Arc::clone(&shared);
                let ta = tools_a.clone();
                let tb = tools_b.clone();
                let wa = want_a.clone();
                let wb = want_b.clone();
                std::thread::spawn(move || {
                    let m = [Message::user("hi")];
                    let o = RenderOptions::default();
                    for step in 0..32 {
                        let (t, w) = if (tid + step) % 2 == 0 {
                            (&ta, &wa)
                        } else {
                            (&tb, &wb)
                        };
                        assert_eq!(tmpl.render(&m, Some(t), &o).unwrap(), *w);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn cached_display_bounds_matches_live_content_budget_byte_for_byte() {
        let mut wide = serde_json::Map::new();
        for i in 0..16 {
            wide.insert(
                format!("prop_{i:02}"),
                json!({
                    "type": "string",
                    "desc": format!("line \"quoted\"\n\t café {i}"),
                    "vals": [i, -i, 1.5, true, false, null, []]
                }),
            );
        }
        let tools = vec![json!({
            "type": "function",
            "empty_obj": {},
            "empty_arr": [],
            "wide": Json::Object(wide),
        })];

        let cache = Mutex::new(ToolsValueCache::new());
        let cached_root = ToolsValueCache::get_or_build(&cache, &tools);
        let serde_root = Value::from_serialize(&tools);

        // Compare cached root and nested map/seq nodes against a live walk.
        let mut live = ContentBudget::new(MAX_RENDER_OUTPUT_BYTES);
        live.charge_value(&serde_root, StringifyMode::Display, "test")
            .unwrap();
        let bounds = cached_display_bounds(&cached_root).expect("root bounds");
        assert_eq!(bounds.bytes, live.used);
        assert_eq!(bounds.elements, live.elements);

        let cached_tool = cached_root.get_item(&Value::from(0)).unwrap();
        let serde_tool = serde_root.get_item(&Value::from(0)).unwrap();
        let mut live_tool = ContentBudget::new(MAX_RENDER_OUTPUT_BYTES);
        live_tool
            .charge_value(&serde_tool, StringifyMode::Display, "test")
            .unwrap();
        let tool_bounds = cached_display_bounds(&cached_tool).expect("tool bounds");
        assert_eq!(tool_bounds.bytes, live_tool.used);
        assert_eq!(tool_bounds.elements, live_tool.elements);

        // Tighter limit below `bounds.bytes` falls through to the exact refusal.
        let mut tight = ContentBudget::new(bounds.bytes - 1);
        let err = tight
            .charge_value(&cached_root, StringifyMode::Display, "test")
            .expect_err("tight budget must refuse");
        assert!(err.to_string().contains("stringification limit"), "{err}");
    }

    #[test]
    fn cached_json_and_zero_copy_trim_strip_match_stock_semantics() {
        let mut props = serde_json::Map::new();
        for i in 0..15 {
            props.insert(format!("k{i:02}"), json!(i));
        }
        let tools = vec![json!({
            "name": "fn_wide",
            "props": Json::Object(props),
            "nums": [0, -7, 1.25, true, false, null],
            "plain": "hello",
            "escaped": "a\"b\nc"
        })];

        let src = concat!(
            "eq={{ tools[0].plain == 'hello' }}|",
            "in={{ 'k14' in tools[0].props and 'missing' not in tools[0].props }}|",
            "get={{ tools[0].props.get('k14') }}/{{ tools[0].props.get('nope', 'def') }}|",
            "items_len={{ tools[0].props.items()|length }}|",
            "sort={{ tools[0].nums|tojson(ensure_ascii=true, sort_keys=true) }}|",
            "trim1={{ 'clean'|trim }}|",
            "trim2={{ '  dirty  '|trim }}|",
            "trim3={{ 'xxcleanxx'|trim('x') }}|",
            "trim_safe={{ 'clean'|safe|trim is safe }}|",
            "strip1={{ 'clean'.strip() }}|",
            "strip2={{ '  dirty  '.strip() }}|",
            "strip3={{ 'abcleanba'.strip('ab') }}|",
            "lstrip={{ '  a  '.lstrip() }}|",
            "rstrip={{ '  a  '.rstrip() }}|",
            "rev={{ messages[::-1]|map(attribute='role')|join(',') }}"
        );
        let tmpl = JinjaChatTemplate::compile(src).unwrap();
        let msgs = [
            Message::system("s"),
            Message::user("u"),
            Message::assistant("a"),
        ];
        let opts = RenderOptions::default();
        let first = tmpl.render(&msgs, Some(&tools), &opts).unwrap();
        let second = tmpl.render(&msgs, Some(&tools), &opts).unwrap();
        assert_eq!(first, second);
        assert_eq!(
            first,
            "eq=True|in=True|get=14/def|items_len=15|sort=[0, -7, 1.25, true, false, null]|trim1=clean|trim2=dirty|trim3=clean|trim_safe=True|strip1=clean|strip2=dirty|strip3=clean|lstrip=a  |rstrip=  a|rev=assistant,user,system"
        );

        // Positional arguments and unknown keywords to `tojson` are still refused.
        let bad_pos = JinjaChatTemplate::compile("{{ tools[0]|tojson(2) }}").unwrap();
        assert!(bad_pos.render(&msgs, Some(&tools), &opts).is_err());
        let bad_kw = JinjaChatTemplate::compile("{{ tools[0]|tojson(unknown=1) }}").unwrap();
        assert!(bad_kw.render(&msgs, Some(&tools), &opts).is_err());

        // `strip()` clears safe flag even on no-op inputs, matching `Value::from(trimmed)`.
        let strip_safe =
            JinjaChatTemplate::compile("{{ ('clean'|safe).strip() is safe }}").unwrap();
        assert_eq!(strip_safe.render(&msgs, None, &opts).unwrap(), "False");

        // `debug()` and `pprint` work cleanly over direct `RenderContextObj`/`CachedJsonMap`.
        let dbg_tmpl =
            JinjaChatTemplate::compile("{{ debug(tools[0].nums) }}|{{ messages[0]|pprint }}")
                .unwrap();
        let dbg_out = dbg_tmpl.render(&msgs, Some(&tools), &opts).unwrap();
        assert!(
            dbg_out.contains("1.25") && dbg_out.contains("\"role\": \"system\""),
            "{dbg_out}"
        );
    }

    #[test]
    fn swar_json_escape_matches_lut_for_every_byte_and_lane() {
        for b in 0u8..=255u8 {
            let expected = JSON_ESCAPE_LUT[b as usize] != 0;
            for lane in 0..8 {
                // Surround `b` with neutral ASCII bytes and non-ASCII bytes to
                // verify neither borrow nor carry corrupts adjacent lanes.
                for fill in [b'a', 0x20u8, 0x7fu8, 0x80u8, 0xffu8] {
                    let mut bytes = [fill; 8];
                    bytes[lane] = b;
                    let word = u64::from_le_bytes(bytes);
                    assert_eq!(
                        swar_needs_json_escape(word),
                        expected,
                        "byte={b:#04x} lane={lane} fill={fill:#04x}"
                    );
                }
            }
        }
        // Check `write_json_string` across lengths 0..48 with escapes at every
        // alignment relative to the 8-byte SWAR stride.
        let samples = [
            "",
            "a",
            "abcdefgh",
            "abcdefghi",
            "café 日本語 🚀 plain UTF-8 bytes over 16",
            "0123456\"89abcdef\\ghijkl\n\t\r\u{0008}\u{000c}\u{0001}\u{001f}z",
            "\"leading and trailing\\",
            "01234567\u{0000}89abcdef01234567\"",
        ];
        for s in samples {
            let mut out = LimitedOutput::new(4096);
            write_json_string(s, false, &mut out).unwrap();
            let got = String::from_utf8(out.bytes).unwrap();
            let want = serde_json::to_string(s).unwrap();
            assert_eq!(got, want, "sample={s:?}");
        }
    }

    #[test]
    fn tojson_single_kwarg_and_digits200_match_stock_semantics() {
        let tmpl = JinjaChatTemplate::compile(concat!(
            "def={{ tools[0]|tojson }}|",
            "ea_f={{ tools[0]|tojson(ensure_ascii=False) }}|",
            "ea_n={{ tools[0]|tojson(ensure_ascii=None) }}|",
            "ea_t={{ tools[0]|tojson(ensure_ascii=True) }}|",
            "ea_sort={{ tools[0]|tojson(ensure_ascii=False, sort_keys=True) }}|",
            "ints={{ tools[0].nums|tojson(ensure_ascii=False) }}"
        ))
        .unwrap();
        let tools = vec![serde_json::from_str(
            r#"{"z": "café", "a": "ok", "nums": [0, 9, 10, 99, 100, -42]}"#,
        )
        .unwrap()];
        let msgs = [Message::user("hi")];
        let opts = RenderOptions::default();
        // Also exercise `format_u64_stack` and `format_i64_stack` across digit
        // widths (1, 2, 3, max, min).
        let mut buf = [0u8; 24];
        for u in [0u64, 1, 9, 10, 99, 100, 999, 1000, 123_456_789, u64::MAX] {
            assert_eq!(format_u64_stack(u, &mut buf), u.to_string());
        }
        for i in [
            i64::MIN,
            -1000,
            -100,
            -99,
            -10,
            -9,
            -1,
            0,
            1,
            9,
            10,
            99,
            100,
            i64::MAX,
        ] {
            assert_eq!(format_i64_stack(i, &mut buf), i.to_string());
        }

        let got = tmpl.render(&msgs, Some(&tools), &opts).unwrap();
        assert!(
            got.contains(r#"def={"z": "café", "a": "ok", "nums": [0, 9, 10, 99, 100, -42]}"#)
                && got
                    .contains(r#"ea_f={"z": "café", "a": "ok", "nums": [0, 9, 10, 99, 100, -42]}"#)
                && got
                    .contains(r#"ea_n={"z": "café", "a": "ok", "nums": [0, 9, 10, 99, 100, -42]}"#)
                && got.contains(
                    r#"ea_t={"z": "caf\u00e9", "a": "ok", "nums": [0, 9, 10, 99, 100, -42]}"#
                )
                && got.contains(
                    r#"ea_sort={"a": "ok", "nums": [0, 9, 10, 99, 100, -42], "z": "café"}"#
                )
                && got.contains("ints=[0, 9, 10, 99, 100, -42]"),
            "{got}"
        );

        // Positional dict and bad `ensure_ascii` type must still fail.
        let pos_dict =
            JinjaChatTemplate::compile("{{ tools[0]|tojson({'ensure_ascii': false}) }}").unwrap();
        assert!(pos_dict.render(&msgs, Some(&tools), &opts).is_err());
        let bad_type =
            JinjaChatTemplate::compile("{{ tools[0]|tojson(ensure_ascii=123) }}").unwrap();
        assert!(bad_type.render(&msgs, Some(&tools), &opts).is_err());
    }

    fn assistant_call(
        content: impl Into<String>,
        tool_calls: Vec<crate::chat::ToolCallMessage>,
    ) -> Message {
        Message {
            role: "assistant".into(),
            content: content.into(),
            reasoning: None,
            tool_calls,
            tool_call_id: None,
        }
    }

    fn tool_reply(call_id: impl Into<String>, content: impl Into<String>) -> Message {
        Message {
            role: "tool".into(),
            content: content.into(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: Some(call_id.into()),
        }
    }

    #[test]
    fn dictsort_items_split_trim_and_methods_match_stock_semantics() {
        let src = concat!(
            "ds_tool={{ tools[0]|dictsort|tojson }}|",
            "ds_rev={{ tools[0]|dictsort(reverse=true)|tojson }}|",
            "ds_cs={{ tools[0]|dictsort(case_sensitive=true)|tojson }}|",
            "ds_arg={{ messages[1].tool_calls[0].function.arguments|dictsort|tojson }}|",
            "it_arg={{ messages[1].tool_calls[0].function.arguments.items()|list|tojson }}|",
            "sp0={{ 'hello world'.split('<missing>')|tojson }}|",
            "sp1={{ ''|split('<missing>')|tojson }}|",
            "sp2={{ 'a,b,c'|split(',', 0)|tojson }}|",
            "sp3={{ 'a,b,c'|split(',', 1)|tojson }}|",
            "sp4={{ 'a b  c'.split()|tojson }}|",
            "sp_safe={{ ('plain'|safe|split('x'))[0] is safe }}|",
            "tr_u={{ ('\u{00a0}hi\u{2003}')|trim }}|",
            "tr_utf8={{ '日本語'|trim }}|",
            "st_u={{ ('\u{00a0}hi\u{2003}').strip() }}|",
            "st_l={{ '  abc  '.lstrip() }}|",
            "st_r={{ '  abc  '.rstrip() }}|",
            "rp={{ 'abc'.replace('b', 'X') }}"
        );
        let tmpl = JinjaChatTemplate::compile(src).unwrap();
        let tools = vec![serde_json::from_str(r#"{"b": 1, "A": 2, "a": 3}"#).unwrap()];
        let call = crate::chat::ToolCallMessage {
            id: Some("c1".into()),
            name: "read".into(),
            arguments: serde_json::from_str(r#"{"z": 1, "a": "ok"}"#).unwrap(),
        };
        let msgs = [Message::user("hi"), assistant_call("", vec![call])];
        let opts = RenderOptions::default();
        let first = tmpl.render(&msgs, Some(&tools), &opts).unwrap();
        // Turn N+1 forces prefix `msg_values` reuse (warming `JsonMapObj` caches).
        let mut turn2 = msgs.to_vec();
        turn2.push(tool_reply("c1", "done"));
        let second = tmpl.render(&turn2, Some(&tools), &opts).unwrap();
        assert_eq!(first, second);
        let fresh = JinjaChatTemplate::compile(src)
            .unwrap()
            .render(&turn2, Some(&tools), &opts)
            .unwrap();
        assert_eq!(second, fresh);
        assert!(
            first.contains(r#"ds_arg=[["a", "ok"], ["z", 1]]"#)
                && first.contains(r#"it_arg=[["z", 1], ["a", "ok"]]"#)
                && first.contains(r#"sp0=["hello world"]"#)
                && first.contains(r#"sp1=[""]"#)
                && first.contains(r#"sp2=["a,b,c"]"#)
                && first.contains(r#"sp3=["a", "b,c"]"#)
                && first.contains(r#"sp4=["a", "b", "c"]"#)
                && first.contains("sp_safe=True")
                && first.contains("tr_u=hi|")
                && first.contains("tr_utf8=日本語|")
                && first.contains("st_u=hi|")
                && first.contains("st_l=abc  |")
                && first.contains("st_r=  abc|")
                && first.contains("rp=aXc"),
            "{first}"
        );
    }

    #[test]
    fn render_cache_exact_prefix_growth_discrimination_and_concurrency() {
        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/chat_templates");
        let qwen_src = std::fs::read_to_string(format!("{base}/qwen38.jinja")).unwrap();
        let glm_src = std::fs::read_to_string(format!("{base}/glm53.jinja")).unwrap();
        let gemma_src = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/chat-templates/gemma4-canonical-12b-26b.jinja"
        ))
        .unwrap();

        let tools_a = vec![json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Path"},
                        "limit": {"type": "integer", "description": "Lines"}
                    },
                    "required": ["path"]
                }
            }
        })];
        let tools_b = vec![json!({
            "type": "function",
            "function": {
                "name": "grep",
                "description": "Search files",
                "parameters": {
                    "type": "object",
                    "properties": {"pattern": {"type": "string"}},
                    "required": ["pattern"]
                }
            }
        })];

        // 1. Multi-turn growth replaces parent in-place (1 slot per session)
        //    and matches fresh uncached renders byte-for-byte across all 3 families.
        for (name, src) in [
            ("qwen38", &qwen_src),
            ("glm53", &glm_src),
            ("gemma4", &gemma_src),
        ] {
            let tmpl = JinjaChatTemplate::compile(src).unwrap();
            let opts = RenderOptions::default();
            let mut history = vec![
                Message::system("You are a coding assistant."),
                Message::user("Inspect main.rs"),
            ];
            let r1 = tmpl.render(&history, Some(&tools_a), &opts).unwrap();
            let r1_exact = tmpl.render(&history, Some(&tools_a), &opts).unwrap();
            assert_eq!(r1, r1_exact, "{name} exact hit");
            assert_eq!(tmpl.render_cache.lock().unwrap().len(), 1, "{name}");

            for turn in 0..4 {
                history.push(assistant_call(
                    format!("Checking turn {turn}."),
                    vec![crate::chat::ToolCallMessage {
                        id: Some(format!("call_{turn}")),
                        name: "read_file".into(),
                        arguments: json!({"path": format!("src/f{turn}.rs"), "limit": 100 + turn}),
                    }],
                ));
                history.push(tool_reply(
                    format!("call_{turn}"),
                    format!("fn f{turn}() {{}}"),
                ));
                let cached = tmpl.render(&history, Some(&tools_a), &opts).unwrap();
                let cached_exact = tmpl.render(&history, Some(&tools_a), &opts).unwrap();
                let fresh = JinjaChatTemplate::compile(src)
                    .unwrap()
                    .render(&history, Some(&tools_a), &opts)
                    .unwrap();
                assert_eq!(cached, fresh, "{name} turn {turn} continuation");
                assert_eq!(cached_exact, fresh, "{name} turn {turn} exact");
                // Advancing the same session replaces its parent entry in-place.
                assert_eq!(
                    tmpl.render_cache.lock().unwrap().len(),
                    1,
                    "{name} turn {turn}"
                );
            }

            // Forked branch shares prefix `msg_values` without replacing sibling.
            let mut fork_b = history[..history.len() - 1].to_vec();
            fork_b.push(tool_reply("call_3", "alternate tool output"));
            let fork_cached = tmpl.render(&fork_b, Some(&tools_a), &opts).unwrap();
            let fork_fresh = JinjaChatTemplate::compile(src)
                .unwrap()
                .render(&fork_b, Some(&tools_a), &opts)
                .unwrap();
            assert_eq!(fork_cached, fork_fresh, "{name} fork");
            assert_eq!(
                tmpl.render_cache.lock().unwrap().len(),
                2,
                "{name} fork len"
            );
            assert!(tmpl.render_cache.lock().unwrap().total_bytes() > 0);
        }

        // 2. Strict key discrimination: key order, -0.0 vs 0.0, 1 vs 1.0,
        //    RenderOptions, and tools changes never alias.
        let strict_tmpl = JinjaChatTemplate::compile(concat!(
            "agp={{ add_generation_prompt }}|",
            "et={{ enable_thinking }}|",
            "re={{ reasoning_effort }}|",
            "pt={{ preserve_thinking }}|",
            "tools={{ tools|tojson if tools else 'none' }}|",
            "arg={{ messages[0].tool_calls[0].function.arguments|tojson if messages[0].tool_calls else '' }}"
        ))
        .unwrap();
        let make_msg = |raw_args: &str| {
            vec![assistant_call(
                "",
                vec![crate::chat::ToolCallMessage {
                    id: Some("c".into()),
                    name: "f".into(),
                    arguments: serde_json::from_str(raw_args).unwrap(),
                }],
            )]
        };
        let base_opts = RenderOptions::default();
        for (raw, want_arg) in [
            (r#"{"z": 1, "a": 2}"#, r#"{"z": 1, "a": 2}"#),
            (r#"{"a": 2, "z": 1}"#, r#"{"a": 2, "z": 1}"#),
            (r#"{"v": 1}"#, r#"{"v": 1}"#),
            (r#"{"v": 1.0}"#, r#"{"v": 1.0}"#),
            (r#"{"v": 0.0}"#, r#"{"v": 0.0}"#),
            (r#"{"v": -0.0}"#, r#"{"v": -0.0}"#),
        ] {
            let out = strict_tmpl
                .render(&make_msg(raw), None, &base_opts)
                .unwrap();
            assert!(out.ends_with(&format!("arg={want_arg}")), "{out}");
        }
        let m0 = make_msg(r#"{"a": 1}"#);
        let o_agp = RenderOptions {
            add_generation_prompt: false,
            ..RenderOptions::default()
        };
        let o_et = RenderOptions {
            enable_thinking: Some(false),
            ..RenderOptions::default()
        };
        let o_re = RenderOptions {
            reasoning_effort: Some("high".into()),
            ..RenderOptions::default()
        };
        let o_pt = RenderOptions {
            preserve_thinking: Some(true),
            ..RenderOptions::default()
        };
        assert_ne!(
            strict_tmpl.render(&m0, None, &base_opts).unwrap(),
            strict_tmpl.render(&m0, None, &o_agp).unwrap()
        );
        assert_ne!(
            strict_tmpl.render(&m0, None, &base_opts).unwrap(),
            strict_tmpl.render(&m0, None, &o_et).unwrap()
        );
        assert_ne!(
            strict_tmpl.render(&m0, None, &base_opts).unwrap(),
            strict_tmpl.render(&m0, None, &o_re).unwrap()
        );
        assert_ne!(
            strict_tmpl.render(&m0, None, &base_opts).unwrap(),
            strict_tmpl.render(&m0, None, &o_pt).unwrap()
        );
        assert_ne!(
            strict_tmpl.render(&m0, Some(&tools_a), &base_opts).unwrap(),
            strict_tmpl.render(&m0, Some(&tools_b), &base_opts).unwrap()
        );
        assert_ne!(
            strict_tmpl.render(&m0, None, &base_opts).unwrap(),
            strict_tmpl.render(&m0, Some(&tools_a), &base_opts).unwrap()
        );

        // 3. Invalid tool arguments in suffix still fail and never pollute cache.
        let mut bad_hist = m0.clone();
        bad_hist.push(assistant_call(
            "",
            vec![crate::chat::ToolCallMessage {
                id: Some("bad".into()),
                name: "broken".into(),
                arguments: json!(42),
            }],
        ));
        let before_len = strict_tmpl.render_cache.lock().unwrap().len();
        assert!(strict_tmpl.render(&bad_hist, None, &base_opts).is_err());
        assert_eq!(strict_tmpl.render_cache.lock().unwrap().len(), before_len);

        // 4. LRU capacity bound (<= RENDER_CACHE_CAPACITY entries) and oversized entry refusal.
        let cap_tmpl = JinjaChatTemplate::compile("{{ messages[0].content }}").unwrap();
        for i in 0..(RENDER_CACHE_CAPACITY + 16) {
            let m = [Message::user(format!("session-{i}"))];
            assert_eq!(
                cap_tmpl.render(&m, None, &base_opts).unwrap(),
                format!("session-{i}")
            );
        }
        assert_eq!(
            cap_tmpl.render_cache.lock().unwrap().len(),
            RENDER_CACHE_CAPACITY
        );
        // 3 MiB input yields ~9 MiB total charge (> MAX_RENDER_ENTRY_BYTES = 8 MiB)
        // while staying under MAX_RENDER_OUTPUT_BYTES (8 MiB).
        let huge = [Message::user("x".repeat(3 * 1024 * 1024))];
        assert_eq!(
            cap_tmpl.render(&huge, None, &base_opts).unwrap().len(),
            3 * 1024 * 1024
        );
        // Oversized entry (> MAX_RENDER_ENTRY_BYTES) is skipped without disturbing LRU.
        assert_eq!(
            cap_tmpl.render_cache.lock().unwrap().len(),
            RENDER_CACHE_CAPACITY
        );
        assert!(cap_tmpl.render_cache.lock().unwrap().total_bytes() <= MAX_RENDER_CACHE_BYTES);
        const {
            assert!(MAX_RENDER_ENTRY_BYTES <= MAX_RENDER_CACHE_BYTES);
        }

        // 5. Concurrent access across 8 threads matches uncached reference.
        let shared = std::sync::Arc::new(JinjaChatTemplate::compile(&qwen_src).unwrap());
        let h_a = vec![Message::system("sys"), Message::user("question A")];
        let h_b = vec![Message::system("sys"), Message::user("question B")];
        let want_a = JinjaChatTemplate::compile(&qwen_src)
            .unwrap()
            .render(&h_a, Some(&tools_a), &base_opts)
            .unwrap();
        let want_b = JinjaChatTemplate::compile(&qwen_src)
            .unwrap()
            .render(&h_b, Some(&tools_b), &base_opts)
            .unwrap();
        let handles: Vec<_> = (0..8)
            .map(|tid| {
                let tmpl = std::sync::Arc::clone(&shared);
                let ha = h_a.clone();
                let hb = h_b.clone();
                let ta = tools_a.clone();
                let tb = tools_b.clone();
                let wa = want_a.clone();
                let wb = want_b.clone();
                std::thread::spawn(move || {
                    let o = RenderOptions::default();
                    for step in 0..24 {
                        if (tid + step) % 2 == 0 {
                            assert_eq!(tmpl.render(&ha, Some(&ta), &o).unwrap(), *wa);
                        } else {
                            assert_eq!(tmpl.render(&hb, Some(&tb), &o).unwrap(), *wb);
                        }
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn avx2_and_swar_json_escape_scanners_match_scalar_for_every_byte_and_offset() {
        // Exhaustive 256-byte x 65-offset verification across AVX2 (32B) and
        // SWAR (8B) boundaries for both `ensure_ascii == false` and `true`.
        let mut buf = [b'a'; 72];
        for byte in 0u8..=255 {
            let want_utf8 = JSON_ESCAPE_LUT[byte as usize] != 0;
            let want_ascii = byte >= 0x7f || want_utf8;
            for pos in 0..=64 {
                buf[pos] = byte;
                let slice = &buf[..65];
                let expected_utf8 = if want_utf8 { pos } else { slice.len() };
                let expected_ascii = if want_ascii { pos } else { slice.len() };
                assert_eq!(
                    find_next_json_escape(slice, 0),
                    expected_utf8,
                    "utf8 mismatch byte=0x{byte:02x} pos={pos}"
                );
                assert_eq!(
                    find_next_json_escape_swar(slice, 0),
                    expected_utf8,
                    "utf8 swar mismatch byte=0x{byte:02x} pos={pos}"
                );
                assert_eq!(
                    find_next_json_escape_ascii(slice, 0),
                    expected_ascii,
                    "ascii mismatch byte=0x{byte:02x} pos={pos}"
                );
                assert_eq!(
                    find_next_json_escape_ascii_swar(slice, 0),
                    expected_ascii,
                    "ascii swar mismatch byte=0x{byte:02x} pos={pos}"
                );
                // Also test non-zero starting offset across 0..=33.
                if pos > 0 {
                    let start = pos.saturating_sub(33);
                    assert_eq!(find_next_json_escape(slice, start), expected_utf8);
                    assert_eq!(find_next_json_escape_ascii(slice, start), expected_ascii);
                }
                buf[pos] = b'a';
            }
        }

        // Verify `write_json_string` byte-exact parity against scalar oracle on
        // controls, quotes, backslashes, DEL (0x7f), 2/3/4-byte UTF-8, and long runs.
        let mut rich = String::new();
        rich.push_str(&"x".repeat(45));
        for c in 0u8..=0x7f {
            rich.push(c as char);
        }
        rich.push_str(&"y".repeat(64));
        rich.push_str("café — 日本語 🚀 \"quoted\\path\"\t\r\n\x08\x0c\x7f");
        rich.push_str(&"z".repeat(129));

        struct StrSink(String);
        impl JsonSink for StrSink {
            fn write_str(&mut self, s: &str) -> std::result::Result<(), MjError> {
                self.0.push_str(s);
                Ok(())
            }
        }
        let reference_write = |s: &str, ensure_ascii: bool| -> String {
            let mut out = String::with_capacity(s.len() + 2);
            out.push('"');
            for ch in s.chars() {
                let code = ch as u32;
                if code < 0x7f {
                    let esc = JSON_ESCAPE_LUT[code as usize];
                    if esc == 0 {
                        out.push(ch);
                    } else if esc == 1 {
                        out.push_str(&format!("\\u{code:04x}"));
                    } else {
                        out.push_str(short_json_escape(esc));
                    }
                } else if !ensure_ascii {
                    out.push(ch);
                } else {
                    for unit in ch.encode_utf16(&mut [0; 2]) {
                        out.push_str(&format!("\\u{unit:04x}"));
                    }
                }
            }
            out.push('"');
            out
        };

        for ensure_ascii in [false, true] {
            let mut sink = StrSink(String::new());
            write_json_string(&rich, ensure_ascii, &mut sink).unwrap();
            assert_eq!(
                sink.0,
                reference_write(&rich, ensure_ascii),
                "write_json_string mismatch for ensure_ascii={ensure_ascii}"
            );
        }
    }

    #[test]
    #[ignore = "CPU A/B microbenchmark for AVX2 vs SWAR/scalar JSON escape scanning in chat_jinja"]
    fn bench_tojson_escape_scanners() {
        struct CountingSink {
            out: String,
        }
        impl JsonSink for CountingSink {
            fn write_str(&mut self, s: &str) -> std::result::Result<(), MjError> {
                self.out.push_str(s);
                Ok(())
            }
        }
        // 16 KiB realistic code/tool-argument payload with occasional newlines/quotes.
        let mut payload = String::with_capacity(16 * 1024);
        while payload.len() < 16 * 1024 {
            payload.push_str(
                "fn process_request(ctx: &Context, slot: usize) -> Result<usize> { // normal ASCII run of code\n",
            );
            payload.push_str("    let key = \"tool_call_argument_value_0123456789abcdef\";\n");
        }
        let bytes = payload.as_bytes();
        let iters = 5_000u32;

        // 1) ensure_ascii == false: AVX2+SWAR vs SWAR-only scanner.
        let mut sink_new = CountingSink {
            out: String::with_capacity(payload.len() + 1024),
        };
        for _ in 0..200 {
            sink_new.out.clear();
            write_json_string(std::hint::black_box(&payload), false, &mut sink_new).unwrap();
        }
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            sink_new.out.clear();
            write_json_string(std::hint::black_box(&payload), false, &mut sink_new).unwrap();
            std::hint::black_box(sink_new.out.len());
        }
        let utf8_new_ns = t0.elapsed().as_secs_f64() * 1e9 / f64::from(iters);

        let mut sink_swar = CountingSink {
            out: String::with_capacity(payload.len() + 1024),
        };
        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            sink_swar.out.clear();
            sink_swar.write_str("\"").unwrap();
            let mut rs = 0usize;
            let mut i = find_next_json_escape_swar(std::hint::black_box(bytes), 0);
            while i < bytes.len() {
                if rs < i {
                    sink_swar.write_str(&payload[rs..i]).unwrap();
                }
                let esc = JSON_ESCAPE_LUT[bytes[i] as usize];
                if esc == 1 {
                    write_u16_escape(u16::from(bytes[i]), &mut sink_swar).unwrap();
                } else {
                    sink_swar.write_str(short_json_escape(esc)).unwrap();
                }
                rs = i + 1;
                i = find_next_json_escape_swar(bytes, rs);
            }
            if rs < bytes.len() {
                sink_swar.write_str(&payload[rs..]).unwrap();
            }
            sink_swar.write_str("\"").unwrap();
            std::hint::black_box(sink_swar.out.len());
        }
        let utf8_old_ns = t1.elapsed().as_secs_f64() * 1e9 / f64::from(iters);
        assert_eq!(sink_new.out, sink_swar.out);

        // 2) ensure_ascii == true: AVX2+SWAR vs old 1-byte scalar loop.
        let t2 = std::time::Instant::now();
        for _ in 0..iters {
            sink_new.out.clear();
            write_json_string(std::hint::black_box(&payload), true, &mut sink_new).unwrap();
            std::hint::black_box(sink_new.out.len());
        }
        let ascii_new_ns = t2.elapsed().as_secs_f64() * 1e9 / f64::from(iters);

        let t3 = std::time::Instant::now();
        for _ in 0..iters {
            sink_swar.out.clear();
            sink_swar.write_str("\"").unwrap();
            let mut rs = 0usize;
            let mut i = 0usize;
            while i < bytes.len() {
                let b = bytes[i];
                if b < 0x7f {
                    let esc = JSON_ESCAPE_LUT[b as usize];
                    if esc == 0 {
                        i += 1;
                        continue;
                    }
                    if rs < i {
                        sink_swar.write_str(&payload[rs..i]).unwrap();
                    }
                    if esc == 1 {
                        write_u16_escape(u16::from(b), &mut sink_swar).unwrap();
                    } else {
                        sink_swar.write_str(short_json_escape(esc)).unwrap();
                    }
                    i += 1;
                    rs = i;
                } else {
                    if rs < i {
                        sink_swar.write_str(&payload[rs..i]).unwrap();
                    }
                    let ch = payload[i..].chars().next().unwrap();
                    for unit in ch.encode_utf16(&mut [0; 2]) {
                        write_u16_escape(*unit, &mut sink_swar).unwrap();
                    }
                    i += ch.len_utf8();
                    rs = i;
                }
            }
            if rs < bytes.len() {
                sink_swar.write_str(&payload[rs..]).unwrap();
            }
            sink_swar.write_str("\"").unwrap();
            std::hint::black_box(sink_swar.out.len());
        }
        let ascii_old_ns = t3.elapsed().as_secs_f64() * 1e9 / f64::from(iters);
        assert_eq!(sink_new.out, sink_swar.out);

        eprintln!(
            "BENCH_CHAT_JINJA_ESCAPE utf8_swar_ns={utf8_old_ns:.1} utf8_avx2_ns={utf8_new_ns:.1} utf8_speedup={:.2}x | ascii_scalar_ns={ascii_old_ns:.1} ascii_avx2_ns={ascii_new_ns:.1} ascii_speedup={:.2}x",
            utf8_old_ns / utf8_new_ns,
            ascii_old_ns / ascii_new_ns
        );
    }
}
