# Ember fork of minijinja 2.24.0

This is an unmodified copy of `minijinja` 2.24.0 from crates.io except for the
operator bounds introduced for david/ember review 2040 (B9). The fork exists
because the `*` and `+` operators are evaluated by the VM before any filter
runs, so a template could ask for a 24 TB lazy sequence (`[1] * 10^12`) or a
100 MB string (`"x" * 100000000`) without entering a filter at all.

Behavioral changes are confined to `src/value/ops.rs`, `src/value/argtypes.rs`,
`src/vm/mod.rs` and `src/compiler/ast.rs`. Four trailing spaces in upstream
`src/syntax.rs` doc comments were also removed so `git diff --check` is clean:

- repeated string output is capped at 8 MiB (was 100 MB);
- repeated sequence length is checked with `checked_mul` and capped at 2^18
  elements before an iterator is built; an empty sequence is short-circuited;
- string `+` and `~` concatenation is capped at 8 MiB before the result is
  allocated (`try_string_concat` is used by the VM and constant folder);
- `String`, `Cow<str>` and `StringInput` argument conversion runs the recursive
  content/structure budget before `Value::to_string`. This central `ArgType`
  boundary covers every registered filter, test and function that accepts one
  of those types, including select/reject test names, selectattr/rejectattr
  names, `raise_exception` and `startingwith`/`endingwith`. A root string is
  still borrowed unchanged; only non-string values are walked.
- The recursive walkers descend into compound map keys and charge nested Bytes
  by their actual escaped Debug spelling instead of a flat 32-byte/1-byte leaf
  charge or a four-byte worst case: one byte per printable input byte, two for
  `\t`/`\n`/`\r`/`'`/`\`, four for every other byte, plus the three-byte
  `b'...'` wrapper (the quote is literal in `Debug for Value`). A root under
  `Display` keeps its lossy-UTF-8 charge.
- `Output::begin_capture` and macro result buffers use `BoundedString`, an
  8 MiB `fmt::Write` sink that refuses the first over-limit write. Each active
  capture has its own byte budget; `begin_capture` saves the enclosing usage
  and `end_capture` restores it, so sequential captures start clean and a nested
  value is charged to the outer capture only when written there. The vendor's
  public `Template::render`, `Template::render_captured`,
  `State::render_block` and `State::format` destinations use the same bound as
  defence in depth.

The limits match `MAX_RENDER_OUTPUT_BYTES` and
`MAX_MATERIALIZED_ELEMENTS` in `crates/ember-core/src/chat_jinja.rs`. Keep the
two copies in sync. The audit table, registered-surface inventory and the
allocator-backed regressions are in
`docs/history/108-chat-template-resource-boundary.md`,
`docs/history/109-chat-template-compound-value-bounds.md`,
`docs/history/110-chat-template-argument-stringification-bounds.md` and
`docs/history/112-chat-template-bytes-and-sequential-captures.md`.

License: Apache-2.0, copied from the upstream crate (`LICENSE`).
