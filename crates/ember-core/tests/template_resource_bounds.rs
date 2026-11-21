//! Repeated iterables/strings, materialising filters and
//! `tojson` must refuse template-controlled allocations before they reach the
//! allocator. This test measures the process allocator through a per-thread
//! accounting wrapper; a typed error alone would not prove that the 24 TB /
//! >1 GiB intermediate was never requested.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use ember_core::chat::Message;
use ember_core::chat_jinja::{render_chat_template, MAX_RENDER_OUTPUT_BYTES};
use ember_core::RenderOptions;

struct TrackingAllocator;

/// A per-thread replacement for `AtomicUsize` with the handful of operations
/// the allocator and the gates use. The harness runs several of these tests at
/// once; a process-wide counter needs a lock around every measured render and
/// charges one test's 8 MiB fixture to another. Every allocation a measured
/// render makes is on the test thread, so per-thread counters are exact for
/// that window and the gates run in parallel.
macro_rules! thread_counter {
    ($type:ident, $cell:ident) => {
        struct $type;

        thread_local! {
            static $cell: Cell<usize> = const { Cell::new(0) };
        }

        // Each counter uses a subset of the operations: CURRENT adds and
        // subtracts, PEAK and SINGLE reset and take a maximum.
        #[allow(dead_code)]
        impl $type {
            fn load(&self, _: Ordering) -> usize {
                $cell.try_with(Cell::get).unwrap_or(0)
            }

            fn store(&self, value: usize, _: Ordering) {
                let _ = $cell.try_with(|cell| cell.set(value));
            }

            fn fetch_add(&self, size: usize, _: Ordering) -> usize {
                $cell
                    .try_with(|cell| {
                        let previous = cell.get();
                        cell.set(previous.saturating_add(size));
                        previous
                    })
                    .unwrap_or(0)
            }

            fn fetch_sub(&self, size: usize, _: Ordering) {
                let _ = $cell.try_with(|cell| cell.set(cell.get().saturating_sub(size)));
            }

            fn fetch_max(&self, value: usize, _: Ordering) {
                let _ = $cell.try_with(|cell| cell.set(cell.get().max(value)));
            }
        }
    };
}

thread_counter!(CurrentCounter, CURRENT_BYTES);
thread_counter!(PeakCounter, PEAK_BYTES);
thread_counter!(SingleCounter, SINGLE_BYTES);

static CURRENT: CurrentCounter = CurrentCounter;
static PEAK: PeakCounter = PeakCounter;
static SINGLE: SingleCounter = SingleCounter;

fn record(size: usize) {
    let current = CURRENT.fetch_add(size, Ordering::SeqCst) + size;
    PEAK.fetch_max(current, Ordering::SeqCst);
    SINGLE.fetch_max(size, Ordering::SeqCst);
}

// SAFETY: every method forwards its caller's layout/pointer contract to the
// same `System` implementation (`alloc`, `alloc_zeroed`, `dealloc`, `realloc`)
// and only records the size; it neither invents a pointer nor changes an
// alignment. The counters are per-thread test instrumentation.
unsafe impl GlobalAlloc for TrackingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = System.alloc(layout);
        if !pointer.is_null() {
            record(layout.size());
        }
        pointer
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let pointer = System.alloc_zeroed(layout);
        if !pointer.is_null() {
            record(layout.size());
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        System.dealloc(pointer, layout);
        CURRENT.fetch_sub(layout.size(), Ordering::SeqCst);
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_pointer = System.realloc(pointer, layout, new_size);
        if !new_pointer.is_null() {
            if new_size >= layout.size() {
                record(new_size - layout.size());
            } else {
                CURRENT.fetch_sub(layout.size() - new_size, Ordering::SeqCst);
            }
        }
        new_pointer
    }
}

#[global_allocator]
static ALLOCATOR: TrackingAllocator = TrackingAllocator;

fn render(template: &str) -> Result<String, String> {
    let messages = [Message::user("resource bound")];
    render_chat_template(template, &messages, None, &RenderOptions::default())
        .map_err(|error| error.to_string())
}

/// A refusal is a control-flow decision, not a performance claim. These bounds
/// are hang detectors: debug builds run the template interpreter roughly ten
/// times slower than release, so the deadline is scaled by profile instead of
/// leaving a bound whose outcome depends on the build. The fixtures are also
/// sized (see `compound_map_keys_are_budgeted_before_stringification`) so the
/// measured window covers the budget walk, not fixture construction.
fn refusal_deadline() -> Duration {
    if cfg!(debug_assertions) {
        Duration::from_secs(60)
    } else {
        Duration::from_secs(5)
    }
}

fn refusal_cases() -> Vec<(&'static str, &'static str)> {
    vec![
        // Literal B9 template, and the same shape with a
        // computed multiplier so the refusal cannot depend on literal folding.
        (
            "{{ ([1] * 1000000000000) | list | length }}",
            "repeated sequence is too large",
        ),
        (
            "{{ ([1] * 1e12) | list | length }}",
            "repeated sequence is too large",
        ),
        (
            "{% set n = 1000000000000 %}{{ ([1] * n) | list | length }}",
            "repeated sequence is too large",
        ),
        (
            "{{ (\"x\" * 40000000) | list | length }}",
            "repeated string is too large",
        ),
        (
            "{% set n = 40000000 %}{{ (\"x\" * n) | list | length }}",
            "repeated string is too large",
        ),
        (
            "{{ ([1] * 1000000000000) | tojson }}",
            "repeated sequence is too large",
        ),
        (
            "{{ (range(100000) | chain(range(100000))) ~ '' }}",
            "concatenate",
        ),
        // Declared lengths are refused before `Vec::with_capacity`; these do
        // not rely on the repeated-sequence operator.
        (
            "{{ (range(100000) | chain(range(100000), range(100000), range(100000))) | list | length }}",
            "materialization limit",
        ),
        (
            "{{ (range(100000) | chain(range(100000), range(100000), range(100000))) | sort | length }}",
            "materialization limit",
        ),
        (
            "{{ (range(100000) | chain(range(100000), range(100000), range(100000))) | unique | length }}",
            "materialization limit",
        ),
        (
            "{{ (range(100000) | chain(range(100000), range(100000), range(100000))) | map('string') | length }}",
            "materialization limit",
        ),
        (
            "{{ (range(100000) | chain(range(100000), range(100000), range(100000))) | join(',') }}",
            "materialization limit",
        ),
        (
            "{{ (range(100000) | chain(range(100000), range(100000), range(100000))) | batch(2) | length }}",
            "materialization limit",
        ),
        (
            "{{ (range(100000) | chain(range(100000), range(100000), range(100000))) | slice(2) | length }}",
            "materialization limit",
        ),
        // String output filters with a template-controlled width/estimate.
        ("{{ 'x'|indent(width=1000000000) }}", "indent width"),
        ("{{ '%1000000000s'|format('x') }}", "field width"),
        ("{{ '%+1000000000s'|format('x') }}", "field width"),
        ("{{ ('ab' * 1000000)|replace('a', 'xxxxxxxx') }}", "estimated output"),
        // The Python string methods share the same bounds.
        ("{{ ('ab' * 1000000).replace('a', 'xxxxxxxx') }}", "estimated output"),
        ("{{ ('ab' * 1000000).split('') | length }}", "materialization limit"),
    ]
}

#[test]
fn hostile_templates_are_refused_before_the_allocator() {
    for (template, expected) in refusal_cases() {
        let baseline = CURRENT.load(Ordering::SeqCst);
        PEAK.store(baseline, Ordering::SeqCst);
        let started = Instant::now();
        let error = render(template).expect_err("hostile template must be refused");
        assert!(
            error.contains(expected),
            "{template}: expected {expected:?}, got {error}"
        );
        assert!(
            started.elapsed() < refusal_deadline(),
            "{template}: refusal was not quick ({:?})",
            started.elapsed()
        );
        let peak = PEAK.load(Ordering::SeqCst);
        let allocated = peak.saturating_sub(baseline);
        assert!(
            allocated < MAX_RENDER_OUTPUT_BYTES,
            "{template}: refusal allocated {allocated} bytes, over the {MAX_RENDER_OUTPUT_BYTES}-byte render bound"
        );
    }
}

#[test]
fn ordinary_materialising_filters_are_byte_identical() {
    let cases = [
        ("{{ [3, 1, 2] | sort | join(',') }}", "1,2,3"),
        ("{{ [3, 1, 2] | sort(reverse=true) | join(',') }}", "3,2,1"),
        ("{{ [1, 2, 1, 3] | unique | join(',') }}", "1,2,3"),
        ("{{ [1, 2, 3] | map('string') | join('-') }}", "1-2-3"),
        ("{{ [1, 2, 3] | list | length }}", "3"),
        ("{{ 'abc' | list | length }}", "3"),
        ("{{ ([1] * 3) | join(',') }}", "1,1,1"),
        ("{{ 'ab' * 3 }}", "ababab"),
        ("{{ [1, 2, 3, 4] | batch(2) | length }}", "2"),
        ("{{ [1, 2, 3, 4] | slice(2) | length }}", "2"),
        ("{{ [1, 2, 3] | sum }}", "6"),
        ("{{ [1, 2, 3] | min }}/{{ [1, 2, 3] | max }}", "1/3"),
        ("{{ [1, 2, 3] | last }}", "3"),
        ("{{ 'abc' | reverse }}", "cba"),
        ("{{ 'a,b,c' | split(',') | join('|') }}", "a|b|c"),
        ("{{ 'a\\nb' | lines | join('|') }}", "a|b"),
        ("{{ 'a-b' | replace('-', ':') }}", "a:b"),
        ("{{ 'ab' | upper }}/{{ 'AB' | lower }}", "AB/ab"),
        ("{{ 'x' | indent(2, true) }}", "  x"),
        (
            "{{ {'z': 1, 'a': 2} | dictsort | map(attribute=0) | join(',') }}",
            "a,z",
        ),
        (
            "{{ {'z': 1, 'a': 2} | items | map(attribute=0) | join(',') }}",
            "z,a",
        ),
        ("{{ [1, 2, 3, 4] | select('odd') | join(',') }}", "1,3"),
        ("{{ [1, 2, 3, 4] | reject('odd') | join(',') }}", "2,4"),
        ("{{ [1, 2, 3, 4] | selectattr('x') | length }}", "0"),
    ];
    for (template, expected) in cases {
        assert_eq!(render(template).unwrap(), expected, "{template}");
    }
}

#[test]
fn ordinary_tojson_is_byte_identical() {
    assert_eq!(render("{{ [1, 2, 3] | tojson }}").unwrap(), "[1, 2, 3]");
    assert_eq!(
        render("{{ {'b': 2, 'a': [1, 'x']} | tojson }}").unwrap(),
        "{\"b\": 2, \"a\": [1, \"x\"]}"
    );
    assert_eq!(
        render("{{ {'b': 2, 'a': 1} | tojson(sort_keys=true) }}").unwrap(),
        "{\"a\": 1, \"b\": 2}"
    );
}

fn marker(source: &str) -> String {
    // A valid Qwen marker makes the renderer take the same ChatFamily path as a
    // shipped package template; it is not part of the resource test's payload.
    format!("<function=example_function_name>{source}")
}

/// Just under 8 MiB, so the template's own source-string allocation fits inside
/// the tracked render bound while ten copies of it still cannot be stringified.
const NEAR_EIGHT_MIB: usize = MAX_RENDER_OUTPUT_BYTES - 64 * 1024;

fn compound_filter_cases(
    copies: usize,
    string_bytes: usize,
) -> Vec<(&'static str, String, &'static str)> {
    let compound = format!("([(\"x\" * {string_bytes})] * {copies})");
    vec![
        (
            "string",
            marker(&format!("{{{{ ({compound}) | string | length }}}}")),
            "stringification limit",
        ),
        (
            "format",
            marker(&format!("{{{{ \"%s\" | format({compound}) | length }}}}")),
            "stringification limit",
        ),
        (
            "nested join",
            marker(&format!("{{{{ [({compound})] | join(',') | length }}}}")),
            "stringification limit",
        ),
        (
            "~",
            marker(&format!("{{{{ (({compound}) ~ '') | length }}}}")),
            "concatenated compound value is too large",
        ),
        (
            "pprint",
            marker(&format!("{{{{ ({compound}) | pprint | length }}}}")),
            "stringification limit",
        ),
        (
            "replace",
            marker(&format!(
                "{{{{ ({compound}) | replace('x', 'y') | length }}}}"
            )),
            "stringification limit",
        ),
        (
            "escape",
            marker(&format!("{{{{ ({compound}) | escape | length }}}}")),
            "stringification limit",
        ),
        (
            "safe",
            marker(&format!("{{{{ ({compound}) | safe | length }}}}")),
            "stringification limit",
        ),
        (
            "`in`",
            marker(&format!("{{{{ ({compound}) in 'abc' }}}}")),
            "concatenated compound value is too large",
        ),
    ]
}

#[test]
fn compound_values_are_budgeted_before_stringification() {
    for copies in [10usize, 1000] {
        for (name, template, expected) in compound_filter_cases(copies, NEAR_EIGHT_MIB) {
            let baseline = CURRENT.load(Ordering::SeqCst);
            PEAK.store(baseline, Ordering::SeqCst);
            SINGLE.store(0, Ordering::SeqCst);
            let started = Instant::now();
            let error = render(&template)
                .expect_err("a compound stringifier must be refused before it allocates");
            assert!(
                error.contains(expected),
                "{name}/{copies}: expected {expected:?}, got {error}"
            );
            assert!(
                started.elapsed() < refusal_deadline(),
                "{name}/{copies}: refusal was not quick ({:?})",
                started.elapsed()
            );
            let peak = PEAK.load(Ordering::SeqCst);
            let allocated = peak.saturating_sub(baseline);
            // An 8 MiB template string is represented twice by minijinja while
            // it is built (`String` then its owning `Arc<str>`), so the fixture
            // itself has a ~16 MiB peak. What must never happen is a single
            // formatter allocation at or over the render bound; the old paths
            // requested the whole 10x/1000x compound in one `String`.
            assert!(
                allocated < 2 * MAX_RENDER_OUTPUT_BYTES,
                "{name}/{copies}: refusal allocated {allocated} bytes, over twice the {MAX_RENDER_OUTPUT_BYTES}-byte fixture bound"
            );
            let single = SINGLE.load(Ordering::SeqCst);
            assert!(
                single < MAX_RENDER_OUTPUT_BYTES,
                "{name}/{copies}: refusal made a single {single}-byte allocation at or over the {MAX_RENDER_OUTPUT_BYTES}-byte render bound"
            );
        }
    }
}

#[test]
fn exact_eight_mib_marker_templates_are_refused_quickly() {
    for copies in [10usize, 1000] {
        for (name, template, expected) in compound_filter_cases(copies, MAX_RENDER_OUTPUT_BYTES) {
            let baseline = CURRENT.load(Ordering::SeqCst);
            PEAK.store(baseline, Ordering::SeqCst);
            SINGLE.store(0, Ordering::SeqCst);
            let started = Instant::now();
            let error =
                render(&template).expect_err("an exact-8-MiB compound must be a typed refusal");
            assert!(
                error.contains(expected),
                "{name}/{copies}: expected {expected:?}, got {error}"
            );
            assert!(
                started.elapsed() < refusal_deadline(),
                "{name}/{copies}: exact-8-MiB refusal was not quick ({:?})",
                started.elapsed()
            );
            // The fixture's own Arc<str> allocation is 16 bytes over the string
            // payload (the allocator header); the formatter must not add a
            // compound-sized buffer of its own.
            let single = SINGLE.load(Ordering::SeqCst);
            assert!(
                single < MAX_RENDER_OUTPUT_BYTES + 4096,
                "{name}/{copies}: exact-8-MiB refusal made a single {single}-byte allocation"
            );
            let allocated = PEAK.load(Ordering::SeqCst).saturating_sub(baseline);
            assert!(
                allocated < 3 * MAX_RENDER_OUTPUT_BYTES,
                "{name}/{copies}: exact-8-MiB refusal allocated {allocated} bytes (fixture owns two copies)"
            );
        }
    }
}

#[test]
fn ordinary_compound_stringifiers_are_byte_identical() {
    let cases = [
        ("{{ [1, 2, 3] | string }}", "[1, 2, 3]"),
        ("{{ [[1, 2], [3]] | string }}", "[[1, 2], [3]]"),
        ("{{ '%s' | format([1, 2]) }}", "[1, 2]"),
        (
            "{{ [['a', 'b'], ['c']] | join(';') }}",
            "[\"a\", \"b\"];[\"c\"]",
        ),
        ("{{ [1, 2] ~ '' }}", "[1, 2]"),
        ("{{ [1, 2] | pprint }}", "[\n    1,\n    2,\n]"),
        (
            "{{ {'a': [1, 2]} | pprint }}",
            "{\n    \"a\": [\n        1,\n        2,\n    ],\n}",
        ),
        ("{{ [1, 2] | replace('1', 'x') }}", "[x, 2]"),
        ("{{ [1, 2] | escape }}", "[1, 2]"),
        ("{{ [1, 2] | safe }}", "[1, 2]"),
        ("{{ [1, 2] in 'abc' }}", "False"),
        ("{{ 'a,b' | split([',']) }}", "[\"a,b\"]"),
        ("{{ ['a', 'b'] | join([',']) }}", "a[\",\"]b"),
        ("{{ '  a  ' | trim([' a']) }}", ""),
        ("{{ [1, 2] | map('string') | join('-') }}", "1-2"),
    ];
    for (template, expected) in cases {
        assert_eq!(render(template).unwrap(), expected, "{template}");
    }
}

/// The class: argument conversion for the registered filters,
/// tests and functions can stringify a compound before the function body runs.
/// `select`/`reject` test names, `selectattr`/`rejectattr` attribute and test
/// names, `raise_exception`'s message and both `startingwith`/`endingwith`
/// `Cow<str>` parameters are all attacker-controlled template expressions.
fn argument_stringifier_cases(
    copies: usize,
    string_bytes: usize,
) -> Vec<(&'static str, String, &'static str)> {
    let compound = format!("([(\"x\" * {string_bytes})] * {copies})");
    vec![
        (
            "select",
            marker(&format!("{{{{ [1] | select({compound}) | length }}}}")),
            "argument stringification limit",
        ),
        (
            "reject",
            marker(&format!("{{{{ [1] | reject({compound}) | length }}}}")),
            "argument stringification limit",
        ),
        (
            "selectattr attribute",
            marker(&format!(
                "{{{{ [{{'x': 1}}] | selectattr({compound}) | length }}}}"
            )),
            "argument stringification limit",
        ),
        (
            "selectattr test",
            marker(&format!(
                "{{{{ [{{'x': 1}}] | selectattr('x', {compound}) | length }}}}"
            )),
            "argument stringification limit",
        ),
        (
            "rejectattr attribute",
            marker(&format!(
                "{{{{ [{{'x': 1}}] | rejectattr({compound}) | length }}}}"
            )),
            "argument stringification limit",
        ),
        (
            "rejectattr test",
            marker(&format!(
                "{{{{ [{{'x': 1}}] | rejectattr('x', {compound}) | length }}}}"
            )),
            "argument stringification limit",
        ),
        (
            "raise_exception",
            marker(&format!("{{{{ raise_exception({compound}) }}}}")),
            "argument stringification limit",
        ),
        (
            "startingwith argument",
            marker(&format!("{{{{ 'x' is startingwith({compound}) }}}}")),
            "argument stringification limit",
        ),
        (
            "startingwith receiver",
            marker(&format!("{{{{ ({compound}) is startingwith('x') }}}}")),
            "argument stringification limit",
        ),
        (
            "endingwith argument",
            marker(&format!("{{{{ 'x' is endingwith({compound}) }}}}")),
            "argument stringification limit",
        ),
        (
            "endingwith receiver",
            marker(&format!("{{{{ ({compound}) is endingwith('x') }}}}")),
            "argument stringification limit",
        ),
        // `debug` is the one registered builtin that formats its `Rest<Value>`
        // directly instead of through `ArgType`; it now writes through a
        // bounded `fmt::Write` sink.
        (
            "debug",
            marker(&format!("{{{{ debug({compound}) }}}}")),
            "debug: output exceeds",
        ),
    ]
}

#[test]
fn pre_budget_argument_stringifiers_are_refused_quickly() {
    for copies in [10usize, 1000] {
        for (name, template, expected) in
            argument_stringifier_cases(copies, MAX_RENDER_OUTPUT_BYTES)
        {
            let baseline = CURRENT.load(Ordering::SeqCst);
            PEAK.store(baseline, Ordering::SeqCst);
            SINGLE.store(0, Ordering::SeqCst);
            let started = Instant::now();
            let error =
                render(&template).expect_err("a pre-budget argument stringifier must be refused");
            assert!(
                error.contains(expected),
                "{name}/{copies}: expected {expected:?}, got {error}"
            );
            assert!(
                started.elapsed() < refusal_deadline(),
                "{name}/{copies}: refusal was not quick ({:?})",
                started.elapsed()
            );
            let single = SINGLE.load(Ordering::SeqCst);
            assert!(
                single < MAX_RENDER_OUTPUT_BYTES + 4096,
                "{name}/{copies}: refusal made a single {single}-byte allocation"
            );
            let allocated = PEAK.load(Ordering::SeqCst).saturating_sub(baseline);
            assert!(
                allocated < 3 * MAX_RENDER_OUTPUT_BYTES,
                "{name}/{copies}: refusal allocated {allocated} bytes (fixture owns two copies)"
            );
        }
    }
}

#[test]
fn central_argtype_refuses_compounds_before_stringification() {
    use std::borrow::Cow;

    for copies in [10usize, 1000] {
        // The fixture is built before the allocator baseline: this test is
        // about the conversion, not about the template engine building the
        // hostile compound in the first place.
        let hostile = minijinja::value::Value::from(vec![
            minijinja::value::Value::from(
                "x".repeat(MAX_RENDER_OUTPUT_BYTES)
            );
            copies
        ]);
        let args = [hostile];
        let baseline = CURRENT.load(Ordering::SeqCst);
        PEAK.store(baseline, Ordering::SeqCst);
        SINGLE.store(0, Ordering::SeqCst);
        let started = Instant::now();
        let error = minijinja::value::from_args::<(String,)>(&args).expect_err("String conversion");
        assert!(
            error.to_string().contains("argument stringification limit"),
            "String/{copies}: {error}"
        );
        let error =
            minijinja::value::from_args::<(Cow<'_, str>,)>(&args).expect_err("Cow conversion");
        assert!(
            error.to_string().contains("argument stringification limit"),
            "Cow/{copies}: {error}"
        );
        assert!(
            started.elapsed() < refusal_deadline(),
            "ArgType/{copies}: refusal was not quick ({:?})",
            started.elapsed()
        );
        let single = SINGLE.load(Ordering::SeqCst);
        assert!(
            single < 4096,
            "ArgType/{copies}: conversion allocated {single} bytes before refusing"
        );
    }

    // A nested list control keeps the ordinary Display spelling and proves
    // that `String` and `Cow` are byte-identical for accepted compounds.
    let nested = minijinja::value::Value::from(vec![
        minijinja::value::Value::from(vec![
            minijinja::value::Value::from("a"),
            minijinja::value::Value::from("b"),
        ]),
        minijinja::value::Value::from("c"),
    ]);
    let args = [nested];
    let (text,) = minijinja::value::from_args::<(String,)>(&args).unwrap();
    let (cow,) = minijinja::value::from_args::<(Cow<'_, str>,)>(&args).unwrap();
    assert_eq!(text, "[[\"a\", \"b\"], \"c\"]");
    assert_eq!(cow, text);

    // The same control for a nested map, through the central conversion.
    let nested_map = minijinja::value::Value::from_serialize(serde_json::json!({
        "k": [1, 2]
    }));
    let args = [nested_map];
    let (text,) = minijinja::value::from_args::<(String,)>(&args).unwrap();
    let (cow,) = minijinja::value::from_args::<(Cow<'_, str>,)>(&args).unwrap();
    assert_eq!(text, "{\"k\": [1, 2]}");
    assert_eq!(cow, text);
}

#[test]
fn ordinary_argument_conversions_are_byte_identical() {
    let cases = [
        ("{{ [1, 2, 3, 4] | select('odd') | join(',') }}", "1,3"),
        ("{{ [1, 2, 3, 4] | reject('odd') | join(',') }}", "2,4"),
        (
            "{{ [{'x': 1}, {'x': 2}] | selectattr('x', 'odd') | map(attribute='x') | join(',') }}",
            "1",
        ),
        (
            "{{ [{'x': 1}, {'x': 2}] | rejectattr('x', 'odd') | map(attribute='x') | join(',') }}",
            "2",
        ),
        ("{{ [[1, 2], [3]] | select('iterable') | length }}", "2"),
        ("{{ [[1, 2], [3]] | reject('iterable') | length }}", "0"),
        ("{{ 'abc' is startingwith('ab') }}", "True"),
        ("{{ 'abc' is endingwith('bc') }}", "True"),
        ("{{ 'abc' is startingwith('bc') }}", "False"),
        ("{{ 'abc' is endingwith('ab') }}", "False"),
        ("{{ debug('x') }}", "\"x\""),
        ("{{ debug(42) }}", "42"),
    ];
    for (template, expected) in cases {
        assert_eq!(render(template).unwrap(), expected, "{template}");
    }
    let error = render("{{ raise_exception('boom') }}").expect_err("raise_exception must fail");
    assert!(error.contains("boom"), "{error}");
}

/// Printable nested Bytes are charged their actual
/// `escape_ascii` spelling. A 2 MiB printable map key renders to 2,097,160
/// Display bytes (well under the 8 MiB bound), so both the central argument
/// walker and the installed `string` filter must keep it byte-identical.
#[test]
fn printable_bytes_map_keys_and_escaped_bytes_are_byte_identical() {
    use std::collections::BTreeMap;

    let key = minijinja::value::Value::from_bytes(vec![b'x'; 2 * 1024 * 1024]);
    let map = minijinja::value::Value::from_object(BTreeMap::from([(
        key.clone(),
        minijinja::value::Value::from(1),
    )]));
    let actual = format!("{map}");
    assert_eq!(actual.len(), 2_097_160);
    assert!(actual.len() < MAX_RENDER_OUTPUT_BYTES);

    let args = [map.clone()];
    let converted = minijinja::value::from_args::<(String,)>(&args)
        .expect("the central argument walker must accept the printable map");
    assert_eq!(converted.0, actual);

    // The stock `string` filter is the oracle for the installed bounded filter;
    // the ember `ContentBudget` positive path is covered in `chat_jinja` tests.
    let env = minijinja::Environment::new();
    let rendered = env
        .render_str("{{ value | string }}", minijinja::context! { value => map })
        .expect("the string filter must accept the printable map");
    assert_eq!(rendered, actual);

    // Escaped Bytes keep their true per-byte cost (1, 2 or 4 bytes), not just
    // the printable length. The exact total is the sum of escape_ascii lengths.
    let raw = (0..=255).collect::<Vec<u8>>();
    let escaped = minijinja::value::Value::from_bytes(raw.clone());
    let expected_len = 3
        + (0..=255u8)
            .map(|byte| {
                // `Debug for Value` writes a double quote literally.
                if byte == b'"' {
                    1
                } else {
                    byte.escape_ascii().count()
                }
            })
            .sum::<usize>();
    assert_eq!(format!("{escaped:?}").len(), expected_len);

    // A root Bytes uses lossy-UTF-8 Display; a nested Bytes uses the actual
    // escaped Debug spelling. Both must stay byte-identical to the value's own
    // rendering after the argument walker accepts them.
    let converted = minijinja::value::from_args::<(String,)>(std::slice::from_ref(&escaped))
        .expect("all 256 escaped bytes are far below the render bound");
    assert_eq!(converted.0, format!("{escaped}"));
    let nested = minijinja::value::Value::from(vec![minijinja::value::Value::from_bytes(raw)]);
    let converted = minijinja::value::from_args::<(String,)>(std::slice::from_ref(&nested))
        .expect("the nested escaped Bytes are far below the render bound");
    assert_eq!(converted.0, format!("{nested:?}"));
    assert_eq!(format!("{nested:?}").len(), expected_len + 2);
}

/// Sequential captures each start with a clean per-capture
/// budget, while a nested capture is charged to its own buffer and again to
/// the outer buffer only when its value is written there. Every string here is
/// valid and under 8 MiB, so the pre-hardening engine returned these exact
/// bytes instead of a typed capture refusal.
fn capture_positive_cases() -> Vec<(&'static str, &'static str, String)> {
    let looped = std::iter::repeat_n("900000", 10)
        .collect::<Vec<_>>()
        .join(",");
    vec![
        (
            "looped set captures",
            r#"{% for i in range(10) %}{% set x %}{{ "x" * 900000 }}{% endset %}{{ x | length }}{% if not loop.last %},{% endif %}{% endfor %}"#,
            looped.clone(),
        ),
        (
            "two sequential 8 MiB captures",
            r#"{% set a %}{{ "x" * 8388608 }}{% endset %}{% set b %}{{ "x" * 8388608 }}{% endset %}{{ b | length }}"#,
            "8388608".to_string(),
        ),
        (
            "nested 3 MiB literal and 3 MiB inner capture appended once",
            r#"{% set outer %}{{ "x" * 3145728 }}{% set inner %}{{ "x" * 3145728 }}{% endset %}{{ inner }}{% endset %}{{ outer | length }}"#,
            "6291456".to_string(),
        ),
        (
            "nested filter capture inside a set capture",
            r#"{% set outer %}{{ "x" * 3145728 }}{% filter upper %}{{ "x" * 3145728 }}{% endfilter %}{% endset %}{{ outer | length }}"#,
            "6291456".to_string(),
        ),
        (
            "looped set captures around a filter capture",
            r#"{% for i in range(10) %}{% set x %}{% filter upper %}{{ "x" * 900000 }}{% endfilter %}{% endset %}{{ x | length }}{% if not loop.last %},{% endif %}{% endfor %}"#,
            looped.clone(),
        ),
        (
            "looped set captures around a macro capture",
            r#"{% macro m(n) %}{{ "x" * n }}{% endmacro %}{% for i in range(10) %}{% set x %}{{ m(900000) }}{% endset %}{{ x | length }}{% if not loop.last %},{% endif %}{% endfor %}"#,
            looped,
        ),
    ]
}

#[test]
fn sequential_and_nested_valid_captures_are_byte_identical() {
    for (name, template, expected) in capture_positive_cases() {
        let got = render(template).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(got, expected, "{name}");
    }
}

/// A nested capture that fits on its own can still push the outer capture over
/// when its value is written there. The restored outer usage must make that
/// write a typed refusal, not let the outer buffer cross its bound.
#[test]
fn nested_capture_that_pushes_the_outer_over_is_refused() {
    let template = r#"{% set outer %}{{ "x" * 4194304 }}{% set inner %}{{ "x" * 5242880 }}{% endset %}{{ inner }}{% endset %}{{ outer | length }}"#;
    let started = Instant::now();
    let error = render(template).expect_err("a 9 MiB outer capture must be refused");
    assert!(
        error.contains("captured block/filter output exceeds the"),
        "expected a typed capture refusal, got {error}"
    );
    assert!(
        started.elapsed() < refusal_deadline(),
        "the outer capture refusal was not quick ({:?})",
        started.elapsed()
    );
}

/// A map key can itself be a compound. Jinja accepts
/// `{[1]: 2}`, so a key holding N copies of an 8 MiB string used to pass both
/// recursive walkers as a flat 32-byte charge and bypass every filter,
/// argument and operator budget. Apply the same key expression to the seven
/// compound stringifiers, the argument-converting string consumers, and the
/// reject/rejectattr/endingwith controls.
fn compound_map_key_cases(
    copies: usize,
    string_bytes: usize,
) -> Vec<(&'static str, String, &'static str)> {
    let map = format!("{{[(\"x\" * {string_bytes})] * {copies}: 1}}");
    vec![
        (
            "string",
            marker(&format!("{{{{ ({map}) | string | length }}}}")),
            "stringification limit",
        ),
        (
            "format",
            marker(&format!("{{{{ \"%s\" | format({map}) | length }}}}")),
            "stringification limit",
        ),
        (
            "nested join",
            marker(&format!("{{{{ [({map})] | join(',') | length }}}}")),
            "stringification limit",
        ),
        (
            "~",
            marker(&format!("{{{{ (({map}) ~ '') | length }}}}")),
            "concatenated compound value is too large",
        ),
        (
            "pprint",
            marker(&format!("{{{{ ({map}) | pprint | length }}}}")),
            "stringification limit",
        ),
        (
            "replace",
            marker(&format!("{{{{ ({map}) | replace('x', 'y') | length }}}}")),
            "stringification limit",
        ),
        (
            "escape",
            marker(&format!("{{{{ ({map}) | escape | length }}}}")),
            "stringification limit",
        ),
        (
            "select",
            marker(&format!("{{{{ [1] | select({map}) | length }}}}")),
            "argument stringification limit",
        ),
        (
            "reject",
            marker(&format!("{{{{ [1] | reject({map}) | length }}}}")),
            "argument stringification limit",
        ),
        (
            "selectattr",
            marker(&format!(
                "{{{{ [{{'x': 1}}] | selectattr({map}) | length }}}}"
            )),
            "argument stringification limit",
        ),
        (
            "rejectattr",
            marker(&format!(
                "{{{{ [{{'x': 1}}] | rejectattr({map}) | length }}}}"
            )),
            "argument stringification limit",
        ),
        (
            "raise_exception",
            marker(&format!("{{{{ raise_exception({map}) }}}}")),
            "argument stringification limit",
        ),
        (
            "startingwith",
            marker(&format!("{{{{ 'x' is startingwith({map}) }}}}")),
            "argument stringification limit",
        ),
        (
            "endingwith",
            marker(&format!("{{{{ 'x' is endingwith({map}) }}}}")),
            "argument stringification limit",
        ),
    ]
}

#[test]
fn compound_map_keys_are_budgeted_before_stringification() {
    // A map key is hashed to insert it, so building the fixture costs
    // O(copies * string_bytes). Cap that construction (80 MiB for the 10-copy
    // case, 32 MiB for the 1000-copy case) instead of asking the refusal walk
    // to beat a debug-profile interpreter: both fixtures still hold far more
    // bytes than the 8 MiB render budget, which is the bypass under test.
    for (copies, string_bytes) in [
        (10usize, MAX_RENDER_OUTPUT_BYTES),
        (1000usize, MAX_RENDER_OUTPUT_BYTES / 256),
    ] {
        for (name, template, expected) in compound_map_key_cases(copies, string_bytes) {
            let baseline = CURRENT.load(Ordering::SeqCst);
            PEAK.store(baseline, Ordering::SeqCst);
            SINGLE.store(0, Ordering::SeqCst);
            let started = Instant::now();
            let error = render(&template)
                .expect_err("a compound map key must be refused before it allocates");
            assert!(
                error.contains(expected),
                "map key {name}/{copies}: expected {expected:?}, got {error}"
            );
            assert!(
                started.elapsed() < refusal_deadline(),
                "map key {name}/{copies}: refusal was not quick ({:?})",
                started.elapsed()
            );
            let single = SINGLE.load(Ordering::SeqCst);
            assert!(
                single < MAX_RENDER_OUTPUT_BYTES + 4096,
                "map key {name}/{copies}: refusal made a single {single}-byte allocation"
            );
            let allocated = PEAK.load(Ordering::SeqCst).saturating_sub(baseline);
            assert!(
                allocated < 3 * MAX_RENDER_OUTPUT_BYTES,
                "map key {name}/{copies}: refusal allocated {allocated} bytes (fixture owns two copies)"
            );
        }
    }
}

/// `{% set x %}` block captures, `{% filter %}` captures and macro
/// result buffers used a plain `String` outside the render sink. A loop of 8 MiB writes therefore
/// grew without bound or aborted. Every capture now writes through a buffer
/// that refuses the first byte over the same 8 MiB render bound.
fn capture_cases(copies: usize) -> Vec<(&'static str, String)> {
    let body = format!(
        "{{% for i in range({copies}) %}}{{{{ \"x\" * {MAX_RENDER_OUTPUT_BYTES} }}}}{{% endfor %}}"
    );
    vec![
        (
            "set block",
            marker(&format!(
                "{{% set x %}}{body}{{% endset %}}{{{{ x | length }}}}"
            )),
        ),
        (
            "filter capture",
            marker(&format!("{{% filter upper %}}{body}{{% endfilter %}}")),
        ),
        (
            "macro capture",
            marker(&format!(
                "{{% macro m() %}}{body}{{% endmacro %}}{{{{ m() | length }}}}"
            )),
        ),
    ]
}

#[test]
fn block_filter_and_macro_captures_are_bounded_from_the_first_byte() {
    for copies in [10usize, 1000] {
        for (name, template) in capture_cases(copies) {
            let baseline = CURRENT.load(Ordering::SeqCst);
            PEAK.store(baseline, Ordering::SeqCst);
            SINGLE.store(0, Ordering::SeqCst);
            let started = Instant::now();
            let error =
                render(&template).expect_err("an unbounded block/filter capture must be refused");
            assert!(
                error.contains("captured block/filter output exceeds the"),
                "{name}/{copies}: expected a typed capture refusal, got {error}"
            );
            assert!(
                started.elapsed() < refusal_deadline(),
                "{name}/{copies}: capture refusal was not quick ({:?})",
                started.elapsed()
            );
            let single = SINGLE.load(Ordering::SeqCst);
            assert!(
                single < MAX_RENDER_OUTPUT_BYTES + 4096,
                "{name}/{copies}: capture refusal made a single {single}-byte allocation"
            );
            let allocated = PEAK.load(Ordering::SeqCst).saturating_sub(baseline);
            assert!(
                allocated < 4 * MAX_RENDER_OUTPUT_BYTES,
                "{name}/{copies}: capture refusal allocated {allocated} bytes (fixture owns two copies and the capture buffer)"
            );
        }
    }
}

#[test]
fn ordinary_map_keys_and_captures_are_byte_identical() {
    let cases = [
        ("{{ ({[1]: 2}) | string }}", "{[1]: 2}"),
        (
            "{{ ({[\"a\", 2]: {\"k\": 1}}) | string }}",
            "{[\"a\", 2]: {\"k\": 1}}",
        ),
        ("{{ ({[1]: 2}) ~ '' }}", "{[1]: 2}"),
        (
            "{% set x %}Hello {{ 'world' }}!{% endset %}{{ x }}|{{ x|length }}",
            "Hello world!|12",
        ),
        (
            "{% filter upper %}hello {{ 'x' }}{% endfilter %}",
            "HELLO X",
        ),
        (
            "{% set outer %}{% filter upper %}a{% endfilter %}b{% endset %}{{ outer }}",
            "Ab",
        ),
    ];
    for (template, expected) in cases {
        assert_eq!(render(template).unwrap(), expected, "{template}");
    }
}

/// Bytes reach the same recursive budget. A 2 MiB byte string has an 8 MiB
/// Debug spelling (`\xNN` per byte plus quotes), so it must be refused before
/// a formatter builds that spelling.
#[test]
fn central_argtype_charges_nested_bytes_before_stringification() {
    let hostile = minijinja::value::Value::from(vec![minijinja::value::Value::from_bytes(vec![
            0u8;
            MAX_RENDER_OUTPUT_BYTES
                / 4
        ])]);
    let args = [hostile];
    let error =
        minijinja::value::from_args::<(String,)>(&args).expect_err("nested Bytes conversion");
    assert!(
        error.to_string().contains("argument stringification limit"),
        "nested Bytes: {error}"
    );
}
