//! The bounded filter family and its registration, moved out of
//! `chat_jinja.rs` unchanged.
use super::*;
/// Replace every built-in filter that can materialise an iterable or build a
/// template-sized string with a bounded implementation. The audit table in
/// `docs/108-chat-template-resource-boundary.md` names each path; the short
/// version is that declared lengths are refused before `Vec::with_capacity`,
/// unknown lengths are stopped while they are collected, and string output is
/// checked before it is produced.
pub(super) fn install_bounded_filters(env: &mut Environment<'static>) {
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
    if kwargs.assert_all_used().is_ok() {
        if let Some(map) = value.downcast_object_ref::<CachedJsonMap>() {
            if let Some(bounds) = map.display_bounds {
                if map.entries.len() <= MAX_MATERIALIZED_ELEMENTS
                    && bounds.max_rel_depth <= MAX_VALUE_NESTING
                    && bounds.elements <= MAX_VALUE_ELEMENTS
                    && bounds.bytes <= MAX_RENDER_OUTPUT_BYTES
                {
                    if let Some(sorted) = map.cached_dictsort_value(value) {
                        return Ok(sorted);
                    }
                }
            }
        } else if let Some(map) = value.downcast_object_ref::<JsonMapObj>() {
            if let Some(bounds) = map.display_bounds {
                if map.entries.len() <= MAX_MATERIALIZED_ELEMENTS
                    && bounds.max_rel_depth <= MAX_VALUE_NESTING
                    && bounds.elements <= MAX_VALUE_ELEMENTS
                    && bounds.bytes <= MAX_RENDER_OUTPUT_BYTES
                {
                    if let Some(sorted) = map.cached_dictsort_value(value) {
                        return Ok(sorted);
                    }
                }
            }
        }
    }
    check_materialized_len(value, "dictsort")?;
    check_value_content_bounds(value, StringifyMode::Display, "dictsort")?;
    minijinja::filters::dictsort(value, kwargs)
}

pub(super) fn bounded_items(value: &Value) -> std::result::Result<Value, MjError> {
    if let Some(map) = value.downcast_object_ref::<CachedJsonMap>() {
        if let Some(bounds) = map.display_bounds {
            if map.entries.len() <= MAX_MATERIALIZED_ELEMENTS
                && bounds.max_rel_depth <= MAX_VALUE_NESTING
                && bounds.elements <= MAX_VALUE_ELEMENTS
                && bounds.bytes <= MAX_RENDER_OUTPUT_BYTES
            {
                return Ok(map.cached_items_value());
            }
        }
    } else if let Some(map) = value.downcast_object_ref::<JsonMapObj>() {
        if let Some(bounds) = map.display_bounds {
            if map.entries.len() <= MAX_MATERIALIZED_ELEMENTS
                && bounds.max_rel_depth <= MAX_VALUE_NESTING
                && bounds.elements <= MAX_VALUE_ELEMENTS
                && bounds.bytes <= MAX_RENDER_OUTPUT_BYTES
            {
                return Ok(map.cached_items_value());
            }
        }
    }
    check_materialized_len(value, "items")?;
    check_value_content_bounds(value, StringifyMode::Display, "items")?;
    if let Some(map) = value.as_object().and_then(|o| o.downcast::<JsonMapObj>()) {
        return Ok(Value::from_object(JsonMapItemsObj(map)));
    }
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

pub(super) fn bounded_split(
    value: &Value,
    split: Option<Value>,
    maxsplits: Option<i64>,
) -> std::result::Result<Value, MjError> {
    // A compound separator would be stringified by argument conversion in the
    // stock filter. Budget it while it is still a Value.
    let split_sep: Option<Cow<'_, str>> = match &split {
        Some(split) if !split.is_none() && !split.is_undefined() => {
            if let Some(s) = split.as_str() {
                if s.len() > MAX_RENDER_OUTPUT_BYTES {
                    check_value_content_bounds(split, StringifyMode::Display, "split")?;
                }
                Some(Cow::Borrowed(s))
            } else {
                check_value_content_bounds(split, StringifyMode::Display, "split")?;
                Some(Cow::Owned(split.to_string()))
            }
        }
        _ => None,
    };
    bounded_split_str(value, split_sep.as_deref(), maxsplits)
}

pub(super) fn bounded_split_str(
    value: &Value,
    split_sep: Option<&str>,
    maxsplits: Option<i64>,
) -> std::result::Result<Value, MjError> {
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
    if let Some(sep) = split_sep {
        if !sep.is_empty() && (limit == Some(1) || !text.contains(sep)) {
            return Ok(Value::from(vec![value.clone()]));
        }
    }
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
    match (split_sep, limit) {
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
    if value.kind() == ValueKind::String {
        if let Some(text) = value.as_str() {
            if text.len() > MAX_RENDER_OUTPUT_BYTES {
                return Err(filter_resource_error(
                    "safe",
                    format!("string output exceeds the {MAX_RENDER_OUTPUT_BYTES}-byte filter limit"),
                ));
            }
            if value.is_safe() {
                return Ok(value);
            }
            return Ok(Value::from_safe_string(text.to_owned()));
        }
    } else {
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

pub(super) fn bounded_replace(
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
    let orig_value = value;
    let value = string_input(state, value)?;
    let from = string_input(state, from)?;
    let to = string_input(state, to)?;
    let text = value.as_str();
    let old = from.as_str();
    let new = to.as_str();
    let safety_aware = !matches!(state.auto_escape(), minijinja::AutoEscape::None)
        && (value.is_safe() || from.is_safe() || to.is_safe());

    if !old.is_empty() && new.len() <= old.len() && text.len() <= MAX_RENDER_OUTPUT_BYTES {
        // A non-expanding replacement can never exceed `text.len()` (already
        // within `MAX_RENDER_OUTPUT_BYTES`), so skip the full `matches().count()`
        // pre-pass. When `!safety_aware`, a single `find()` handles both the
        // zero-alloc no-match path and avoids re-scanning the unmatched prefix.
        if !safety_aware {
            let mut matches = text.match_indices(old);
            let Some((first, _)) = matches.next() else {
                return Ok(if orig_value.kind() == ValueKind::String {
                    orig_value.clone()
                } else {
                    Value::from(text)
                });
            };
            let mut out = String::with_capacity(text.len());
            out.push_str(&text[..first]);
            out.push_str(new);
            let mut last_end = first + old.len();
            for (pos, _) in matches {
                out.push_str(&text[last_end..pos]);
                out.push_str(new);
                last_end = pos + old.len();
            }
            out.push_str(&text[last_end..]);
            return Ok(Value::from(out));
        }
        return minijinja::filters::replace(state, value, from, to);
    }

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
    if occurrences == 0 && !safety_aware {
        return Ok(if orig_value.kind() == ValueKind::String {
            orig_value.clone()
        } else {
            Value::from(text)
        });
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

pub(super) fn bounded_upper(_state: &State, value: &Value) -> std::result::Result<Value, MjError> {
    case_filter(value, "upper", str::to_uppercase)
}

pub(super) fn bounded_lower(_state: &State, value: &Value) -> std::result::Result<Value, MjError> {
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
    let chars_str: Option<Cow<'_, str>> = match &chars {
        Some(chars) if !chars.is_none() && !chars.is_undefined() => {
            if let Some(s) = chars.as_str() {
                if s.len() > MAX_RENDER_OUTPUT_BYTES {
                    check_value_content_bounds(chars, StringifyMode::Display, "trim")?;
                }
                Some(Cow::Borrowed(s))
            } else {
                check_value_content_bounds(chars, StringifyMode::Display, "trim")?;
                Some(Cow::Owned(chars.to_string()))
            }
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
    let trimmed = match chars_str.as_deref() {
        Some(chars) => text.trim_matches(|ch: char| chars.contains(ch)),
        None => {
            let bytes = text.as_bytes();
            if bytes.is_empty()
                || ((0x21..=0x7f).contains(&bytes[0])
                    && (0x21..=0x7f).contains(&bytes[bytes.len() - 1]))
            {
                return Ok(value.clone());
            }
            text.trim()
        }
    };
    if trimmed.len() == text.len() {
        return Ok(value.clone());
    }
    Ok(if value.is_safe() {
        Value::from_safe_string(trimmed.to_owned())
    } else {
        Value::from(trimmed)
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

#[cfg(test)]
mod bounded_replace_parity_tests {
    use super::*;

    #[test]
    fn bounded_replace_fast_paths_match_stock_minijinja() {
        for auto_escape in [minijinja::AutoEscape::None, minijinja::AutoEscape::Html] {
            let mut env_bounded = minijinja::Environment::new();
            env_bounded.set_auto_escape_callback(move |_| auto_escape);
            env_bounded.add_filter("replace", bounded_replace);

            let mut env_stock = minijinja::Environment::new();
            env_stock.set_auto_escape_callback(move |_| auto_escape);

            let templates = [
                "{{ s|replace('missing', '') }}",
                "{{ s|replace('missing', 'longer_replacement') }}",
                "{{ s|replace('aa', 'x') }}",
                "{{ s|replace('a', 'b') }}",
                "{{ s|replace('a', 'xyz') }}",
                "{{ s|replace('', '-') }}",
                "{{ 12345|replace('9', '0') }}",
                "{{ 12345|replace('23', 'x') }}",
                "{{ s|replace('missing', ''|safe) }}",
                "{{ s|safe|replace('missing', '') }}",
            ];
            const NAMES: [&str; 10] = ["t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9"];
            for (idx, src) in templates.iter().enumerate() {
                let name = NAMES[idx];
                env_bounded.add_template(name, src).unwrap();
                env_stock.add_template(name, src).unwrap();
                for input in ["", "aaaa<b>&</b>", "hello world\r\nfoo\r\nbar"] {
                    let got = env_bounded
                        .get_template(name)
                        .unwrap()
                        .render(minijinja::context!(s => input))
                        .unwrap();
                    let want = env_stock
                        .get_template(name)
                        .unwrap()
                        .render(minijinja::context!(s => input))
                        .unwrap();
                    assert_eq!(
                        got, want,
                        "escape={auto_escape:?} src={src} input={input:?}"
                    );
                }
            }
        }

        // Expanding replace above `MAX_RENDER_OUTPUT_BYTES` still returns the exact budget error.
        let mut env = minijinja::Environment::new();
        env.add_filter("replace", bounded_replace);
        env.add_template("boom", "{{ s|replace('a', big) }}")
            .unwrap();
        let s = "a".repeat(2048);
        let big = "x".repeat(MAX_RENDER_OUTPUT_BYTES / 1024);
        let err = env
            .get_template("boom")
            .unwrap()
            .render(minijinja::context!(s => s, big => big))
            .expect_err("over-budget expansion must refuse")
            .to_string();
        assert!(err.contains("estimated output is"), "{err}");
    }
}
