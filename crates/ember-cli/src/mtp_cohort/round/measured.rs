//! Receipt-priced wide-round planning from a measured v1 profile.
//!
//! A profile is a strict, boot-scoped receipt table: for one package, card and
//! dense staging policy it records, per exact live width, the complete dense
//! step's mean wall and complete templates that were actually run. A template
//! is an ordered list of launches (`dense` or an exact captured graph) with a
//! lane count for each; repeated graphs are written once per launch. The
//! template's `wall_us` is the sum of its sampled whole-round walls. An
//! optional serial split prices a dense complement and one or more identical
//! occupied packed groups separately.
//!
//! Selection is pre-dispatch: the same forecast/survival ranking and row
//! allocation the round will use prices every template's expected all-lane
//! emitted tokens, including the packed row budget. That token total over the
//! complete wall estimate is compared with the width's dense mean
//! (`n` tokens over the dense mean wall). A template wins only by a strict
//! margin; a tie keeps ordinary dense. Missing widths, cold prices, unknown
//! graph names and infeasible templates never authorize a speculative plan.
//!
//! No candidate is materialized during ranking: demand tokens are computed on
//! fixed stack scratch, and only the winning template allocates the returned
//! [`WavePlan`] groups. Its test-only diagnostics carry the predicted all-lane
//! tokens, the rounded wall estimate and the selection rate.
use serde::Deserialize;

use super::*;

/// The strict wide price-profile version this build reads.
pub(crate) const PROFILE_VERSION: u32 = 1;

/// The profile key for one dense complement launch. No captured graph may
/// claim this name.
pub(crate) const DENSE_PROFILE_GRAPH: &str = "dense";

/// A profile price must contain at least this many complete rounds. This is
/// the same gate as [`crate::mtp_serve::ROUND_COST_MIN_SAMPLES`].
pub(crate) const PROFILE_MIN_SAMPLES: u64 = crate::mtp_serve::ROUND_COST_MIN_SAMPLES as u64;

/// One round price: the sum of the sampled complete round walls and the
/// number of rounds that sum covers.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct RoundPrice {
    pub(crate) samples: u64,
    pub(crate) wall_us: u64,
}

/// One launch in a measured template.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct GroupPrice {
    /// [`DENSE_PROFILE_GRAPH`] or an exact captured graph name.
    pub(crate) graph: String,
    /// Live lanes this launch carries.
    pub(crate) lanes: usize,
}

/// One complete measured template: every lane of the width appears once.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct TemplatePrice {
    pub(crate) samples: u64,
    pub(crate) wall_us: u64,
    /// Launches in execution order.
    pub(crate) groups: Vec<GroupPrice>,
}

/// A dense complement followed by `repeats` identical packed launches. Each
/// component has a measured wall at its own occupancy, not a mixed-round sample.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct SerialSplit {
    graph: String,
    lanes: usize,
    repeats: usize,
    packed: RoundPrice,
    dense: RoundPrice,
}

/// One width's prices: the ordinary dense step and every complete template.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct WidthPrice {
    pub(crate) lanes: usize,
    pub(crate) dense: RoundPrice,
    pub(crate) partitions: Vec<TemplatePrice>,
    #[serde(default)]
    splits: Vec<SerialSplit>,
}

/// The strict v1 wide price profile.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct WideProfile {
    pub(crate) version: u32,
    pub(crate) package_key: String,
    pub(crate) card_key: String,
    pub(crate) dense_policy: String,
    pub(crate) widths: Vec<WidthPrice>,
}

/// A profile refusal. Every failure is reported as one descriptive message.
#[derive(Debug, thiserror::Error)]
#[error("wide-profile: {detail}")]
pub(crate) struct ProfileError {
    detail: String,
}

impl ProfileError {
    fn invalid(detail: impl Into<String>) -> Self {
        Self {
            detail: detail.into(),
        }
    }
}

impl WideProfile {
    /// Prove the profile's identity against this boot's actual calibration
    /// identity and dense staging policy. Every field is an exact match.
    pub(crate) fn check_identity(
        &self,
        package_key: &str,
        card_key: &str,
        dense_policy: &str,
    ) -> Result<(), ProfileError> {
        self.validate_header()?;
        exact_identity("package_key", &self.package_key, package_key)?;
        exact_identity("card_key", &self.card_key, card_key)?;
        exact_identity("dense_policy", &self.dense_policy, dense_policy)
    }

    /// Validate the profile and bind every graph name to its catalogue index.
    ///
    /// `graph_names[i]` must name the shape in [`WaveInput::shapes`] slot `i`.
    /// A missing name, a duplicate width or template, a partial template, a
    /// cold sample or a zero wall refuses the whole profile.
    pub(crate) fn resolve(&self, graph_names: &[String]) -> Result<ResolvedProfile, ProfileError> {
        self.validate_header()?;
        if self.widths.is_empty() {
            return Err(ProfileError::invalid("the profile has no widths"));
        }
        for (index, name) in graph_names.iter().enumerate() {
            if name == DENSE_PROFILE_GRAPH {
                return Err(ProfileError::invalid(format!(
                    "catalogue graph {name:?} is reserved for the dense complement"
                )));
            }
            if graph_names[..index].iter().any(|prior| prior == name) {
                return Err(ProfileError::invalid(format!(
                    "catalogue graph {name:?} appears more than once"
                )));
            }
        }

        let mut widths = Vec::with_capacity(self.widths.len());
        for (index, width) in self.widths.iter().enumerate() {
            if self.widths[..index]
                .iter()
                .any(|prior| prior.lanes == width.lanes)
            {
                return Err(ProfileError::invalid(format!(
                    "width {} appears more than once",
                    width.lanes
                )));
            }
            if width.lanes == 0 || width.lanes > MAX_WAVE_LANES {
                return Err(ProfileError::invalid(format!(
                    "width {} is outside 1..={MAX_WAVE_LANES}",
                    width.lanes
                )));
            }
            check_price(width.lanes, "dense", width.dense)?;

            let mut partitions = Vec::with_capacity(width.partitions.len() + width.splits.len());
            for (template_index, template) in width.partitions.iter().enumerate() {
                if width.partitions[..template_index]
                    .iter()
                    .any(|prior| prior.groups == template.groups)
                {
                    return Err(ProfileError::invalid(format!(
                        "width {} template {template_index} appears more than once",
                        width.lanes
                    )));
                }
                check_price(
                    width.lanes,
                    "template",
                    RoundPrice {
                        samples: template.samples,
                        wall_us: template.wall_us,
                    },
                )?;
                if template.groups.is_empty() {
                    return Err(ProfileError::invalid(format!(
                        "width {} template {template_index} has no groups",
                        width.lanes
                    )));
                }
                let mut sum = 0usize;
                let mut groups = Vec::with_capacity(template.groups.len());
                for (group_index, group) in template.groups.iter().enumerate() {
                    if group.graph.is_empty() || group.lanes == 0 {
                        return Err(ProfileError::invalid(format!(
                            "width {} template {template_index} group {group_index} is empty",
                            width.lanes
                        )));
                    }
                    sum = sum.saturating_add(group.lanes);
                    if sum > width.lanes {
                        return Err(ProfileError::invalid(format!(
                            "template {template_index} exceeds its {}-lane width",
                            width.lanes
                        )));
                    }
                    let graph = if group.graph == DENSE_PROFILE_GRAPH {
                        None
                    } else {
                        Some(
                            graph_names
                                .iter()
                                .position(|name| name == &group.graph)
                                .ok_or_else(|| {
                                    ProfileError::invalid(format!(
                                        "graph {:?} is not in the boot catalogue",
                                        group.graph
                                    ))
                                })?,
                        )
                    };
                    groups.push(ResolvedGroup {
                        graph,
                        lanes: group.lanes,
                    });
                }
                if sum != width.lanes {
                    return Err(ProfileError::invalid(format!(
                        "width {} template {template_index} covers {sum} lanes, not {}",
                        width.lanes, width.lanes
                    )));
                }
                partitions.push(ResolvedTemplate {
                    us: template.wall_us as f64 / template.samples as f64,
                    groups,
                });
            }
            for split in &width.splits {
                let occupied = split.lanes.saturating_mul(split.repeats);
                if occupied == 0 || occupied >= width.lanes {
                    return Err(ProfileError::invalid(
                        "a split needs a packed and a dense cohort",
                    ));
                }
                let rest = width.lanes - occupied;
                check_price(rest, "split dense", split.dense)?;
                check_price(split.lanes, "split packed", split.packed)?;
                let graph = graph_names
                    .iter()
                    .position(|name| name == &split.graph)
                    .ok_or_else(|| {
                        ProfileError::invalid(format!("unknown split graph {:?}", split.graph))
                    })?;
                let dense = ResolvedGroup {
                    graph: None,
                    lanes: rest,
                };
                let packed = ResolvedGroup {
                    graph: Some(graph),
                    lanes: split.lanes,
                };
                let groups: Vec<_> = std::iter::once(dense)
                    .chain(std::iter::repeat_n(packed, split.repeats))
                    .collect();
                if partitions.iter().any(|p| p.groups == groups) {
                    return Err(ProfileError::invalid("split duplicates a priced partition"));
                }
                partitions.push(ResolvedTemplate {
                    us: split.dense.wall_us as f64 / split.dense.samples as f64
                        + split.repeats as f64 * split.packed.wall_us as f64
                            / split.packed.samples as f64,
                    groups,
                });
            }
            widths.push(ResolvedWidth {
                lanes: width.lanes,
                dense: width.dense,
                partitions,
            });
        }
        Ok(ResolvedProfile { widths })
    }

    /// Identity check followed by resolution.
    pub(crate) fn resolve_checked(
        &self,
        package_key: &str,
        card_key: &str,
        dense_policy: &str,
        graph_names: &[String],
    ) -> Result<ResolvedProfile, ProfileError> {
        self.check_identity(package_key, card_key, dense_policy)?;
        self.resolve(graph_names)
    }

    fn validate_header(&self) -> Result<(), ProfileError> {
        if self.version != PROFILE_VERSION {
            return Err(ProfileError::invalid(format!(
                "version {} is not supported; expected {PROFILE_VERSION}",
                self.version
            )));
        }
        for (field, value) in [
            ("package_key", &self.package_key),
            ("card_key", &self.card_key),
            ("dense_policy", &self.dense_policy),
        ] {
            if value.is_empty() {
                return Err(ProfileError::invalid(format!("{field} is empty")));
            }
        }
        Ok(())
    }
}

fn exact_identity(field: &'static str, profile: &str, boot: &str) -> Result<(), ProfileError> {
    if profile == boot {
        Ok(())
    } else {
        Err(ProfileError::invalid(format!(
            "{field} {profile:?} does not match this boot's {boot:?}"
        )))
    }
}

fn check_price(lanes: usize, kind: &'static str, price: RoundPrice) -> Result<(), ProfileError> {
    if price.samples < PROFILE_MIN_SAMPLES {
        return Err(ProfileError::invalid(format!(
            "width {lanes} {kind} price has {} samples; at least {PROFILE_MIN_SAMPLES} are required",
            price.samples
        )));
    }
    if price.wall_us == 0 {
        return Err(ProfileError::invalid(format!(
            "width {lanes} {kind} price has a zero wall"
        )));
    }
    Ok(())
}

/// One validated profile group. `graph` is `None` for a dense complement and
/// otherwise the index into [`WaveInput::shapes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedGroup {
    graph: Option<usize>,
    lanes: usize,
}

/// One validated complete template.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ResolvedTemplate {
    us: f64,
    groups: Vec<ResolvedGroup>,
}

/// One validated width table.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ResolvedWidth {
    lanes: usize,
    dense: RoundPrice,
    partitions: Vec<ResolvedTemplate>,
}

/// A validated profile bound to one boot catalogue.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ResolvedProfile {
    widths: Vec<ResolvedWidth>,
}

impl ResolvedProfile {
    /// The measured complete templates at `lanes`, if that width was priced.
    pub(crate) fn partitions(&self, lanes: usize) -> Option<&[ResolvedTemplate]> {
        self.widths
            .iter()
            .find(|width| width.lanes == lanes)
            .map(|width| width.partitions.as_slice())
    }

    fn width(&self, lanes: usize) -> Option<&ResolvedWidth> {
        self.widths.iter().find(|width| width.lanes == lanes)
    }
}

/// The ordinary whole-wave dense step: one dense group, one token per lane.
/// This is the profile planner's deterministic fallback for a missing width,
/// no cheaper template, and every infeasible partition.
pub(crate) fn dense_plan(lanes: usize) -> WavePlan {
    let mut groups = Vec::new();
    if lanes > 0 && lanes <= MAX_WAVE_LANES {
        groups.push(Group {
            kind: GroupKind::Dense,
            shape: None,
            mask: lane_span(lanes),
            lengths: vec![1usize; lanes],
            #[cfg(test)]
            expected_tokens: lanes as f64,
            #[cfg(test)]
            duration_us: None,
        });
    }
    WavePlan {
        groups,
        #[cfg(test)]
        expected_tokens: if lanes <= MAX_WAVE_LANES {
            lanes as f64
        } else {
            0.0
        },
        #[cfg(test)]
        serial_us: None,
        #[cfg(test)]
        rate: 0.0,
        #[cfg(test)]
        exploration: false,
        #[cfg(test)]
        dense: true,
    }
}

fn lane_span(lanes: usize) -> u64 {
    if lanes >= MAX_WAVE_LANES {
        u64::MAX
    } else {
        (1u64 << lanes) - 1
    }
}

/// The ordinary dense step with the profile's own dense mean retained as a
/// diagnostic. The planner still executes exactly the same dense group.
#[cfg(test)]
fn priced_dense_plan(lanes: usize, dense: RoundPrice) -> WavePlan {
    let mut plan = dense_plan(lanes);
    let mean_us = (dense.wall_us as f64 / dense.samples as f64).max(1.0);
    plan.expected_tokens = lanes as f64;
    plan.serial_us = Some(mean_us.round() as u64);
    plan.rate = lanes as f64 * 1_000_000.0 / mean_us;
    plan
}

#[cfg(not(test))]
fn priced_dense_plan(lanes: usize, _dense: RoundPrice) -> WavePlan {
    dense_plan(lanes)
}

/// Plan one complete round from a measured v1 profile.
///
/// `width` must equal `input.lanes.len()`. Each feasible template is priced by
/// its expected all-lane emitted tokens (the same forecast and row allocation
/// the round will use) over its complete wall estimate. Only a template whose
/// tokens-per-microsecond strictly beats the width's measured dense step
/// (`n` tokens over the dense mean) wins; a tie keeps ordinary dense.
///
/// Every selected group is materialized exactly: every live lane appears once,
/// pinned lanes stay on width one, lanes without a sidecar stay dense, forced
/// lanes are never demoted into a dense complement, and per-lane ceilings and
/// captured extents are honored. A missing width, a cold or absent price, or
/// an infeasible template returns [`dense_plan`].
pub(crate) fn plan_profiled_round(
    input: &WaveInput<'_, '_>,
    width: usize,
    profile: &ResolvedProfile,
) -> WavePlan {
    let n = input.lanes.len();
    if width != n
        || n == 0
        || n > MAX_WAVE_LANES
        || !input.alpha.is_finite()
        || input.alpha < 0.0
        || !input.output_token_value.is_finite()
        || input.output_token_value < 0.0
        || !input.decode_age_price.is_finite()
        || input.decode_age_price < 0.0
        || input.lanes.iter().any(|lane| lane.ceiling == 0)
        || input
            .lanes
            .iter()
            .any(|lane| lane.width_one && !lane.speculable)
    {
        return dense_plan(n);
    }
    let Some(entry) = profile.width(n) else {
        return dense_plan(n);
    };
    let stats = Stats::of(input);
    if stats.dense_only == n {
        return priced_dense_plan(n, entry.dense);
    }
    // `fill_group` changes row budgets, not scratch.order. Reuse the order
    // for repeats and adjacent templates of the same captured graph.
    let mut order = None;
    let dense_rate = n as f64 * entry.dense.samples as f64 / entry.dense.wall_us as f64;
    let mut scratch = Scratch::new(input);
    let mut best: Option<(&ResolvedTemplate, ProfileAssignment)> = None;
    let mut best_rate = dense_rate;
    for template in &entry.partitions {
        if !profile_template_fits(input, stats, template) {
            continue;
        }
        let Some(assignment) =
            assign_profile_template(input, stats, template, &mut scratch, &mut order)
        else {
            continue;
        };
        let rate = assignment.tokens / template.us;
        if rate > best_rate {
            best = Some((template, assignment));
            best_rate = rate;
        }
    }
    let Some((template, assignment)) = best else {
        return priced_dense_plan(n, entry.dense);
    };
    let Some(groups) = materialize_profile_assignment(input, template, &assignment, &mut scratch)
    else {
        return priced_dense_plan(n, entry.dense);
    };
    #[cfg(test)]
    let expected_tokens = assignment.tokens;
    #[cfg(test)]
    let mean_us = template.us;
    WavePlan {
        groups,
        #[cfg(test)]
        expected_tokens,
        #[cfg(test)]
        serial_us: Some(mean_us.round() as u64),
        #[cfg(test)]
        rate: expected_tokens * 1_000_000.0 / mean_us,
        #[cfg(test)]
        exploration: false,
        #[cfg(test)]
        dense: false,
    }
}

/// Capacity check with no candidate allocation.
fn profile_template_fits(
    input: &WaveInput<'_, '_>,
    stats: Stats,
    template: &ResolvedTemplate,
) -> bool {
    let mut dense = 0usize;
    let mut width_one = 0usize;
    let mut packed = 0usize;
    for group in &template.groups {
        match group.graph {
            None => dense = dense.saturating_add(group.lanes),
            Some(index) => {
                let Some(shape) = input.shapes.get(index) else {
                    return false;
                };
                if shape.width == 1 {
                    if shape.batch == 0 || group.lanes > shape.batch || group.lanes > shape.packed {
                        return false;
                    }
                    width_one = width_one.saturating_add(group.lanes);
                } else {
                    if !valid_packed_shape(shape) || group.lanes > shape.batch {
                        return false;
                    }
                    packed = packed.saturating_add(group.lanes);
                }
            }
        }
    }
    if dense < stats.dense_only || width_one < stats.pinned {
        return false;
    }
    let Some(extra) = extra_dense(input, stats, dense) else {
        return false;
    };
    packed.saturating_add(width_one - stats.pinned) == stats.spec_wide - extra
}

fn extra_dense(input: &WaveInput<'_, '_>, stats: Stats, dense_count: usize) -> Option<usize> {
    let extra = dense_count.checked_sub(stats.dense_only)?;
    if extra > stats.spec_wide.saturating_sub(stats.forced)
        || (extra > 0 && !input.allow_dense_complement)
    {
        return None;
    }
    Some(extra)
}

fn ordered_count(
    index: usize,
    input: &WaveInput<'_, '_>,
    scratch: &mut Scratch,
    cached: &mut Option<(usize, usize)>,
) -> usize {
    if let Some((_, count)) = cached.filter(|(shape, _)| *shape == index) {
        return count;
    }
    let count = packed_order(&input.shapes[index], input, scratch);
    *cached = Some((index, count));
    count
}

/// Mark the lanes the template demotes to a dense complement: the lowest
/// packed-priority tail of its first packed graph, or the latest-admitted
/// non-forced lanes when it has no packed graph. Forced lanes are never
/// demoted.
fn profile_demoted(
    input: &WaveInput<'_, '_>,
    template: &ResolvedTemplate,
    extra: usize,
    scratch: &mut Scratch,
    order: &mut Option<(usize, usize)>,
) -> Option<[bool; MAX_WAVE_LANES]> {
    let mut demoted = [false; MAX_WAVE_LANES];
    if extra == 0 {
        return Some(demoted);
    }
    let n = input.lanes.len();
    let first_packed = template.groups.iter().find_map(|group| {
        let index = group.graph?;
        let shape = input.shapes.get(index)?;
        (shape.width > 1).then_some(index)
    });
    if let Some(index) = first_packed {
        let count = ordered_count(index, input, scratch, order);
        if extra > count {
            return None;
        }
        for &lane in &scratch.order[count - extra..count] {
            demoted[lane] = true;
        }
    } else {
        let mut remaining = extra;
        for position in (0..n).rev() {
            let lane = &input.lanes[position];
            if lane.width_one || !lane.speculable || lane.skipped >= input.force_after {
                continue;
            }
            demoted[position] = true;
            remaining -= 1;
            if remaining == 0 {
                break;
            }
        }
        if remaining != 0 {
            return None;
        }
    }
    Some(demoted)
}

/// One stack-resident assignment of lanes to template groups. `start[g]` and
/// `start[g + 1]` bound group `g`'s lanes in `lanes`; group order is the
/// profile's execution order.
#[derive(Clone, Copy)]
struct ProfileAssignment {
    start: [usize; MAX_WAVE_LANES + 1],
    lanes: [usize; MAX_WAVE_LANES],
    tokens: f64,
}

/// Assign every live lane to the template's groups exactly once and price the
/// resulting expected all-lane emitted tokens.
///
/// This is the one lane-selection path: the same function ranks candidates
/// (no heap allocation) and supplies the winning template's lanes for group
/// materialization. Packed lanes use [`packed_order`] and [`fill_group`], so
/// both priority and the captured row budget are priced exactly as the launch
/// will stage them. Pinned lanes fill width-one capacity first, lanes without a
/// sidecar fill dense capacity, and forced lanes are never demoted.
fn assign_profile_template(
    input: &WaveInput<'_, '_>,
    stats: Stats,
    template: &ResolvedTemplate,
    scratch: &mut Scratch,
    order: &mut Option<(usize, usize)>,
) -> Option<ProfileAssignment> {
    let n = input.lanes.len();
    if n == 0 || n > MAX_WAVE_LANES || template.groups.len() > MAX_WAVE_LANES {
        return None;
    }
    let dense_count = template
        .groups
        .iter()
        .filter(|group| group.graph.is_none())
        .map(|group| group.lanes)
        .sum::<usize>();
    let extra = extra_dense(input, stats, dense_count)?;
    let demoted = profile_demoted(input, template, extra, scratch, order)?;

    let mut dense_order = [0usize; MAX_WAVE_LANES];
    let mut dense_len = 0usize;
    for (position, lane) in input.lanes.iter().enumerate() {
        if !lane.width_one && !lane.speculable {
            dense_order[dense_len] = position;
            dense_len += 1;
        }
    }
    if dense_len != stats.dense_only {
        return None;
    }
    for (position, &is_demoted) in demoted[..n].iter().enumerate() {
        if is_demoted {
            dense_order[dense_len] = position;
            dense_len += 1;
        }
    }
    if dense_len != dense_count {
        return None;
    }

    let mut start = [0usize; MAX_WAVE_LANES + 1];
    for (index, group) in template.groups.iter().enumerate() {
        start[index + 1] = start[index].checked_add(group.lanes)?;
    }
    if start[template.groups.len()] != n {
        return None;
    }

    let mut lanes = [0usize; MAX_WAVE_LANES];
    let mut assigned = [false; MAX_WAVE_LANES];
    let mut dense_at = 0usize;
    let mut packed_lanes = 0usize;
    let mut packed_tokens = 0.0;
    for (index, group) in template.groups.iter().enumerate() {
        let begin = start[index];
        let end = start[index + 1];
        match group.graph {
            None => {
                let chunk = dense_order.get(dense_at..dense_at + group.lanes)?;
                for (offset, &lane) in chunk.iter().enumerate() {
                    if assigned[lane] {
                        return None;
                    }
                    assigned[lane] = true;
                    lanes[begin + offset] = lane;
                }
                dense_at += group.lanes;
            }
            Some(shape_index) => {
                let shape = input.shapes.get(shape_index)?;
                if shape.width == 1 {
                    continue;
                }
                let count = ordered_count(shape_index, input, scratch, order);
                let mut selected = 0usize;
                for &lane in &scratch.order[..count] {
                    if selected == group.lanes {
                        break;
                    }
                    if assigned[lane] || demoted[lane] {
                        continue;
                    }
                    assigned[lane] = true;
                    lanes[begin + selected] = lane;
                    selected += 1;
                }
                if selected != group.lanes {
                    return None;
                }
                packed_tokens += fill_group(shape, input.lanes, &lanes[begin..end], scratch)?;
                packed_lanes += group.lanes;
            }
        }
    }
    if dense_at != dense_count {
        return None;
    }

    let mut pinned = [0usize; MAX_WAVE_LANES];
    let mut pinned_count = 0usize;
    for (position, lane) in input.lanes.iter().enumerate() {
        if lane.width_one {
            pinned[pinned_count] = position;
            pinned_count += 1;
        }
    }
    if pinned_count != stats.pinned {
        return None;
    }

    let mut filled_per_group = [0usize; MAX_WAVE_LANES];
    let mut pinned_at = 0usize;
    for (index, group) in template.groups.iter().enumerate() {
        if !profile_width_one_group(group, input) {
            continue;
        }
        let mut filled = 0usize;
        while filled < group.lanes && pinned_at < pinned_count {
            let lane = pinned[pinned_at];
            assigned[lane] = true;
            lanes[start[index] + filled] = lane;
            filled += 1;
            pinned_at += 1;
        }
        filled_per_group[index] = filled;
    }
    if pinned_at != pinned_count {
        return None;
    }

    let mut residual_at = 0usize;
    for (index, group) in template.groups.iter().enumerate() {
        if !profile_width_one_group(group, input) {
            continue;
        }
        let mut filled = filled_per_group[index];
        while filled < group.lanes {
            while residual_at < n {
                let lane = &input.lanes[residual_at];
                if !lane.width_one
                    && lane.speculable
                    && !assigned[residual_at]
                    && !demoted[residual_at]
                {
                    break;
                }
                residual_at += 1;
            }
            if residual_at == n {
                return None;
            }
            assigned[residual_at] = true;
            lanes[start[index] + filled] = residual_at;
            filled += 1;
            residual_at += 1;
        }
        filled_per_group[index] = filled;
    }
    if assigned[..n].iter().any(|&assigned| !assigned) {
        return None;
    }

    Some(ProfileAssignment {
        start,
        lanes,
        tokens: packed_tokens + (n - packed_lanes) as f64,
    })
}

fn profile_width_one_group(group: &ResolvedGroup, input: &WaveInput<'_, '_>) -> bool {
    group
        .graph
        .and_then(|index| input.shapes.get(index))
        .is_some_and(|shape| shape.width == 1)
}

/// Materialize the winning assignment once. Packed groups reuse
/// [`push_packed_group`]; the assignment already proved every group is legal.
fn materialize_profile_assignment(
    input: &WaveInput<'_, '_>,
    template: &ResolvedTemplate,
    assignment: &ProfileAssignment,
    scratch: &mut Scratch,
) -> Option<Vec<Group>> {
    let n = input.lanes.len();
    let mut groups = Vec::with_capacity(template.groups.len());
    for (index, group) in template.groups.iter().enumerate() {
        let lanes = assignment
            .lanes
            .get(assignment.start[index]..assignment.start[index + 1])?;
        match group.graph {
            None => push_dense_group(lanes, None, &mut groups, n),
            Some(shape_index) => {
                let shape = input.shapes.get(shape_index)?;
                if shape.width == 1 {
                    let mut lengths = vec![0usize; n];
                    let mut mask = 0u64;
                    for &lane in lanes {
                        lengths[lane] = 1;
                        mask |= lane_mask(lane);
                    }
                    groups.push(Group {
                        kind: GroupKind::WidthOne,
                        shape: Some(shape_index),
                        mask,
                        lengths,
                        #[cfg(test)]
                        expected_tokens: lanes.len() as f64,
                        #[cfg(test)]
                        duration_us: None,
                    });
                } else {
                    push_packed_group(shape_index, shape, input, lanes, scratch, &mut groups)?;
                }
            }
        }
    }
    Some(groups)
}

#[cfg(test)]
#[path = "measured_tests.rs"]
mod measured_tests;

#[cfg(test)]
#[path = "measured_replay.rs"]
mod measured_replay;
