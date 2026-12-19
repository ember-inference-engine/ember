//! Incremental, route-aware host-stop scanning and speculative burst truncation.
//!
//! A host-stop lane speculates at full width and runs two-frame pipelining.
//! After each committed round (or admission token), this scanner advances over
//! only the newly added tokens, matches stops using the exact same projection
//! rules as the lane's route, and truncates any trailing burst tokens past the
//! first matching token boundary.
use super::*;

/// Which text projection a host-stop scanner evaluates against.
pub(crate) enum HostStopMode {
    /// `/v1/completions` (and raw text from byte 0).
    Raw,
    /// `/v1/chat/completions` without a native tool parser.
    Chat,
    /// `/v1/chat/completions` with a native tool parser.
    ChatNative(Arc<ember_core::tool_parser::ParserConfig>),
    /// `/v1/messages`, `/v1/responses`, and Ollama routes.
    Protocol,
}

/// The active host stop strings for one batch lane, matching its reply route.
pub(crate) fn lane_host_stops(live: &Live) -> Vec<String> {
    if live.completion.is_some() {
        return stop_strings(&live.req);
    }
    match &live.reply {
        LaneReply::Chat => stop_strings(&live.req),
        LaneReply::Messages { plan, .. } => {
            let mut stops = without_empty_stops(plan.stop_sequences.clone());
            if stops.is_empty() {
                stops = responses_stop_strings(&live.req);
            }
            stops
        }
        LaneReply::Responses { .. } => responses_stop_strings(&live.req),
    }
}

/// Incremental host-stop matcher attached to one speculative lane.
pub(crate) struct HostStopScanner {
    stops: Vec<String>,
    mode: HostStopMode,
    reasoning_expected: bool,
    visible: IncrementalVisibleText,
    answer: AnswerTrack,
    trimmed: TrimmedText,
    stops_cursor: StopCursor,
    stripper: MarkerStripper,
    protocol_base: usize,
    protocol_channel: bool,
    tool: NativePreambleScan,
    close_split: Option<bool>,
}

impl HostStopScanner {
    /// Build a scanner for a batch lane, or `None` when no stop strings apply.
    pub(crate) fn for_live(live: &Live) -> Option<Self> {
        let stops = lane_host_stops(live);
        if stops.is_empty() {
            return None;
        }
        let mode = if live.completion.is_some() {
            HostStopMode::Raw
        } else if let Some(native) = live.native.as_ref() {
            // Native argument markers and reasoning boundaries have the same
            // meaning on chat and Responses.
            HostStopMode::ChatNative(native.parser.shared_config())
        } else if matches!(live.reply, LaneReply::Chat) {
            HostStopMode::Chat
        } else {
            HostStopMode::Protocol
        };
        Self::for_single(stops, live.reasoning_expected, mode)
    }

    /// Build a scanner for a single-request or custom route, or `None` when
    /// `stops` is empty.
    pub(crate) fn for_single(
        stops: Vec<String>,
        reasoning_expected: bool,
        mode: HostStopMode,
    ) -> Option<Self> {
        if stops.is_empty() {
            return None;
        }
        Some(Self {
            stops,
            mode,
            reasoning_expected,
            visible: IncrementalVisibleText::default(),
            answer: AnswerTrack::default(),
            trimmed: TrimmedText::default(),
            stops_cursor: StopCursor::default(),
            stripper: MarkerStripper::default(),
            protocol_base: 0,
            protocol_channel: false,
            tool: NativePreambleScan::default(),
            close_split: None,
        })
    }

    /// Scan `out[prev_len..]` token by token, returning the prefix length
    /// (`Some(keep_len)`) at the first token boundary that completes a stop.
    pub(crate) fn scan_burst(
        &mut self,
        tokenizer: &ember_core::Tokenizer,
        out: &[u32],
        prev_len: usize,
    ) -> Result<Option<usize>> {
        let provenance = matches!(&self.mode, HostStopMode::ChatNative(config)
            if super::native::uses_dsml_provenance(config, tokenizer));
        let start = prev_len.min(out.len()) + 1;
        for len in start..=out.len() {
            let prefix = &out[..len];
            if provenance {
                self.visible.ingest_native(tokenizer, prefix, false)?;
            } else {
                self.visible.ingest(tokenizer, prefix, false)?;
            }
            let text = self.visible.text();
            let matched = match &self.mode {
                HostStopMode::Raw => self.stops_cursor.cut(text, &self.stops, 0).is_some(),
                HostStopMode::Chat => {
                    let state = self.answer.update(tokenizer, prefix, text, false)?;
                    if self.reasoning_expected && !state.marker_seen {
                        false
                    } else {
                        let content_start = if !self.reasoning_expected && !state.marker_seen {
                            0
                        } else {
                            state.start
                        };
                        self.stops_cursor
                            .cut(text, &self.stops, content_start)
                            .is_some()
                    }
                }
                HostStopMode::ChatNative(config) => {
                    let view = native_view(
                        &mut self.tool,
                        &mut self.answer,
                        &mut self.trimmed,
                        &mut self.stops_cursor,
                        tokenizer,
                        prefix,
                        text,
                        provenance.then_some(self.visible.added.as_slice()),
                        &self.stops,
                        self.reasoning_expected,
                        false,
                        Some(config),
                        Some(&mut self.close_split),
                    )?;
                    view.stop_cut.is_some()
                }
                HostStopMode::Protocol => {
                    if self.reasoning_expected {
                        let (source, close) = self.answer.update_responses(
                            tokenizer,
                            prefix,
                            text,
                            self.visible.ends(),
                            false,
                        )?;
                        if !close {
                            false
                        } else {
                            let (answer, base, channel) = match source {
                                AnswerSource::Visible(start) => {
                                    (text.get(start..).unwrap_or(""), start, false)
                                }
                                AnswerSource::Channel => {
                                    (self.answer.channel_suffix.text(), 0, true)
                                }
                            };
                            if channel != self.protocol_channel || base != self.protocol_base {
                                self.protocol_channel = channel;
                                self.protocol_base = base;
                                self.stops_cursor = StopCursor::default();
                            }
                            self.stops_cursor.cut(answer, &self.stops, 0).is_some()
                        }
                    } else {
                        let answer = self.stripper.update(text, false);
                        self.stops_cursor.cut(answer, &self.stops, 0).is_some()
                    }
                }
            };
            if matched {
                return Ok(Some(len));
            }
        }
        Ok(None)
    }
}

fn suppressed_usage(
    publish: Option<&ember_core::mtp::Publish>,
    prev_len: usize,
    out_len: usize,
    keep_len: usize,
) -> usize {
    match publish {
        Some(publish) => publish.suppressed_usage_after(keep_len.saturating_sub(prev_len)),
        None => out_len.saturating_sub(keep_len),
    }
}

/// Apply incremental host-stop detection to a batch `Live` lane after admission
/// or commit. Runs identically regardless of `live.gone` so TP4 ranks stay
/// lockstep.
pub(crate) fn apply_mtp_host_stop(
    live: &mut Live,
    tokenizer: &ember_core::Tokenizer,
    prev_len: usize,
    publish: Option<&ember_core::mtp::Publish>,
) -> Result<bool> {
    if live
        .mtp
        .as_ref()
        .is_some_and(|sidecar| sidecar.host_stopped)
    {
        return Ok(true);
    }
    let Some(scanner) = live.publication.host_stop.as_mut() else {
        return Ok(false);
    };
    let Some(keep_len) = scanner.scan_burst(tokenizer, &live.out, prev_len)? else {
        return Ok(false);
    };
    let suppressed = suppressed_usage(publish, prev_len, live.out.len(), keep_len);
    live.out.truncate(keep_len);
    if let Some(prov) = live.native.as_mut().and_then(|n| n.provenance.as_mut()) {
        prov.truncate(keep_len);
    }
    if let Some(sidecar) = live.mtp.as_mut() {
        sidecar.lane.text.truncate(keep_len);
        sidecar.lane.usage = sidecar.lane.usage.saturating_sub(suppressed);
        sidecar.host_stopped = true;
        sidecar.lane.end = Some(ember_core::mtp::End::Stop);
    }
    live.stopped = true;
    live.done = true;
    Ok(true)
}

/// Apply incremental host-stop detection directly to a single-request
/// `ServingLane`.
pub(crate) fn apply_lane_host_stop(
    lane: &mut crate::mtp_serve::ServingLane,
    scanner: &mut Option<HostStopScanner>,
    tokenizer: &ember_core::Tokenizer,
    prev_len: usize,
    publish: Option<&ember_core::mtp::Publish>,
) -> Result<bool> {
    if lane.host_stopped {
        return Ok(true);
    }
    let Some(scanner) = scanner.as_mut() else {
        return Ok(false);
    };
    let Some(keep_len) = scanner.scan_burst(tokenizer, &lane.lane.text, prev_len)? else {
        return Ok(false);
    };
    let suppressed = suppressed_usage(publish, prev_len, lane.lane.text.len(), keep_len);
    lane.lane.text.truncate(keep_len);
    lane.lane.usage = lane.lane.usage.saturating_sub(suppressed);
    lane.host_stopped = true;
    lane.lane.end = Some(ember_core::mtp::End::Stop);
    Ok(true)
}
