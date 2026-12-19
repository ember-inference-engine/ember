use super::*;
use sha2::{Digest, Sha256};

/// Host-only receipt: extract replies with tools/agent-replay/publication_inputs.py,
/// set EMBER_PUBLICATION_INPUTS to its JSON output path, then run this ignored
/// test in release mode. Same-width digests cover every publication's byte
/// count, the terminal chat choice and the complete SSE tail. No socket I/O.
#[test]
#[ignore = "receipt harness; requires recorded inputs and --release --nocapture"]
fn real_reply_publication_cost() {
    let input = std::env::var_os("EMBER_PUBLICATION_INPUTS").expect("recorded input JSON path");
    let input: serde_json::Value = serde_json::from_slice(&std::fs::read(input).unwrap()).unwrap();
    let tokenizer = crate::recipe_conformance::tokenizer();
    let encoder = ember_core::dsml::DsmlEncoder::from_builtin_asset();
    let mut rows = Vec::new();
    for row in input["selected"].as_array().unwrap() {
        let message = &row["message"];
        let request = &row["request"];
        assert_eq!(request["thinking"]["type"], "enabled");
        let mut output = message.clone();
        // The generation starts AFTER the prompt's open thinking marker. The
        // reference context renders no bytes, but keeps that boundary intact.
        output["wo_eos"] = true.into();
        let case = ember_core::dsml::Case::from_vector(
            &serde_json::json!({"context": [{"role":"user","content":""}],
                "messages": [output], "thinking_mode": "thinking", "drop_thinking": false}),
            " ",
        )
        .unwrap();
        let text = encoder.render_case_prompt(&case).unwrap();
        let ids = tokenizer
            .encode_prompt(&text.text, &text.special_ranges)
            .unwrap();
        let config = recorded_native_stream(request).parser.config().clone();
        rows.push((row, ids, config));
    }
    assert!(!rows.is_empty());
    let token_count = rows.iter().map(|(_, ids, _)| ids.len()).sum::<usize>();
    let meta = ChunkMeta {
        id: "resp".into(),
        model: "test-model".into(),
        created: 0,
    };
    let serving = replay_dsv41_serving(&[], true);
    let stamp = RequestStamp::from_headers("x-ember-request-stamp: 67000000.abcdef\r\n");
    let resume = crate::contract_stage::Resume {
        prefix_len: 0,
        prefix_slot: 0,
        snapshot_slot: 0,
        generation: 1,
        page_base: 0,
    };
    for width in [1usize, 4] {
        let mut digest = Sha256::new();
        let mut samples = Vec::new();
        let mut finishes = Vec::new();
        let mut publications = 0;
        let mut wire_bytes = 0;
        let mut allocations = 0;
        let mut allocated_bytes = 0;
        for pass in 0..8 {
            let mut elapsed = std::time::Duration::ZERO;
            let mut finish_elapsed = std::time::Duration::ZERO;
            for (row, ids, config) in &rows {
                let mut stream = Some(NativeStream::new(config.clone(), "resp"));
                let (mut role, mut tool) = (false, false);
                let mut ends = Vec::with_capacity(ids.len().div_ceil(width) + 2);
                let mut wire = Vec::new();
                let mut choice = None;
                let mut publish = || {
                    for n in (0..ids.len()).step_by(width).chain([ids.len()]) {
                        let finalizing = n == ids.len();
                        assert!(stream_single_request_native(
                            &mut wire,
                            &row["request"],
                            &ids[..(n + width).min(ids.len())],
                            false,
                            &mut stream,
                            true,
                            &mut role,
                            &meta,
                            &tokenizer,
                            finalizing,
                            false,
                            &mut tool,
                            None,
                        )
                        .unwrap());
                        ends.push(wire.len());
                    }
                    let finish_start = std::time::Instant::now();
                    let reply = chat_reply_wire(
                        &serving,
                        &tokenizer,
                        &row["request"],
                        &meta.id,
                        &stamp,
                        &[],
                        ids,
                        &resume,
                        true,
                        EosPolicy::default(),
                        ids.len(),
                        None,
                        &[],
                        0.0,
                        &crate::modality::MediaSpans::default(),
                        stream.as_ref().map(|s| s.parser.shared_config()),
                        true,
                    )
                    .unwrap();
                    assert_eq!(reply.body["choices"][0]["finish_reason"], "tool_calls");
                    write_sse_tail(&mut wire, &reply.body, &meta, role, false, false, tool);
                    write_sse_done(&mut wire).unwrap();
                    ends.push(wire.len());
                    finish_elapsed += finish_start.elapsed();
                    if pass == 0 {
                        choice = Some(reply.body);
                    }
                };
                if pass == 0 {
                    let (count, ()) = crate::serve::tests::alloc_probe::count_allocations(publish);
                    allocations += count.allocations;
                    allocated_bytes += count.bytes;
                } else {
                    let start = std::time::Instant::now();
                    publish();
                    elapsed += start.elapsed();
                }
                if pass == 0 {
                    let body = choice.expect("terminal body");
                    digest.update(serde_json::to_vec(&body["choices"][0]).unwrap());
                    let message = &row["message"];
                    let (reasoning, arguments, content) =
                        native_sse_channels(std::str::from_utf8(&wire).unwrap());
                    let id = &row["id"];
                    // The reference encoder inserts a blank line between
                    // the recorded prose and the DSML tool block.
                    assert!(
                        content.strip_suffix("\n\n") == message["content"].as_str(),
                        "{id}: content mismatch"
                    );
                    assert!(
                        reasoning == message["reasoning_content"].as_str().unwrap(),
                        "{id}: reasoning mismatch"
                    );
                    let calls = message["tool_calls"].as_array().unwrap();
                    assert_eq!(arguments.len(), calls.len(), "{id}: tool count");
                    for (arg, call) in arguments.iter().zip(calls) {
                        let parse = |s: &str| serde_json::from_str::<serde_json::Value>(s).unwrap();
                        assert!(
                            parse(arg) == parse(call["function"]["arguments"].as_str().unwrap()),
                            "{id}: argument mismatch"
                        );
                    }
                    digest.update((ends.len() as u64).to_le_bytes());
                    for &end in &ends {
                        digest.update((end as u64).to_le_bytes());
                    }
                    digest.update(&wire);
                    publications += ends.len();
                    wire_bytes += wire.len();
                }
            }
            if pass > 0 {
                samples.push(elapsed.as_micros());
                finishes.push(finish_elapsed.as_micros());
            }
        }
        samples.sort_unstable();
        finishes.sort_unstable();
        println!(
            "width={width} terminal_median_us={} terminal_samples_us={finishes:?}",
            finishes[finishes.len() / 2]
        );
        println!("real replies={} tokens={token_count} width={width} publications={publications} wire_bytes={wire_bytes} allocations={allocations} allocated_bytes={allocated_bytes} sha256={:x} median_us={} samples_us={samples:?}", rows.len(), digest.finalize(), samples[samples.len() / 2]);
    }
}
