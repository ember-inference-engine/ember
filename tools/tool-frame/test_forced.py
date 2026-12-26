#!/usr/bin/env python3
"""Forced-draft census and round-model checks."""

from __future__ import annotations

import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import forced  # noqa: E402
import grammar  # noqa: E402


class FrameCensus(unittest.TestCase):
    def setUp(self):
        self.tokenizer = forced.ByteTokenizer()
        self.declared = {
            "read": {"path": True, "limit": False},
            "bash": {"command": True},
        }
        self.calls = [{
            "name": "read",
            "arguments": {"path": "x", "limit": 5},
        }]

    def spans(self, text, declared):
        ok, _error, _reason, parser = grammar.parse(
            text, schema=forced.grammar_schema(declared), mode="canonical")
        self.assertTrue(ok)
        return parser

    @staticmethod
    def covered(spans):
        return len({index for start, end in spans for index in range(start, end)})

    def test_frame_follows_the_declared_string_flags(self):
        text = forced.frame_text(self.calls, self.declared)
        self.assertIn('name="path" string="true">x<', text)
        self.assertIn('name="limit" string="false">5<', text)

    def test_labels_cover_every_token_exactly_once(self):
        frame = forced.frame_text(self.calls, self.declared)
        parser = self.spans(frame, self.declared)
        analysis = forced.analyse_reply(
            [("reasoning", "why"), ("calls", self.calls)], self.tokenizer,
            declared=self.declared)
        self.assertEqual(analysis.tokens, 3 + len(frame))
        self.assertEqual(analysis.fixed, self.covered(parser.fixed))
        self.assertEqual(analysis.schema, self.covered(parser.constrained))
        self.assertEqual(
            analysis.fixed + analysis.schema + analysis.free, analysis.tokens)
        self.assertEqual(analysis.reasoning, 3)
        self.assertEqual(analysis.frame, len(frame))
        self.assertFalse(analysis.first_forced)

    def test_first_token_is_forced_when_the_frame_opens_the_reply(self):
        analysis = forced.analyse_reply(
            [("calls", self.calls)], self.tokenizer, declared=self.declared)
        self.assertTrue(analysis.first_forced)
        self.assertEqual(analysis.labels[0], 2)

    def test_byte_offsets_keep_unicode_reasoning_out_of_a_frame_token(self):
        calls = [{"name": "read", "arguments": {"path": "é😀"}}]
        analysis = forced.analyse_reply(
            [("reasoning", "é😀"), ("calls", calls)], self.tokenizer,
            declared=self.declared)
        self.assertEqual(analysis.tokens, 2 + len(forced.frame_text(calls, self.declared)))
        self.assertEqual(
            analysis.fixed + analysis.schema + analysis.free, analysis.tokens)
        self.assertGreater(analysis.fixed, 0)
        self.assertGreater(analysis.schema, 0)
        self.assertFalse(analysis.first_forced)

    def test_a_frame_that_does_not_parse_is_counted_not_claimed(self):
        calls = [{"name": 'bad"name', "arguments": {"x": 1}}]
        analysis = forced.analyse_reply(
            [("calls", calls)], self.tokenizer, declared=self.declared)
        self.assertEqual(analysis.frame_failures, 1)
        self.assertEqual(analysis.fixed, 0)
        self.assertEqual(analysis.schema, 0)
        self.assertEqual(analysis.free, analysis.tokens)

    def test_alternatives_come_from_the_declared_schema(self):
        analysis = forced.analyse_reply(
            [("calls", self.calls)], self.tokenizer, declared=self.declared)
        self.assertEqual(analysis.tool_alternatives, [2])
        self.assertEqual(analysis.param_alternatives, [2])


class Rounds(unittest.TestCase):
    def test_baseline_rounds_with_certain_acceptance_fill_the_packed_width(self):
        curve = (1.0,) * forced.DRAFT_WIDTH
        self.assertEqual(forced.baseline_rounds(1, curve), 1.0)
        self.assertEqual(forced.baseline_rounds(8, curve), 1.0)
        self.assertEqual(forced.baseline_rounds(9, curve), 2.0)
        self.assertEqual(forced.baseline_rounds(16, curve), 2.0)

    def test_baseline_rounds_with_zero_acceptance_emit_one_target(self):
        curve = (0.0,) * forced.DRAFT_WIDTH
        self.assertEqual(forced.baseline_rounds(1, curve), 1.0)
        self.assertEqual(forced.baseline_rounds(2, curve), 2.0)
        self.assertEqual(forced.baseline_rounds(4, curve), 4.0)
        self.assertEqual(forced.baseline_rounds(5, curve), 5.0)

    def test_forced_tokens_do_not_consume_drafter_rejections(self):
        curve = (0.0,) * forced.DRAFT_WIDTH
        labels = [0, 1, 1, 1]
        self.assertEqual(forced.forced_rounds(labels, curve), 1.0)
        self.assertEqual(forced.baseline_rounds(4, curve), 4.0)

    def test_all_forced_tokens_are_capped_at_the_packed_width(self):
        curve = (0.0,) * forced.DRAFT_WIDTH
        self.assertEqual(forced.forced_rounds([1] * 8, curve), 1.0)
        self.assertEqual(forced.forced_rounds([1] * 9, curve), 2.0)
        self.assertEqual(forced.forced_rounds([1] * 16, curve), 2.0)

    def test_a_round_stops_at_the_first_free_rejection(self):
        curve = (0.0,) * forced.DRAFT_WIDTH
        labels = [0, 0, 1, 1]
        self.assertEqual(forced.forced_rounds(labels, curve), 2.0)

    def test_survival_is_converted_to_conditional_acceptance(self):
        curve = (0.5, 0.25, 0.0)
        self.assertAlmostEqual(forced.acceptance(curve, 0), 0.5)
        self.assertAlmostEqual(forced.acceptance(curve, 1), 0.5)
        self.assertAlmostEqual(forced.acceptance(curve, 2), 0.0)
        self.assertAlmostEqual(forced.acceptance(curve, 3), 0.0)
        self.assertAlmostEqual(forced.acceptance((0.0, 0.5), 1), 0.0)

    def test_low_curve_emits_the_measured_two_point_five_eight_tokens(self):
        self.assertAlmostEqual(1.0 + sum(forced.LOW_CURVE), 2.58)
        rounds = forced.baseline_rounds(2580, forced.LOW_CURVE)
        self.assertAlmostEqual(rounds, 1000.0, delta=2.0)

    def test_geometric_curve_matches_the_aggregate_acceptance(self):
        mass = sum(forced.HIGH_CURVE)
        self.assertAlmostEqual(mass, forced.HIGH_ALPHA * forced.DRAFT_WIDTH, places=9)
        self.assertTrue(all(0.0 < value <= 1.0 for value in forced.HIGH_CURVE))


class Reduce(unittest.TestCase):
    def replies(self):
        calls = [{"name": "read", "arguments": {"path": "x", "limit": 5}}]
        return [
            ("cell-a", [("reasoning", "why"), ("calls", calls)],
             {"read": {"path": True, "limit": False}}, ["read"]),
            ("cell-a", [("content", "done")],
             {"read": {"path": True, "limit": False}}, ["read"]),
            ("cell-b", [("calls", calls)],
             {"read": {"path": True, "limit": False}}, ["read"]),
        ]

    def test_census_splits_fixed_schema_and_free(self):
        document = forced.reduce_replies(
            self.replies(), forced.ByteTokenizer(), with_rounds=False)
        overall = document["overall"]
        self.assertEqual(overall["turns"], 3)
        self.assertEqual(overall["call_turns"], 2)
        self.assertEqual(overall["reasoning_call_turns"], 1)
        self.assertEqual(overall["first_forced_turns"], 1)
        self.assertEqual(overall["calls"], 2)
        self.assertGreater(overall["fixed_tokens"], 0)
        self.assertGreater(overall["schema_tokens"], 0)
        self.assertEqual(
            overall["fixed_tokens"] + overall["schema_tokens"]
            + overall["free_tokens"], overall["tokens"])
        self.assertEqual(sorted(document["groups"]), ["cell-a", "cell-b"])

    def test_round_model_is_attached_and_forced_rounds_never_increase(self):
        document = forced.reduce_replies(
            self.replies(), forced.ByteTokenizer(), with_rounds=True)
        rounds = document["overall"]["rounds"]
        for curve in ("low", "high"):
            self.assertGreater(rounds[curve]["baseline"], 0.0)
            self.assertLessEqual(rounds[curve]["forced_all"], rounds[curve]["baseline"])
            self.assertLessEqual(
                rounds[curve]["forced_fixed"], rounds[curve]["baseline"])
        text = forced.render(document)
        self.assertIn("forced-drafts:", text)
        self.assertIn("by cell prefix:", text)


class Readers(unittest.TestCase):
    def test_event_cell_uses_the_log_hash(self):
        self.assertEqual(
            forced.event_cell(Path("events-1794560241-e8686b09ca5d-603221-0.jsonl")),
            "cell-e8686b09ca5d")

    def test_event_messages_keep_only_assistant_ends(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events-1-abcdef-2-0.jsonl"
            rows = [
                {"event": {"type": "message_end", "message": {"role": "assistant"}}},
                {"event": {"type": "message_end", "message": {"role": "user"}}},
                {"event": {"type": "turn_start"}},
            ]
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
            messages = list(forced.iter_event_messages(path))
        self.assertEqual(messages, [{"role": "assistant"}])

    def test_trace_reader_takes_the_reply_the_next_turn_carries(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.json.gz"
            trace = {
                "schema": forced.TRACE_SCHEMA,
                "id": "t",
                "api": "openai-chat",
                "source": {"set": "real"},
                "request": {"tools": []},
                "turns": [
                    {"messages": [{"role": "system"}, {"role": "user"}]},
                    {"messages": [{"role": "system"}, {"role": "user"},
                                  {"role": "assistant", "content": "hi"}]},
                ],
            }
            path.write_bytes(gzip.compress(json.dumps(trace).encode(), mtime=0))
            replies = list(forced.iter_trace_replies(path))
        self.assertEqual(len(replies), 1)
        group, segments, declared, order = replies[0]
        self.assertEqual(group, "real")
        self.assertEqual(segments, [("content", "hi")])
        self.assertEqual((declared, order), ({}, []))


if __name__ == "__main__":
    unittest.main()
