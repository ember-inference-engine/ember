#!/usr/bin/env python3
"""Session reducer checks: which failed tool turns ended a session, and the
reverse view of a short session that stopped on frame text."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sessions  # noqa: E402

DAY1 = 1795855038000  # 2026-11-28T05:57:18Z
DAY2 = DAY1 + 24 * 60 * 60 * 1000


def log_row(ts_ms, request_id, **extra):
    row = {
        "schema": "ember-request-log/2",
        "ts_ms": ts_ms,
        "host": "gpu0",
        "session": "cell/run",
        "request_id": request_id,
        "model": "m",
        "prompt_tokens": 100,
        "cached_tokens": 0,
        "prefilled_tokens": 100,
        "completion_tokens": 10,
        "reasoning_tokens": 0,
        "queue_ms": 0.0,
        "ttft_ms": 1.0,
        "decode_tokens_per_second": 10.0,
        "lanes_at_admission": 1,
        "lanes_at_finish": 1,
        "tool_calls": 1,
        "tool_calls_parsed": 1,
        "finish_reason": "tool_calls",
        "status": 200,
        "error_class": None,
        "stream_cut": False,
        "failure_bundle": None,
        "frame_outcome": None,
        "frame_markers": 1,
        "tools_declared": 1,
    }
    row.update(extra)
    return row


def ok(ts_ms, request_id, **extra):
    return log_row(ts_ms, request_id, **extra)


def failed(ts_ms, request_id, error_class="native_tool_frame_malformed", **extra):
    return log_row(
        ts_ms,
        request_id,
        error_class=error_class,
        finish_reason="stop",
        tool_calls=0,
        tool_calls_parsed=0,
        frame_outcome="text_with_frames",
        failure_bundle="failure-%s.json.gz" % request_id,
        **extra,
    )


class Reducer(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="ember-sessions-"))
        self.log = self.dir / "requests.jsonl"

    def tearDown(self):
        self.log.unlink(missing_ok=True)
        self.dir.rmdir()

    def write(self, rows):
        self.log.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def reduce(self, rows, label="e0b9f739"):
        self.write(rows)
        logs = sessions.read_log(label, self.log)
        return sessions.reduce_sessions(logs)

    def run_main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = sessions.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_a_failed_turn_that_ended_its_session(self):
        document = self.reduce([
            ok(DAY1, "a1", session="arch/solo", prompt_tokens=400),
            failed(DAY1 + 60_000, "a2", session="arch/solo", prompt_tokens=900),
        ])
        self.assertEqual(document["failed_turns"], 1)
        self.assertEqual(document["sessions_ended"], 1)
        self.assertEqual(document["sessions_continued"], 0)
        ended = document["ended_sessions"][0]
        self.assertEqual(ended["session"], "arch/solo")
        self.assertEqual(ended["turns"], 2)
        self.assertEqual(ended["duration_ms"], 60_000)
        self.assertEqual(ended["cell"], "arch")
        self.assertEqual(ended["failure_bundle"], "failure-a2.json.gz")
        self.assertEqual(document["by_day"]["2026-11-28"]["ended"], 1)
        self.assertEqual(document["by_cell"][0]["cell"], "arch")

    def test_the_undeclared_as_text_class_is_a_failed_turn(self):
        document = self.reduce([
            ok(DAY1, "d1", session="arch/solo"),
            failed(
                DAY1 + 1,
                "d2",
                session="arch/solo",
                error_class="tool_frame_undeclared_as_text",
            ),
        ])
        self.assertEqual(document["failed_turns"], 1)
        self.assertEqual(document["sessions_ended"], 1)
        self.assertEqual(
            document["ended_sessions"][0]["class"],
            "tool_frame_undeclared_as_text",
        )

    def test_stopped_incomplete_ends_its_session(self):
        klass = "native_tool_stopped_incomplete"
        document = self.reduce([
            log_row(DAY1, "s1", session="arch/solo", error_class=klass,
                    finish_reason="length"),
        ])
        self.assertEqual(document["sessions_ended"], 1)
        self.assertEqual(document["ended_sessions"][0]["class"], klass)

    def test_a_continued_turn_reports_the_gap_and_a_same_length_retry(self):
        document = self.reduce([
            ok(DAY1, "b1", session="builder/run", prompt_tokens=1000),
            failed(DAY1 + 1_000, "b2", session="builder/run", prompt_tokens=1100),
            ok(DAY1 + 5_000, "b3", session="builder/run", prompt_tokens=1100),
            ok(DAY1 + 9_000, "b4", session="builder/run", prompt_tokens=1200),
        ])
        self.assertEqual(document["sessions_ended"], 0)
        self.assertEqual(document["sessions_continued"], 1)
        self.assertEqual(document["retried_same_prompt"], 1)
        self.assertEqual(document["continued_next_gap_ms_p50"], 4000)
        continued = document["continued"][0]
        self.assertEqual(continued["gap_ms"], 4000)
        self.assertEqual(continued["prompt_delta"], 0)
        self.assertTrue(continued["retried_same_prompt"])
        self.assertIsNone(continued["next_class"])

    def test_a_continued_turn_with_grown_prompt_is_not_a_retry(self):
        document = self.reduce([
            failed(DAY1, "c1", session="builder/run2", prompt_tokens=2000),
            ok(DAY1 + 9_000, "c2", session="builder/run2", prompt_tokens=2400),
        ])
        self.assertEqual(document["sessions_continued"], 1)
        self.assertEqual(document["retried_same_prompt"], 0)
        self.assertEqual(document["continued"][0]["prompt_delta"], 400)
        self.assertEqual(document["continued_next_gap_ms_p50"], 9000)

    def test_by_day_and_by_cell_split_the_failed_turns(self):
        document = self.reduce([
            failed(DAY1, "d1", session="arch/one"),
            failed(DAY1 + 1_000, "d2", session="builder/one"),
            ok(DAY1 + 2_000, "d3", session="builder/one"),
            failed(DAY2, "d4", session="builder/two"),
            ok(DAY2 + 1_000, "d5", session="builder/two"),
        ], label="other")
        self.assertEqual(document["failed_turns"], 3)
        self.assertEqual(document["by_day"]["2026-11-28"]["failed_turns"], 2)
        self.assertEqual(document["by_day"]["2026-11-28"]["ended"], 1)
        self.assertEqual(document["by_day"]["2026-11-28"]["continued"], 1)
        self.assertEqual(document["by_day"]["2026-11-29"]["failed_turns"], 1)
        cells = {row["cell"]: row for row in document["by_cell"]}
        self.assertEqual(cells["arch"]["ended"], 1)
        self.assertEqual(cells["builder"]["failed_turns"], 2)
        self.assertEqual(cells["builder"]["continued"], 2)
        self.assertTrue(all(row["label"] == "other" for row in document["by_cell"]))

    def test_the_reverse_view_finds_a_short_session_that_stopped_on_a_frame(self):
        document = self.reduce([
            ok(DAY1, "e1", session="arch/quiet", tool_calls=0,
               tool_calls_parsed=0, finish_reason="stop", frame_markers=0),
            ok(DAY1 + 1_000, "e2", session="arch/quiet", tool_calls=0,
               tool_calls_parsed=0, finish_reason="stop", frame_markers=2),
            # Three requests: outside the reverse view's short-session bound.
            ok(DAY1, "f1", session="arch/long", tool_calls=0,
               tool_calls_parsed=0, finish_reason="stop", frame_markers=0),
            ok(DAY1 + 1_000, "f2", session="arch/long", tool_calls=0,
               tool_calls_parsed=0, finish_reason="stop", frame_markers=0),
            ok(DAY1 + 2_000, "f3", session="arch/long", tool_calls=0,
               tool_calls_parsed=0, finish_reason="stop", frame_markers=3),
            # A /1 row can answer neither marker question: unrecorded.
            log_row(DAY1, "g1", session="arch/old", tool_calls=0,
                    tool_calls_parsed=0, finish_reason="stop",
                    schema="ember-request-log/1", frame_markers=None),
        ])
        reverse = document["reverse"]
        self.assertEqual(reverse["sessions_total"], 1)
        self.assertEqual(reverse["sessions"][0]["session"], "arch/quiet")
        self.assertEqual(reverse["sessions"][0]["frame_markers"], 2)
        self.assertEqual(reverse["unrecorded"], 1)
        self.assertIn("frame_markers", document["needs"]["reverse_view_frame_marker"])

    def test_a_failed_last_turn_is_not_the_reverse_view(self):
        document = self.reduce([
            ok(DAY1, "j1", session="arch/failed", frame_markers=0),
            failed(DAY1 + 1_000, "j2", session="arch/failed", frame_markers=2),
            # /1 row with an error class: a malformed turn, not unrecorded.
            log_row(DAY1, "j3", session="arch/old", frame_markers=None,
                    schema="ember-request-log/1",
                    error_class="native_tool_frame_malformed",
                    finish_reason="stop", tool_calls=0, tool_calls_parsed=0),
        ])
        self.assertEqual(document["sessions_ended"], 2)
        self.assertEqual(
            document["ended_sessions"][0]["class"],
            "native_tool_frame_malformed",
        )
        self.assertEqual(document["reverse"]["sessions_total"], 0)
        self.assertEqual(document["reverse"]["sessions"], [])
        self.assertEqual(document["reverse"]["unrecorded"], 0)

    def test_a_failed_turn_with_no_session_is_unattributed(self):
        document = self.reduce([
            failed(DAY1, "h1", session=None),
            ok(DAY1 + 1_000, "h2", session=None),
        ])
        self.assertEqual(document["failed_turns"], 1)
        self.assertEqual(document["unattributed_failures"], 1)
        self.assertEqual(document["sessions_ended"], 0)
        self.assertEqual(document["by_day"], {})

    def test_the_failure_bundle_name_is_named_for_the_join(self):
        document = self.reduce([failed(DAY1, "i1", session="arch/one")])
        self.assertEqual(
            document["ended_sessions"][0]["failure_bundle"],
            "failure-i1.json.gz",
        )
        self.assertIn("source.request_id", document["needs"]["bundle_join"])

    def test_schema_two_rows_are_counted_and_one_rows_still_read(self):
        document = self.reduce([
            ok(DAY1, "j1", session="arch/a"),
            log_row(DAY1, "j2", session="arch/a", schema="ember-request-log/1"),
        ])
        self.assertEqual(document["rows"], 2)
        self.assertEqual(document["schema2_rows"], 1)

    def test_malformed_input_exits_2(self):
        self.log.write_text("{not json\n", encoding="utf-8")
        code, _, err = self.run_main(["--request-log", str(self.log)])
        self.assertEqual(code, 2)
        self.assertIn("not JSON", err)

        self.log.write_text(
            json.dumps(log_row(DAY1, "k1", schema="ember-request-log/3")) + "\n",
            encoding="utf-8")
        code, _, err = self.run_main(["--request-log", str(self.log)])
        self.assertEqual(code, 2)
        self.assertIn("schema", err)

        code, _, err = self.run_main([])
        self.assertEqual(code, 2)
        self.assertIn("nothing to reduce", err)

    def test_the_human_report_prints_the_tables(self):
        self.write([
            ok(DAY1, "l1", session="builder/run", prompt_tokens=1000),
            failed(DAY1 + 1_000, "l2", session="builder/run", prompt_tokens=1100),
            ok(DAY1 + 3_000, "l3", session="builder/run", prompt_tokens=1100),
        ])
        code, out, err = self.run_main(["--request-log", str(self.log)])
        self.assertEqual(code, 0, err)
        self.assertIn("failed tool turns", out)
        self.assertIn("by cell prefix", out)
        self.assertIn("builder", out)
        self.assertIn("reverse view", out)


if __name__ == "__main__":
    unittest.main()
