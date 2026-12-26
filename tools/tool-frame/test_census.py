#!/usr/bin/env python3
"""Census reducer checks: log denominators, bundle kinds, and refusal."""

from __future__ import annotations

import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import census  # noqa: E402

MARK = "\uff5cDSML\uff5c"
TOOLS = [{
    "type": "function",
    "function": {
        "name": "respond",
        "parameters": {
            "type": "object",
            "required": ["stage"],
            "properties": {
                "stage": {"type": "string"},
                "headline": {
                    "type": "object",
                    "properties": {"field": {"type": "string"}},
                },
            },
        },
    },
}]


def log_row(ts_ms, request_id, **extra):
    row = {
        "schema": census.LOG_SCHEMA,
        "ts_ms": ts_ms,
        "host": "h",
        "session": "s",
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
        "api": "openai-chat",
        "max_tokens": 1024,
        "stream": False,
        "ignore_eos": False,
        "temperature": None,
        "top_p": None,
        "tools_declared": 1,
        "tool_choice": "auto",
        "thinking": False,
        "stop_sequences": 0,
        "gate_degrades": 0,
        "gate_degrade_reason": None,
    }
    row.update(extra)
    return row


def bundle(failure_id, raw, failure_class, thinking=False, tools=TOOLS,
           required="stage"):
    return {
        "schema": census.BUNDLE_SCHEMA,
        "id": failure_id,
        "source": {"failure_class": failure_class, "raw_completion": raw},
        "request": {"tools": tools, "thinking": thinking},
        "request_shape": {"tools_declared": len(tools), "thinking": thinking},
    }


def frame(opening, rest):
    return ("<" + MARK + " calls>\n<" + MARK + " invoke name=\"respond\">\n"
            + opening + rest + "\n</" + MARK + " invoke>\n</" + MARK + " calls>")


class Census(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.log = self.root / "requests.jsonl"
        rows = [
            log_row(1700000000000, "a"),
            log_row(1700000000001, "b", error_class=census.FRAME,
                    thinking=True, prompt_tokens=20000, tools_declared=3),
            log_row(1700000000002, "c", error_class=census.ARGUMENTS),
            log_row(1700100000000, "d", tool_calls=0, tool_calls_parsed=0,
                    finish_reason="stop"),
            log_row(1700100000001, "e", error_class=census.CAPPED),
        ]
        self.log.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
        self.bundles = self.root / "capture"
        self.bundles.mkdir()
        cases = [
            ("failure-1700000000001", frame(
                '<' + MARK + ' parameter name="headline": {"field": "passed"}',
                "</" + MARK + " parameter>"), census.FRAME, True),
            ("failure-1700000000002", frame(
                '<' + MARK + ' parameter name="stage" string="true">current',
                "</" + MARK + " parameter>").replace('name="respond"', 'name="missing"'),
             census.FRAME, False),
            ("failure-1700000000003", frame(
                '<' + MARK + ' parameter name="headline" string="false">'
                '{"field": "passed"}{"field": "failed"}',
                "</" + MARK + " parameter>"), census.ARGUMENTS, False),
            ("failure-1700000000004", "<" + MARK + " calls>\n<" + MARK
             + " invoke name=\"respond\">\n<" + MARK + " parameter name=\"stage\"",
             census.CAPPED, False),
            ("failure-1700000000005", "<" + MARK + " calls>\n<" + MARK
             + " invoke name=\"respond\">\n<" + MARK + " parameter name=\"stage\" string=\"true\">x",
             census.FRAME, False),
        ]
        for failure_id, raw, failure_class, thinking in cases:
            with gzip.open(self.bundles / (failure_id + ".json.gz"), "wt",
                           encoding="utf-8") as handle:
                json.dump(bundle(failure_id, raw, failure_class, thinking), handle)

    def tearDown(self):
        self.temp.cleanup()

    def test_stopped_incomplete_is_truncated_but_not_capped(self):
        row = log_row(1700000000000, "stopped", error_class=census.STOPPED_INCOMPLETE,
                      finish_reason="length", tool_calls=0, tool_calls_parsed=0)
        totals = census.reduce_census([("build-a", row)], [])["totals"]["build-a"]
        self.assertEqual(totals["tool_turns"], 1)
        self.assertEqual(totals["stopped_incomplete"], 1)
        self.assertEqual(totals["capped"], 0)
        self.assertEqual(census.classify("", census.STOPPED_INCOMPLETE, []), "truncated_at_limit")

    def test_log_denominators_and_shares(self):
        logs = census.read_log("build-a", self.log)
        document = census.reduce_census(logs, [])
        totals = document["totals"]["build-a"]
        self.assertEqual(totals["turns"], 5)
        self.assertEqual(totals["tool_turns"], 4)
        self.assertEqual(totals["malformed_frame"], 1)
        self.assertEqual(totals["malformed_arguments"], 1)
        self.assertEqual(totals["capped"], 1)
        self.assertEqual(census.share(1, 5), 20.0)
        self.assertEqual(census.share(1, 4), 25.0)
        self.assertEqual(sum(day["turns"] for day in document["days"]["build-a"].values()), 5)

    def test_bundle_kinds(self):
        bundles = census.read_bundles("build-a", self.bundles)
        document = census.reduce_census([], bundles)
        kinds = document["kind_counts"]
        self.assertEqual(kinds["wrong_attribute_syntax"], 1)
        self.assertEqual(kinds["wrong_tool_name"], 1)
        self.assertEqual(kinds["trailing_second_document"], 1)
        self.assertEqual(kinds["truncated_at_limit"], 1)
        self.assertEqual(kinds["unclosed_tag"], 1)
        self.assertEqual(document["classified_instances"], 5)
        preceding = document["preceding"]["from_bundles"]
        self.assertEqual(preceding["instances"], 5)
        self.assertEqual(preceding["thinking_on"], 1)
        self.assertEqual(preceding["nested_parameters"], 5)
        self.assertIsNone(preceding["long_prompt"])

    def test_nested_parameters_ignores_the_root_object(self):
        flat = [{
            "type": "function",
            "function": {
                "name": "respond",
                "parameters": {"type": "object", "properties": {"stage": {"type": "string"}}},
            },
        }]
        self.assertFalse(census.nested_parameters(flat))
        self.assertTrue(census.nested_parameters(TOOLS))

    def test_bundle_days_and_second_frame(self):
        document = census.reduce_census([], census.read_bundles("build-a", self.bundles))
        days = document["bundle_days"]["build-a"]
        self.assertEqual(len(days), 1)
        day = census.day_of(1700000000001)
        self.assertEqual(sum(days[day].values()), 5)
        self.assertEqual(days[day]["wrong_attribute_syntax"], 1)
        raw = frame(
            '<' + MARK + ' parameter name="stage" string="true">x',
            "</" + MARK + " parameter>")
        self.assertEqual(census.classify(raw + "\n" + "<" + MARK + " calls>",
                                         census.FRAME, TOOLS), "trailing_second_frame")

    def test_classifier_names_the_remaining_kinds(self):
        def one(value, string='false'):
            return frame(
                '<' + MARK + ' parameter name="headline" string="' + string + '">' + value,
                "</" + MARK + " parameter>")
        self.assertEqual(census.classify(one('42'), census.ARGUMENTS, TOOLS),
                         "arguments_not_matching_schema")
        self.assertEqual(census.classify(one('{"a":'), census.ARGUMENTS, TOOLS),
                         "truncated_arguments")
        empty = "<" + MARK + " calls>\n</" + MARK + " calls>"
        self.assertEqual(census.classify(empty, census.FRAME, TOOLS), "unclassified_frame")

    def test_spaced_string_attribute_is_json_like_the_parser(self):
        def one(value, attribute):
            return frame(
                '<' + MARK + ' parameter name="headline" ' + attribute + '>' + value,
                "</" + MARK + " parameter>")
        for attribute in ('string = "false"', "string = 'false'",
                          'string="false"', "string='false'"):
            self.assertEqual(
                census.classify(one('{"a":1}{"b":2}', attribute),
                                census.ARGUMENTS, TOOLS),
                "trailing_second_document", attribute)
        # Every value except exactly "true" announces JSON, as the parser does.
        self.assertEqual(
            census.classify(one('{"a":1}{"b":2}', 'string = "yes"'),
                            census.ARGUMENTS, TOOLS),
            "trailing_second_document")
        # parse_attrs needs no whitespace after a quoted value.
        self.assertEqual(
            census.classify(one('{"a":1}{"b":2}', 'foo="x"string="false"'),
                            census.ARGUMENTS, TOOLS),
            "trailing_second_document")
        # ... and a repeated string attribute is last-wins, not first-wins.
        self.assertEqual(
            census.classify(one('{"a":1}{"b":2}',
                                'string="true" string="false"'),
                            census.ARGUMENTS, TOOLS),
            "trailing_second_document")
        self.assertEqual(
            census.classify(one('{"a":1}{"b":2}',
                                'string="false" string="true"'),
                            census.ARGUMENTS, TOOLS),
            "arguments_not_matching_schema")
        # A missing string is JSON-if-JSON-shaped, like an explicit non-true.
        self.assertEqual(
            census.classify(one('{"a":1}{"b":2}', ""),
                            census.ARGUMENTS, TOOLS),
            "trailing_second_document")
        self.assertEqual(
            census.classify(one('{"a":', ""), census.ARGUMENTS, TOOLS),
            "truncated_arguments")

    def test_plain_text_arguments_are_not_malformed_arguments(self):
        missing_outer = (
            "<" + MARK + " calls>\n<" + MARK + " invoke name=\"respond\">\n"
            '<' + MARK + ' parameter name="stage">current'
            "</" + MARK + " parameter>\n</" + MARK + " invoke>")
        self.assertEqual(census.classify(missing_outer, census.FRAME, TOOLS),
                         "unclosed_tag")
        unclosed_parameter = (
            "<" + MARK + " calls>\n<" + MARK + " invoke name=\"respond\">\n"
            '<' + MARK + ' parameter name="stage">current')
        self.assertEqual(census.classify(unclosed_parameter, census.FRAME, TOOLS),
                         "unclosed_tag")
        closed_invoke = (
            "<" + MARK + " calls>\n<" + MARK + " invoke name=\"respond\">\n"
            '<' + MARK + ' parameter name="stage">current\n'
            "</" + MARK + " invoke>\n</" + MARK + " calls>")
        self.assertEqual(census.classify(closed_invoke, census.FRAME, TOOLS),
                         "unclosed_tag")
        self.assertEqual(
            census.classify(frame('<' + MARK + ' parameter name="stage">{"a":',
                                  "</" + MARK + " parameter>"),
                            census.ARGUMENTS, TOOLS),
            "truncated_arguments")
        # A `</` inside a JSON string is value text, not the tag close.
        self.assertEqual(
            census.classify(frame(
                '<' + MARK + ' parameter name="headline" string="false">'
                '{"html": "</div>", "bad": ', "</" + MARK + " parameter>"),
                census.ARGUMENTS, TOOLS),
            "truncated_arguments")

    def test_non_string_id_is_refused_with_exit_two(self):
        directory = self.root / "bad-id"
        directory.mkdir()
        data = bundle("failure-1700000000001", frame(
            '<' + MARK + ' parameter name="stage" string="true">x',
            "</" + MARK + " parameter>"), census.FRAME)
        data["id"] = ["failure-1700000000001"]
        with gzip.open(directory / "failure-1700000000001.json.gz", "wt",
                       encoding="utf-8") as handle:
            json.dump(data, handle)
        self.assertEqual(census.main(["--failure", "x=" + str(directory)]), 2)

    def test_non_integer_tools_declared_is_refused_with_exit_two(self):
        bad = self.root / "bad-tools.jsonl"
        row = log_row(1700000000001, "b", error_class=census.FRAME)
        row["tools_declared"] = ["three"]
        bad.write_text(json.dumps(row) + "\n")
        self.assertEqual(census.main(["--request-log", "x=" + str(bad)]), 2)

        directory = self.root / "bad-declared"
        directory.mkdir()
        data = bundle("failure-1700000000001", frame(
            '<' + MARK + ' parameter name="stage" string="true">x',
            "</" + MARK + " parameter>"), census.FRAME)
        data["request_shape"]["tools_declared"] = "many"
        with gzip.open(directory / "failure-1700000000001.json.gz", "wt",
                       encoding="utf-8") as handle:
            json.dump(data, handle)
        self.assertEqual(census.main(["--failure", "x=" + str(directory)]), 2)

    def test_log_shape_precedes_frames(self):
        document = census.reduce_census(census.read_log("build-a", self.log), [])
        preceding = document["preceding"]
        self.assertEqual(preceding["malformed_frame_turns"], 1)
        self.assertEqual(preceding["from_log"]["thinking_on"], 1)
        self.assertEqual(preceding["from_log"]["long_prompt"], 1)
        self.assertEqual(preceding["from_log"]["tools_declared_gt1"], 1)

    def test_json_shape_and_limits(self):
        document = census.reduce_census(census.read_log("build-a", self.log),
                                        census.read_bundles("build-a", self.bundles))
        self.assertEqual(document["schema"], census.CASES_SCHEMA)
        self.assertEqual(document["long_prompt_threshold"], 16384)
        self.assertEqual(len(document["limits"]), 4)
        self.assertEqual(set(document["kind_counts"]), set(census.KINDS))
        shares = {item["kind"]: item for item in document["kind_shares"]}
        wrong = shares["wrong_attribute_syntax"]
        self.assertEqual(wrong["count"], 1)
        self.assertEqual(wrong["builds"][0]["build"], "build-a")
        self.assertEqual(wrong["builds"][0]["share_of_all_turns"], 20.0)

    def test_bad_log_is_refused(self):
        bad = self.root / "bad.jsonl"
        bad.write_text('{"schema": "wrong"}\n')
        with self.assertRaises(census.InputError):
            census.read_log("x", bad)
        self.assertEqual(census.main(["--request-log", "x=" + str(bad)]), 2)

    def test_missing_input_is_usage_error(self):
        self.assertEqual(census.main([]), 2)


if __name__ == "__main__":
    unittest.main()
