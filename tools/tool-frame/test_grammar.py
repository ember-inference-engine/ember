#!/usr/bin/env python3
"""Replay and forced-position checks for the DSML frame grammar."""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grammar  # noqa: E402


class GrammarReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = grammar.load_cases(HERE / "cases.json")
        cls.failures, cls.rows = grammar.run_cases(cls.document)

    def test_corpus_rows_are_all_accounted(self):
        self.assertEqual(len(self.document["cases"]), 258)
        self.assertEqual(self.document["corpus"]["rows"], 258)
        self.assertEqual(sum(1 for row in self.rows if row["total_tokens"]), 36)

    def test_every_well_formed_dsml_call_is_accepted(self):
        accepted = [row for row in self.rows if row["expect"] == "accept"]
        self.assertEqual(len(accepted), 21)
        for row in accepted:
            self.assertTrue(row["ok"], (row["id"], row["reason"], row["first_bad_token"]))

    def test_frozen_corpus_hash_matches_the_live_corpus(self):
        corpus = HERE.parent / "toolcall-conformance" / "expected-events.json"
        self.assertEqual(
            hashlib.sha256(corpus.read_bytes()).hexdigest(),
            self.document["corpus"]["sha256"],
        )

    def test_non_dsml_families_are_skipped_not_claimed(self):
        skipped = [row for row in self.rows if row["expect"] == "skip"]
        dsml_skipped = [row for row in skipped if row["total_tokens"]]
        other = [row for row in skipped if not row["total_tokens"]]
        self.assertEqual(len(dsml_skipped), 15)
        self.assertEqual(len(other), 222)
        # A skipped row is not a grammar claim: some are semantically bad
        # (unknown tool, parallel calls refused) yet syntactically legal.
        for row in dsml_skipped:
            self.assertIsNotNone(row["family"])

    def test_malformed_cases_reject_at_the_pinned_token(self):
        failures, rows = grammar.run_cases(
            {"cases": self.document["malformed"], "schemas": self.document["schemas"]})
        self.assertEqual(failures, [])
        self.assertEqual(len(rows), 13)
        by_id = {row["id"]: row for row in rows}
        frame = by_id["recorded-c60143-frame"]
        self.assertFalse(frame["ok"])
        self.assertEqual(frame["reason"], "attribute key without '='")
        self.assertEqual(frame["first_bad_token"], 34)
        arguments = by_id["recorded-c60143-arguments"]
        self.assertFalse(arguments["ok"])
        self.assertEqual(arguments["reason"], "argument value is not one JSON value")
        self.assertEqual(arguments["first_bad_token"], 45)
        for row in rows:
            self.assertFalse(row["ok"], row["id"])
            if row["id"] == "derived-unclosed-outer":
                self.assertIsNone(row["first_bad_token"])
            else:
                self.assertIsNotNone(row["first_bad_token"], row["id"])

    def test_token_bytes_reproduce_every_case_text(self):
        for case in self.document["cases"] + self.document["malformed"] + \
                self.document["measurements"]:
            if not case["tokens"]:
                continue
            tokens = [bytes.fromhex(item) for item in case["tokens"]]
            self.assertEqual(b"".join(tokens), case["text"].encode("utf-8"), case["id"])
            self.assertEqual(len(tokens), len(case["token_ids"]), case["id"])

    def test_canonical_forced_positions_are_pinned(self):
        measured = {item["id"]: item for item in self.document["measurements"]}
        self.assertEqual(set(measured), {"respond-1param", "respond-2param", "respond-3param"})
        for item in measured.values():
            tokens = [bytes.fromhex(value) for value in item["tokens"]]
            result = grammar.analyze(
                item["text"], tokens,
                schema=self.document["schemas"][item["schema"]], mode="canonical")
            self.assertTrue(result["ok"], (item["id"], result["reason"]))
            self.assertEqual(result["total_tokens"], item["total_tokens"])
            self.assertEqual(result["fixed_tokens"], item["fixed_tokens"])
            self.assertEqual(result["constrained_tokens"], item["constrained_tokens"])
            self.assertEqual(result["free_tokens"], item["free_tokens"])
            self.assertGreater(result["fixed_tokens"], 0)
            self.assertGreater(result["constrained_tokens"], 0)
            self.assertEqual(result["fixed_tokens"] + result["constrained_tokens"]
                             + result["free_tokens"], result["total_tokens"])
        # One parameter carries 27 fixed tokens; each further parameter adds
        # fixed punctuation and a schema-decided value, never a free tag byte.
        self.assertEqual(measured["respond-1param"]["fixed_tokens"], 27)
        self.assertEqual(measured["respond-2param"]["fixed_tokens"], 38)
        self.assertEqual(measured["respond-3param"]["fixed_tokens"], 50)
        self.assertEqual(measured["respond-1param"]["constrained_tokens"], 3)
        self.assertEqual(measured["respond-2param"]["constrained_tokens"], 6)
        self.assertEqual(measured["respond-3param"]["constrained_tokens"], 8)

    def test_canonical_mode_refuses_prose_after_the_frame(self):
        item = self.document["measurements"][0]
        tokens = [bytes.fromhex(value) for value in item["tokens"]]
        text = item["text"] + "\ntrailing"
        result = grammar.analyze(text, tokens + [b"\ntrailing"],
                                 schema=self.document["schemas"]["respond"],
                                 mode="canonical")
        self.assertFalse(result["ok"])
        self.assertEqual(result["first_bad_token"], len(tokens))

    def test_non_json_text_with_string_false_is_still_the_parser_s_string(self):
        text = grammar.render_frame("respond", [("headline", False, "hello")])
        ok, error, reason, _ = grammar.parse(text, schema=self.document["schemas"]["respond"],
                                            mode="canonical")
        self.assertTrue(ok, (error, reason))
        bad = text.replace(">hello<", ">{\"a\":<", 1)
        ok, error, reason, _ = grammar.parse(bad, schema=self.document["schemas"]["respond"],
                                            mode="canonical")
        self.assertFalse(ok)
        self.assertEqual(reason, "argument value is not one JSON value")

    def test_a_string_value_other_than_true_is_json_like_the_parser(self):
        text = grammar.render_frame("respond", [("headline", False, '{"a":')])
        bad = text.replace('string="false"', 'string="yes"')
        ok, _error, reason, _ = grammar.parse(bad, mode="canonical")
        self.assertFalse(ok)
        self.assertEqual(reason, "argument value is not one JSON value")
        raw = text.replace('string="false"', 'string="true"')
        ok, _error, reason, _ = grammar.parse(raw, mode="canonical")
        self.assertTrue(ok, (_error, reason))

    def test_schema_rejects_an_undeclared_name_at_its_own_token(self):
        case = next(item for item in self.document["malformed"]
                    if item["id"] == "derived-wrong-tool-name")
        tokens = [bytes.fromhex(value) for value in case["tokens"]]
        result = grammar.analyze(case["text"], tokens,
                                 schema=self.document["schemas"]["respond"])
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "tool name is not declared")
        self.assertEqual(result["first_bad_token"], case["expected_first_bad_token"])


if __name__ == "__main__":
    unittest.main()
