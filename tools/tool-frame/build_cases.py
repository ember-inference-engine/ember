#!/usr/bin/env python3
"""Freeze the replay cases and the canonical forced-position measurements.

The package tokenizer lives zstd-compressed in the deepseek recipe fixture.
`tokenizers` is used only here, so the replay and the census need nothing but
the standard library. Regenerate after a corpus or tokenizer change:

    python3 tools/tool-frame/build_cases.py

The corpus row count and source hash are recorded; the replay test compares
that hash to the live corpus so a drift fails instead of silently changing what
was measured.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grammar  # noqa: E402


def zstd_decompress(data: bytes) -> bytes:
    lib = ctypes.CDLL(ctypes.util.find_library("zstd"))
    lib.ZSTD_getFrameContentSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.ZSTD_getFrameContentSize.restype = ctypes.c_ulonglong
    lib.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                    ctypes.c_void_p, ctypes.c_size_t]
    lib.ZSTD_decompress.restype = ctypes.c_size_t
    lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
    lib.ZSTD_isError.restype = ctypes.c_uint
    source = ctypes.create_string_buffer(data, len(data))
    size = lib.ZSTD_getFrameContentSize(source, len(data))
    if size in ((1 << 64) - 1, (1 << 64) - 2):
        raise RuntimeError("zstd frame has no content size")
    out = ctypes.create_string_buffer(size)
    got = lib.ZSTD_decompress(out, size, source, len(data))
    if lib.ZSTD_isError(got):
        raise RuntimeError("zstd decompress failed")
    return out.raw[:got]


def byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
        list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for byte in range(256):
        if byte not in bs:
            bs.append(byte)
            cs.append(256 + n)
            n += 1
    return {chr(code): byte for byte, code in zip(bs, cs)}


BYTE_DECODER = byte_decoder()


def bytes_of_token(token: str) -> bytes:
    try:
        return bytes(BYTE_DECODER[ch] for ch in token)
    except KeyError:
        return token.encode("utf-8")


def tokenize(tokenizer, text: str):
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    tokens = []
    for token_id in ids:
        token = tokenizer.id_to_token(token_id)
        if token is None:
            raise RuntimeError("tokenizer has no text for id %d" % token_id)
        tokens.append(bytes_of_token(token))
    joined = b"".join(tokens)
    if joined != text.encode("utf-8"):
        raise RuntimeError("token bytes do not reproduce the case text")
    return ids, tokens


def sha256(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def token_case(tokenizer, case, mode):
    ids, tokens = tokenize(tokenizer, case["text"])
    result = grammar.analyze(case["text"], tokens, schema=None, mode=mode)
    return {
        **case,
        "token_ids": ids,
        "tokens": [token.hex() for token in tokens],
        "mode": mode,
        "expected_first_bad_token": result["first_bad_token"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokenizer", default="fixtures/deepseek-recipe/tokenizer.json.zst")
    parser.add_argument("--corpus", default="tools/toolcall-conformance/expected-events.json")
    parser.add_argument("--out", default="tools/tool-frame/cases.json")
    args = parser.parse_args(argv)
    try:
        from tokenizers import Tokenizer
    except ImportError:
        print("build_cases.py needs the optional `tokenizers` package; "
              "pip install tokenizers", file=sys.stderr)
        return 2
    tokenizer_path = Path(args.tokenizer)
    raw = zstd_decompress(tokenizer_path.read_bytes())
    tokenizer = Tokenizer.from_str(raw.decode("utf-8"))
    corpus_path = Path(args.corpus)
    corpus = json.loads(corpus_path.read_text())

    schema = {
        "tools": {
            "respond": {
                "stage": {"string": True},
                "headline": {"string": False},
                "summary": {"string": True},
            }
        }
    }

    cases = []
    for row in corpus["rows"]:
        fixture = row.get("fixture") or {}
        text = fixture.get("text")
        case = {
            "id": row["id"],
            "family": row["family"],
            "title": row["title"],
            "bar": row["bar"]["kind"],
            "source": "expected-events.json",
            "text": text or "",
        }
        if text is None:
            case.update({"tokens": [], "token_ids": [], "mode": "skip",
                         "expect": "skip", "expected_first_bad_token": None})
        elif "｜DSML｜" not in text:
            case.update({"tokens": [], "token_ids": [], "mode": "skip",
                         "expect": "skip", "expected_first_bad_token": None})
        else:
            mode = "permissive"
            if row["bar"]["kind"] == "call":
                expect = "accept"
            else:
                expect = "skip"
            ids, tokens = tokenize(tokenizer, text)
            case.update({"tokens": [token.hex() for token in tokens],
                         "token_ids": ids, "mode": mode, "expect": expect,
                         "expected_first_bad_token": None})
        cases.append(case)

    tag = lambda word: "<%s %s>" % (grammar.MARK, word)  # noqa: E731
    def param(name, string, value):
        return '%s name="%s" string="%s">%s%s' % (
            "<%s parameter" % grammar.MARK, name, "true" if string else "false",
            value, "</%s parameter>" % grammar.MARK)

    headline = '{"field": "passed", "agg": "last", "better": "higher"}'
    bad_headline = '<%s parameter name="headline": %s</%s parameter>' % (
        grammar.MARK, headline, grammar.MARK)
    recorded = "\n".join([
        tag("calls"),
        '<%s invoke name="respond">' % grammar.MARK,
        param("stage", True, "current"),
        bad_headline,
        "</%s invoke>" % grammar.MARK,
        "</%s calls>" % grammar.MARK,
    ])

    recorded_args = "\n".join([
        tag("calls"),
        '<%s invoke name="respond">' % grammar.MARK,
        param("stage", True, "current"),
        param("headline", False, '{"field": "passed"}{"field": "failed"}'),
        "</%s invoke>" % grammar.MARK,
        "</%s calls>" % grammar.MARK,
    ])
    valid = "\n".join([
        tag("calls"),
        '<%s invoke name="respond">' % grammar.MARK,
        param("stage", True, "current"),
        param("headline", False, headline),
        "</%s invoke>" % grammar.MARK,
        "</%s calls>" % grammar.MARK,
    ])

    derived = [
        ("unclosed-outer", "permissive", valid.rsplit("\n", 1)[0]),
        ("unclosed-tag", "permissive",
         valid.replace(' name="stage" string="true">', ' name="stage" string="true"', 1)),
        ("missing-name", "permissive", valid.replace(' name="stage"', "", 1)),
        ("empty-name", "permissive", valid.replace('name="stage"', 'name=""', 1)),
        ("duplicate-name", "permissive", valid.replace(
            ' name="stage" string="true"',
            ' name="stage" name="summary" string="true"', 1)),
        ("wrong-tool-name", "permissive", valid.replace('name="respond"', 'name="missing__respond"', 1)),
        ("value-has-close-marker", "permissive", valid.replace(
            ">current<", ">a</%s parameter>b<" % grammar.MARK, 1)),
        ("truncated-json", "permissive", valid.replace(
            param("headline", False, headline), param("headline", False, '{"a":'))),
        ("trailing-second-frame", "canonical", valid + "\n" + tag("calls")),
        ("trailing-after-frame", "canonical", valid + "\nDone."),
        ("schema-string-contradiction", "permissive", valid.replace(
            param("headline", False, headline), param("headline", True, headline))),
    ]

    malformed = [
        {"id": "recorded-c60143-frame", "family": "builder",
         "bar": "native_tool_frame_malformed", "source": "c60143 quoted frame",
         "text": recorded, "mode": "permissive", "expect": "reject"},
        {"id": "recorded-c60143-arguments", "family": "builder",
         "bar": "native_tool_malformed", "source": "c60143 quoted pattern",
         "text": recorded_args, "mode": "permissive", "expect": "reject"},
    ]
    for name, mode, text in derived:
        malformed.append({
            "id": "derived-" + name, "family": "derived",
            "bar": "derived", "source": "mechanical variant of a well-formed respond frame",
            "text": text, "mode": mode, "expect": "reject",
        })
    # Schema checks are the only cases that need the declared tool set.
    for case in malformed:
        case["schema"] = "respond"
        ids, tokens = tokenize(tokenizer, case["text"])
        # Derive the first bad token twice: once with the permissive tag
        # syntax, once with the declaration. A schema-only refusal (an
        # undeclared name) is still a mask refusal at that name's token.
        result = grammar.analyze(case["text"], tokens, schema=schema,
                                 mode=case["mode"])
        case.update({"token_ids": ids, "tokens": [token.hex() for token in tokens],
                     "expected_first_bad_token": result["first_bad_token"]})
        if result["ok"]:
            print("%s: generated case is accepted; the grammar needs a stricter "
                  "state before it can pin a refusal" % case["id"], file=sys.stderr)
            return 1

    measurements = []
    for count in (1, 2, 3):
        params = [("stage", True, "current")]
        if count >= 2:
            params.append(("headline", False, headline))
        if count >= 3:
            params.append(("summary", True, "done"))
        text = grammar.render_frame("respond", params)
        ids, tokens = tokenize(tokenizer, text)
        result = grammar.analyze(text, tokens, schema=schema, mode="canonical")
        if not result["ok"]:
            raise RuntimeError("canonical frame rejected: %s" % result["reason"])
        measurements.append({
            "id": "respond-%dparam" % count,
            "parameters": count,
            "text": text,
            "token_ids": ids,
            "tokens": [token.hex() for token in tokens],
            "mode": "canonical",
            "schema": "respond",
            "expect": "accept",
            "expected_first_bad_token": None,
            "fixed_tokens": result["fixed_tokens"],
            "constrained_tokens": result["constrained_tokens"],
            "free_tokens": result["free_tokens"],
            "total_tokens": result["total_tokens"],
        })

    document = {
        "schema": "tool-frame-cases/1",
        "description": "Frozen token replays for the DSML frame grammar. "
                       "Corpus rows are the 258-row five-model expectation set; "
                       "malformed cases are the one frame quoted in c60143 plus "
                       "mechanical variants and one case per malformed kind.",
        "tokenizer": {
            "source": str(tokenizer_path),
            "sha256_compressed": sha256(tokenizer_path),
            "sha256_json": hashlib.sha256(raw).hexdigest(),
            "vocab_size": tokenizer.get_vocab_size(),
        },
        "corpus": {
            "source": str(corpus_path),
            "sha256": sha256(corpus_path),
            "rows": len(corpus["rows"]),
        },
        "schemas": {"respond": schema},
        "cases": cases,
        "malformed": malformed,
        "measurements": measurements,
    }
    out = Path(args.out)
    out.write_text(json.dumps(document, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    print("wrote %s: %d corpus rows, %d malformed cases, %d measurements"
          % (out, len(cases), len(malformed), len(measurements)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
