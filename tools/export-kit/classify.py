#!/usr/bin/env python3
"""Classify package graph names with Ember f8353f6c recognizer rules (ported).  #2479 c140082 c140087

is_served_graph_name: ember-core/src/payload2/facts.rs:509
strip_cp_decode_graph_prefix: facts.rs:470
parse_cp_graph_name: ember-cli/src/dual_mode/cp_ep.rs
SplitSpecGraph::from_name / SpecGraph: ember-core/src/mtp.rs (MAX_RECORD_TOKENS=128)
parse_coexec_prefill_capacity / parse_cp_prefill_capacity / parse_compact_packed_prefill: facts.rs:541-571

usage: classify.py graphs-json.out [inspect-all-json.out]
exit: 0 printed summary, 2 usage
"""
import collections
import json
import re
import sys

FAMILIES = ["init", "restore", "snapshot", "prefill", "terminal_prefill", "packed_prefill",
            "terminal_packed_prefill", "packed-prefill", "packed-terminal-prefill", "scored_prefill",
            "decode", "resume", "vision", "audio", "speculative", "packed-speculative",
            "packed-proposal", "packed-verify"]
CP_DECODE = ["decode", "speculative", "packed-proposal", "packed-verify"]
MAXW = 128
NUM = r"[1-9][0-9]*"


def cp_decode(name):
    for g in ("cp4_", "cp2_"):
        if name.startswith(g):
            tail = name[len(g):]
            return tail if any(tail.startswith(f) for f in CP_DECODE) else None
    return None


def served(name):
    if name.startswith(("coexec_prefill", "cp4_prefill", "cp2_prefill")) or cp_decode(name) is not None:
        return True
    logical = name[len("narrow-"):] if name.startswith("narrow-") else name
    return any(logical.startswith(f) for f in FAMILIES)


def spec_ok(n):
    """Strict mtp.rs parse; returns reason string on failure, None when ok."""
    if m := re.fullmatch(r"packed-proposal(\d+)x(\d+)-drafts(\d+)", n):
        b, w, d = map(int, m.groups())
        return None if b and 2 <= w <= MAXW and 1 <= d <= w else "proposal bounds"
    if m := re.fullmatch(r"packed-verify(\d+)x(\d+)-drafts(\d+)-tokens(\d+)", n):
        b, w, d, p = map(int, m.groups())
        return None if b and 2 <= w <= MAXW and 1 <= d <= w and b <= p <= b * w else "verify bounds"
    if m := re.fullmatch(r"speculative(\d+)x(\d+)(?:p(\d+))?", n):
        b, w = int(m[1]), int(m[2])
        p = int(m[3]) if m[3] else b * w
        return None if b and 1 <= w <= MAXW and b <= p <= b * w else "speculative bounds"
    if n.startswith("packed-speculative"):
        return None  # not emitted by this recipe; Ember parser not ported
    return "spec name does not parse"


def strict(name):
    """(family, problem-or-None)."""
    base = name[:-len("-no-mtp")] if name.endswith("-no-mtp") else name
    if m := re.fullmatch(rf"cp(\d+)_(terminal_prefill|prefill|decode)({NUM})", base):
        g, kind, cap = int(m[1]), m[2], int(m[3])
        if g < 2 or g & (g - 1):
            return f"cp{g}_{kind}", "cp degree not power of two >=2"
        if kind != "decode" and cap % (2 * g):
            return f"cp{g}_{kind}", f"capacity {cap} not multiple of {2*g}"
        if g not in (2, 4):
            return f"cp{g}_{kind}", "facts.rs only knows cp2_/cp4_"
        return f"cp{g}_{kind}", None
    if (t := cp_decode(name)) is not None:
        return name[:4] + re.sub(r"[0-9].*", "", t), spec_ok(t) if not t.startswith("decode") else (
            None if re.fullmatch(rf"decode{NUM}", t) else "cp decode name")
    if m := re.fullmatch(rf"coexec_prefill({NUM})", base):
        return "coexec_prefill", None
    if name.startswith(("coexec_prefill", "cp")):
        return re.sub(r"[0-9].*", "", name), "prefix claimed but name does not parse"
    narrow = name.startswith("narrow-")
    logical = base[len("narrow-"):] if narrow else base
    pre = "narrow-" if narrow else ""
    for fam in ("packed-terminal-prefill-", "packed-prefill-"):
        if logical.startswith(fam):
            ok = re.fullmatch(rf"{fam}b(\d+)-w(\d+)-p(\d+)", logical)
            return pre + fam.rstrip("-"), None if ok else "compact packed prefill does not parse"
    if logical.startswith(("speculative", "packed-proposal", "packed-verify", "packed-speculative")):
        fam = re.sub(r"[0-9].*", "", logical)
        return pre + fam, spec_ok(logical)
    for fam in ("terminal_prefill", "scored_prefill", "prefill", "decode", "resume", "init", "restore",
                "snapshot", "vision", "audio"):
        if logical.startswith(fam):
            ok = re.fullmatch(rf"{fam}({NUM})", logical)
            return pre + fam, None if ok else f"{fam} suffix not digits"
    return pre + re.sub(r"[0-9].*", "", logical), "outside every Ember family (left unused)"


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) not in (1, 2):
        print("usage: classify.py graphs-json.out [inspect-all-json.out]", file=sys.stderr)
        return 2
    with open(args[0]) as fh:
        gj = json.load(fh)
    ranks = {rv.get("rank", i): [g["name"] for g in rv["graphs"]] for i, rv in enumerate(gj["rank_views"])}
    names0 = next(iter(ranks.values()))
    same = all(sorted(v) == sorted(names0) for v in ranks.values())
    print(f"ranks={len(ranks)} graphs/rank={[len(v) for v in ranks.values()]} identical_name_sets={same}")
    fam = collections.Counter()
    problems = []
    for n in names0:
        f, p = strict(n)
        fam[f + ("-no-mtp" if n.endswith("-no-mtp") else "")] += 1
        if not served(n) and p is None:
            p = "outside is_served_graph_name"
        if p:
            problems.append((n, f, p))
    for f, c in sorted(fam.items()):
        print(f"  {c:4d} {f}")
    print(f"problems={len(problems)}")
    for n, f, p in problems:
        print(f"  PROBLEM {n}: {p}")
    if len(args) > 1:
        with open(args[1]) as fh:
            ij = json.load(fh)
        nc = ij.get("narrow_catalog") or {}
        print("inspect narrow_catalog.other_graphs:", nc.get("other_graphs"))
        ex = ij.get("execution") or {}
        print("inspect execution: contract_error=%r parsed=%r graphs=%d" % (
            ex.get("contract_error"), ex.get("contract_graph_count_parsed"), len(ex.get("graphs") or [])))
        print("inspect parallelism:", json.dumps(ij.get("parallelism"), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
