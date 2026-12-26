#!/usr/bin/env python3
"""Diff moe.decode candidate catalogs for one obligation (c139720).  #2479 c139720

OLD is a ledger extract (old-1216-1536.json); NEW files are p5_cache_forecast
--dump-obligation outputs.  Candidates are matched by canonical config JSON.

usage: diff_cands.py OLD.json NEW.json [NEW2.json ...]
exit: 0 diff printed, 2 usage
"""

import json
import sys


def load(path):
    with open(path) as fh:
        data = json.load(fh)
    if "dumped_obligations" in data:
        (entry,) = data["dumped_obligations"].values()
        return path, entry
    return path, data


def canon(value):
    return json.dumps(value, sort_keys=True)


def table(entry):
    return {canon(c["config"]): c for c in entry["candidates"]}


def diff(paths):
    base_path, base = load(paths[0])
    base_t = table(base)
    print(f"{base_path}: {len(base_t)} candidates, key {base.get('key')}")
    for path in paths[1:]:
        new_path, new = load(path)
        new_t = table(new)
        print(f"\n== {new_path}: {len(new_t)} candidates, key {new.get('key')}, selection {new.get('selection')}")
        print(f"query equal to OLD: {canon(new.get('query')) == canon(base.get('query'))}")
        if canon(new.get("query")) != canon(base.get("query")):
            bq, nq = base.get("query") or {}, new.get("query") or {}
            for k in sorted(set(bq) | set(nq)):
                if canon(bq.get(k)) != canon(nq.get(k)):
                    print(f"  query.{k}: OLD={canon(bq.get(k))[:300]} NEW={canon(nq.get(k))[:300]}")
        only_old = sorted(base_t[k]["index"] for k in base_t.keys() - new_t.keys())
        only_new = sorted(new_t[k]["index"] for k in new_t.keys() - base_t.keys())
        print(f"configs only in OLD (old idx): {only_old}")
        print(f"configs only in NEW (new idx): {only_new}")
        prog_diff = []
        idx_moves = []
        for k in base_t.keys() & new_t.keys():
            o, n = base_t[k], new_t[k]
            if o["index"] != n["index"]:
                idx_moves.append((o["index"], n["index"]))
            if canon(o["programs"]) != canon(n["programs"]):
                prog_diff.append((o["index"], n["index"], o["programs"], n["programs"]))
        print(f"index moves (old->new): {sorted(idx_moves)}")
        print(f"same config, different programs: {len(prog_diff)}")
        for oi, ni, op, np_ in sorted(prog_diff):
            print(f"  old {oi} / new {ni}:")
            print(f"    OLD {op}")
            print(f"    NEW {np_}")
        for i in only_new:
            c = [c for c in new_t.values() if c["index"] == i][0]
            print(f"  NEW-only {i}: config {canon(c['config'])[:600]} programs {c['programs']}")
        for i in only_old:
            c = [c for c in base_t.values() if c["index"] == i][0]
            print(f"  OLD-only {i}: config {canon(c['config'])[:600]} programs {c['programs']}")


def main(argv=None):
    paths = sys.argv[1:] if argv is None else list(argv)
    if len(paths) < 2:
        print("usage: diff_cands.py OLD.json NEW.json [NEW2.json ...]", file=sys.stderr)
        return 2
    diff(paths)
    return 0


if __name__ == "__main__":
    sys.exit(main())
