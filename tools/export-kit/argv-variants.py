#!/usr/bin/env python3
"""Validate export-argv draft-depth variants against the recipes' validate_export_argv (CPU only).

Runs with the export/debug-serve venv python, which must provide ignition and hyperflare_recipes.
Shows which row-8 argv variants pass the split draft depth + --sa-extension-depth limit.  #2479 c135144

usage: <venv>/bin/python argv-variants.py <argv.json>
exit: 0 all variants evaluated, 2 usage
"""
import importlib
import json
import sys


def sub(a, flag, val):
    a = list(a)
    if flag in a:
        i = a.index(flag)
        if val is None:
            del a[i:i + 2]
        else:
            a[i + 1] = val
    elif val is not None:
        a += [flag, val]
    return a


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) != 1:
        print("usage: argv-variants.py <argv.json>", file=sys.stderr)
        return 2
    from ignition.preparation.rebuild_manifest import validate_export_argv
    recipe = importlib.import_module("hyperflare_recipes.recipes.deepseek41.recipe")
    with open(args[0]) as fh:
        argv = json.load(fh)
    variants = {"as-posted (mtp 5, sa 10)": argv,
                "mtp 7": sub(argv, "--mtp-draft-tokens", "7"),
                "split-drafts 5": sub(argv, "--split-speculative-drafts", "5"),
                "sa 8": sub(argv, "--sa-extension-depth", "8")}
    for name, a in variants.items():
        try:
            m = validate_export_argv(a, recipes=(recipe.RECIPE,), gpus=None)
            r = m["reproduction_args"]
            g = lambda f: r[r.index(f) + 1] if f in r else "-"
            print(f"{name}: OK  mtp={g('--mtp-draft-tokens')} split={g('--split-speculative-drafts')} "
                  f"sa={g('--sa-extension-depth')}")
        except Exception as e:  # noqa: BLE001
            print(f"{name}: {type(e).__name__}: {str(e).splitlines()[-1][:200]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
