#!/bin/bash
# Selftest for tools/check-notice.py.
#
# The checker derives every classification from NOTICE's own Inventory: lines
# plus the receipt MANIFEST.json copies, so these cases exercise that contract
# on throwaway git trees: a declaration makes a path third-party, an exclusion
# returns it to Ember-authored, a stale or ambiguous declaration fails, a path
# named in a third-party entry but omitted from its inventory fails, and a
# copied fixture that falls through to the Ember-authored catch-all fails.
# Each case needs no packages, GPU, credentials or network.  The last case runs
# the guard on this checkout.
#
#   tools/check-notice.test.sh
#
# Every case prints "ok" or "FAIL"; the last line is the pass/fail count.

set -u

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
guard=$here/check-notice.py
work=$(mktemp -d "${TMPDIR:-/tmp}/check-notice-test.XXXXXX") || exit 2
trap 'rm -rf "$work"' EXIT INT TERM

cases=0
failed=0

pass() {
    cases=$((cases + 1))
    printf 'ok   %s\n' "$1"
}

fail() {
    cases=$((cases + 1))
    failed=$((failed + 1))
    printf 'FAIL %s: %s\n' "$1" "$2"
    if [ -n "${3:-}" ]; then
        printf '     guard output:\n'
        printf '%s\n' "$3" | sed 's/^/     | /'
    fi
}

tree() { # tree NAME -> path to a fresh git tree
    mkdir -p "$work/$1" || exit 2
    git -C "$work/$1" init -q || exit 2
    printf '%s\n' "$work/$1"
}

write() { # write PATH TEXT
    mkdir -p "$(dirname -- "$1")" || exit 2
    printf '%s\n' "$2" >"$1" || exit 2
}

# run ROOT — sets $out and $code.
run() {
    out=$(python3 "$guard" --root "$1" 2>&1)
    code=$?
}

# contains NAME NEEDLE — the last run must contain NEEDLE.
contains() {
    if printf '%s\n' "$out" | grep -qF -- "$2"; then
        pass "$1"
    else
        fail "$1" "output lacks: $2" "$out"
    fi
}

# lacks NAME NEEDLE — the last run must not contain NEEDLE.
lacks() {
    if printf '%s\n' "$out" | grep -qF -- "$2"; then
        fail "$1" "output contains: $2" "$out"
    else
        pass "$1"
    fi
}

printf 'guard: %s\n' "$guard"

# --- 1. a declaration in NOTICE makes a tracked path third-party -----------

d=$(tree declared)
write "$d/data/a.bin" 'third-party bytes'
write "$d/NOTICE" 'Derived-Lines: 0

Third-party data
----------------

Test data
  Copyright 2026 Test Authors
  Apache License, Version 2.0
  Inventory: data/**
'
git -C "$d" add -A
run "$d"
if [ "$code" -eq 0 ]; then
    pass "declared path exits 0"
else
    fail "declared path exits 0" "exit $code, want 0" "$out"
fi
contains "declared path is third-party" 'declared third-party paths: 1'
contains "declared path has the NOTICE origin" 'third party: 2026 Test Authors'

# --- 2. an exclusion returns a path to the Ember-authored catch-all --------

d=$(tree excluded)
write "$d/data/a.bin" 'third-party bytes'
write "$d/data/README.md" 'ours'
write "$d/NOTICE" 'Derived-Lines: 0

Third-party data
----------------

Test data
  Copyright 2026 Test Authors
  Apache License, Version 2.0
  Inventory: data/**
  Inventory: !data/README.md
'
git -C "$d" add -A
run "$d"
if [ "$code" -eq 0 ]; then
    pass "excluded path exits 0"
else
    fail "excluded path exits 0" "exit $code, want 0" "$out"
fi
contains "excluded path stays third-party count" 'declared third-party paths: 1'
contains "excluded path is catch-all" 'Ember-authored (not declared): 2'

# --- 3. a stale declaration fails ------------------------------------------

d=$(tree stale)
write "$d/data/a.bin" 'bytes'
write "$d/NOTICE" 'Third-party data
----------------

Test data
  Copyright 2026 Test Authors
  Apache License, Version 2.0
  Inventory: data/missing.bin
'
git -C "$d" add -A
run "$d"
if [ "$code" -eq 1 ]; then
    pass "stale declaration exits 1"
else
    fail "stale declaration exits 1" "exit $code, want 1" "$out"
fi
contains "stale declaration is named" \
    "declares data/missing.bin, but no tracked path matches"

# --- 4. two entries claiming one path fail ---------------------------------

d=$(tree ambiguous)
write "$d/data/a.bin" 'bytes'
write "$d/NOTICE" 'Third-party data
----------------

First
  Copyright 2026 A
  Apache License, Version 2.0
  Inventory: data/**

Second
  Copyright 2026 B
  Apache License, Version 2.0
  Inventory: data/**
'
git -C "$d" add -A
run "$d"
if [ "$code" -eq 1 ]; then
    pass "ambiguous path exits 1"
else
    fail "ambiguous path exits 1" "exit $code, want 1" "$out"
fi
contains "ambiguous path names both entries" \
    "path data/a.bin is declared by both 'First' and 'Second'"

# --- 5. a path discussed by a third-party entry must be declared there -----

d=$(tree prose)
write "$d/data/a.bin" 'bytes'
write "$d/data/b.bin" 'bytes'
write "$d/NOTICE" 'Third-party data
----------------

Test data
  Copyright 2026 Test Authors
  Apache License, Version 2.0
  Inventory: data/b.bin
  The group also ships data/a.bin.
'
git -C "$d" add -A
run "$d"
if [ "$code" -eq 1 ]; then
    pass "prose/inventory drift exits 1"
else
    fail "prose/inventory drift exits 1" "exit $code, want 1" "$out"
fi
contains "prose/inventory drift is named" \
    "NOTICE entry 'Test data' names data/a.bin, but classification is"

# --- 6. a glob discussed by a third-party entry must be declared there -----

d=$(tree glob-drift)
write "$d/data/a.bin" 'bytes'
write "$d/data/b.bin" 'bytes'
write "$d/NOTICE" 'Third-party data
----------------

Test data
  Copyright 2026 Test Authors
  Apache License, Version 2.0
  Inventory: data/a.bin
  The group ships data/*.bin.
'
git -C "$d" add -A
run "$d"
if [ "$code" -eq 1 ]; then
    pass "prose glob drift exits 1"
else
    fail "prose glob drift exits 1" "exit $code, want 1" "$out"
fi
contains "prose glob drift is named" \
    "NOTICE entry 'Test data' names data/*.bin, but 1 matched path(s) are"

# --- 7. a copy that falls through to the catch-all fails -------------------

d=$(tree misclassified)
write "$d/docs/history/receipts/r/fixtures/a.wav" 'copy bytes'
write "$d/docs/history/receipts/r/fixtures/MANIFEST.json" \
    '{"a.wav": {"kind": "copy", "source": "/artifacts/a.wav"}}'
write "$d/NOTICE" 'Third-party data
----------------

Test data
  Copyright 2026 Test Authors
  Apache License, Version 2.0
  Inventory: data/**
'
git -C "$d" add -A
run "$d"
if [ "$code" -eq 1 ]; then
    pass "misclassified copy exits 1"
else
    fail "misclassified copy exits 1" "exit $code, want 1" "$out"
fi
contains "misclassified copy is named" \
    'copied fixture docs/history/receipts/r/fixtures/a.wav is classified as Ember-authored (not declared in NOTICE), not attributed'

# --- 7. a manifest copy that is not in the tree ----------------------------

d=$(tree untracked)
write "$d/data/a.bin" 'bytes'
write "$d/docs/history/receipts/r/fixtures/MANIFEST.json" \
    '{"missing.wav": {"kind": "copy", "source": "/artifacts/missing.wav"}}'
write "$d/NOTICE" 'Third-party data
----------------

Test data
  Copyright 2026 Test Authors
  Apache License, Version 2.0
  Inventory: data/**
'
git -C "$d" add -A
run "$d"
contains "untracked copy is named" \
    'copied fixture docs/history/receipts/r/fixtures/missing.wav is not tracked'

# --- 8. a generated fixture is not a copy ----------------------------------

d=$(tree generated)
write "$d/data/a.bin" 'bytes'
write "$d/docs/history/receipts/r/fixtures/a.wav" 'generated bytes'
write "$d/docs/history/receipts/r/fixtures/MANIFEST.json" \
    '{"a.wav": {"kind": "generated", "source": "generated: sine"}}'
write "$d/NOTICE" 'Third-party data
----------------

Test data
  Copyright 2026 Test Authors
  Apache License, Version 2.0
  Inventory: data/**
'
git -C "$d" add -A
run "$d"
contains "generated kind is counted" 'MANIFEST copies: 0'
lacks "generated kind is not reported as a copy" 'copied fixture'

# --- 9. a declared copy with no recorded origin ----------------------------

d=$(tree no-origin)
write "$d/docs/history/receipts/x/a.wav" 'copy bytes'
write "$d/docs/history/receipts/x/MANIFEST.json" \
    '{"a.wav": {"kind": "copy", "source": "/artifacts/x/a.wav"}}'
write "$d/NOTICE" 'Third-party data
----------------

Test data
  Copyright 2026 Test Authors
  Apache License, Version 2.0
  Inventory: docs/history/receipts/x/a.wav
'
git -C "$d" add -A
run "$d"
contains "missing origin is named" \
    'copied fixture docs/history/receipts/x/a.wav has no recorded origin: /artifacts/x/a.wav'

# --- 10. a third-party entry with no declaration fails ---------------------

d=$(tree undeclared-group)
write "$d/data/a.bin" 'bytes'
write "$d/NOTICE" 'Third-party data
----------------

Test data
  Copyright 2026 Test Authors
  Apache License, Version 2.0
  This group states terms but declares no paths.
'
git -C "$d" add -A
run "$d"
if [ "$code" -eq 1 ]; then
    pass "third-party entry without inventory exits 1"
else
    fail "third-party entry without inventory exits 1" "exit $code, want 1" "$out"
fi
contains "third-party entry without inventory is named" \
    "NOTICE entry 'Test data' states third-party terms but declares no Inventory: lines"

# --- 11. the facts contract: a marker outside a fact module fails ----------

d=$(tree facts-marker)
write "$d/data/facts.rs" '//! Format facts: test.
pub const FACT: u8 = 1;
'
write "$d/data/logic.rs" '//! Logic.
pub fn run() {}
'
write "$d/NOTICE" 'Derived-Lines: 3

Third-party data
----------------

Test data
  Copyright 2026 Test Authors
  Apache License, Version 2.0
  Inventory: data/**
  Facts: data/facts.rs
'
git -C "$d" add -A
run "$d"
if [ "$code" -eq 0 ]; then
    pass "fact module passes"
else
    fail "fact module passes" "exit $code, want 0" "$out"
fi
contains "fact module lines are counted" 'derived lines: 3'

write "$d/data/logic.rs" '//! Portions derived from somewhere.
pub fn run() {}
'
git -C "$d" add -A
run "$d"
contains "marker outside the fact modules is named" \
    "attribution marker 'Portions derived from' is outside the Facts: modules: data/logic.rs"

# --- 12. a fact-module line change must update the record -----------------

d=$(tree facts-count)
write "$d/data/facts.rs" '//! Format facts: test.
pub const FACT: u8 = 1;
'
write "$d/data/logic.rs" '//! Logic.
'
write "$d/NOTICE" 'Derived-Lines: 3

Third-party data
----------------

Test data
  Copyright 2026 Test Authors
  Apache License, Version 2.0
  Inventory: data/**
  Facts: data/facts.rs
'
git -C "$d" add -A
write "$d/data/facts.rs" '//! Format facts: test.
pub const FACT: u8 = 1;
pub const MORE: u8 = 2;
'
git -C "$d" add -A
run "$d"
contains "a grown fact module is refused against its record" \
    'NOTICE records Derived-Lines: 3, but the Facts: modules total 4 physical lines'

# --- 13. the derived-line budget is enforced ------------------------------

d=$(tree facts-budget)
write "$d/data/facts.rs" '//! Format facts: test.
'
write "$d/data/logic.rs" '//! Logic.
'
write "$d/NOTICE" 'Derived-Lines: 2001

Third-party data
----------------

Test data
  Copyright 2026 Test Authors
  Apache License, Version 2.0
  Inventory: data/**
  Facts: data/facts.rs
'
git -C "$d" add -A
run "$d"
contains "over-budget recorded count is refused" \
    'Derived-Lines: 2001 exceeds the 2000-line budget'

# --- 14. this checkout is clean --------------------------------------------

run "$here/.."
if [ "$code" -eq 0 ]; then
    pass "checkout exits 0"
else
    fail "checkout exits 0" "exit $code, want 0" "$out"
fi
contains "checkout has no manifest problems" 'manifest problems: 0'
contains "checkout has no classification disagreements" \
    'classification disagreements: 0'

printf '\n%d cases, %d failed\n' "$cases" "$failed"
[ "$failed" -eq 0 ] || exit 1
