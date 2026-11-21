#!/bin/bash
# Selftest for tools/check-notice.py.
#
# The checker derives every classification from NOTICE's own Inventory: lines,
# so these cases exercise that contract on throwaway git trees: a declaration
# makes a path third-party, an exclusion returns it to Ember-authored, a stale
# or ambiguous declaration fails, and a path named in a third-party entry but
# omitted from its inventory fails.  Each case needs no packages, GPU,
# credentials or network.  The last case runs the guard on this checkout.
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
write "$d/NOTICE" 'Third-party data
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
write "$d/NOTICE" 'Third-party data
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

# --- 11. this checkout is clean --------------------------------------------

run "$here/.."
if [ "$code" -eq 0 ]; then
    pass "checkout exits 0"
else
    fail "checkout exits 0" "exit $code, want 0" "$out"
fi
contains "checkout has no classification disagreements" \
    'classification disagreements: 0'

printf '\n%d cases, %d failed\n' "$cases" "$failed"
[ "$failed" -eq 0 ] || exit 1
