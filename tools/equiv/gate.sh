#!/bin/sh
# gate.sh — the fast equivalence gate fixture: one commit, one package shape.
#
# `run.sh` takes one digest for one package (or manifest). The refactor gate
# needs the shape a valid package and its captures take: the signed four-rank
# payload-2 fixture with its publisher, authenticated assets, catalog Engram
# rows, vision contract and MTP ladder: the shape the 5,582 captures run on.
# The branch ledger is
# `coverage.py --exempt tools/equiv/not-in-gate.tsv`, which fails when a
# capture-reachable decision is no longer taken. `selftest.py` stays the
# harness's "can this fail?" gate; this script is the per-PR comparison.
#
# usage: gate.sh <commit|-> <outdir>
#
# The commit may be `-` for the current worktree. Writes:
#   <outdir>/p2.jsonl         the digest
#   <outdir>/coverage-p2.json the branch ledger
#   <outdir>/worktree         the throwaway worktree
#
# Exit: 0 the digest and the coverage check passed, 1 either failed, 2 usage.

set -u
export LC_ALL=C

prog=$(basename -- "$0")
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd) || exit 2
root=$(CDPATH= cd -- "$script_dir/../.." && pwd) || exit 2
runner=$script_dir/run.sh
coverage=$script_dir/coverage.py
exempt=$script_dir/not-in-gate.tsv
package=$script_dir/fixtures/payload2-catalog-4rank.safetensors
publisher=$root/fixtures/publisher-abi5-fixture.json
requests=$script_dir/fixtures/requests.json

usage() {
    cat <<'EOF'
usage: gate.sh <commit|-> <outdir>

Runs the p2 fixture over every case in tools/equiv/fixtures/requests.json and
checks the branch ledger against tools/equiv/not-in-gate.tsv.

Exit: 0 pass, 1 a digest or coverage failure, 2 usage.
EOF
}

die() {
    printf '%s: %s\n' "$prog" "$1" >&2
    exit "${2:-2}"
}

[ $# -eq 2 ] || {
    usage >&2
    exit 2
}
commit=$1
outdir=$2
case $commit in
-h | --help)
    usage
    exit 0
    ;;
esac

[ -f "$package" ] || die "missing fixture package: $package"
[ -f "$publisher" ] || die "missing publisher profile: $publisher"
[ -f "$requests" ] || die "missing request corpus: $requests"
mkdir -p "$outdir" || die "cannot create $outdir"

worktree=$outdir/worktree
run() {
    mode=$1
    shift
    stem=$outdir/$mode
    printf 'GATE mode=%s begin\n' "$mode"
    "$runner" "$commit" --worktree "$worktree" \
        --requests "$requests" --coverage "$stem-coverage.json" \
        --out "$stem.jsonl" "$@" || die "mode $mode failed" 1
}

run p2 --package "$package" --publisher "$publisher"

printf 'GATE coverage begin\n'
"$coverage" --report "$outdir/p2-coverage.json" \
    --exempt "$exempt" --check || exit 1
printf 'GATE pass commit=%s out=%s\n' "$commit" "$outdir"
