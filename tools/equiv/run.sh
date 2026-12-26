#!/bin/sh
# run.sh — write one equivalence digest for one commit.
#
# The digest code lives in tools/equiv/digest.rs, not in the commit under test.
# This script materializes the commit in a throwaway worktree, injects the
# digester as `crates/ember-cli/src/equiv_digest.rs` (a `#[cfg(test)]` module, so
# it is never part of the shipped binary), builds the test binary from that
# commit's own sources, and runs only the digester tests.
#
# usage:
#   tools/equiv/run.sh <commit|-> --package PATH --requests PATH --out FILE [options]
#   tools/equiv/run.sh <commit|-> --manifest PATH --requests PATH --out FILE [options]
#
# options:
#   --publisher PATH   publisher profile for payload-2 admission (optional)
#   --overlay DIR      kernel-overlay directory whose boot digest to record
#   --budget N         cap a request's own max_tokens at N (default: no cap)
#   --sample N         plan only N cases, selected by --seed (default: all)
#   --seed S           selection seed (default 1)
#   --threads N        request workers (default: available parallelism, max 8)
#   --determinism      build the digest twice and compare (slow)
#   --coverage FILE    write the branch ledger the fixture is measured by
#   --worktree DIR     reuse this worktree (the self-test's variants do)
#   --keep             keep the worktree (debugging)
#   --bin PATH         cargo binary (default: cargo)
#
# Exit: 0 a digest was written, 1 the digester failed, 2 usage.

set -u
export LC_ALL=C
umask 077

prog=$(basename -- "$0")
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd) || exit 2
root=$(CDPATH= cd -- "$script_dir/../.." && pwd) || exit 2

usage() {
    cat <<'EOF'
usage: run.sh <commit|-> --package PATH --requests PATH --out FILE [options]
       run.sh <commit|-> --manifest PATH --requests PATH --out FILE [options]

  --package PATH     a package file or directory (its model.safetensors)
  --manifest PATH    a bare signed flare.metadata blob
  --requests PATH    a request directory, .json/.jsonl file, or a gzip
                     ember-agent-replay/1 trace
  --out FILE         where to write the JSONL digest
  --publisher PATH   publisher profile for payload-2 admission
  --overlay DIR      kernel-overlay directory to digest
  --budget N         cap a request's own max_tokens at N (default: no cap)
  --sample N         plan only N cases selected by --seed (default: all)
  --seed S           selection seed (default 1)
  --threads N        request workers (default: available parallelism, max 8)
  --determinism      build the digest twice and compare (slow)
  --coverage FILE    write the branch ledger (JSON) for coverage measurement
  --worktree DIR     reuse this worktree instead of making a fresh one
  --keep             keep the throwaway worktree
  --bin PATH         cargo binary (default: cargo)

The commit may be `-` for the current worktree. The digest code is copied from
this checkout; the sources under test come from <commit>.

Exit: 0 a digest was written, 1 the digester failed, 2 usage.
EOF
}

die() {
    printf '%s: %s\n' "$prog" "$1" >&2
    exit "${2:-2}"
}

commit=
package=
manifest=
requests=
out=
publisher=
overlay=
budget=0
sample=
seed=1
threads=
determinism=0
coverage=
explicit_worktree=
keep=0
cargo_bin=${CARGO:-cargo}

while [ $# -gt 0 ]; do
    case $1 in
    -h | --help)
        usage
        exit 0
        ;;
    --package)
        [ $# -ge 2 ] || die "--package needs a path"
        package=$2
        shift 2
        ;;
    --manifest)
        [ $# -ge 2 ] || die "--manifest needs a path"
        manifest=$2
        shift 2
        ;;
    --requests)
        [ $# -ge 2 ] || die "--requests needs a path"
        requests=$2
        shift 2
        ;;
    --out)
        [ $# -ge 2 ] || die "--out needs a path"
        out=$2
        shift 2
        ;;
    --publisher)
        [ $# -ge 2 ] || die "--publisher needs a path"
        publisher=$2
        shift 2
        ;;
    --overlay)
        [ $# -ge 2 ] || die "--overlay needs a directory"
        overlay=$2
        shift 2
        ;;
    --budget)
        [ $# -ge 2 ] || die "--budget needs a number"
        budget=$2
        shift 2
        ;;
    --sample)
        [ $# -ge 2 ] || die "--sample needs a number"
        sample=$2
        shift 2
        ;;
    --seed)
        [ $# -ge 2 ] || die "--seed needs a number"
        seed=$2
        shift 2
        ;;
    --threads)
        [ $# -ge 2 ] || die "--threads needs a number"
        threads=$2
        shift 2
        ;;
    --determinism)
        determinism=1
        shift
        ;;
    --coverage)
        [ $# -ge 2 ] || die "--coverage needs a file"
        coverage=$2
        shift 2
        ;;
    --worktree)
        [ $# -ge 2 ] || die "--worktree needs a directory"
        explicit_worktree=$2
        shift 2
        ;;
    --bin)
        [ $# -ge 2 ] || die "--bin needs a path"
        cargo_bin=$2
        shift 2
        ;;
    --keep)
        keep=1
        shift
        ;;
    -)
        [ -z "$commit" ] || die "unexpected argument: $1"
        commit=$1
        shift
        ;;
    -*)
        die "unknown option: $1"
        ;;
    *)
        [ -z "$commit" ] || die "unexpected argument: $1"
        commit=$1
        shift
        ;;
    esac
done

[ -n "$commit" ] || die "a commit (or -) is required"
[ -n "$requests" ] || die "--requests is required"
[ -n "$out" ] || die "--out is required"
if [ -n "$package" ] && [ -n "$manifest" ]; then
    die "give --package or --manifest, not both"
fi
[ -n "$package" ] || [ -n "$manifest" ] || die "--package or --manifest is required"
[ -d "$requests" ] || [ -f "$requests" ] || die "requests not found: $requests"
[ -f "$out" ] && [ "$out" = "$requests" ] && die "--out must not be the requests file"

command -v "$cargo_bin" >/dev/null 2>&1 || die "cargo not found: $cargo_bin"
command -v git >/dev/null 2>&1 || die "git is not on PATH"

# Absolute paths survive the worktree change of directory.
abs() {
    case $1 in
    /*) printf '%s\n' "$1" ;;
    *) printf '%s\n' "$(CDPATH= cd -- "$(dirname -- "$1")" && pwd)/$(basename -- "$1")" ;;
    esac
}
requests=$(abs "$requests")
out=$(abs "$out")
[ -n "$coverage" ] && coverage=$(abs "$coverage")
[ -n "$package" ] && package=$(abs "$package")
[ -n "$manifest" ] && manifest=$(abs "$manifest")
[ -n "$publisher" ] && publisher=$(abs "$publisher")
[ -n "$overlay" ] && overlay=$(abs "$overlay")
mkdir -p "$(dirname -- "$out")" || die "cannot create $(dirname -- "$out")"

scratch=${EMBER_EQUIV_SCRATCH:-/cache/scratch/work}
mkdir -p "$scratch" || die "cannot create scratch directory $scratch"

if [ "$commit" = "-" ]; then
    head=$(git -C "$root" rev-parse HEAD) || die "root is not a git checkout"
else
    head=$(git -C "$root" rev-parse --verify --quiet "$commit^{commit}") ||
        die "commit not found: $commit"
fi
id=$(printf '%s' "$head" | cut -c1-12)
if [ -n "$explicit_worktree" ]; then
    worktree=$explicit_worktree
    if [ ! -d "$worktree" ]; then
        git -C "$root" worktree add --detach "$worktree" "$head" >/dev/null 2>&1 ||
            die "cannot create worktree at $worktree"
    else
        current=$(git -C "$worktree" rev-parse HEAD 2>/dev/null) ||
            die "$worktree is not a git worktree"
        [ "$current" = "$head" ] ||
            die "$worktree is at $current, not $head; a reused worktree must stay on one commit"
    fi
else
    worktree=$scratch/equiv-$id-$$
    git -C "$root" worktree add --detach "$worktree" "$head" >/dev/null 2>&1 ||
        die "cannot create worktree at $worktree"
fi

cleanup() {
    if [ "$keep" -eq 0 ] && [ -z "$explicit_worktree" ]; then
        git -C "$root" worktree remove --force "$worktree" >/dev/null 2>&1 || true
    fi
}
trap cleanup EXIT HUP INT TERM

module=$worktree/crates/ember-cli/src/equiv_digest.rs
# A reused worktree must not rebuild ember-cli just because the file was
# copied again with a new mtime; copy only when the bytes differ.
if ! cmp -s "$script_dir/digest.rs" "$module" 2>/dev/null; then
    cp "$script_dir/digest.rs" "$module" || die "cannot inject the digester"
fi
parser_module=$worktree/crates/ember-cli/src/digest_parser.rs
if ! cmp -s "$script_dir/digest_parser.rs" "$parser_module" 2>/dev/null; then
    cp "$script_dir/digest_parser.rs" "$parser_module" ||
        die "cannot inject the parser corpus module"
fi
coverage_module=$worktree/crates/ember-cli/src/equiv_digest_coverage.rs
if ! cmp -s "$script_dir/coverage.rs" "$coverage_module" 2>/dev/null; then
    cp "$script_dir/coverage.rs" "$coverage_module" ||
        die "cannot inject the coverage ledger"
fi
# The fixture image is named by a repository-relative path; the worktree needs
# its own copy because the digester resolves it against the commit under test.
mkdir -p "$worktree/tools/equiv/fixtures" || die "cannot create the fixture directory"
cp -R "$script_dir"/fixtures/. "$worktree/tools/equiv/fixtures/" 2>/dev/null || true
if ! grep -q '^mod equiv_digest;$' "$worktree/crates/ember-cli/src/main.rs" 2>/dev/null; then
    printf '\n#[cfg(test)]\nmod equiv_digest;\n#[cfg(test)]\nmod equiv_digest_coverage;\n' \
        >>"$worktree/crates/ember-cli/src/main.rs" ||
        die "cannot declare the digester module"
elif ! grep -q '^mod equiv_digest_coverage;$' "$worktree/crates/ember-cli/src/main.rs" 2>/dev/null; then
    printf '\n#[cfg(test)]\nmod equiv_digest_coverage;\n' \
        >>"$worktree/crates/ember-cli/src/main.rs" ||
        die "cannot declare the coverage ledger"
fi

# Cargo writes into the repository's own target directory. The fleet runner
# points CARGO_TARGET_DIR at a shared cache; a builder who does not gets the
# normal ./target.
(
    cd "$worktree" || exit 2
    EMBER_EQUIV_REQUESTS=$requests \
    EMBER_EQUIV_PACKAGE=$package \
    EMBER_EQUIV_MANIFEST=$manifest \
    EMBER_EQUIV_PUBLISHER=$publisher \
    EMBER_EQUIV_OVERLAY=$overlay \
    EMBER_EQUIV_OUT=$out \
    EMBER_EQUIV_BUDGET=$budget \
    EMBER_EQUIV_SAMPLE=$sample \
    EMBER_EQUIV_SEED=$seed \
    EMBER_EQUIV_THREADS=$threads \
    EMBER_EQUIV_DETERMINISM=$determinism \
    EMBER_EQUIV_COVERAGE=$coverage \
    RUST_MIN_STACK=${RUST_MIN_STACK:-33554432} \
        "$cargo_bin" test --locked -p ember-cli --bin ember equiv_digest \
        -- --nocapture --test-threads=1
) || die "the digester failed for $head" 1

[ -s "$out" ] || die "the digester wrote no digest" 1
lines=$(wc -l <"$out" | tr -d ' ')
digest=$(sha256sum "$out" | cut -d' ' -f1)
printf 'DIGEST commit=%s lines=%s sha256=%s path=%s\n' "$head" "$lines" "$digest" "$out"
