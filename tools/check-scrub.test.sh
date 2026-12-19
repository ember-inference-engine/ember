#!/bin/bash
# Selftest for tools/check-scrub.sh (the publishability scrub guard).
#
# Builds throwaway git repositories under mktemp -d, so it needs no packages, no
# GPU, no credentials and never touches the real checkout, its remotes or its
# history. Every fixture is synthetic. Each case passes an explicit --allowlist
# file and an explicit scan mode, because the temporary repositories have no
# upstream/main.
#
#   tools/check-scrub.test.sh
#
# Every case prints "ok" or "FAIL"; the last line is the pass/fail count.

set -u

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
guard=$here/check-scrub.sh

if ! command -v git >/dev/null 2>&1; then
    printf 'check-scrub.test.sh: git is required\n' >&2
    exit 2
fi
if [ ! -f "$guard" ]; then
    printf 'check-scrub.test.sh: guard not found: %s\n' "$guard" >&2
    exit 2
fi

# The guard is POSIX sh; run it directly when it is executable, through sh
# otherwise, so an un-chmodded checkout still tests the same script.
if [ -x "$guard" ]; then
    guardcmd=("$guard")
else
    guardcmd=(sh "$guard")
fi

work=$(mktemp -d "${TMPDIR:-/tmp}/check-scrub-test.XXXXXX") || exit 2
trap 'rm -rf "$work"' EXIT INT TERM

cases=0
failed=0
out=
code=0
r=
a=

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

repo() { # repo NAME -> path to a fresh repo on branch `feature`
    local dir=$work/$1
    mkdir -p "$dir" || exit 2
    git -C "$dir" init -q -b main || exit 2
    git -C "$dir" config user.name 'check-scrub selftest'
    git -C "$dir" config user.email 'selftest@example.invalid'
    git -C "$dir" config commit.gpgsign false
    printf 'base fixture\n' >"$dir/base.txt" || exit 2
    git -C "$dir" add base.txt || exit 2
    git -C "$dir" commit -qm base || exit 2
    git -C "$dir" checkout -q -b feature || exit 2
    printf '# empty allowlist for %s\n' "$1" >"$work/$1.allow" || exit 2
    printf '%s\n' "$dir"
}

newrepo() { # newrepo NAME -> sets r (repo root) and a (its allowlist file)
    r=$(repo "$1") || exit 2
    a=$work/$1.allow
}

wfile() { # wfile ROOT RELPATH TEXT -- create/overwrite one text file
    mkdir -p "$(dirname -- "$1/$2")" || exit 2
    printf '%s\n' "$3" >"$1/$2" || exit 2
}

addc() { # addc ROOT MESSAGE PATH... -- stage and commit
    local dir=$1 msg=$2
    shift 2
    git -C "$dir" add -- "$@" || exit 2
    git -C "$dir" commit -qm "$msg" || exit 2
}

allow() { # allow FILE ROW... -- rows are already tab-separated
    local f=$1 row
    shift
    printf '# purpose-built allowlist\n' >"$f" || exit 2
    for row in "$@"; do
        printf '%s\n' "$row" >>"$f" || exit 2
    done
}

run() { # run ROOT ALLOWLIST [GUARD_ARG...] -> out, code
    local root=$1 allowfile=$2
    shift 2
    out=$("${guardcmd[@]}" --root "$root" --allowlist "$allowfile" "$@" 2>&1)
    code=$?
}

# check NAME ROOT ALLOWLIST EXPECTED_EXIT [-- GUARD_ARG...] [-- NEEDLE...]
# Every NEEDLE must occur in the combined output; a NEEDLE prefixed with `!`
# must not occur. Guard arguments are mandatory: pass the mode explicitly.
check() {
    local name=$1 root=$2 allowfile=$3 want=$4
    shift 4

    local -a gargs=()
    if [ "${1:-}" = "--" ]; then
        shift
        while [ $# -gt 0 ] && [ "$1" != "--" ]; do
            gargs+=("$1")
            shift
        done
        if [ $# -gt 0 ]; then
            shift
        fi
    fi

    run "$root" "$allowfile" "${gargs[@]+"${gargs[@]}"}"

    if [ "$code" -ne "$want" ]; then
        fail "$name" "exit $code, want $want" "$out"
        return
    fi

    local needle
    for needle in "$@"; do
        case $needle in
        '!'*)
            needle=${needle#!}
            if printf '%s\n' "$out" | grep -qF -- "$needle"; then
                fail "$name" "output must not contain: $needle" "$out"
                return
            fi
            ;;
        *)
            if ! printf '%s\n' "$out" | grep -qF -- "$needle"; then
                fail "$name" "output lacks: $needle" "$out"
                return
            fi
            ;;
        esac
    done
    pass "$name"
}

printf 'guard: %s\n' "$guard"

# --- 1. a clean branch -----------------------------------------------------

newrepo clean
wfile "$r" added.txt 'nothing private here'
addc "$r" 'add clean note' added.txt
check 'clean branch exits 0' "$r" "$a" 0 -- --base main -- \
    'scrub guard: clean' '!VIOLATION:'

# --- 2. internal host name -------------------------------------------------

newrepo host
wfile "$r" leak.txt 'deployed on stromboli overnight'
addc "$r" 'add host' leak.txt
check 'internal host name is reported' "$r" "$a" 1 -- --base main -- \
    'VIOLATION: internal host name:' 'leak.txt:'

# --- 3. tailnet domain -----------------------------------------------------

newrepo tailnet
wfile "$r" net.txt 'ssh admin@box.tail1234.ts.net'
addc "$r" 'add tailnet peer' net.txt
check 'tailnet domain is reported' "$r" "$a" 1 -- --base main -- \
    'VIOLATION: tailnet domain:' 'net.txt:'

# --- 4. private IPs (RFC1918 and the Tailscale range) ----------------------

newrepo private-ip
wfile "$r" ip-ten.txt 'endpoint 10.1.2.3'
wfile "$r" ip-cgnat.txt 'endpoint 100.64.9.9'
wfile "$r" ip-lan.txt 'endpoint 192.168.1.5'
addc "$r" 'add addresses' ip-ten.txt ip-cgnat.txt ip-lan.txt
check 'private IPs are reported per file' "$r" "$a" 1 -- --base main -- \
    'VIOLATION: private IP:' 'ip-ten.txt:' 'ip-cgnat.txt:' 'ip-lan.txt:'

# --- 5. internal paths -----------------------------------------------------

newrepo internal-path
wfile "$r" paths.txt '/mnt/2king/models'
printf '/workspace/ember/target\n' >>"$r/paths.txt"
addc "$r" 'add absolute paths' paths.txt
check 'internal paths are reported' "$r" "$a" 1 -- --base main -- \
    'VIOLATION: internal path:' 'paths.txt:'

# --- 6. secret-shaped string, value never echoed ---------------------------

newrepo secret
wfile "$r" creds.txt 'Authorization: Bearer abcdefghijklmnopqrstuvwx'
addc "$r" 'add credential line' creds.txt
check 'secret-shaped string is reported without its value' "$r" "$a" 1 -- --base main -- \
    'VIOLATION: secret-shaped string:' 'creds.txt:' '(value not printed)' \
    '!abcdefghijklmnopqrstuvwx'

# --- 7. an exact allowlist row suppresses the finding ----------------------

newrepo allow-exact
wfile "$r" notes/hosts.txt 'run on stromboli every night'
addc "$r" 'add host note' notes/hosts.txt
allow "$a" $'notes/hosts\\.txt\tstromboli\tpublic fixture host'
check 'exact allowlist row suppresses the finding' "$r" "$a" 0 -- --base main -- \
    'scrub guard: clean' '!VIOLATION:'

# --- 8. the allowlist is precise ------------------------------------------

newrepo allow-token-miss
wfile "$r" notes/hosts.txt 'run on stromboli every night'
addc "$r" 'add host note' notes/hosts.txt
allow "$a" $'notes/hosts\\.txt\twagwan-vm\tanother token'
check 'allowlist row with another token does not suppress' "$r" "$a" 1 -- --base main -- \
    'VIOLATION: internal host name:' 'notes/hosts.txt:'

newrepo allow-path-miss
wfile "$r" notes/hosts.txt 'run on stromboli every night'
addc "$r" 'add host note' notes/hosts.txt
allow "$a" $'notes/other\\.txt\tstromboli\tanother path'
check 'allowlist row for another path does not suppress' "$r" "$a" 1 -- --base main -- \
    'VIOLATION: internal host name:' 'notes/hosts.txt:'

# --- 9. base occurrences stay outside the diff-against-base gate -----------

newrepo base-baseline
git -C "$r" checkout -q main
wfile "$r" legacy.txt 'old note about stromboli'
addc "$r" 'base host' legacy.txt
git -C "$r" checkout -q feature
git -C "$r" merge -q --ff-only main || exit 2
wfile "$r" added.txt 'all clean here'
addc "$r" 'clean addition' added.txt
check 'host committed in the base does not block' "$r" "$a" 0 -- --base main -- \
    'scrub guard: clean' '!VIOLATION:'
wfile "$r" added-ip.txt 'endpoint 10.1.2.3'
addc "$r" 'private IP addition' added-ip.txt
check 'private IP added on the branch fails' "$r" "$a" 1 -- --base main -- \
    'VIOLATION: private IP:' 'added-ip.txt:'

# --- 10. untouched occurrences in a modified file stay outside the gate ----

newrepo modified-untouched
git -C "$r" checkout -q main
wfile "$r" legacy.txt 'old note about stromboli'
addc "$r" 'base host' legacy.txt
git -C "$r" checkout -q feature
git -C "$r" merge -q --ff-only main || exit 2
printf 'a clean appended line\n' >>"$r/legacy.txt"
addc "$r" 'clean append' legacy.txt
check 'untouched host in a modified file stays clean' "$r" "$a" 0 -- --base main -- \
    'scrub guard: clean' '!VIOLATION:'
printf 'now ssh wagwan-vm\n' >>"$r/legacy.txt"
addc "$r" 'bad append' legacy.txt
check 'host appended to a modified file fails' "$r" "$a" 1 -- --base main -- \
    'VIOLATION: internal host name:' 'legacy.txt:'

# --- 11. untracked files are scanned --------------------------------------

newrepo untracked
wfile "$r" untracked.txt 'boxes on stromboli'
check 'untracked added file is scanned' "$r" "$a" 1 -- --base main -- \
    'VIOLATION: internal host name:' 'untracked.txt:'

# --- 12. --diff commit ranges ---------------------------------------------

newrepo diff-range
wfile "$r" net.txt 'peer box.tail1234.ts.net'
addc "$r" 'add tailnet peer' net.txt
check '--diff main..HEAD finds the added tailnet domain' "$r" "$a" 1 -- \
    --diff main..HEAD -- 'VIOLATION: tailnet domain:' 'net.txt:'
check '--diff main...HEAD finds the added tailnet domain' "$r" "$a" 1 -- \
    --diff main...HEAD -- 'VIOLATION: tailnet domain:' 'net.txt:'

# --- 13. --all and --all --warn -------------------------------------------

newrepo all-mode
git -C "$r" checkout -q main
wfile "$r" legacy.txt 'deployed on stromboli'
addc "$r" 'base host' legacy.txt
git -C "$r" checkout -q feature
git -C "$r" merge -q --ff-only main || exit 2
check '--all scans base-committed content' "$r" "$a" 1 -- --all -- \
    'VIOLATION: internal host name:' 'legacy.txt:'
check '--all --warn reports but exits 0' "$r" "$a" 0 -- --all --warn -- \
    'VIOLATION: internal host name:' '(warn only)'

# --- 14. --staged scans index additions only -------------------------------

newrepo staged
wfile "$r" staged.txt 'host stromboli here'
git -C "$r" add staged.txt || exit 2
check '--staged scans the index without a commit' "$r" "$a" 1 -- --staged -- \
    'VIOLATION: internal host name:' 'staged.txt:'

# --- 15. --all --archives scans archive members ----------------------------

newrepo archive
if command -v tar >/dev/null 2>&1; then
    mkdir -p "$work/archive-src/members" || exit 2
    printf 'host stromboli\n' >"$work/archive-src/members/old.log" || exit 2
    tar -czf "$r/bundle.tar.gz" -C "$work/archive-src" members || exit 2
    addc "$r" 'add archive' bundle.tar.gz
    check '--all --archives reports the member path' "$r" "$a" 1 -- \
        --all --archives -- 'VIOLATION: internal host name:' \
        'bundle.tar.gz::members/old.log'
else
    fail '--all --archives reports the member path' 'tar is not on PATH' ''
fi

# --- 16. usage and fail-closed errors --------------------------------------

newrepo usage
check 'unknown base revision exits 2' "$r" "$a" 2 -- --base does-not-exist
check 'missing allowlist file exits 2' "$r" "$work/does-not-exist.allow" 2 -- --all

printf 'notes/hosts.txt\n' >"$work/usage-malformed.allow" || exit 2
check 'malformed allowlist row exits 2' "$r" "$work/usage-malformed.allow" 2 -- --all

printf 'notes/hosts\\.txt\t[\treason\n' >"$work/usage-bad-ere.allow" || exit 2
check 'invalid allowlist ERE exits 2' "$r" "$work/usage-bad-ere.allow" 2 -- --all

check '--archives without --all exits 2' "$r" "$a" 2 -- --base main --archives
check '--help exits 0 and prints usage' "$r" "$a" 0 -- --help -- 'usage:'

# --- 17. the guard does not flag its own pattern table or allowlist --------

newrepo selfscan
mkdir -p "$r/tools" || exit 2
cp "$guard" "$r/tools/check-scrub.sh" || exit 2
if [ -f "$here/scrub-allowlist.tsv" ]; then
    cp "$here/scrub-allowlist.tsv" "$r/tools/scrub-allowlist.tsv" || exit 2
else
    printf '# no default allowlist yet\n' >"$r/tools/scrub-allowlist.tsv" || exit 2
fi
addc "$r" 'guard and allowlist' tools/check-scrub.sh tools/scrub-allowlist.tsv
# Invoke the committed copy, not the checkout's guard: self-skip is keyed on
# the running script's own path.
if [ -x "$r/tools/check-scrub.sh" ]; then
    selfcmd=("$r/tools/check-scrub.sh")
else
    selfcmd=(sh "$r/tools/check-scrub.sh")
fi
out=$("${selfcmd[@]}" --root "$r" --allowlist "$r/tools/scrub-allowlist.tsv" --all 2>&1)
code=$?
if [ "$code" -eq 0 ] && printf '%s\n' "$out" | grep -qF 'scrub guard: clean' &&
    ! printf '%s\n' "$out" | grep -qF 'VIOLATION:'; then
    pass 'guard and its allowlist do not flag themselves'
else
    fail 'guard and its allowlist do not flag themselves' "exit $code, want 0" "$out"
fi

# --- verdict ---------------------------------------------------------------

printf '\n%d passed, %d failed\n' "$((cases - failed))" "$failed"
[ "$failed" -eq 0 ]
