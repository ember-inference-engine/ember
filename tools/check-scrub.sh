#!/bin/sh
# check-scrub.sh — refuse new internal host names, tailnet domains, private
# IPs, internal paths and credential-shaped strings in tracked text.
#
# The tree still carries the pre-scrub baseline (the receipt audit on #456
# counted thousands of lines), so a tree-wide gate would be red on `main` and
# could not merge. This guard therefore gates only what the branch introduces,
# relative to the merge base with --base (default `upstream/main`), exactly the
# shape of tools/check-fmt.sh:
#
#   * every line the branch adds or changes in tracked text, including lines in
#     files the branch adds; and
#   * untracked (non-ignored) text files in full, so a cell can run the guard
#     before `git add`.
#
# `--all` audits the whole tree for the burn-down. `--warn` makes either mode
# report without failing, for the weekly drain before the scrub PRs land.
#
# The allowlist is TSV, `<path-ERE> <token-ERE> <reason>`: a finding is
# suppressed only when both the repository-relative path and the matched token
# match. Token `-` matches any token. Blank lines and `#` comments are ignored.
# The allowlist file itself and this script are never scanned: their pattern
# tables are the check, not a leak.
#
# `--all` reads the working tree for every tracked file, so unstaged edits are
# seen; a tracked file deleted from the worktree has no content to audit.
# Archive members are scanned only with `--all --archives`; they need
# tar/gzip (and zstd for a tracked *.zst). Binary files are skipped. Paths
# containing a colon are parsed as path:line:text (the tree has none); plain
# `super` is caught only in host context, and the assignment heuristic
# ignores lower-case code fields, code expressions and values without both a
# digit and a letter.
#
# usage: check-scrub.sh [--root DIR] [--allowlist FILE]
#                       [--base REV | --diff RANGE | --staged | --all]
#                       [--archives] [--warn]
#
# exit: 0 clean, 1 finding, 2 usage or missing tool

set -u
export LC_ALL=C
umask 077

prog=$(basename -- "$0")
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd) || exit 2

usage() {
    cat <<EOF
usage: $prog [--root DIR] [--allowlist FILE]
       [$prog --base REV | --diff A..B | --staged | --all]
       [--archives] [--warn]

Refuse new internal host names, tailnet domains, private IPs, internal paths
and credential-shaped strings in tracked text.

Mode (default: --base):
  --base REV      scan lines this branch adds relative to the merge base with
                  REV (default \`upstream/main\`), plus untracked text files.
  --diff A..B     scan lines added by a commit range (also A...B).
  --staged        scan lines added to the index.
  --all           scan every tracked text file.
  --archives      with --all, also scan tracked *.tar.gz, *.tgz, *.gz and
                  *.zst members.
  --warn          report findings but exit 0.

Options:
  --root DIR      checkout to scan (default: the parent of this script).
  --allowlist F   TSV allowlist; default tools/scrub-allowlist.tsv next to
                  this script. A row is <path-ERE> <token-ERE> <reason>.
                  Token \`-\` matches any token.

A secret value is never printed: only its path, line and class.

exit: 0 clean, 1 finding, 2 usage or missing tool
EOF
}

usage_error() {
    printf '%s: %s\n\n' "$prog" "$1" >&2
    usage >&2
    exit 2
}

# --- arguments -------------------------------------------------------------

root=
allowlist=
base=upstream/main
mode=base
mode_set=no
base_set=no
range=
archives=no
warn=no

while [ $# -gt 0 ]; do
    case $1 in
    -h | --help)
        usage
        exit 0
        ;;
    --root)
        [ $# -ge 2 ] || usage_error "--root needs a directory"
        root=$2
        shift 2
        ;;
    --root=*)
        root=${1#--root=}
        [ -n "$root" ] || usage_error "--root needs a directory"
        shift
        ;;
    --allowlist)
        [ $# -ge 2 ] || usage_error "--allowlist needs a file"
        allowlist=$2
        shift 2
        ;;
    --allowlist=*)
        allowlist=${1#--allowlist=}
        [ -n "$allowlist" ] || usage_error "--allowlist needs a file"
        shift
        ;;
    --base)
        [ $# -ge 2 ] || usage_error "--base needs a revision"
        base=$2
        base_set=yes
        shift 2
        ;;
    --base=*)
        base=${1#--base=}
        [ -n "$base" ] || usage_error "--base needs a revision"
        base_set=yes
        shift
        ;;
    --diff)
        [ $# -ge 2 ] || usage_error "--diff needs A..B or A...B"
        [ "$mode_set" = no ] || usage_error "only one of --base, --diff, --staged, --all may be given"
        mode=diff
        mode_set=yes
        range=$2
        shift 2
        ;;
    --diff=*)
        [ "$mode_set" = no ] || usage_error "only one of --base, --diff, --staged, --all may be given"
        mode=diff
        mode_set=yes
        range=${1#--diff=}
        [ -n "$range" ] || usage_error "--diff needs A..B or A...B"
        shift
        ;;
    --staged)
        [ "$mode_set" = no ] || usage_error "only one of --base, --diff, --staged, --all may be given"
        mode=staged
        mode_set=yes
        shift
        ;;
    --all)
        [ "$mode_set" = no ] || usage_error "only one of --base, --diff, --staged, --all may be given"
        mode=all
        mode_set=yes
        shift
        ;;
    --archives)
        archives=yes
        shift
        ;;
    --warn)
        warn=yes
        shift
        ;;
    -*)
        usage_error "unknown option: $1"
        ;;
    *)
        usage_error "unexpected argument: $1"
        ;;
    esac
done

if [ "$mode" != base ] && [ "$base_set" = yes ]; then
    usage_error "--base cannot be combined with --diff, --staged or --all"
fi
if [ "$archives" = yes ] && [ "$mode" != all ]; then
    usage_error "--archives needs --all"
fi

if [ -z "$root" ]; then
    root=$(CDPATH= cd -- "$script_dir/.." && pwd) || exit 2
fi
[ -d "$root" ] || usage_error "not a directory: $root"
root=$(CDPATH= cd -- "$root" && pwd) || exit 2

command -v git >/dev/null 2>&1 || usage_error "git is not on PATH"
command -v awk >/dev/null 2>&1 || usage_error "awk is not on PATH"
git -C "$root" rev-parse --git-dir >/dev/null 2>&1 ||
    usage_error "not a git checkout: $root"
top=$(git -C "$root" rev-parse --show-toplevel 2>/dev/null) ||
    usage_error "not a git worktree: $root"
root=$(CDPATH= cd -- "$top" && pwd) || exit 2

if [ -z "$allowlist" ]; then
    allowlist=$script_dir/scrub-allowlist.tsv
fi
[ -e "$allowlist" ] || usage_error "no such allowlist: $allowlist"
[ -f "$allowlist" ] || usage_error "not a regular allowlist file: $allowlist"
allowlist_abs=$(CDPATH= cd -- "$(dirname -- "$allowlist")" && pwd)/$(basename -- "$allowlist") ||
    usage_error "cannot resolve allowlist: $allowlist"

if [ "$mode" = base ]; then
    git -C "$root" rev-parse --verify --quiet "$base^{commit}" >/dev/null ||
        usage_error "base revision not found: $base (fetch it, or pass --base)"
    merge_base=$(git -C "$root" merge-base "$base" HEAD) ||
        usage_error "no merge base between $base and HEAD"
fi
if [ "$mode" = diff ]; then
    case $range in
    *...*)
        a=${range%%...*}
        b=${range#*...}
        ;;
    *..*)
        a=${range%%..*}
        b=${range#*..}
        ;;
    *)
        usage_error "--diff needs A..B or A...B"
        ;;
    esac
    [ -n "$a" ] && [ -n "$b" ] || usage_error "--diff needs A..B or A...B"
    git -C "$root" rev-parse --verify --quiet "$a^{commit}" >/dev/null ||
        usage_error "bad revision: $a"
    git -C "$root" rev-parse --verify --quiet "$b^{commit}" >/dev/null ||
        usage_error "bad revision: $b"
fi
if [ "$mode" = all ]; then
    command -v xargs >/dev/null 2>&1 || usage_error "--all needs xargs"
    command -v tr >/dev/null 2>&1 || usage_error "--all needs tr"
fi
if [ "$archives" = yes ]; then
    command -v tar >/dev/null 2>&1 || usage_error "--archives needs tar"
    command -v gzip >/dev/null 2>&1 || usage_error "--archives needs gzip"
    if git -C "$root" ls-files -- '*.zst' | grep -q .; then
        command -v zstd >/dev/null 2>&1 || usage_error "--archives needs zstd for a tracked *.zst"
    fi
fi

# --- patterns --------------------------------------------------------------
# Host names carry boundaries so prose such as "supersedes" stays clean; plain
# `super` is matched only in host context. Tailnet domains are separate from
# host names so a finding names the precise class.

HOST_RE='(^|[^A-Za-z0-9_-])(stromboli|wagwan-vm|git-droplet(-[a-z]+)?|super-lan|super\.home\.arpa|super host|on super|ssh super|super GPU)([^A-Za-z0-9_]|$)'
HOST_TOKEN_RE='stromboli|wagwan-vm|git-droplet(-[a-z]+)?|super-lan|super\.home\.arpa|super host|on super|ssh super|super GPU'
TAILNET_RE='(^|[^A-Za-z0-9.-])([A-Za-z0-9.-]*\.)?ts\.net([^A-Za-z0-9.-]|$)'
TAILNET_TOKEN_RE='([A-Za-z0-9.-]*\.)?ts\.net'
IP_RE='(^|[^0-9.])(10\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}|172\.(1[6-9]|2[0-9]|3[01])\.[0-9]{1,3}\.[0-9]{1,3}|192\.168\.[0-9]{1,3}\.[0-9]{1,3}|100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.[0-9]{1,3}\.[0-9]{1,3})([^0-9.]|$)'
IP_TOKEN_RE='10\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}|172\.(1[6-9]|2[0-9]|3[01])\.[0-9]{1,3}\.[0-9]{1,3}|192\.168\.[0-9]{1,3}\.[0-9]{1,3}|100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.[0-9]{1,3}\.[0-9]{1,3}'
PATH_RE='(^|[^A-Za-z0-9_.-])(/srv/agent-mother|/mnt/2king)([^A-Za-z0-9_]|$)|(^|[^A-Za-z0-9_.-])/workspace/'
PATH_TOKEN_RE='/srv/agent-mother|/mnt/2king|/workspace/'
SECRET_RE='-----BEGIN [A-Z ]*PRIVATE KEY-----|(^|[^A-Za-z0-9_])hf_[A-Za-z0-9]{20,}|(^|[^A-Za-z0-9_])sk-[A-Za-z0-9_-]{20,}|(^|[^A-Za-z0-9_])gh[pousr]_[A-Za-z0-9]{20,}|(^|[^A-Za-z0-9_])glpat-[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16}|eyJ[A-Za-z0-9_-]{10,256}\.[A-Za-z0-9_-]{10,256}\.[A-Za-z0-9_-]{10,256}|https?://[^/[:space:]]{1,80}:[^/[:space:]]{1,120}@|[0-9a-fA-F]{40}@|([Aa]uthorization|[Xx]-[Aa][Pp][Ii]-[Kk]ey)["]?[[:space:]]*:[[:space:]]*["]?([Bb]earer|[Bb]asic)?[[:space:]]*["]?[A-Za-z0-9._~+/=-]{12,256}|(^|[^A-Za-z0-9_])(([A-Z0-9_]*[_-])?(TOKEN|KEY|SECRET|PASSWORD))[[:space:]]*=[[:space:]]*["]?[0-9._~+/=-]*[A-Za-z][A-Za-z0-9._~+/=-]{5,255}'
ALL_RE="$HOST_RE|$TAILNET_RE|$IP_RE|$PATH_RE|$SECRET_RE"

re_ok() { # label regex
    printf '' | grep -Eq -e "$2"
    case $? in
    2) usage_error "invalid $1 regular expression" ;;
    esac
}

re_ok host "$HOST_RE"
re_ok host-token "$HOST_TOKEN_RE"
re_ok tailnet "$TAILNET_RE"
re_ok tailnet-token "$TAILNET_TOKEN_RE"
re_ok private-ip "$IP_RE"
re_ok private-ip-token "$IP_TOKEN_RE"
re_ok internal-path "$PATH_RE"
re_ok internal-path-token "$PATH_TOKEN_RE"
re_ok secret "$SECRET_RE"

# --- allowlist -------------------------------------------------------------

tab=$(printf '\t')
line=0
while IFS= read -r row || [ -n "$row" ]; do
    line=$((line + 1))
    case $row in
    '' | '#'*) continue ;;
    esac
    case $row in
    *"$tab"*) ;;
    *) usage_error "malformed allowlist row $line: need path<TAB>token<TAB>reason" ;;
    esac
    apat=${row%%"$tab"*}
    rest=${row#*"$tab"}
    case $rest in
    *"$tab"*) ;;
    *) usage_error "malformed allowlist row $line: need path<TAB>token<TAB>reason" ;;
    esac
    atok=${rest%%"$tab"*}
    reason=${rest#*"$tab"}
    [ -n "$apat" ] && [ -n "$atok" ] && [ -n "$reason" ] ||
        usage_error "malformed allowlist row $line: empty field"
    printf '' | grep -Eq -e "$apat"
    [ $? -eq 2 ] && usage_error "invalid path ERE at allowlist row $line"
    if [ "$atok" != - ]; then
        printf '' | grep -Eq -e "$atok"
        [ $? -eq 2 ] && usage_error "invalid token ERE at allowlist row $line"
    fi
done <"$allowlist"

# --- scanning --------------------------------------------------------------

tmp=$(mktemp -d 2>/dev/null) || {
    printf '%s: cannot create a temporary directory\n' "$prog" >&2
    exit 2
}
tmp=$(CDPATH= cd -- "$tmp" && pwd) || {
    rm -rf "$tmp"
    exit 2
}
trap 'rm -rf "$tmp"' EXIT INT TERM
: >"$tmp/hits"
: >"$tmp/out"
: >"$tmp/err"

self_abs=$script_dir/$(basename -- "$0")
skip_path() { # repository-relative path
    [ "$root/$1" = "$self_abs" ] && return 0
    [ "$root/$1" = "$allowlist_abs" ] && return 0
    return 1
}

first_token() { # regex text
    printf '%s\n' "$2" | grep -Eo -e "$1" | {
        IFS= read -r first && printf '%s' "$first"
    }
}

emit() { # path line category token placeholder -> one TSV record
    printf '%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" "$5" >>"$tmp/hits"
}

scan_line() { # path line text
    p=$1
    n=$2
    t=$3
    # Extract first; the token regex is cheap. The full regex runs only on a
    # candidate line and confirms the boundaries the token regex omits.
    tok=$(first_token "$HOST_TOKEN_RE" "$t")
    if [ -n "$tok" ] && printf '%s\n' "$t" | grep -Eq -e "$HOST_RE"; then
        emit "$p" "$n" "internal host name" "$tok" "<host>"
    fi
    tok=$(first_token "$TAILNET_TOKEN_RE" "$t")
    if [ -n "$tok" ] && printf '%s\n' "$t" | grep -Eq -e "$TAILNET_RE"; then
        emit "$p" "$n" "tailnet domain" "$tok" "<tailnet>"
    fi
    tok=$(first_token "$IP_TOKEN_RE" "$t")
    if [ -n "$tok" ] && printf '%s\n' "$t" | grep -Eq -e "$IP_RE"; then
        emit "$p" "$n" "private IP" "$tok" "<private-ip>"
    fi
    tok=$(first_token "$PATH_TOKEN_RE" "$t")
    if [ -n "$tok" ] && printf '%s\n' "$t" | grep -Eq -e "$PATH_RE"; then
        emit "$p" "$n" "internal path" "$tok" "<internal-path>"
    fi
    tok=$(first_token "$SECRET_RE" "$t")
    if [ -n "$tok" ] && secret_ok "$tok"; then
        emit "$p" "$n" "secret-shaped string" "$tok" "<redacted>"
    fi
}

scan_stream() { # path; reads "<line>:<text>" rows
    while IFS= read -r row; do
        n=${row%%:*}
        t=${row#*:}
        scan_line "$1" "$n" "$t"
    done
}

secret_ok() { # matched token
    # The assignment heuristic is deliberately narrow: a value that is a code
    # expression (`os.environ.get(...)`), all digits (`MAX_TOKEN=100000000`)
    # or all letters is not a credential. Header and URL matches bypass this:
    # their 12+ character value rule is already specific.
    case $1 in
    *://* | *@*) return 0 ;;
    *[Aa]uthorization* | *[Xx]-[Aa][Pp][Ii]-[Kk]ey*) return 0 ;;
    *=*) ;;
    *) return 0 ;;
    esac
    v=${1#*=}
    case $v in
    *[0-9]*) ;;
    *) return 1 ;;
    esac
    case $v in
    *[A-Za-z]*) ;;
    *) return 1 ;;
    esac
    case $v in
    *'('* | *'$'* | *'<'* | *'>'*) return 1 ;;
    esac
    return 0
}

scan_one() { # path line text category token-regex placeholder
    tok=$(first_token "$5" "$3")
    [ -n "$tok" ] || return 0
    if [ "$4" = "secret-shaped string" ] && ! secret_ok "$tok"; then
        return 0
    fi
    emit "$1" "$2" "$4" "$tok" "$6"
}

scan_diff() { # extra git-diff arguments
    if ! git -C "$root" -c core.quotePath=false diff --unified=0 --no-color --no-ext-diff "$@" \
        >"$tmp/out" 2>"$tmp/err"; then
        printf '%s: git diff failed: %s\n' "$prog" "$(sed -n '1p' "$tmp/err")" >&2
        exit 2
    fi
    awk -v OFS="$tab" '
        /^diff --git / { next }
        /^\+\+\+ / {
            p = substr($0, 5)
            sub(/^b\//, "", p)
            sub(/\t$/, "", p)
            if (p == "/dev/null") p = ""
            next
        }
        /^@@ / {
            if (match($0, /\+[0-9]+/)) n = substr($0, RSTART + 1, RLENGTH - 1) + 0
            next
        }
        /^\+/ {
            if (p != "") { print p, n, substr($0, 2); n++ }
            next
        }
        /^ / { n++ }
    ' "$tmp/out" >"$tmp/lines"

    # One batched prefilter: scan_line runs five regexes per line, and a
    # 30k-line pure move has no candidates. grep over the whole record stream
    # is one process; the per-category checks only see matching lines.
    grep -E -e "$ALL_RE" -- "$tmp/lines" >"$tmp/candidates" 2>"$tmp/err"
    rc=$?
    if [ "$rc" -gt 1 ]; then
        printf '%s: grep failed: %s\n' "$prog" "$(sed -n '1p' "$tmp/err")" >&2
        exit 2
    fi
    while IFS="$tab" read -r p n t; do
        [ -n "$p" ] || continue
        skip_path "$p" && continue
        scan_line "$p" "$n" "$t"
    done <"$tmp/candidates"
}

scan_untracked() {
    git -C "$root" ls-files --others --exclude-standard |
        while IFS= read -r p; do
            [ -n "$p" ] || continue
            [ -f "$root/$p" ] || continue
            skip_path "$p" && continue
            grep -I -n -E -e "$ALL_RE" -- "$root/$p" 2>/dev/null | scan_stream "$p"
        done
}

scan_category() { # name regex token-regex placeholder
    [ -s "$tmp/list" ] || return 0
    # `git grep`'s regex engine is pathologically slow on this alternation
    # (minutes on the receipt tree), so run GNU/BSD grep over the tracked
    # files. `-H` keeps the path on a one-file batch; `-I` skips binary files.
    (cd "$root" && xargs -0 grep -H -n -I -E -e "$2" -- <"$tmp/list") \
        >"$tmp/cat" 2>"$tmp/err"
    if [ -s "$tmp/err" ]; then
        printf '%s: grep failed: %s\n' "$prog" "$(sed -n '1p' "$tmp/err")" >&2
        exit 2
    fi
    while IFS= read -r row; do
        p=${row%%:*}
        rest=${row#*:}
        n=${rest%%:*}
        t=${rest#*:}
        skip_path "$p" && continue
        scan_one "$p" "$n" "$t" "$1" "$3" "$4"
    done <"$tmp/cat"
}

scan_all() {
    # One pass per category: a `/workspace` line must not be fed to the
    # expensive credential regex, and only the matching category's token
    # regex runs on the line. A tracked file deleted from the worktree has no
    # content to audit, so the list is filtered to existing files.
    git -C "$root" ls-files -z >"$tmp/list0"
    tr '\0' '\n' <"$tmp/list0" >"$tmp/list1"
    : >"$tmp/list"
    while IFS= read -r p; do
        [ -n "$p" ] || continue
        [ -f "$root/$p" ] && printf '%s\0' "$p"
    done <"$tmp/list1" >"$tmp/list"

    scan_category "internal host name" "$HOST_RE" "$HOST_TOKEN_RE" "<host>"
    scan_category "tailnet domain" "$TAILNET_RE" "$TAILNET_TOKEN_RE" "<tailnet>"
    scan_category "private IP" "$IP_RE" "$IP_TOKEN_RE" "<private-ip>"
    scan_category "internal path" "$PATH_RE" "$PATH_TOKEN_RE" "<internal-path>"
    scan_category "secret-shaped string" "$SECRET_RE" "$SECRET_RE" "<redacted>"
}

scan_archives() {
    git -C "$root" ls-files -- '*.tar.gz' '*.tgz' '*.gz' '*.zst' >"$tmp/out"
    while IFS= read -r p; do
        [ -n "$p" ] || continue
        case $p in
        *.tar.gz | *.tgz)
            if ! tar -tzf "$root/$p" >"$tmp/members" 2>/dev/null; then
                printf '%s: cannot list archive %s; skipped\n' "$prog" "$p" >&2
                continue
            fi
            while IFS= read -r m; do
                case $m in
                '' | */) continue ;;
                esac
                tar -xzOf "$root/$p" -- "$m" 2>/dev/null |
                    grep -I -n -E -e "$ALL_RE" |
                    scan_stream "$p::$m"
            done <"$tmp/members"
            ;;
        *.gz)
            gzip -dc -- "$root/$p" 2>/dev/null |
                grep -I -n -E -e "$ALL_RE" |
                scan_stream "$p"
            ;;
        *.zst)
            zstd -dc -- "$root/$p" 2>/dev/null |
                grep -I -n -E -e "$ALL_RE" |
                scan_stream "$p"
            ;;
        esac
    done <"$tmp/out"
}

case $mode in
base)
    scan_diff "$merge_base"
    scan_untracked
    ;;
diff)
    scan_diff "$range"
    ;;
staged)
    scan_diff --cached
    ;;
all)
    scan_all
    [ "$archives" = yes ] && scan_archives
    ;;
esac

# --- verdict ---------------------------------------------------------------

# One pass applies the allowlist and formats the report: the token is read from
# the record file, never placed on an argument list. Secrets are not printed.
awk -F"$tab" -v allowfile="$allowlist" -v countfile="$tmp/count" '
    BEGIN {
        while ((getline row < allowfile) > 0) {
            if (row == "" || row ~ /^#/) continue
            split(row, f, "\t")
            if (f[1] == "" || f[2] == "") continue
            n++
            apat[n] = f[1]
            atok[n] = f[2]
        }
        close(allowfile)
    }
    {
        path = $1; line = $2; cat = $3; tok = $4; place = $5
        for (i = 1; i <= n; i++) {
            if (path !~ apat[i]) continue
            if (atok[i] == "-" || tok ~ atok[i]) next
        }
        if (cat == "secret-shaped string")
            printf "VIOLATION: %s: %s:%s (value not printed)\n", cat, path, line
        else {
            printf "VIOLATION: %s: %s:%s\n", cat, path, line
            printf "    replace with %s\n", place
        }
        found++
    }
    END { printf "%d\n", found > countfile }
' "$tmp/hits" >"$tmp/report" || {
    printf '%s: could not apply the allowlist\n' "$prog" >&2
    exit 2
}

findings=$(cat "$tmp/count" 2>/dev/null) || findings=0
if [ "$findings" -gt 0 ]; then
    cat "$tmp/report"
    if [ "$warn" = yes ]; then
        printf 'scrub guard: %d finding(s) (warn only)\n' "$findings"
        exit 0
    fi
    printf 'scrub guard: %d finding(s)\n' "$findings"
    printf 'next action: replace the value with its placeholder, or add a precise allowlist row (path, token, reason) in %s.\n' \
        "$(basename -- "$allowlist")"
    exit 1
fi

printf 'scrub guard: clean\n'
exit 0
