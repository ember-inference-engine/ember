#!/usr/bin/env bash
# Build an isolated export venv from the pinned runtime repo's uv.lock, then
# install the exact pinned runtime, flare-heliopause, FlashInfer (+ b12x), and
# recipes clones (one-shot: refuses to overwrite an existing VENV).
#
# Defaults load from tools/export-kit/pins.env and can be overridden via env.
# Runs strictly off-card (CUDA_VISIBLE_DEVICES is forced empty).
#
# Usage:
#   OFF=<official-text dir> LOOP_DIR=<source checkouts> WORK_DIR=<scratch build dir> PYTHON_BIN=<python3.12> \
#     bash tools/export-kit/build_venv.sh
#   RUNTIME_SHA=... RUNTIME_TREE=... VENV=/path/to/venv bash tools/export-kit/build_venv.sh
#   QUALIFICATION=1 bash tools/export-kit/build_venv.sh   # debug-serve venv: same pins, Heliopause built
#                                                         # with --features=qualification (flare_heliopause.Server)
# Exit codes: 0 verified venv built; 1 setup/pin/verify failure (missing env paths abort with a usage message).
set -uo pipefail

KIT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# Preserve caller environment overrides over pins.env defaults.
_SAVE_RUNTIME_SHA=${RUNTIME_SHA-}
_SAVE_RUNTIME_TREE=${RUNTIME_TREE-}
_SAVE_RECIPES_SHA=${RECIPES_SHA-}
_SAVE_RECIPES_TREE=${RECIPES_TREE-}
_SAVE_FLASHINFER_SHA=${FLASHINFER_SHA-}
_SAVE_FLASHINFER_TREE=${FLASHINFER_TREE-}
# shellcheck source=pins.env
source "$KIT_DIR/pins.env"
RUNTIME_SHA=${_SAVE_RUNTIME_SHA:-$RUNTIME_SHA}
RUNTIME_TREE=${_SAVE_RUNTIME_TREE:-$RUNTIME_TREE}
RECIPES_SHA=${_SAVE_RECIPES_SHA:-$RECIPES_SHA}
RECIPES_TREE=${_SAVE_RECIPES_TREE:-$RECIPES_TREE}
FLASHINFER_SHA=${_SAVE_FLASHINFER_SHA:-$FLASHINFER_SHA}
FLASHINFER_TREE=${_SAVE_FLASHINFER_TREE:-$FLASHINFER_TREE}

OFF=${OFF:?set OFF to the official-text export directory}
LOOP_DIR=${LOOP_DIR:?set LOOP_DIR to the source checkout root}
RUNTIME_REPO=${RUNTIME_REPO:-$LOOP_DIR/runtime}
RECIPES_REPO=${RECIPES_REPO:-$LOOP_DIR/recipes}
FLASHINFER_REPO=${FLASHINFER_REPO:-$LOOP_DIR/flashinfer}
SRC_DIR=${SRC_DIR:-$OFF/src}
RT_SRC=${RT_SRC:-$SRC_DIR/runtime-${RUNTIME_SHA:0:12}}
RC_SRC=${RC_SRC:-$SRC_DIR/recipes-${RECIPES_SHA:0:12}}
QUALIFICATION=${QUALIFICATION:-0}
if [ "$QUALIFICATION" = 1 ]; then VKIND=debug-serve; else VKIND=export; fi
# FlashInfer's pip build leaves untracked LICENSE.* in its checkout (clean=no for a second venv), so each venv kind
# gets its own FlashInfer checkout.
FI_SRC=${FI_SRC:-$SRC_DIR/flashinfer-${FLASHINFER_SHA:0:12}-$VKIND}
VENV=${VENV:-$OFF/venv-$VKIND-${RUNTIME_SHA:0:8}}
LOG_DIR=${LOG_DIR:-$OFF/log}
LOG_PREFIX=${LOG_PREFIX:-$VKIND-venv-${RUNTIME_SHA:0:8}}
WORK_DIR=${WORK_DIR:?set WORK_DIR to a scratch build directory}
PYTHON_BIN=${PYTHON_BIN:?set PYTHON_BIN to the Python 3.12 interpreter}
BUILD_ENV_SCRIPT=${BUILD_ENV_SCRIPT:-$LOOP_DIR/build-env.sh}
SKIP_FETCH=${SKIP_FETCH:-0}
REQUIRE_ORIGIN_MAIN=${REQUIRE_ORIGIN_MAIN:-0}
ALLOW_ONLINE_FALLBACK=${ALLOW_ONLINE_FALLBACK:-1}
UV_CACHE_DIR=${UV_CACHE_DIR:-$OFF/uv-cache}
UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$OFF/uv-python}

export OFF LOOP_DIR VENV RT_SRC RC_SRC FI_SRC LOG_DIR LOG_PREFIX WORK_DIR PYTHON_BIN QUALIFICATION
export RUNTIME_SHA RUNTIME_TREE RECIPES_SHA RECIPES_TREE FLASHINFER_SHA FLASHINFER_TREE

if [ -f "$BUILD_ENV_SCRIPT" ]; then
  # shellcheck disable=SC1090
  source "$BUILD_ENV_SCRIPT"
fi
export CUDA_VISIBLE_DEVICES=
unset GIT_INDEX_FILE
export UV_CACHE_DIR UV_PYTHON_INSTALL_DIR UV_PROJECT_ENVIRONMENT="$VENV"
export TMPDIR="$WORK_DIR/tmp"
export CARGO_TARGET_DIR="$WORK_DIR/heliopause-target"
mkdir -p "$LOG_DIR" "$SRC_DIR" "$WORK_DIR" "$TMPDIR" "$CARGO_TARGET_DIR"

test "$CUDA_VISIBLE_DEVICES" = "" || { echo "refusing: CUDA_VISIBLE_DEVICES must be empty" >&2; exit 1; }
test -x "$PYTHON_BIN" || { echo "missing python binary $PYTHON_BIN" >&2; exit 1; }
if [ -e "$VENV" ]; then
  echo "refusing: $VENV already exists; remove it or pass a new VENV path" >&2
  exit 1
fi

START=$SECONDS
stamp() { date -u +%FT%TZ; }
phase() {
  local name=$1; shift
  local t0=$SECONDS
  ( "$@" ) > "$LOG_DIR/${LOG_PREFIX}-${name}.log" 2>&1
  local rc=$?
  printf '{"phase":"%s","rc":%d,"s":%d,"end":"%s"}\n' \
    "$name" "$rc" "$((SECONDS - t0))" "$(stamp)" | tee -a "$LOG_DIR/${LOG_PREFIX}-phases.jsonl"
  return "$rc"
}
uvn() { env -u _PYTHON_SYSCONFIGDATA_NAME uv "$@"; }
uvretry() {
  echo "=== $* (UV_OFFLINE=1) ==="
  ( export UV_OFFLINE=1; "$@" )
  local rc=$?
  [ "$rc" -eq 0 ] && return 0
  if [ "$ALLOW_ONLINE_FALLBACK" != 1 ]; then
    echo "=== offline attempt failed rc=$rc (ALLOW_ONLINE_FALLBACK=0) ==="
    return "$rc"
  fi
  echo "=== offline attempt failed rc=$rc; retrying ONLINE ==="
  ( unset UV_OFFLINE; "$@" )
}

pin_check() {
  local name=$1 repo=$2 sha=$3 tree=$4 commit treegot om eq anc
  if [ "$SKIP_FETCH" != 1 ]; then
    echo "+ git -C $repo fetch origin --prune"
    git -C "$repo" fetch origin --prune || { echo "fetch failed: $name"; return 1; }
  fi
  commit=$(git -C "$repo" rev-parse "${sha}^{commit}") || return 1
  treegot=$(git -C "$repo" rev-parse "${commit}^{tree}") || return 1
  [ "$treegot" = "$tree" ] || { echo "$name: tree $treegot != pinned $tree"; return 1; }
  om=$(git -C "$repo" rev-parse origin/main 2>/dev/null || echo "")
  eq=no; [ -n "$om" ] && [ "$om" = "$commit" ] && eq=yes
  anc=no; [ -n "$om" ] && git -C "$repo" merge-base --is-ancestor "$commit" origin/main && anc=yes
  if [ "$REQUIRE_ORIGIN_MAIN" = 1 ] && [ "$eq" != yes ]; then
    echo "$name: commit $commit != origin/main $om (REQUIRE_ORIGIN_MAIN=1)"
    return 1
  fi
  printf '%s commit=%s tree=%s origin/main=%s pin==origin/main=%s pin_ancestor_of_origin/main=%s\n' \
    "$name" "$commit" "$treegot" "$om" "$eq" "$anc"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$name" "$commit" "$treegot" "$om" "$eq" "$anc" \
    "$(git -C "$repo" remote get-url origin 2>/dev/null || echo "")" >> "$WORK_DIR/pins.tsv"
}

pins() {
  : > "$WORK_DIR/pins.tsv"
  pin_check runtime "$RUNTIME_REPO" "$RUNTIME_SHA" "$RUNTIME_TREE" || return 1
  pin_check recipes "$RECIPES_REPO" "$RECIPES_SHA" "$RECIPES_TREE" || return 1
  pin_check flashinfer "$FLASHINFER_REPO" "$FLASHINFER_SHA" "$FLASHINFER_TREE" || return 1
}

clone_pin() {
  local name=$1 dir=$2 mirror=$3 sha=$4 tree=$5 head treegot clean
  [ -d "$dir" ] || git clone -q --shared --no-checkout "$mirror" "$dir" || return 1
  git -C "$dir" checkout -q -f --detach "$sha" || return 1
  head=$(git -C "$dir" rev-parse HEAD) || return 1
  treegot=$(git -C "$dir" rev-parse 'HEAD^{tree}') || return 1
  clean=no; [ -z "$(git -C "$dir" status --porcelain)" ] && clean=yes
  printf '%s %s %s\n' "$head" "$treegot" "$clean"
  if [ "$head" != "$sha" ] || [ "$treegot" != "$tree" ] || [ "$clean" != yes ]; then
    echo "$name: checkout mismatch head=$head tree=$treegot clean=$clean"
    return 1
  fi
  printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$dir" "$head" "$treegot" "$clean" >> "$WORK_DIR/clones.tsv"
}
clone_runtime() { : > "$WORK_DIR/clones.tsv"; clone_pin runtime "$RT_SRC" "$RUNTIME_REPO" "$RUNTIME_SHA" "$RUNTIME_TREE"; }
clone_recipes() { clone_pin recipes "$RC_SRC" "$RECIPES_REPO" "$RECIPES_SHA" "$RECIPES_TREE"; }
clone_flashinfer() { clone_pin flashinfer "$FI_SRC" "$FLASHINFER_REPO" "$FLASHINFER_SHA" "$FLASHINFER_TREE"; }

uv_sync() {
  cd "$RT_SRC" || return 1
  uvretry uvn sync --locked --extra prepare --python "$PYTHON_BIN" \
    --no-install-project --no-install-package flashinfer-python --no-install-package flare-heliopause
}
install_ignition() {
  uvretry uvn pip install --python "$VENV/bin/python" --no-deps -e "$RT_SRC"
}
install_heliopause() {
  local features=()
  if [ "$QUALIFICATION" = 1 ]; then features=(--config-settings "build-args=--features=qualification"); fi
  uvretry uvn pip install --python "$VENV/bin/python" --no-deps --reinstall "${features[@]}" \
    "flare-heliopause @ git+file://${RT_SRC}@${RUNTIME_SHA}#subdirectory=heliopause"
}
flashinfer_submodules() {
  cd "$FI_SRC" || return 1
  git submodule init || return 1
  for s in cccl cutlass nixl spdlog; do
    if [ -d "$FLASHINFER_REPO/.git/modules/3rdparty/$s" ]; then
      git config "submodule.3rdparty/$s.url" "$FLASHINFER_REPO/.git/modules/3rdparty/$s" || return 1
    fi
  done
  git -c protocol.file.allow=always submodule update --recursive || return 1
  git submodule status
  test -z "$(git status --porcelain)" || { echo "submodule working tree dirty"; return 1; }
}
install_flashinfer() {
  uvretry uvn pip install --python "$VENV/bin/python" --no-deps "${FI_SRC}[b12x]"
}
install_recipes() {
  # Installed last so hyperflare-recipes provides <venv>/bin/ignition.
  uvretry uvn pip install --python "$VENV/bin/python" --no-deps -e "$RC_SRC"
}

verify() {
  "$VENV/bin/python" - <<'PY'
import hashlib, importlib.metadata as md, json, os, re, subprocess, sys
from pathlib import Path

VENV = Path(os.environ["VENV"])
RT = Path(os.environ["RT_SRC"])
RC = Path(os.environ["RC_SRC"])
FI = Path(os.environ["FI_SRC"])
WORK = Path(os.environ["WORK_DIR"])
LOG = Path(os.environ["LOG_DIR"])
LOG_PREFIX = os.environ["LOG_PREFIX"]
RUNTIME = os.environ["RUNTIME_SHA"]
FLASHINFER = os.environ["FLASHINFER_SHA"]
SP = VENV / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
FLAGS = [
    "--dp-ep", "--max-concurrency-per-rank", "--dp-ep-narrow-max-fleet-concurrency",
    "--speculative-schedule", "--packed-grammar-mask", "--ep-dispatch-codec",
    "--ep-combine-codec", "--ep-expert-layout", "--mla-compute-mode", "--reuse-weights",
]
assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CUDA_VISIBLE_DEVICES must be empty"
bad = []

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def under(path: str, root: Path) -> bool:
    return str(Path(path).resolve()).startswith(str(root.resolve()) + os.sep)

def dist_info(name: str) -> dict:
    d = md.distribution(name)
    raw = d.read_text("direct_url.json")
    return {"version": d.version, "direct_url": json.loads(raw) if raw else None}

import b12x, flare_heliopause, flashinfer, hyperflare_recipes, ignition, torch, transformers, triton

modules = {
    m.__name__: {"file": str(Path(m.__file__).resolve()), "version": getattr(m, "__version__", None)}
    for m in (hyperflare_recipes, flashinfer, b12x, ignition, flare_heliopause, torch, triton, transformers)
}
if not under(hyperflare_recipes.__file__, RC):
    bad.append(f"hyperflare_recipes imported from {hyperflare_recipes.__file__}")
if not under(ignition.__file__, RT):
    bad.append(f"ignition imported from {ignition.__file__}")
for name, mod in (("flashinfer", flashinfer), ("b12x", b12x), ("flare_heliopause", flare_heliopause)):
    if not under(mod.__file__, SP):
        bad.append(f"{name} imported from {mod.__file__} (want {SP})")

dists = {name: dist_info(name) for name in ("ignition", "hyperflare-recipes", "flashinfer-python", "flare-heliopause")}
hp_commit = ((dists["flare-heliopause"]["direct_url"] or {}).get("vcs_info") or {}).get("commit_id")
if hp_commit != RUNTIME:
    bad.append(f"heliopause commit {hp_commit} != {RUNTIME}")
QUALIFICATION = os.environ["QUALIFICATION"] == "1"
if QUALIFICATION and not hasattr(flare_heliopause, "Server"):
    bad.append("QUALIFICATION=1 but flare_heliopause has no Server (qualification feature not built)")

fi_commit = getattr(getattr(flashinfer, "_build_meta", None), "__git_commit__", None)
if fi_commit is None:
    try:
        from flashinfer import _build_meta
        fi_commit = getattr(_build_meta, "__git_commit__", None)
    except ImportError:
        fi_commit = getattr(flashinfer, "__git_commit__", None)
if fi_commit != FLASHINFER:
    bad.append(f"flashinfer commit {fi_commit} != {FLASHINFER}")

env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
def has_flag(text: str, flag: str) -> bool:
    return re.search(r"(?<![\w-])" + re.escape(flag) + r"(?![\w-])", text) is not None

bare = subprocess.run([str(VENV / "bin/ignition"), "export", "--help"], capture_output=True, text=True, env=env)
deep = subprocess.run(
    [str(VENV / "bin/ignition"), "export", "deepseek-v4.1-flash", "--help"],
    capture_output=True, text=True, env=env,
)
if bare.returncode != 0:
    bad.append(f"ignition export --help rc={bare.returncode}")
if deep.returncode != 0:
    bad.append(f"ignition export deepseek-v4.1-flash --help rc={deep.returncode}")
missing = [f for f in FLAGS if not has_flag(deep.stdout, f)]
if missing:
    bad.append(f"missing deepseek-v4.1-flash export flags: {missing}")

check_env = dict(os.environ)
check_env.pop("_PYTHON_SYSCONFIGDATA_NAME", None)
pip_check = subprocess.run(
    ["uv", "pip", "check", "--python", str(VENV / "bin/python")],
    capture_output=True, text=True, env=check_env,
)
if pip_check.returncode != 0:
    bad.append(f"uv pip check rc={pip_check.returncode}: {(pip_check.stdout + pip_check.stderr).strip()}")

def read_tsv(name: str) -> list[list[str]]:
    return [line.split("\t") for line in (WORK / name).read_text().splitlines() if line]

pins = {
    row[0]: {
        "commit": row[1], "tree": row[2], "origin_main": row[3],
        "pin_equals_origin_main": row[4] == "yes", "pin_ancestor_of_origin_main": row[5] == "yes",
        "remote": row[6],
    }
    for row in read_tsv("pins.tsv")
}
clones = {
    row[0]: {"path": row[1], "head": row[2], "tree": row[3], "status_clean_at_checkout": row[4] == "yes"}
    for row in read_tsv("clones.tsv")
}
so_path = Path(flare_heliopause.__file__).resolve()
manifest = {
    "built_at": subprocess.run(["date", "-u", "+%FT%TZ"], capture_output=True, text=True).stdout.strip(),
    "host": os.uname().nodename,
    "venv": str(VENV),
    "python": {"executable": str(VENV / "bin/python"), "version": sys.version.split()[0], "base": os.environ["PYTHON_BIN"]},
    "pins": pins,
    "clones": clones,
    "module_files": modules,
    "dists": dists,
    "flashinfer_git_commit": fi_commit,
    "heliopause_sha256": sha256(so_path) if so_path.is_file() else None,
    "heliopause_qualification": hasattr(flare_heliopause, "Server"),
    "uv_sync_online_fallback": "retrying ONLINE" in (LOG / f"{LOG_PREFIX}-uv-sync.log").read_text(),
    "uv_pip_check_rc": pip_check.returncode,
    "ok": not bad,
    "bad": bad,
}
out = VENV / "export-venv-manifest.json"
out.write_text(json.dumps(manifest, indent=2, default=str) + "\n")
print(json.dumps({"ok": manifest["ok"], "bad": bad, "manifest": str(out), "pins": pins}, indent=2))
sys.exit(0 if not bad else 1)
PY
}

phase pins pins || exit 1
phase clone-runtime clone_runtime || exit 1
phase clone-recipes clone_recipes || exit 1
phase clone-flashinfer clone_flashinfer || exit 1
phase uv-sync uv_sync || exit 1
phase install-ignition install_ignition || exit 1
phase install-heliopause install_heliopause || exit 1
phase flashinfer-submodules flashinfer_submodules || exit 1
phase install-flashinfer install_flashinfer || exit 1
phase install-recipes install_recipes || exit 1
phase verify verify || exit 1
printf 'total wall time: %ds (venv=%s)\n' "$((SECONDS - START))" "$VENV"
