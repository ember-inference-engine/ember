#!/usr/bin/env bash
# Fork-main unified (DP4-EP4) DeepSeek V4.1 Flash export kit.
#
# Defaults load from tools/export-kit/pins.env; every pin and path may be
# overridden in the environment.  Refuses to touch any GPU unless EXPORT_GO=1
# (DEBUG_SERVE_GO=1 for DEBUG_SERVE=1, or PREFLIGHT_ONLY=1 for GPU idle/power
# verification) and CPU preflight (including off-card graph-catalog dry-run in
# catalog_dryrun.py and read-only P5 cache forecast in p5_cache_forecast.py) passes.
#
#   DRY=1 bash tools/export-kit/run.sh            # CPU preflight + catalog dry-run + disk fit check, no GPU probe
#   PREFLIGHT_ONLY=1 bash tools/export-kit/run.sh # CPU preflight + GPU idle/power check, no export
#   EXPORT_GO=1 bash tools/export-kit/run.sh      # preflight -> supervisor.py -> hardlink pack + inspect
#   DEBUG_SERVE=1 DEBUG_SERVE_GO=1 bash tools/export-kit/run.sh
#       # same recipe argv as `ignition debug-serve` (no export-only flags) in DEBUG_VENV (qualification
#       # Heliopause build), same kernel-cache copy; listens on 127.0.0.1:DEBUG_SERVE_PORT, sends one chat
#       # request (DEBUG_SERVE_SMOKE=1), holds DEBUG_SERVE_HOLD_SECONDS, then stops. Never packs.
#
# To build a fresh pinned export venv first, run:
#   bash tools/export-kit/build_venv.sh                 # export venv
#   QUALIFICATION=1 bash tools/export-kit/build_venv.sh # debug-serve venv (Heliopause --features=qualification)
#
# Required env paths: WS (workspace root), OFF (official-text export dir), LOOP_DIR (source checkouts),
# HUB_CACHE (HF hub cache), OUT (receipt output dir). Missing values abort with a usage message.
# Exit codes: 0 success; 2 refused/preflight/usage failure; otherwise the supervisor or pack step rc.
set -euo pipefail

say() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }
fail() { say "REFUSED: $*" >&2; exit 2; }

# --- refuse obsolete env knobs with direct replacements ---------------------
[ -z "${MAX_CONCURRENCY:-}" ] || fail "MAX_CONCURRENCY is ambiguous under --dp-ep; set MAX_CONCURRENCY_PER_RANK instead (fleet = per_rank * world_size)"
[ -z "${NARROW_LANES:-}" ] || fail "NARROW_LANES was replaced by NARROW_MAX_FLEET_CONCURRENCY (--dp-ep-narrow-max-fleet-concurrency)"
[ -z "${SPLIT_SPECULATIVE:-}" ] || fail "SPLIT_SPECULATIVE was replaced by SPECULATIVE_SCHEDULE (--speculative-schedule)"
[ -z "${PACKED_GRAMMAR:-}" ] || fail "PACKED_GRAMMAR was replaced by PACKED_GRAMMAR_MASK (--packed-grammar-mask)"
[ -z "${ALLOW_TUNING_ENV:-}" ] || fail "ALLOW_TUNING_ENV (blanket B12X_*/FLARE_*/FLASHINFER_* pass-through) was replaced by TUNING_ENV_ALLOW=NAME[,NAME...] (exact names)"

KIT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# Preserve explicit caller overrides while reading defaults from pins.env.
_SAVE_RUNTIME_SHA=${RUNTIME_SHA-}
_SAVE_RUNTIME_TREE=${RUNTIME_TREE-}
_SAVE_RECIPES_SHA=${RECIPES_SHA-}
_SAVE_RECIPES_TREE=${RECIPES_TREE-}
_SAVE_FLASHINFER_SHA=${FLASHINFER_SHA-}
_SAVE_FLASHINFER_TREE=${FLASHINFER_TREE-}
_SAVE_TORCH_VERSION=${TORCH_VERSION-}
_SAVE_EXPORT_MODEL=${EXPORT_MODEL-}
_SAVE_POWER_LIMIT_W=${POWER_LIMIT_W-}
# shellcheck source=pins.env
source "$KIT_DIR/pins.env"
RUNTIME_SHA=${_SAVE_RUNTIME_SHA:-$RUNTIME_SHA}
RUNTIME_TREE=${_SAVE_RUNTIME_TREE:-$RUNTIME_TREE}
RECIPES_SHA=${_SAVE_RECIPES_SHA:-$RECIPES_SHA}
RECIPES_TREE=${_SAVE_RECIPES_TREE:-$RECIPES_TREE}
FLASHINFER_SHA=${_SAVE_FLASHINFER_SHA:-$FLASHINFER_SHA}
FLASHINFER_TREE=${_SAVE_FLASHINFER_TREE:-$FLASHINFER_TREE}
TORCH_VERSION=${_SAVE_TORCH_VERSION:-$TORCH_VERSION}
EXPORT_MODEL=${_SAVE_EXPORT_MODEL:-$EXPORT_MODEL}
POWER_LIMIT_W=${_SAVE_POWER_LIMIT_W:-$POWER_LIMIT_W}

WS=${WS:?set WS to the workspace root directory}
OFF=${OFF:?set OFF to the official-text export directory}
LOOP_DIR=${LOOP_DIR:?set LOOP_DIR to the source checkout root}
HUB_CACHE=${HUB_CACHE:?set HUB_CACHE to the Hugging Face hub cache directory}

RUNTIME_REPO=${RUNTIME_REPO:-$LOOP_DIR/runtime}
RECIPES_REPO=${RECIPES_REPO:-$LOOP_DIR/recipes}
FLASHINFER_REPO=${FLASHINFER_REPO:-$LOOP_DIR/flashinfer}
RUNTIME_SRC=${RUNTIME_SRC:-$OFF/src/runtime-${RUNTIME_SHA:0:12}}
RECIPES_SRC=${RECIPES_SRC:-$OFF/src/recipes-${RECIPES_SHA:0:12}}
VENV=${VENV:-$OFF/venv-export-${RUNTIME_SHA:0:8}}
DEBUG_VENV=${DEBUG_VENV:-$OFF/venv-debug-serve-${RUNTIME_SHA:0:8}}

# Export operates on isolated copies; source caches are never mutated.
KERNEL_CACHE_SRC=${KERNEL_CACHE_SRC:-$OFF/dserve/kc-n32p256-w4d3-20261211T0300Z}
CORE_CACHE_SRC=${CORE_CACHE_SRC:-$OFF/unified-core-w4d3-20261211}
KERNEL_CACHE=${KERNEL_CACHE:-$OFF/dserve/kc-c512-export1-20261211}
CORE_CACHE=${CORE_CACHE:-$OFF/unified-core-export1-20261211}
PREPARE_CACHE_COPIES=${PREPARE_CACHE_COPIES:-0}

INSPECT_BIN=${INSPECT_BIN:-}
FLARE_BIN=${FLARE_BIN:-}
PUBLISHER_JSON=${PUBLISHER_JSON:-$OFF/development-publisher.json}

# --- recipe shape & codec knobs (current fork-main C512 DP4-EP4 defaults) ---
GPUS=${GPUS:-0-3}
MAX_CONCURRENCY_PER_RANK=${MAX_CONCURRENCY_PER_RANK:-128}
NARROW_MAX_FLEET_CONCURRENCY=${NARROW_MAX_FLEET_CONCURRENCY:-32}
SPECULATIVE_SCHEDULE=${SPECULATIVE_SCHEDULE:-split}
PACKED_GRAMMAR_MASK=${PACKED_GRAMMAR_MASK:-1}
MTP_DRAFT_TOKENS=${MTP_DRAFT_TOKENS:-7}
SPECULATIVE_TOKEN_CAPACITY=${SPECULATIVE_TOKEN_CAPACITY:-1024}
SPECULATIVE_GRAPH_BUDGET=${SPECULATIVE_GRAPH_BUDGET:-64}
EP_DISPATCH_CODEC=${EP_DISPATCH_CODEC:-mxfp8}
EP_COMBINE_CODEC=${EP_COMBINE_CODEC:-mxfp8}
# --prefill-ep-dispatch-codec (recipes main e37e841a: auto|mxfp8|mxfp4|...); empty = flag omitted (recipe default).
PREFILL_EP_DISPATCH_CODEC=${PREFILL_EP_DISPATCH_CODEC:-}
PREFILL_EP_COMBINE_CODEC=${PREFILL_EP_COMBINE_CODEC:-}
PREFILL_DMA_CODEC=${PREFILL_DMA_CODEC:-}
EP_EXPERT_LAYOUT=${EP_EXPERT_LAYOUT:-interleaved}
EP_HETERO_RECV_TOKENS=${EP_HETERO_RECV_TOKENS:-8192}
MLA_COMPUTE_MODE=${MLA_COMPUTE_MODE:-bf16}
PACKED_PREFILL=${PACKED_PREFILL:-1}
WIDE_PACKED_PREFILL=${WIDE_PACKED_PREFILL:-0}
PREFILL_CHUNK_SIZE=${PREFILL_CHUNK_SIZE:-4096}
# Spec 2b cold-prefill stack (prefill c130697/c130840 on #408); all COMBINE/DEPLOYMENT scope, so --reuse-weights holds.
FULL_4K_PACKED_PREFILL=${FULL_4K_PACKED_PREFILL:-0}
DP_EP_PREFILL_TBO=${DP_EP_PREFILL_TBO:-0}
# Combined-export flags (recipes main cdecbc3f). DEPLOYMENT scope: verify-tbo, coexec (needs
# EP_HETERO_RECV_TOKENS >= 512), cp-prefill; COMBINE scope: sa-extension-depth. EP_SHADOW_EXPERTS > 0
# or non-empty EP_SHADOW_LAYER_EXPERTS is TARGET_WEIGHT scope (extra routed-expert rows per layer):
# the weight layout changes, so REUSE_WEIGHTS=0.
DP_EP_VERIFY_TBO=${DP_EP_VERIFY_TBO:-0}
DP_EP_COEXEC_PREFILL=${DP_EP_COEXEC_PREFILL:-0}
DP_EP_CP_PREFILL=${DP_EP_CP_PREFILL:-0}
# Row 8 (recipes #245, main e51f539fb7): sharded-KV decode graphs; DEPLOYMENT scope, needs narrow fleet concurrency > 0.
DP_EP_CP_SHARDED_KV_DECODE=${DP_EP_CP_SHARDED_KV_DECODE:-0}
SA_EXTENSION_DEPTH=${SA_EXTENSION_DEPTH:-0}
EP_SHADOW_EXPERTS=${EP_SHADOW_EXPERTS:-0}
EP_SHADOW_LAYER_EXPERTS=${EP_SHADOW_LAYER_EXPERTS:-}
EP_SHADOW_PROFILE=${EP_SHADOW_PROFILE:-}
PREFILL_W4A4_MX=${PREFILL_W4A4_MX:-0}
PREFILL_W4A4_MX_P1_ONLY=${PREFILL_W4A4_MX_P1_ONLY:-0}
SPLIT_SPECULATIVE_DRAFTS=${SPLIT_SPECULATIVE_DRAFTS:-0}
INTERLEAVED_KV_PAGES=${INTERLEAVED_KV_PAGES:-0}
LANGUAGE_MODEL_ONLY=${LANGUAGE_MODEL_ONLY:-0}
IMAGE_CONCURRENCY=${IMAGE_CONCURRENCY:-}
DRAFT_HEAD_QUANTIZATION=${DRAFT_HEAD_QUANTIZATION:-}
COMPILE_WORKERS=${COMPILE_WORKERS:-12}
REUSE_WEIGHTS=${REUSE_WEIGHTS:-1}
EXPECTED_FLEET_CONCURRENCY=${EXPECTED_FLEET_CONCURRENCY:-}
EXPECTED_GRAPHS=${EXPECTED_GRAPHS:-0}
# Default MIN_FREE_GIB = predicted peak (disk_forecast.py) + DISK_RESERVE_GIB.
MIN_FREE_GIB=${MIN_FREE_GIB:-}
DISK_RESERVE_GIB=${DISK_RESERVE_GIB:-200}
DISK_LOW_GIB=${DISK_LOW_GIB:-50}
ALLOW_LOW_DISK_DRY=${ALLOW_LOW_DISK_DRY:-0}  # 1: DRY=1 warns instead of refusing when disk forecast fits=false
STALL_SECONDS=${STALL_SECONDS:-1800}
P5_COLD_STOP_SECONDS=${P5_COLD_STOP_SECONDS:-0}
SKIP_P5_FORECAST=${SKIP_P5_FORECAST:-0}
COLD_TUNING_STORE=${COLD_TUNING_STORE:-0}  # 1: KERNEL_CACHE has an empty b12x/preparation on purpose (c139673)
P5_WORKERS=${P5_WORKERS:-}
SM_COUNT=${SM_COUNT:-}
MAX_REMEASURE_OBLIGATIONS=${MAX_REMEASURE_OBLIGATIONS:-}
MIN_REUSE_PCT=${MIN_REUSE_PCT:-}
DONTNEED=${DONTNEED:-0}
ALLOW_MISSING_NATIVE_VALIDATOR=${ALLOW_MISSING_NATIVE_VALIDATOR:-0}
# Exact B12X_*/FLARE_*/FLASHINFER_* names to pass to the child (comma-separated); everything else is stripped.
TUNING_ENV_ALLOW=${TUNING_ENV_ALLOW:-}
DEBUG_SERVE=${DEBUG_SERVE:-0}
DEBUG_SERVE_PORT=${DEBUG_SERVE_PORT:-18469}
DEBUG_SERVE_SMOKE=${DEBUG_SERVE_SMOKE:-1}
DEBUG_SERVE_HOLD_SECONDS=${DEBUG_SERVE_HOLD_SECONDS:-0}
SKIP_PACK=${SKIP_PACK:-0}

if { [ "$EP_SHADOW_EXPERTS" != 0 ] || [ -n "$EP_SHADOW_LAYER_EXPERTS" ]; } && [ "$REUSE_WEIGHTS" = 1 ] && [ "${DEBUG_SERVE:-0}" != 1 ]; then
  fail "EP_SHADOW_EXPERTS=$EP_SHADOW_EXPERTS EP_SHADOW_LAYER_EXPERTS=$EP_SHADOW_LAYER_EXPERTS is TARGET_WEIGHT scope (new weight layout); --reuse-weights cannot hold, set REUSE_WEIGHTS=0"
fi
ALLOW_NAMES=()
if [ -n "$TUNING_ENV_ALLOW" ]; then IFS=, read -r -a ALLOW_NAMES <<< "$TUNING_ENV_ALLOW"; fi
if [ "$DEBUG_SERVE" = 1 ]; then
  MODE=debug-serve
  VENV=$DEBUG_VENV
else
  MODE=export
fi

WORLD_SIZE=$(python3 - "$GPUS" "$MAX_CONCURRENCY_PER_RANK" "$NARROW_MAX_FLEET_CONCURRENCY" "$MTP_DRAFT_TOKENS" "$SPECULATIVE_SCHEDULE" "$SPLIT_SPECULATIVE_DRAFTS" "$SA_EXTENSION_DEPTH" "$LANGUAGE_MODEL_ONLY" "$IMAGE_CONCURRENCY" <<'PY'
import sys
spec, per_rank, narrow, mtp_drafts, spec_sched, split_drafts, sa_ext, lm_only, image_conc = sys.argv[1:10]
if not per_rank.isdigit() or int(per_rank) < 1:
    raise SystemExit("MAX_CONCURRENCY_PER_RANK must be a positive integer")
per_rank_i = int(per_rank)
if not narrow.isdigit() or int(narrow) < 0:
    raise SystemExit("NARROW_MAX_FLEET_CONCURRENCY must be a non-negative integer")
if not mtp_drafts.isdigit() or int(mtp_drafts) < 0:
    raise SystemExit("MTP_DRAFT_TOKENS must be a non-negative integer")
mtp_drafts_i = int(mtp_drafts)
if not split_drafts.isdigit() or int(split_drafts) < 0:
    raise SystemExit("SPLIT_SPECULATIVE_DRAFTS must be a non-negative integer")
split_drafts_i = int(split_drafts)
if split_drafts_i > 7:
    raise SystemExit("SPLIT_SPECULATIVE_DRAFTS must be <= 7 (Ember package contract cap)")
if split_drafts_i > mtp_drafts_i:
    raise SystemExit(
        f"SPLIT_SPECULATIVE_DRAFTS ({split_drafts_i}) cannot exceed MTP_DRAFT_TOKENS ({mtp_drafts_i})"
    )
if split_drafts_i > 0 and spec_sched == "fused":
    raise SystemExit("SPLIT_SPECULATIVE_DRAFTS requires SPECULATIVE_SCHEDULE=split or both")
if not sa_ext.isdigit():
    raise SystemExit("SA_EXTENSION_DEPTH must be a non-negative integer")
sa_ext_i = int(sa_ext)
if sa_ext_i > 0:
    if spec_sched not in ("split", "both"):
        raise SystemExit("SA_EXTENSION_DEPTH requires SPECULATIVE_SCHEDULE=split or both")
    if mtp_drafts_i < 1:
        raise SystemExit("SA_EXTENSION_DEPTH requires positive MTP_DRAFT_TOKENS")
    resolved_split = split_drafts_i or mtp_drafts_i
    if resolved_split + sa_ext_i > 15:
        raise SystemExit(
            f"resolved split draft depth ({resolved_split}) + SA_EXTENSION_DEPTH ({sa_ext_i}) "
            "exceeds maximum total draft depth 15 (width 16)"
        )
if lm_only not in ("0", "1"):
    raise SystemExit(f"LANGUAGE_MODEL_ONLY must be 0 or 1 (got {lm_only!r})")
if image_conc != "":
    if lm_only == "1":
        raise SystemExit("IMAGE_CONCURRENCY cannot be combined with LANGUAGE_MODEL_ONLY=1")
    if not image_conc.isdigit() or int(image_conc) < 1 or int(image_conc) > per_rank_i:
        raise SystemExit(
            f"IMAGE_CONCURRENCY must be an integer in 1..={per_rank_i} (got {image_conc!r})"
        )
ordinals = set()
for part in spec.split(","):
    tok = part.strip()
    if "-" in tok:
        lo_s, _, hi_s = tok.partition("-")
        if "-" in hi_s or not (lo_s.isdigit() and hi_s.isdigit()) or int(lo_s) > int(hi_s):
            raise SystemExit(f"cannot determine GPU count from GPUS={spec!r}")
        ordinals.update(range(int(lo_s), int(hi_s) + 1))
    elif tok.isdigit():
        ordinals.add(int(tok))
    else:
        raise SystemExit(f"cannot determine GPU count from GPUS={spec!r}")
if not ordinals:
    raise SystemExit(f"cannot determine GPU count from GPUS={spec!r}")
print(len(ordinals))
PY
) || fail "invalid GPUS=$GPUS, MAX_CONCURRENCY_PER_RANK=$MAX_CONCURRENCY_PER_RANK, NARROW_MAX_FLEET_CONCURRENCY=$NARROW_MAX_FLEET_CONCURRENCY, MTP_DRAFT_TOKENS=$MTP_DRAFT_TOKENS, SPECULATIVE_SCHEDULE=$SPECULATIVE_SCHEDULE, SPLIT_SPECULATIVE_DRAFTS=$SPLIT_SPECULATIVE_DRAFTS, SA_EXTENSION_DEPTH=$SA_EXTENSION_DEPTH, LANGUAGE_MODEL_ONLY=$LANGUAGE_MODEL_ONLY, or IMAGE_CONCURRENCY=$IMAGE_CONCURRENCY"

FLEET_CONCURRENCY=$((WORLD_SIZE * MAX_CONCURRENCY_PER_RANK))
case "$DP_EP_CP_PREFILL" in
  0|1) ;;
  *) fail "DP_EP_CP_PREFILL must be 0 or 1 (got '$DP_EP_CP_PREFILL')" ;;
esac
case "$DP_EP_CP_SHARDED_KV_DECODE" in
  0|1) ;;
  *) fail "DP_EP_CP_SHARDED_KV_DECODE must be 0 or 1 (got '$DP_EP_CP_SHARDED_KV_DECODE')" ;;
esac
if [ "$DP_EP_CP_PREFILL" = 1 ] && [ "$WORLD_SIZE" != 2 ] && [ "$WORLD_SIZE" != 4 ]; then
  fail "DP_EP_CP_PREFILL=1 requires 2 or 4 GPUs (got WORLD_SIZE=$WORLD_SIZE)"
fi
if [ "$DP_EP_CP_SHARDED_KV_DECODE" = 1 ]; then
  if [ "$WORLD_SIZE" != 2 ] && [ "$WORLD_SIZE" != 4 ]; then
    fail "DP_EP_CP_SHARDED_KV_DECODE=1 requires 2 or 4 GPUs (got WORLD_SIZE=$WORLD_SIZE)"
  fi
  if [ "$NARROW_MAX_FLEET_CONCURRENCY" -le 0 ]; then
    fail "DP_EP_CP_SHARDED_KV_DECODE=1 requires NARROW_MAX_FLEET_CONCURRENCY > 0"
  fi
fi
case "$ALLOW_LOW_DISK_DRY" in
  0|1) ;;
  *) fail "ALLOW_LOW_DISK_DRY must be 0 or 1 (got '$ALLOW_LOW_DISK_DRY')" ;;
esac
if [ -n "$MIN_FREE_GIB" ]; then
  case "$MIN_FREE_GIB" in
    *[!0-9]*) fail "MIN_FREE_GIB must be a non-negative integer (got '$MIN_FREE_GIB')" ;;
  esac
fi
CONCURRENCY_SUMMARY="${MAX_CONCURRENCY_PER_RANK}/rank · C${FLEET_CONCURRENCY} fleet (DP${WORLD_SIZE}-EP${WORLD_SIZE})"
WIDTH_TAG="c${FLEET_CONCURRENCY}"
if [ "$NARROW_MAX_FLEET_CONCURRENCY" -gt 0 ]; then
  WIDTH_TAG="${WIDTH_TAG}-n${NARROW_MAX_FLEET_CONCURRENCY}"
fi

STAMP=${EXPORT_STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
RUN=${RUN_DIR:-$OFF/dserve/$MODE-${WIDTH_TAG}-$STAMP}
STAGING=$RUN/staging
PREFIX=$RUN/prefix
CONFIG=${CONFIG_TOML:-$OFF/flare-${WIDTH_TAG}-$STAMP.toml}
PACKAGE=${PACKAGE:-$(dirname "$OFF")/package-dp${WORLD_SIZE}ep${WORLD_SIZE}-${WIDTH_TAG}-$STAMP}
OUT=${OUT:?set OUT to the receipt output directory}

# --- optional isolated warm-cache copy creation -----------------------------
prepare_core_copy() {
  local src=$1 dst=$2
  [ -d "$src" ] || fail "missing CORE_CACHE_SRC $src"
  [ ! -e "$dst" ] || fail "CORE_CACHE $dst already exists; unset PREPARE_CACHE_COPIES to reuse it"
  cp -al "$src" "$dst"
  # Break hardlinks on mutable metadata files so the source core cache stays untouched.
  while IFS= read -r -d '' meta; do
    cp --remove-destination "$meta" "$meta.copy"
    mv "$meta.copy" "$meta"
  done < <(find "$dst" -type f \( -path "$dst/refs/*" -o -name '*.json' -o -name '*.toml' -o -name '*.sqlite*' -o -name '*.txt' \) -print0)
}

if [ "$PREPARE_CACHE_COPIES" = 1 ]; then
  [ ! -e "$KERNEL_CACHE" ] || fail "KERNEL_CACHE $KERNEL_CACHE already exists; unset PREPARE_CACHE_COPIES to reuse it"
  [ -d "$KERNEL_CACHE_SRC" ] || fail "missing KERNEL_CACHE_SRC $KERNEL_CACHE_SRC"
  say "copying kernel cache (reflink=auto): $KERNEL_CACHE_SRC -> $KERNEL_CACHE"
  cp -a --reflink=auto "$KERNEL_CACHE_SRC" "$KERNEL_CACHE"
  say "copying core cache (hardlink blobs, re-copy metadata): $CORE_CACHE_SRC -> $CORE_CACHE"
  prepare_core_copy "$CORE_CACHE_SRC" "$CORE_CACHE"
fi

[ -x "$VENV/bin/python" ] || fail "missing venv $VENV (build with tools/export-kit/build_venv.sh; QUALIFICATION=1 for DEBUG_VENV)"

# --- argv + TOML generation -------------------------------------------------
ARGS=(
  "$MODE" "$EXPORT_MODEL"
  --gpus "$GPUS"
  --config "$CONFIG"
  --compile-workers "$COMPILE_WORKERS"
)
if [ "$DEBUG_SERVE" = 1 ]; then
  ARGS+=(--host 127.0.0.1 --port "$DEBUG_SERVE_PORT")
elif [ "$REUSE_WEIGHTS" = 1 ]; then
  ARGS+=(--reuse-weights)
fi
ARGS+=(
  --verbose
  --dp-ep
  --max-concurrency-per-rank "$MAX_CONCURRENCY_PER_RANK"
)
if [ "$NARROW_MAX_FLEET_CONCURRENCY" -gt 0 ]; then
  ARGS+=(--dp-ep-narrow-max-fleet-concurrency "$NARROW_MAX_FLEET_CONCURRENCY")
fi
ARGS+=(--speculative-schedule "$SPECULATIVE_SCHEDULE")
if [ "$PACKED_GRAMMAR_MASK" = 1 ]; then ARGS+=(--packed-grammar-mask); fi
ARGS+=(
  --mtp-draft-tokens "$MTP_DRAFT_TOKENS"
  --speculative-token-capacity "$SPECULATIVE_TOKEN_CAPACITY"
  --speculative-graph-budget "$SPECULATIVE_GRAPH_BUDGET"
  --ep-dispatch-codec "$EP_DISPATCH_CODEC"
  --ep-combine-codec "$EP_COMBINE_CODEC"
  --ep-expert-layout "$EP_EXPERT_LAYOUT"
  --ep-hetero-recv-tokens "$EP_HETERO_RECV_TOKENS"
  --mla-compute-mode "$MLA_COMPUTE_MODE"
)
if [ -n "$PREFILL_EP_DISPATCH_CODEC" ]; then ARGS+=(--prefill-ep-dispatch-codec "$PREFILL_EP_DISPATCH_CODEC"); fi
if [ -n "$PREFILL_EP_COMBINE_CODEC" ]; then ARGS+=(--prefill-ep-combine-codec "$PREFILL_EP_COMBINE_CODEC"); fi
if [ -n "$PREFILL_DMA_CODEC" ]; then ARGS+=(--prefill-dma-codec "$PREFILL_DMA_CODEC"); fi
if [ "$PACKED_PREFILL" = 1 ]; then ARGS+=(--packed-prefill); fi
if [ "$WIDE_PACKED_PREFILL" = 1 ]; then ARGS+=(--wide-packed-prefill); fi
if [ "$FULL_4K_PACKED_PREFILL" = 1 ]; then ARGS+=(--full-4k-packed-prefill); fi
if [ "$PREFILL_W4A4_MX" = 1 ]; then ARGS+=(--prefill-w4a4-mx); fi
if [ "$PREFILL_W4A4_MX_P1_ONLY" = 1 ]; then ARGS+=(--prefill-w4a4-mx-p1-only); fi
if [ "$DP_EP_PREFILL_TBO" = 1 ]; then ARGS+=(--dp-ep-prefill-tbo); fi
if [ "$DP_EP_VERIFY_TBO" = 1 ]; then ARGS+=(--dp-ep-verify-tbo); fi
if [ "$DP_EP_COEXEC_PREFILL" = 1 ]; then ARGS+=(--dp-ep-coexec-prefill); fi
if [ "$EP_SHADOW_EXPERTS" != 0 ]; then ARGS+=(--ep-shadow-experts "$EP_SHADOW_EXPERTS"); fi
if [ -n "$EP_SHADOW_LAYER_EXPERTS" ]; then ARGS+=(--ep-shadow-layer-experts "$EP_SHADOW_LAYER_EXPERTS"); fi
if [ -n "$EP_SHADOW_PROFILE" ]; then ARGS+=(--ep-shadow-profile "$EP_SHADOW_PROFILE"); fi
ARGS+=(--prefill-chunk-size "$PREFILL_CHUNK_SIZE")
if [ "$SPLIT_SPECULATIVE_DRAFTS" -gt 0 ]; then
  ARGS+=(--split-speculative-drafts "$SPLIT_SPECULATIVE_DRAFTS")
fi
if [ "$SA_EXTENSION_DEPTH" -gt 0 ]; then
  ARGS+=(--sa-extension-depth "$SA_EXTENSION_DEPTH")
fi
if [ "$INTERLEAVED_KV_PAGES" = 1 ]; then ARGS+=(--interleaved-kv-pages); fi
if [ "$LANGUAGE_MODEL_ONLY" = 1 ]; then ARGS+=(--language-model-only); fi
if [ -n "$IMAGE_CONCURRENCY" ]; then
  ARGS+=(--image-concurrency "$IMAGE_CONCURRENCY")
fi
if [ -n "$DRAFT_HEAD_QUANTIZATION" ]; then
  ARGS+=(--draft-head-quantization "$DRAFT_HEAD_QUANTIZATION")
fi
if [ "$DP_EP_CP_PREFILL" = 1 ]; then
  ARGS+=(--dp-ep-cp-prefill)
fi
if [ "$DP_EP_CP_SHARDED_KV_DECODE" = 1 ]; then
  ARGS+=(--dp-ep-cp-sharded-kv-decode)
fi

mkdir -p "$OUT" "$STAGING" "$PREFIX" "$RUN" "$(dirname "$CONFIG")"
cat > "$CONFIG" <<TOML
[preparation]
autotune_effort = "default"

[paths]
hub_cache = "$HUB_CACHE"
kernel_cache = "$KERNEL_CACHE"
core_cache = "$CORE_CACHE"
export_staging = "$STAGING"
prefix_cache = "$PREFIX"
TOML
ARGV_JSON=$OUT/$MODE-argv.json
python3 - "$ARGV_JSON" "${ARGS[@]}" <<'PY'
import json, sys
with open(sys.argv[1], "w") as fh:
    json.dump(sys.argv[2:], fh, indent=1)
    fh.write("\n")
PY

# --- CPU preflight: flags, clean env, pins, manifest, catalog + P5 forecast -
say "concurrency: $CONCURRENCY_SUMMARY · package=$PACKAGE"
say "preflight: pins, flags, manifest, off-card catalog dry-run + P5 cache forecast (no GPU)"
PF=(
  python3 "$KIT_DIR/preflight.py"
  --argv "$ARGV_JSON"
  --config "$CONFIG"
  --hub-cache "$HUB_CACHE"
  --run-dir "$RUN"
  --runtime "$RUNTIME_REPO" --runtime-src "$RUNTIME_SRC"
  --runtime-sha "$RUNTIME_SHA" --runtime-tree "$RUNTIME_TREE"
  --recipes "$RECIPES_REPO" --recipes-src "$RECIPES_SRC"
  --recipes-sha "$RECIPES_SHA" --recipes-tree "$RECIPES_TREE"
  --fi-sha "$FLASHINFER_SHA" --fi-tree "$FLASHINFER_TREE"
  --venv "$VENV"
  --expected-torch "$TORCH_VERSION"
  --kernel-cache-source "$KERNEL_CACHE_SRC"
  --core-cache-source "$CORE_CACHE_SRC"
  --p5-forecast-out "$OUT/p5-forecast.json"
)
if [ -d "$FLASHINFER_REPO" ]; then PF+=(--flashinfer "$FLASHINFER_REPO"); fi
if [ -d "$KERNEL_CACHE" ]; then PF+=(--kernel-cache "$KERNEL_CACHE"); fi
if [ -d "$CORE_CACHE" ]; then PF+=(--core-cache "$CORE_CACHE"); fi
if [ -f "$PUBLISHER_JSON" ]; then PF+=(--publisher-json "$PUBLISHER_JSON"); fi
if [ -n "$EXPECTED_FLEET_CONCURRENCY" ]; then
  PF+=(--expected-fleet-concurrency "$EXPECTED_FLEET_CONCURRENCY")
fi
if [ "$SKIP_P5_FORECAST" = 1 ]; then PF+=(--skip-p5-forecast); fi
if [ "$COLD_TUNING_STORE" = 1 ]; then PF+=(--allow-cold-tuning-store); fi
if [ -n "$P5_WORKERS" ]; then PF+=(--p5-workers "$P5_WORKERS"); fi
if [ -n "$SM_COUNT" ]; then PF+=(--sm-count "$SM_COUNT"); fi
if [ -n "$MAX_REMEASURE_OBLIGATIONS" ]; then
  PF+=(--max-remeasure-obligations "$MAX_REMEASURE_OBLIGATIONS")
fi
if [ -n "$MIN_REUSE_PCT" ]; then PF+=(--min-reuse-pct "$MIN_REUSE_PCT"); fi
if [ "$REUSE_WEIGHTS" = 1 ] && [ "$DEBUG_SERVE" != 1 ]; then
  PF+=(--reuse-weights)
  MODEL_KEY=$(printf '%s' "${EXPORT_MODEL%%@*}" | sed 's|/|%2F|g; s|%2F|_2F|g')
  SEED_REF=$(cat "$CORE_CACHE/refs/$MODEL_KEY" 2>/dev/null || true)
  SEED_CORE=$CORE_CACHE/models/$MODEL_KEY/$SEED_REF
  if [ -n "$FLARE_BIN" ] && [ -x "$FLARE_BIN" ] && [ -d "$SEED_CORE" ]; then
    PF+=(--seed-core "$SEED_CORE" --flare "$FLARE_BIN")
  fi
fi
if [ "$ALLOW_MISSING_NATIVE_VALIDATOR" = 1 ]; then PF+=(--allow-missing-native-validator); fi
for name in "${ALLOW_NAMES[@]}"; do PF+=(--allow-env "$name"); done

set +e
"${PF[@]}" > "$OUT/preflight.json" 2> "$OUT/preflight.err"
prc=$?
set -e
cat "$OUT/preflight.json"
if [ -s "$OUT/preflight.err" ]; then cat "$OUT/preflight.err" >&2; fi
[ "$prc" -eq 0 ] || fail "CPU preflight refused (rc $prc); no card taken"
python3 - "$OUT/preflight.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
fc = (data.get("detail") or {}).get("p5_cache_forecast")
if isinstance(fc, dict) and fc.get("ok"):
    ob = fc["obligations"]
    ca = fc["candidates"]
    mp = fc["modeled_p5"]
    print(
        f"p5 forecast: {ob['tunable']} tunable obligations -> "
        f"{ob['cached']} cached, {ob['restored_full']} restored_full, "
        f"{ob['restored_partial']} restored_partial, {ob['remeasure_cold']} remeasure_cold "
        f"({ob['zero_measurement']}/{ob['tunable']} zero-measurement = {ob['reuse_pct']}%, "
        f"{ob['will_measure']} will measure; "
        f"candidates: {ca['cached']} cached, {ca['restored']} restored, "
        f"{ca['digest_pending']} digest_pending, {ca['remeasure']} remeasure; "
        f"[MODELED] P5 ~{mp['estimated_p5_seconds']:.0f}s / {mp['estimated_p5_card_hours']:.3f} card-h)"
    )
    unb = (fc.get("diagnostics") or {}).get("unbackfilled_donors") or []
    if unb:
        names = [d["database"] if isinstance(d, dict) else str(d) for d in unb]
        print(f"p5 forecast WARNING: unbackfilled donor progress DBs: {', '.join(names)}", file=sys.stderr)
PY

# --- disk: predicted peak written under the caches (fresh weights + shadow experts + deployments + kernel cache) -
MIN_FREE_GIB_EXPLICIT=$MIN_FREE_GIB
DF_ARGS=(
  python3 "$KIT_DIR/disk_forecast.py" --core-cache-source "$CORE_CACHE_SRC" --model "$EXPORT_MODEL" --mode "$MODE"
  --reuse-weights "$REUSE_WEIGHTS" --shadow-experts "$EP_SHADOW_EXPERTS" --world "$WORLD_SIZE"
  --free-path "$WS" --reserve-gib "$DISK_RESERVE_GIB"
)
if [ -n "$EP_SHADOW_LAYER_EXPERTS" ]; then
  DF_ARGS+=(--shadow-layer-experts "$EP_SHADOW_LAYER_EXPERTS")
fi
if [ -n "$MIN_FREE_GIB_EXPLICIT" ]; then
  DF_ARGS+=(--min-free-gib "$MIN_FREE_GIB_EXPLICIT")
fi
rm -f "$OUT/disk-forecast.json"
DF_OUT=$("${DF_ARGS[@]}") || fail "disk forecast failed"
printf '%s\n' "$DF_OUT" > "$OUT/disk-forecast.json"
DF_SUMMARY=$(python3 - "$OUT/disk-forecast.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
parts = json.dumps(d["parts_gib"], separators=(",", ":"))
fits = "true" if d.get("fits") is True else "false"
forecast_min = d.get("forecast_min_free_gib", d["min_free_gib"])
print(f"{d['peak_gib']}\t{d['min_free_gib']}\t{forecast_min}\t{d['free_gib']}\t{fits}\t{parts}")
PY
) || fail "failed to parse $OUT/disk-forecast.json"
IFS=$'\t' read -r PEAK_GIB MIN_FREE_GIB FORECAST_MIN_FREE FREE_GIB DISK_FITS PARTS_GIB <<< "$DF_SUMMARY"
say "disk forecast: peak ${PEAK_GIB} GiB ${PARTS_GIB}; min free ${MIN_FREE_GIB} GiB; free now ${FREE_GIB} GiB under $WS (fits=${DISK_FITS})"
if [ "$DISK_FITS" != "true" ]; then
  if [ -n "$MIN_FREE_GIB_EXPLICIT" ]; then
    DISK_DETAIL="peak ${PEAK_GIB} GiB, explicit MIN_FREE_GIB=${MIN_FREE_GIB} GiB, forecast min free ${FORECAST_MIN_FREE} GiB"
  else
    DISK_DETAIL="peak ${PEAK_GIB} GiB, reserve ${DISK_RESERVE_GIB} GiB"
  fi
  if [ "${DRY:-0}" = 1 ] && [ "$ALLOW_LOW_DISK_DRY" = 1 ]; then
    say "WARNING: disk forecast does not fit under $WS: free ${FREE_GIB} GiB < min free ${MIN_FREE_GIB} GiB (${DISK_DETAIL}; continuing only because DRY=1 and ALLOW_LOW_DISK_DRY=1)" >&2
  else
    fail "disk forecast does not fit under $WS: free ${FREE_GIB} GiB < min free ${MIN_FREE_GIB} GiB (${DISK_DETAIL}; see $OUT/disk-forecast.json)"
  fi
fi

if [ "${DRY:-0}" = 1 ]; then
  say "DRY: $MODE argv (${#ARGS[@]} args) $ARGV_JSON, config=$CONFIG, out=$OUT"
  say "DRY: stop before card checks and $MODE"
  exit 0
fi

if [ "$DEBUG_SERVE" = 1 ]; then
  "$VENV/bin/python" -c 'import flare_heliopause, sys; sys.exit(0 if hasattr(flare_heliopause, "Server") else 1)' \
    || fail "$VENV Heliopause lacks the qualification build (no flare_heliopause.Server); build it with QUALIFICATION=1"
fi
[ -d "$KERNEL_CACHE/b12x/preparation" ] || fail "missing preparation dir under $KERNEL_CACHE"
[ -d "$CORE_CACHE" ] || fail "missing core cache copy $CORE_CACHE"

SUP=(
  python3 "$KIT_DIR/supervisor.py"
  --argv "$ARGV_JSON"
  --config "$CONFIG"
  --venv "$VENV"
  --run-dir "$RUN"
  --receipt-dir "$OUT"
  --kernel-cache "$KERNEL_CACHE"
  --core-cache "$CORE_CACHE"
  --kernel-cache-source "$KERNEL_CACHE_SRC"
  --core-cache-source "$CORE_CACHE_SRC"
  --loop-prefix "$LOOP_DIR/prefix"
  --xdg-cache-home "$OFF/xdg-cache"
  --preflight-json "$OUT/preflight.json"
  --expected-gpus "$WORLD_SIZE"
  --power-limit-w "$POWER_LIMIT_W"
  --min-free-gib "$MIN_FREE_GIB"
  --free-space-path "$WS"
  --stall-seconds "$STALL_SECONDS"
  --p5-cold-stop-seconds "$P5_COLD_STOP_SECONDS"
  --disk-low-gib "$DISK_LOW_GIB"
)
for name in "${ALLOW_NAMES[@]}"; do SUP+=(--keep-env "$name"); done
if [ "$DEBUG_SERVE" = 1 ]; then
  SUP+=(--debug-serve-hold-seconds "$DEBUG_SERVE_HOLD_SECONDS")
  if [ "$DEBUG_SERVE_SMOKE" = 1 ]; then SUP+=(--debug-serve-smoke); fi
fi
if [ "$SKIP_P5_FORECAST" = 1 ]; then SUP+=(--allow-no-p5-forecast); fi
if [ "${ECHO_LOG:-0}" = 1 ]; then SUP+=(--echo-log); fi

if [ "${PREFLIGHT_ONLY:-0}" = 1 ]; then
  exec "${SUP[@]}" --preflight-only
fi

if [ "$DEBUG_SERVE" = 1 ]; then
  [ "${DEBUG_SERVE_GO:-0}" = 1 ] || fail "DEBUG_SERVE_GO=1 not set; no debug-serve started"
  say "debug-serve start run=$RUN ($CONCURRENCY_SUMMARY, workers=$COMPILE_WORKERS, port=$DEBUG_SERVE_PORT)"
  set +e
  "${SUP[@]}"
  rc=$?
  set -e
  say "debug-serve rc=$rc (see $OUT/exit.json, $RUN/export.log)"
  exit "$rc"
fi
[ "${EXPORT_GO:-0}" = 1 ] || fail "EXPORT_GO=1 not set; no export started"

if [ "$DONTNEED" = 1 ]; then
  say "drop clean page cache under $CORE_CACHE and $KERNEL_CACHE"
  python3 - "$CORE_CACHE" "$KERNEL_CACHE" <<'PY'
import os, sys
for root in sys.argv[1:]:
    for base, _, files in os.walk(root):
        for name in files:
            path = os.path.join(base, name)
            try:
                fd = os.open(path, os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
            except OSError:
                pass
PY
fi

say "export start run=$RUN ($CONCURRENCY_SUMMARY, workers=$COMPILE_WORKERS, reuse=$REUSE_WEIGHTS)"
set +e
"${SUP[@]}"
rc=$?
set -e
say "export rc=$rc"
[ "$rc" -eq 0 ] || { say "stop: export failed; see $RUN/export.log"; exit "$rc"; }

if [ "$SKIP_PACK" = 1 ]; then
  say "SKIP_PACK=1: leaving exported entry in $CORE_CACHE"
  exit 0
fi

ENTRY=$(grep -a "Exported cache entry: " "$RUN/export.log" | tail -1 | sed 's/^.*Exported cache entry: //')
[ -f "$ENTRY/model.safetensors" ] || fail "no exported entry in log (ENTRY='$ENTRY')"
[ -n "$INSPECT_BIN" ] && [ -x "$INSPECT_BIN" ] || fail "set INSPECT_BIN to an executable ember binary to pack and verify (or SKIP_PACK=1)"

# --- hardlink pack + inspect gate -------------------------------------------
say "pack $ENTRY -> $PACKAGE"
mkdir -p "$PACKAGE"
cp -al "$ENTRY"/. "$PACKAGE"/
cp "$PUBLISHER_JSON" "$PACKAGE/publisher.json"
diff <(cd "$ENTRY" && find . -type f ! -name publisher.json -printf '%P %i %D\n' | sort) \
     <(cd "$PACKAGE" && find . -type f ! -name publisher.json -printf '%P %i %D\n' | sort) \
  > "$OUT/pack.inode.diff" || fail "pack is not inode-identical"
say "pack inode-identical ($(find "$PACKAGE" -type f | wc -l) files)"
"$INSPECT_BIN" inspect --json "$PACKAGE/model.safetensors" > "$OUT/inspect.json" 2> "$OUT/inspect.err" \
  || fail "ember inspect failed ($(tail -1 "$OUT/inspect.err"))"
if [ "$PACKED_GRAMMAR_MASK" = 1 ]; then
  jq -e '.execution.packed_tool_mask | .state == "declared" and .proposal_graphs > 0 and .verify_graphs > 0' \
    "$OUT/inspect.json" > /dev/null || fail "packed tool mask not declared"
fi
if [ "$EXPECTED_GRAPHS" -gt 0 ]; then
  jq -e --argjson n "$EXPECTED_GRAPHS" '.directory.graphs == $n' \
    "$OUT/inspect.json" > /dev/null || fail "package graph count != $EXPECTED_GRAPHS"
fi
if [ "$NARROW_MAX_FLEET_CONCURRENCY" -gt 0 ]; then
  jq -e '.narrow_catalog and (.narrow_catalog | length) > 0' \
    "$OUT/inspect.json" > /dev/null || fail "package carries no narrow catalog"
fi
say "pack gate: auditing all ranks/graphs for zero unmapped reservation args (CPU only)"
CUDA_VISIBLE_DEVICES="" python3 "$KIT_DIR/unmapped_args_gate.py" \
  "$PACKAGE" --json-out "$OUT/unmapped-args.json" \
  > "$OUT/unmapped-args.summary.json" 2> "$OUT/unmapped-args.err" \
  || fail "unmapped reservation args gate failed ($(head -3 "$OUT/unmapped-args.err" | tr '\n' '; '))"
say "pack gate ok: $(cat "$OUT/unmapped-args.summary.json")"
sha256sum "$ENTRY/model.safetensors" "$PACKAGE/model.safetensors" | tee "$OUT/carrier.sha256"
echo "$PACKAGE" > "$OUT/package.path"
say "done: package $PACKAGE ($CONCURRENCY_SUMMARY)"
