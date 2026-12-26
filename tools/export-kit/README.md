# Export kit

Operational tools for the fork-main DeepSeek V4.1 Flash export and debug-serve runs
(#2479). The core kit (`run.sh`, `build_venv.sh`, `preflight.py`, `supervisor.py`,
`catalog_dryrun.py`, `p5_cache_forecast.py`, `pins.env`) drives the venvs, preflight,
supervisor and package pack. The scripts below wrap that kit for off-card gates, the
prep chain, and post-export checks. Missing paths fail with a usage message; set
`KIT` only when the kit is not this directory.

## Core kit

- `run.sh` — preflight plus supervised export or debug-serve: `WS=... OFF=... LOOP_DIR=... HUB_CACHE=... OUT=... DRY=1 bash run.sh` (refuses with exit 2 if disk forecast `fits=false` unless `ALLOW_LOW_DISK_DRY=1`); then `EXPORT_GO=1 bash run.sh` or `DEBUG_SERVE=1 DEBUG_SERVE_GO=1 bash run.sh`.
- `build_venv.sh` — build the pinned export venv: `OFF=... LOOP_DIR=... WORK_DIR=... PYTHON_BIN=... bash build_venv.sh`. Set `QUALIFICATION=1` for the debug-serve venv.
- `disk_forecast.py` — forecast peak disk use before launching an export or debug-serve: `python3 disk_forecast.py --core-cache-source <dir> --model <repo[@rev]> --free-path <dir> [--mode export|debug-serve] [--reuse-weights 0|1] [--shadow-experts K] [--shadow-layer-experts PRESET|CSV] [--min-free-gib G]`.
- `watch_export.sh` — read-only heartbeat and alert watcher for one supervised run; it exits when `exit.json` appears: `bash watch_export.sh <run-dir> <receipt-dir>`.
- `p4_compile_check.py` — off-card P4 compile sweep that collects every failure: `<venv>/bin/python p4_compile_check.py --argv <argv.json> --out <dir> [--kernel-cache <dir>] [--compile-cache-dir <dir>] [--triton-cache-dir <dir>]`.

## Off-card gates and checks

- `manifest_check.py` — off-card helios manifest validation of the speculation catalog, listing every refusal: `<venv>/bin/python manifest_check.py --argv <argv.json> [--kit <kit dir>] [--out <json>]`.
- `unbacked_scan.py` — AST scan for the `unbacked_sources` negative-store and branch failure class: `python3 unbacked_scan.py <root>...`.
- `classify.py` — classify package graph names with the Ember recognizer rules: `python3 classify.py graphs-json.out [inspect-all-json.out]`.

## Prep chain

- `repin.sh` — pin recipes, flashinfer and runtime commits and write the pins env: `PREP_DIR=... LOOP_DIR=... bash repin.sh [recipes-commit flashinfer-commit]`.
- `build-venvs.sh` — build export and/or debug-serve venvs from the prep pins and check origin/main: `PREP_DIR=... OFF=... LOOP_DIR=... WORK=... PYTHON_BIN=... bash build-venvs.sh`.
- `prep.sh` — run `dry`, `debug` or `export` through the kit with the row-8 flags: `[NOSA=1] [SAEXT0=1] PREP_DIR=... bash prep.sh dry|debug|export`.
- `prep.env.example` — example run env sourced by `prep.sh`; copy to `$PREP_DIR/prep.env` or set `PREP_ENV`.

## Repository prep and post-export

- `pr-check.sh` — fetch a recipes PR head (optional runtime PR), build venvs, run the off-card manifest gate, then debug-serve only: `PREP_DIR=... OFF=... LOOP_DIR=... WORK=... ARGV_TEMPLATE=... bash pr-check.sh <pr> [sha]`.
- `pr-export.sh` — chain the export after a passing `pr-check.sh` run (or `GATE=none` on an explicit GO): `PREP_DIR=... OFF=... LOOP_DIR=... bash pr-export.sh <pid|-> <env-file> <variant> [runtime-src]`.
- `post-export-check.sh` — run `ember-check.sh` and `classify.py` over the exported package; the third argument is the file you redirected `pr-export.sh` output to: `WORK=... PKG=... EMBER_CHECK=... EMBERS="tag=/path/ember ..." bash post-export-check.sh <pid|-> <variant> <pr-export-output-file>`.

## Diagnostics

- `p4check.sh` — off-card P4 compile sweep against reflink copies of the compile caches: `VE=... KC=... SCRATCH=... ARGV=... OUT=... LOOP_DIR=... bash p4check.sh [extra args]`.
- `sweep-fi.sh` — full off-card P4 sweep for a flashinfer commit (repin, venv, `p4check.sh`): `PREP_DIR=... OFF=... LOOP_DIR=... WORK=... ARGV=... bash sweep-fi.sh <fi-commit> <label>`.
- `newest-check.sh` — catalog check with P5 forecast through compile on a recipes/flashinfer pair, then repin back: `PREP_DIR=... OFF=... LOOP_DIR=... WORK=... bash newest-check.sh <recipes-sha> <fi-sha>`.
- `measure-before-tuning.sh` — boot debug-serve up to the "before tuning" memory line and stop it: `PREP_DIR=... bash measure-before-tuning.sh <variant> <ep-shadow-experts>`.
- `bisect_catalog.py` — catalog-only first-parent merge bisect using the same argv: `PREP_DIR=... OFF=... LOOP_DIR=... WORK=... python3 bisect_catalog.py fi|recipes`.
- `argv-variants.py` — validate draft-depth/sa-extension argv variants against `validate_export_argv`: `<venv>/bin/python argv-variants.py <argv.json>`.
- `diff_cands.py` — diff moe.decode candidate catalogs between a ledger extract and forecast dumps: `python3 diff_cands.py OLD.json NEW.json [NEW2.json ...]`.
