#!/bin/sh
# Deterministic CPU runner for the frozen five-model tool-calling corpus.
#
# Usage: run.sh [REPORT_JSON]
#
# The default report path is under target/ so a CI run does not dirty the tree.
# The runner executes the native parser fixtures, request admission, family
# selection and the generated 8 MiB boundary. It does not boot a model, run the
# official runtime, measure tokens or claim a served/differential/speed pass.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
root=$(CDPATH= cd -- "$here/../.." && pwd)
report=${1:-"$root/target/toolcall-conformance/report.json"}
case "$report" in
    /*) ;;
    *) report="$PWD/$report" ;;
esac
mkdir -p "$(dirname -- "$report")"
EMBER_TOOLCALL_REPORT=$report \
    cargo test --manifest-path "$root/Cargo.toml" -p ember-cli toolcall_conformance -- --nocapture
printf 'report: %s\n' "$report"
