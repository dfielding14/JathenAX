#!/usr/bin/env bash
# Run from the repository root. The optional build uses the pinned Git objects.
set -euo pipefail
v=validation/athenak_restart_64
mkdir -p "$v/work" "$v/results"
"$v/check_sources.sh" > "$v/results/source_checks.txt"
if [[ ! -x "$v/work/build/src/athena" ]]; then
    "$v/build_reference.sh"
fi
"$v/cpu.sh" pytest -q tests "$v" | tee "$v/results/tests.txt"
for step in verify_coarsening run_reference verify_forcing test_restart check_splitting \
            verify_sgs run_comparison figures; do
    echo "Running $step"
    "$v/cpu.sh" "validation.athenak_restart_64.$step"
done
trial=$(mktemp -d "$v/work/evaluation-XXXXXXXX")
for label in base example; do
    adapter=()
    if [[ $label == example ]]; then adapter=(--model examples.sgs_model); fi
    "$v/cpu.sh" validation.athenak_restart_64.evaluate --times 21 22 --forecast-to 22 \
        "${adapter[@]}" --output "$trial/$label"
    tr -d '\r' < "$trial/$label/offline.csv" > "$v/results/offline_$label.csv"
    cp "$trial/$label/evaluation.json" "$v/results/forecast_$label.json"
done
