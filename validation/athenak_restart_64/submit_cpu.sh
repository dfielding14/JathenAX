#!/usr/bin/env bash
set -euo pipefail
v=validation/athenak_restart_64
mkdir -p "$v/work"
sbatch -A torch_pr_499_general -c 4 --mem=12G -t 00:15:00 -J "r64-$1" -o "$PWD/$v/work/$1-%j.log" --wrap="$PWD/$v/cpu.sh validation.athenak_restart_64.$1"
