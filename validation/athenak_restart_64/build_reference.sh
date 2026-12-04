#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ath=${ATHENAK:-$HOME/athenak}
rev=85abcbbef3e117ad6179f8b7b8f99c7a6ef99daf
kok=08ceff92bcf3a828844480bc1e6137eb74028517
mkdir -p work
mkdir work/source
git -C "$ath" archive "$rev" | tar -x -C work/source
git -C "$ath/kokkos" archive "$kok" | tar -x -C work/source/kokkos
cp ../athenak_forcing_trace.hpp work/source/src/srcterms/
python3 instrument.py work/source
runner=()
if [[ -n ${TOOLCHAIN:-} ]]; then runner=("$TOOLCHAIN"); fi
"${runner[@]}" cmake -S work/source -B work/build -DCMAKE_BUILD_TYPE=Release \
  -DPROBLEM=turb -DAthena_SINGLE_PRECISION=OFF -DCMAKE_CXX_COMPILER=g++ \
  -DCMAKE_CXX_FLAGS_RELEASE="-O2 -march=x86-64-v3 -ffp-contract=fast -DNDEBUG"
"${runner[@]}" cmake --build work/build --parallel "${SLURM_CPUS_PER_TASK:-4}"
