# Restarting seed 1618 on a 64² grid

Read the [scientific report](restart_validation_report.md) and [six-page diagnostic atlas](figures/diagnostics.pdf). The [experiment deck](input.toml) keeps the original forcing origin at zero. The public helper shifts it once, using the actual header time.

## Run offline evaluation

Run from the JathenAX repository root. On Torch the existing environment works with this checkout when the repository is first on `PYTHONPATH`. Run the calculations on a compute node. The first commands set up CPU float64 and a unique output directory.

```bash
cd /scratch/dbf233/JathenAX
export PYTHON="$PWD/build_info/venv-cuda12/bin/python"
export SGS_ROOT=/scratch/dbf233/SGS_SHARE/SGS_share_v1
v=validation/athenak_restart_64
module=validation.athenak_restart_64.evaluate
mkdir -p runs
out=$(mktemp -d "$PWD/runs/seed1618-XXXXXXXX")
"$v/cpu.sh" "$module" --times 21 22 --forecast-to 22 --output "$out/baseline"
"$v/cpu.sh" "$module" --model examples.sgs_model --times 21 22 \
    --forecast-to 22 --output "$out/example"
```

The first command scores a zero stress and runs the unclosed solver. The second uses the repository's constant-viscosity stand-in. Both commands were exercised. The example has no learned parameters. The forecast starts at the first label given to `--times` and stops at the actual time of `--forecast-to`. Label 22 means `22.00000307881121`.

For a frozen model, supply the importable module and the real checkpoint. The commands below use two environment variables because the student's artifacts were absent. Set `ADAPTER` and `CHECKPOINT` to the actual module name and checkpoint path. Add its module directory to `PYTHONPATH` if needed.

```bash
: "${ADAPTER:?Set ADAPTER to the trained model adapter module}"
: "${CHECKPOINT:?Set CHECKPOINT to the frozen weights path}"
"$v/cpu.sh" "$module" --model "$ADAPTER" --weights "$CHECKPOINT" \
    --times 21 22 --output "$out/offline"
"$v/cpu.sh" "$module" --model "$ADAPTER" --weights "$CHECKPOINT" \
    --times 21 --forecast-to 22 --output "$out/forecast"
```

The first model command evaluates predictions directly on saved DNS states with no integration. The second adds a forecast with fixed weights. For a full inventory, replace `--times 21 22` with `--times $(seq 21 45)`. Use only held-out labels or independent seeds for claims about generalization. This evaluator is specific to seed 1618. Avoid treating neighboring snapshots or two resolutions of a single snapshot as independent samples.

Each new output directory contains `offline.csv` with mean predictions, target means, maximum absolute, RMS and relative L2 errors and Pearson correlations for `tau_xx`, `tau_xy`, `tau_yy` and `pi`. A blank correlation denotes a constant field. `evaluation.json` records the run and any forecast errors. `forecast.npz` stores the initial and final conserved fields, coordinates and both physical times. A pre-existing output directory is refused.

The [adapter contract](../../examples/README.md) requires `load_weights(path)` and `predict_stress(weights, W)`. The predictor gets full periodic `[y,x,channel]` arrays of shape `(64,64,3)` containing density and Favre velocities in code units. It is responsible for training normalization, any batch or channel conversion, periodic padding and output denormalization. Return the positive density-weighted covariance, including any modeled trace, in momentum-flux units and order `xx, xy, yy`. Multiply a per-unit-mass covariance by density. The cell width is `1/64`. Verify the adapter against a known prediction before interpreting forecast skill. Learned stresses have no automatic extra timestep bound.

## Reproduce the validation

The source release and two Git object databases are needed for the full audit. The evaluation commands above require only the index, selected coarse NPZs, the JathenAX checkout and the model environment. On another Linux x86-64-v3 host with CMake and g++, use a Python 3.12 environment and supply the corresponding paths.

```bash
python3.12 -m venv .venv-validation
source .venv-validation/bin/activate
python -m pip install -e '.[analysis,test]' \
    jax==0.12.0.1 jaxlib==0.12.0.1 numpy==2.5.4 matplotlib==3.11.2 pytest==9.2.0
export PYTHON="$PWD/.venv-validation/bin/python"
export ATHENAK="$HOME/athenak"
export SGS_ROOT=/scratch/dbf233/SGS_SHARE/SGS_share_v1
bash validation/athenak_restart_64/run_cpu.sh
```

On this cluster, the following Slurm commands use the installed environment, CPU compiler container and H200 configuration. Submit from the repository root. The CPU wrapper reuses an existing reference binary or builds one on first use.

```bash
cd /scratch/dbf233/JathenAX
export PYTHON="$PWD/build_info/venv-cuda12/bin/python"
export SGS_ROOT=/scratch/dbf233/SGS_SHARE/SGS_share_v1
export ATHENAK="$HOME/athenak"
export TOOLCHAIN=/share/apps/images/run-nvhpc-26.5-cuda-12.9.bash
v=validation/athenak_restart_64
mkdir -p "$v/work"
job=$(sbatch --parsable -A torch_pr_499_general -c 12 --mem=32G -t 00:25:00 \
    -J restart64-cpu -o "$PWD/$v/work/all-%j.log" --wrap="bash $v/run_cpu.sh")
sbatch --dependency="afterok:$job" --kill-on-invalid-dep=yes "$v/h200.sh"
```

The [CPU wrapper](run_cpu.sh) lists the stages in order. To rerun an individual calculation, use the following commands in a compute allocation after setting the same variables. The build step expects an unused `work/source` path. To rebuild while retaining a previous run, move `work` to a fresh backup name first. Keep Python assertions enabled.

```bash
"$v/check_sources.sh" > "$v/results/source_checks.txt"
test -x "$v/work/build/src/athena" || "$v/build_reference.sh"
"$v/cpu.sh" pytest -q tests "$v"
for step in verify_coarsening run_reference verify_forcing test_restart \
            check_splitting verify_sgs run_comparison figures; do
    "$v/cpu.sh" "validation.athenak_restart_64.$step"
done
```

To exercise external weight loading with the stand-in, create a synthetic scalar fixture in the fresh output directory from the first block.

```bash
"$PYTHON" -c 'import numpy as np, sys; np.savez(sys.argv[1], nu=.001)' "$out/example.npz"
"$v/cpu.sh" "$module" --model examples.sgs_model --weights "$out/example.npz" \
    --times 21 22 --forecast-to 22 --output "$out/example-checkpoint"
```

To reproduce the pre-fix test failure without changing the checkout, run the new regression against the original commit in a temporary directory. This negative test is expected to fail on the recorded CPU backend.

```bash
before=$(mktemp -d)
git archive 1fa4f58 | tar -x -C "$before"
cp tests/test_restart_2d.py "$before/tests/"
(cd "$before" && JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu PYTHONPATH="$before" \
    "$PYTHON" -m pytest -q tests/test_restart_2d.py -k compiled)
```

## Evidence and intermediate files

| Question | Artifacts under `results/` |
|---|---|
| What data and settings were used? | `source_checks.txt`, `configuration.json`, `snapshots.csv` |
| Does an independent restriction agree? | `coarsening.csv`, `negative_coarsening.json` |
| Does the driving match? | `forcing.json`, `athenak_raw.csv`, `dns_history.csv`, `clock.csv`, `reset_by_update.csv` |
| What changed in the solver? | `regression_before.txt`, `tests.txt`, [regression](../../tests/test_restart_2d.py), [fix](../../jathenax/forcing.py) |
| What happened in each cycle? | `steps.csv`, `restart.json`, `split_middle.csv`, `split_near.csv`, `splitting.json`, `hardware.json` |
| How does the forecast compare? | `dns_comparison.csv`, `evolution.csv`, `spectra.csv` |
| Does the adapter work? | `sgs.json`, `offline_base.csv`, `offline_example.csv`, `forecast_base.json`, `forecast_example.json` |

Reproduction refreshes these results and figures. `work/` holds the ignored disposable source tree, executable, traces, arrays, logs and caches. The scripts never write under `SGS_ROOT` or in the original AthenaK checkout. The [instrumentation](instrument.py) only modifies a Git archive. It loads the verified one-block state, sets the cycle counter to 1 to enable active driving, and records the unmodified algorithm's results. RNG samples come from copies of the RNG state. No JathenAX coefficient enters AthenaK.
