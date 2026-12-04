#!/usr/bin/env bash
#SBATCH --job-name=r64-h200
#SBATCH --account=torch_pr_499_general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --constraint=h200
#SBATCH --gres=gpu:1
#SBATCH --time=00:09:00
#SBATCH --comment=preemption=yes;preemption_partitions_only=yes;requeue=false
#SBATCH --no-requeue
#SBATCH --output=validation/athenak_restart_64/work/h200-%j.log
set -euo pipefail
unset LD_LIBRARY_PATH PYTHONPATH PYTHONHOME
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
srun --mpi=none --ntasks=1 --gpu-bind=single:1 "${PYTHON:-python}" -u -m validation.athenak_restart_64.hardware
