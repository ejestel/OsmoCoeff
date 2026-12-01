#!/bin/bash
# HP analysis on CPUs. Submit FROM THE RUNS FOLDER; arguments are passed to Analysis/HP_analysis/run_hp.py:
#
#   sbatch --partition=blanca-shirts,blanca --qos=preemptable \
#       $REPO/Analysis/slurm/run_hp_analysis.sbatch --folder HP_NaCl_TIP3P_144 --alphas 2 --record
#
# --record only takes effect for 2 alphas, so it can be used with the whole array.
#
# As a job array, the task id is the number of alpha terms (--array=1-3).
# A requeued job resumes from the bootstrap cache in its output folder.
#SBATCH --job-name=hp_analysis
#SBATCH --partition=blanca-shirts
#SBATCH --qos=blanca-shirts
#SBATCH --account=blanca-shirts
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=%x_%j.log

REPO="${REPO:-/scratch/alpine/$USER/OsmoCoeff}"

module load anaconda
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
# one thread per bootstrap worker process
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
conda activate "${OSMOCOEFF_ENV:-/projects/$USER/software/anaconda/env/polymerist-osmocoeff}" || exit 1

echo "job=$SLURM_JOB_ID restart=${SLURM_RESTART_COUNT:-0} host=$(hostname) cpus=${SLURM_CPUS_PER_TASK:-?} $(date -Iseconds)"
echo "runs folder: $PWD"
echo "arguments: $*"

if [ -n "${SLURM_ARRAY_TASK_ID:-}" ] && [[ " $* " != *" --alphas "* ]]; then
    set -- "$@" --alphas "$SLURM_ARRAY_TASK_ID"
fi

# exec: Slurm's signals reach Python directly
exec python -u "$REPO/Analysis/HP_analysis/run_hp.py" --runs "$PWD" "$@"
