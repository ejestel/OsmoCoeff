#!/bin/bash
# FBP analysis on CPUs. Submit FROM THE RUNS FOLDER; arguments are passed to Analysis/FBP_analysis/run_fbp.py:
#
#   # one job per molality (task id = position in the sorted list of molalities; 0 = lowest):
#   sbatch --partition=blanca-shirts,blanca --qos=preemptable --array=0-7 \
#       $REPO/Analysis/slurm/run_fbp_analysis.sbatch --folder FBP_NaCl_TIP3P_144
#
#   # or everything in one job:
#   sbatch --partition=blanca-shirts,blanca --qos=preemptable \
#       $REPO/Analysis/slurm/run_fbp_analysis.sbatch --folder FBP_NaCl_TIP3P_144
#
# Add --no_profiles to skip the concentration profiles (much faster), --molalities 0.5 3.5 for only some.
# Results: <runs>/analysis/FBP/<folder>/<ktag>_<mi>m/. The job exits 1 if any molality failed or was skipped.
#SBATCH --job-name=fbp_analysis
#SBATCH --partition=blanca-shirts
#SBATCH --qos=blanca-shirts
#SBATCH --account=blanca-shirts
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=%x_%j.log

REPO="${REPO:-/scratch/alpine/$USER/OsmoCoeff}"

module load anaconda
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
conda activate "${OSMOCOEFF_ENV:-/projects/$USER/software/anaconda/env/polymerist-osmocoeff}" || exit 1

echo "job=$SLURM_JOB_ID array_task=${SLURM_ARRAY_TASK_ID:--} restart=${SLURM_RESTART_COUNT:-0} host=$(hostname) $(date -Iseconds)"
echo "runs folder: $PWD"
echo "arguments: $*"

# exec: Slurm's signals reach Python directly
exec python -u "$REPO/Analysis/FBP_analysis/run_fbp.py" --runs "$PWD" "$@"
