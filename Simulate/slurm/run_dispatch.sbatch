#!/bin/bash
# Run osmotic_dispatch.py on one GPU. Submit FROM THE RUN FOLDER (the one holding structures/);
# everything after the script name is passed to osmotic_dispatch.py:
#
#   sbatch $REPO/Simulate/slurm/run_dispatch.sbatch -n NAME -s Na Cl ... --rep_index 0
#
# Preemptable nodes:
#   sbatch --partition=blanca --qos=preemptable $REPO/Simulate/slurm/run_dispatch.sbatch ...
#
# REPO and OSMOCOEFF_ENV can be set in the environment to use other locations.
#SBATCH --job-name=osmo
#SBATCH --partition=blanca-shirts
#SBATCH --qos=blanca-shirts
#SBATCH --account=blanca-shirts
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=%x_%j.log

REPO="${REPO:-/scratch/alpine/$USER/OsmoCoeff}"

module load anaconda
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
conda activate "${OSMOCOEFF_ENV:-/projects/$USER/software/anaconda/env/polymerist-osmocoeff}" || exit 1

echo "=================================================================="
echo "job=$SLURM_JOB_ID restart=${SLURM_RESTART_COUNT:-0} cluster=${SLURM_CLUSTER_NAME:-?} host=$(hostname) $(date -Iseconds)"
echo "SLURM_JOB_GPUS=${SLURM_JOB_GPUS-<unset>} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-<unset>}"
echo "run folder: $PWD"
echo "code: $REPO ($(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo 'commit unknown'))"
echo "arguments: $*"
nvidia-smi -L

# The job locks rely on squeue working from the compute node.
command -v squeue >/dev/null || echo "WARNING: squeue not found; locks of other jobs will count as 'unknown'"

python "$REPO/Setup/check_environment.py" --require-gpu || exit 1

# In a job array, the task id is the replicate index unless one was given.
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ] && [[ " $* " != *" --rep_index "* && " $* " != *" -rn "* ]]; then
    set -- "$@" --rep_index "$SLURM_ARRAY_TASK_ID"
    echo "array task: replicate $SLURM_ARRAY_TASK_ID"
fi

# exec: Slurm's signals reach Python directly
# SIM_SCRIPT is set only by run_pure_water.sbatch
exec python -u "$REPO/Simulate/${SIM_SCRIPT:-osmotic_dispatch.py}" "$@"
