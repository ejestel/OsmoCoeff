#!/bin/bash
# Run pure_water.py on one GPU. Submit FROM THE RUNS FOLDER; arguments are passed to pure_water.py:
#
#   sbatch --array=0-3 $REPO/Simulate/slurm/run_pure_water.sbatch -n PURE_WATER_TIP3P
#
# Uses run_dispatch.sbatch for the environment, checks and array handling; only the Python script differs.
#SBATCH --job-name=pure_water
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
export REPO SIM_SCRIPT=pure_water.py
exec bash "$REPO/Simulate/slurm/run_dispatch.sbatch" "$@"
