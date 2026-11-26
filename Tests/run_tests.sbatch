#!/bin/bash
# Run the test suite on one GPU. Submit from the repository root:  sbatch Tests/run_tests.sbatch
#SBATCH --job-name=osmo_tests
#SBATCH --partition=blanca-shirts
#SBATCH --qos=blanca-shirts
#SBATCH --account=blanca-shirts
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=osmo_tests_%j.log

module load anaconda
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
conda activate "${OSMOCOEFF_ENV:-/projects/$USER/software/anaconda/env/polymerist-osmocoeff}" || exit 1

echo "job=$SLURM_JOB_ID host=$(hostname)"
python Setup/check_environment.py --require-gpu || exit 1
python -m pytest Tests -v -p no:cacheprovider -W ignore::DeprecationWarning --basetemp="${SLURM_SCRATCH:-/tmp/$USER}/osmo_tests_$SLURM_JOB_ID"
