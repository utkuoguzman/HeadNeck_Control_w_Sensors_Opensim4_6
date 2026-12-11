#!/bin/bash
#SBATCH -J EYE_CMAES
#SBATCH -p debug
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=36
#SBATCH --time=03:55:00
#SBATCH -o /arf/scratch/uoguzman/HeadNeck_Control_w_Sensors_Opensim4_6/logs/slurm-EYE_CMAES-%j.out

set -e
source /arf/scratch/uoguzman/miniforge3/etc/profile.d/conda.sh
conda activate opensim_env
cd /arf/scratch/uoguzman/HeadNeck_Control_w_Sensors_Opensim4_6
export PYTHONPATH=.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export SIMBODY_NUM_THREADS=1
export SIMB_NUM_THREADS=1

POPSIZE="${EYE_POPSIZE:-6}"
MAX_GENS="${EYE_MAX_GENS:-40}"
SIGMA0="${EYE_SIGMA0:-0.22}"
ACC="${EYE_ACC:-5e-4}"
PERT_DUR="${EYE_PERT_DUR:-fast}"
SEED_SAMPLE="${EYE_SEED_SAMPLE:-Sample_4}"
SEED_JSON="${EYE_SEED_JSON:-}"
RUN_PREFIX="${EYE_RUN_PREFIX:-eye_6mode_cmaes}"
RESUME_FLAG="${EYE_RESUME:-}"
WORKERS="${SLURM_CPUS_PER_TASK:-36}"

SEED_ARG=""
if [ -n "${SEED_JSON}" ]; then
  SEED_ARG="--seed-json ${SEED_JSON}"
fi

echo "[TRUBA EYE 26D CMA-ES] popsize=${POPSIZE} gens=${MAX_GENS} acc=${ACC} pert=${PERT_DUR} prefix=${RUN_PREFIX} workers=${WORKERS} started at $(date) on $(hostname)"
python -u scripts/optimize_eye_6mode_cmaes.py \
  --popsize "${POPSIZE}" \
  --max-gens "${MAX_GENS}" \
  --sigma0 "${SIGMA0}" \
  --acc "${ACC}" \
  --pert-dur "${PERT_DUR}" \
  --seed-sample "${SEED_SAMPLE}" \
  ${SEED_ARG} \
  --run-prefix "${RUN_PREFIX}" \
  --workers "${WORKERS}" \
  ${RESUME_FLAG}
echo "[TRUBA EYE 26D CMA-ES] finished at $(date)"
