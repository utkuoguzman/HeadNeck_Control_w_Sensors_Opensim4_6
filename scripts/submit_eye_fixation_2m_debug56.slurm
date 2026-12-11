#!/bin/bash
#SBATCH -J EYE_2M_BASE
#SBATCH -p debug
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=18
#SBATCH --time=01:30:00
#SBATCH -o /arf/scratch/uoguzman/HeadNeck_Control_w_Sensors_Opensim4_6/logs/slurm-EYE_2M_BASE-%j.out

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

SAMPLES="${EYE_SAMPLES:-all}"
OUT_JSON="${EYE_OUT_JSON:-logs/eye_fixation_2m_baseline_summary.json}"
TRACE_DIR="${EYE_TRACE_DIR:-results/eye_controller_baseline/traces}"
PERT_DUR="${EYE_PERT_DUR:-full}"
WORKERS="${SLURM_CPUS_PER_TASK:-18}"

echo "[TRUBA EYE 2M] samples=${SAMPLES} pert=${PERT_DUR} out=${OUT_JSON} started at $(date) on $(hostname) cpus=${WORKERS}"
python -u scripts/run_eye_fixation_2m_benchmarks.py --samples "${SAMPLES}" --workers "${WORKERS}" --acc 1e-4 --pert-dur "${PERT_DUR}" --trace-dir "${TRACE_DIR}" --out "${OUT_JSON}"
echo "[TRUBA EYE 2M] finished at $(date)"
