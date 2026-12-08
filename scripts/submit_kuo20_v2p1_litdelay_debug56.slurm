#!/bin/bash
#SBATCH -J HN20_V2P1_LD
#SBATCH -p debug
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=56
#SBATCH --time=03:55:00
#SBATCH -o /arf/scratch/uoguzman/HeadNeck_Control_w_Sensors_Opensim4_6/logs/slurm-HN20_V2P1_LITDELAY-%j.out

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
export KUO20_MODEL_PATH="/arf/scratch/uoguzman/HeadNeck_Control_w_Sensors_Opensim4_6/osim_files/HYOID_HeadNeckNeural_Model_Kuo20DOF_v2p1.osim"

STEP="${SUB2800_STEP:-ab}"
GENS="${SUB2800_GENS:-7}"
EXTRA_ARGS=""
if [ "${SUB2800_RESET_ES:-0}" = "1" ]; then
    EXTRA_ARGS="--reset-es"
fi

SEED_PATH="logs/kuo20_v2p1_local_sanity_champion.json"
if [ ! -f "${SEED_PATH}" ]; then
    SEED_PATH="logs/kuo20_v2_litdelay_5axis_sub2800_champion.json"
fi

COMMON_ARGS="--model-path ${KUO20_MODEL_PATH} --v2-tracts --lit-delays --seed-json ${SEED_PATH} --state-out logs/kuo20_v2p1_litdelay_5axis_opt_state.json --champ-out logs/kuo20_v2p1_litdelay_5axis_sub2800_champion.json --es-ckpt logs/sub2800_v2p1_litdelay_joint_es.pkl"

echo "[TRUBA V2P1 LITDELAY DEBUG56] step=${STEP} gens=${GENS} seed=${SEED_PATH} started at $(date) on $(hostname) cpus=${SLURM_CPUS_PER_TASK}"

verify_plugin() {
    if [ ! -f libosimHeadNeckNeural.so ] || [ HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp -nt libosimHeadNeckNeural.so ] || [ HeadNeckNeuralController_plugin/HeadNeckNeuralController.h -nt libosimHeadNeckNeural.so ]; then
        echo "[BUILD] Rebuilding libosimHeadNeckNeural.so safely..."
        cmake --build HeadNeckNeuralController_plugin/build -j 8
        cp -f HeadNeckNeuralController_plugin/build/libosimHeadNeckNeural.so libosimHeadNeckNeural.so.new
        mv -f libosimHeadNeckNeural.so.new libosimHeadNeckNeural.so
    else
        echo "[BUILD] libosimHeadNeckNeural.so is up-to-date."
    fi
    python -c "import opensim as o; from util.cmaes_worker_p22 import ensure_libraries_loaded; ensure_libraries_loaded(); m=o.Model('${KUO20_MODEL_PATH}'); c=next(m.getControllerSet().get(i) for i in range(m.getControllerSet().getSize()) if 'HeadNeckNeuralController' in m.getControllerSet().get(i).getConcreteClassName()); mu=o.Millard2012EquilibriumMuscle.safeDownCast(m.getMuscles().get('stern_mast_L')); assert c.hasProperty('tau_emd_s') and c.hasProperty('alpha_lead_motor'); assert abs(mu.getFiberDamping()-0.01)<1e-6 and abs(mu.getForceVelocityCurve().calcDerivative(0.0,1)-2.1)<1e-3; print('[BUILD] Verified v2p1 plant (fd=0.01, iso=2.1) & tau_emd_s/alpha_lead properties')"
}

case "${STEP}" in
    build)
        verify_plugin
        ;;
    ab)
        verify_plugin
        export KUO20_INTEGRATOR_ACC="${SUB2800_ACC:-1e-3}"
        export KUO20_INTEGRATOR_DTMAX="${SUB2800_DTMAX:-0.001}"
        echo "[TRUBA V2P1 LITDELAY DEBUG56] Integrator: SemiExplicitEuler2 acc=${KUO20_INTEGRATOR_ACC} dt_max=${KUO20_INTEGRATOR_DTMAX}"
        python -u scripts/optimize_5axis_bode_local.py ${COMMON_ARGS} --phase sub2800_ab --workers 56
        ;;
    joint)
        export KUO20_INTEGRATOR_ACC="${SUB2800_ACC:-1e-3}"
        export KUO20_INTEGRATOR_DTMAX="${SUB2800_DTMAX:-0.001}"
        echo "[TRUBA V2P1 LITDELAY DEBUG56] Integrator: SemiExplicitEuler2 acc=${KUO20_INTEGRATOR_ACC} dt_max=${KUO20_INTEGRATOR_DTMAX}"
        python -u scripts/optimize_5axis_bode_local.py ${COMMON_ARGS} --phase sub2800_joint --workers 56 --gens "${GENS}" ${EXTRA_ARGS}
        ;;
    final)
        export KUO20_INTEGRATOR_ACC="1e-4"
        export KUO20_INTEGRATOR_DTMAX="0.001"
        echo "[TRUBA V2P1 LITDELAY DEBUG56] Integrator (strict final): SemiExplicitEuler2 acc=${KUO20_INTEGRATOR_ACC} dt_max=${KUO20_INTEGRATOR_DTMAX}"
        python -u scripts/optimize_5axis_bode_local.py ${COMMON_ARGS} --phase sub2800_final --workers 56
        echo "[TRUBA V2P1 LITDELAY DEBUG56] Exporting clean .mot files & 5x4 Bode/FFT plot..."
        python -u scripts/export_and_plot_5axis_clean_kuo20.py --model-path "${KUO20_MODEL_PATH}" --champion logs/kuo20_v2p1_litdelay_5axis_sub2800_champion.json --mot-prefix kuo20_v2p1_litdelay_clean --plot-name kuo20_v2p1_litdelay_5axis_sub2800_clean_bode.png
        echo "[TRUBA V2P1 LITDELAY DEBUG56] Running Layer 9 sensory reweighting unit test..."
        python -u unit_tests/test_layer9_sensory_reweighting.py --model-path "${KUO20_MODEL_PATH}" --champion logs/kuo20_v2p1_litdelay_5axis_sub2800_champion.json --out-json logs/layer9_sensory_reweighting_v2p1_litdelay.json --workers 9
        ;;
    *)
        echo "[ERROR] Unknown SUB2800_STEP=${STEP}"
        exit 2
        ;;
esac

echo "[TRUBA V2P1 LITDELAY DEBUG56] step=${STEP} DONE at $(date)"
