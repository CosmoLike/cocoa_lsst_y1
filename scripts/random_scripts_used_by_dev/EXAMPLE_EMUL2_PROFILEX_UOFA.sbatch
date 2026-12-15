#!/bin/bash

#SBATCH --job-name=LSST_Y1_PROFILE
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.err
#SBATCH --array=1
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --time=48:00:00
#SBATCH --partition=high_priority
#SBATCH --qos=user_qos_timeifler
#SBATCH --account=timeifler
#SBATCH --export=ALL

echo Running on host `hostname`
echo Time is `date`
echo Directory is `pwd`
echo Slurm job NAME is $SLURM_JOB_NAME
echo Slurm job ID is $SLURM_JOBID
echo Number of task is $SLURM_NTASKS
echo Number of cpus per task is $SLURM_CPUS_PER_TASK

# Activate Cocoa from Cocoa/ before submitting.
cd "${SLURM_SUBMIT_DIR:?}" || exit 1
if [ -z "${ROOTDIR:-}" ]; then
  sleep "$((5 + ${SLURM_ARRAY_TASK_ID:-0} * 25))" || exit 1
  if [ -z "${CONDA_PREFIX:-}" ]; then
    source ~/.bashrc || exit 1
    if [ -z "${ROOTDIR:-}" ]; then
      conda activate cocoa || exit 1
    fi
  fi
fi
if [ -n "${ROOTDIR:-}" ]; then
  source "${ROOTDIR:?}/installation_scripts/flags_derived.sh" --functions-only || exit 1
else
  source start_cocoa.sh || exit 1
fi


# Match the survey-only models and learned covariance to the profile case.
profile_case="${SLURM_ARRAY_TASK_ID:-1}"
case "$profile_case" in
  1) mcmc_case=1 ;; # Cosmic shear
  2) mcmc_case=3 ;; # 3x2pt
  3) mcmc_case=4 ;; # 3x2pt, w0waCDM
  *) printf "Choose LSST Y1 case 1, 2 or 3 (got %s).\n" "$profile_case" >&2; exit 1 ;;
esac
project="./projects/lsst_y1"
mcmc_prefix="EXAMPLE_EMUL2_MCMC${mcmc_case}"

export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_DYNAMIC=FALSE
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="${PYTHONPATH:-}"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export CLIK_PATH="${CLIK_PATH:-}" CLIK_DATA="${CLIK_DATA:-}" CLIK_PLUGIN="${CLIK_PLUGIN:-}"

unset OMPI_MCA_btl_tcp_if_include
"${CONDA_PREFIX}"/bin/mpirun -n "$SLURM_NTASKS" --oversubscribe \
  --mca pml ob1 --mca btl vader,tcp,self \
  --mca mpi_yield_when_idle 1 \
  --mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0 \
  -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x ROOTDIR \
  -x CLIK_PATH -x CLIK_DATA -x CLIK_PLUGIN \
  -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -x OMP_DYNAMIC \
  -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x VECLIB_MAXIMUM_THREADS \
  -x BLIS_NUM_THREADS -x NUMEXPR_NUM_THREADS \
  --bind-to core --report-bindings --rank-by slot --map-by "numa:pe=${OMP_NUM_THREADS}" \
  "${ROOTDIR}/.local/bin/python" -u \
    "$project/prof/EXAMPLE_EMUL2_PROFILE${profile_case}.py" \
    --input "$project/mcmc/$mcmc_prefix.yaml" \
    --fiducial "$project/EXAMPLE_EMUL2_EVALUATE${profile_case}.yaml" \
    --cov "$project/chains/$mcmc_prefix.covmat" \
    --outroot "${mcmc_prefix}_PROFILE" \
    --profile ns --factor 1 --nstw 200 --numpts 11 \
    --minfile "$project/chains/${mcmc_prefix}_MINIMIZE.json" \
    "$@"
