#!/bin/bash

#SBATCH --job-name=MC
#SBATCH --output=MC-%A_%a.out
#SBATCH -e MC-%A_%a.out.err
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --partition=long-40core-shared
#SBATCH --time=15:00:00

echo Running on host `hostname`
echo Time is `date`
echo Directory is `pwd`
echo Slurm job NAME is $SLURM_JOB_NAME
echo Slurm job ID is $SLURM_JOBID
echo Number of task is $SLURM_NTASKS
echo Number of cpus per task is $SLURM_CPUS_PER_TASK

cd "${SLURM_SUBMIT_DIR:?}" || exit 1
if [ -z "${ROOTDIR:-}" ]; then
  module purge > /dev/null 2>&1 || exit 1
  module load slurm || exit 1
  sleep "$((5 + ${SLURM_ARRAY_TASK_ID:-0} * 25))" || exit 1
  conda activate cocoa || exit 1
fi
if [ -n "${ROOTDIR:-}" ]; then
  source "${ROOTDIR:?}/installation_scripts/flags_derived.sh" --functions-only || exit 1
else
  source start_cocoa.sh || exit 1
fi

export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_NUM_THREADS=1
export OMP_DYNAMIC=FALSE
export OPENBLAS_NUM_THREADS=1 
export MKL_NUM_THREADS=1

"${CONDA_PREFIX}"/bin/mpirun -n ${SLURM_NTASKS} --oversubscribe \
  --mca pml ob1 --mca btl vader,tcp,self \
  --bind-to core:overload-allowed --report-bindings \
  --rank-by slot --map-by slot \
  cobaya-run ./projects/lsst_y1/mcmc/EXAMPLE_EMUL_MCMC${SLURM_ARRAY_TASK_ID}.yaml -r
