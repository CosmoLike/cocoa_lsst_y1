#!/bin/bash

#SBATCH --job-name=MCMC
#SBATCH --output=MCMC-%A-%a.out
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --ntasks-per-socket=4   # trying to reserve the socket that has 48 cores
#SBATCH --cpus-per-task=12      # trying to reserve the socket that has 48 cores
#SBATCH --time=72:00:00
#SBATCH --partition=high_priority
#SBATCH --qos=user_qos_timeifler
#SBATCH --account=timeifler


echo Running on host `hostname`
echo Time is `date`
echo Directory is `pwd`
echo Slurm job NAME is $SLURM_JOB_NAME
echo Slurm job ID is $SLURM_JOBID
echo Number of task is $SLURM_NTASKS
echo Number of cpus per task is $SLURM_CPUS_PER_TASK

cd "${SLURM_SUBMIT_DIR:?}" || exit 1
# conda and (.local) envs should be already loaded prior to submitting a slurm script
if [ -z "${ROOTDIR:-}" ]; then
  sleep "$((10 + ${SLURM_ARRAY_TASK_ID:-0} * 20))" || exit 1
  source ~/.bashrc || exit 1
  if [ -z "${ROOTDIR:-}" ]; then
    conda activate cocoa || exit 1
  fi
fi
if [ -n "${ROOTDIR:-}" ]; then
  source "${ROOTDIR:?}/installation_scripts/flags_derived.sh" --functions-only || exit 1
else
  source start_cocoa.sh || exit 1
fi

export OMP_PROC_BIND=close; export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; 
export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1
if [ -n "$SLURM_CPUS_PER_TASK" ]; then
  export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
else
  export OMP_NUM_THREADS=1
fi

"${CONDA_PREFIX}"/bin/mpirun -n ${SLURM_NTASKS} --oversubscribe --oversubscribe \
  --mca pml ob1 --mca btl vader,tcp,self \
  --bind-to core:overload-allowed --report-bindings \
  --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
  cobaya-run ./projects/lsst_y1/mcmc/EXAMPLE_MCMC${SLURM_ARRAY_TASK_ID}.yaml -r
