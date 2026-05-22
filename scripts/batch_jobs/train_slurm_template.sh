#!/bin/bash
#SBATCH --job-name=train_array       # Job name
#SBATCH --nodes=1                   # Number of nodes
#SBATCH --ntasks-per-node=1         # Number of tasks per node
#SBATCH --cpus-per-task=21           # CPU cores per task
#SBATCH --gpus-per-node=1           # GPUs per node
#SBATCH --mem=100g                  # Memory allocation
#SBATCH --partition=rleap_gpu_48gb  # Partition (queue) to use
#SBATCH --output=/work/rleap1/yannik.hesse/.tmp/plangolin2/out/%A_%a.txt  # Output log file
#SBATCH --time=12:00:00
#SBATCH --array=0-[MAX_INDEX]            # This will be replaced by Python

# Set up MPS directories
export CUDA_MPS_PIPE_DIRECTORY=/var/tmp/mps_$SLURM_JOB_ID/pipe
export CUDA_MPS_LOG_DIRECTORY=/var/tmp/mps_$SLURM_JOB_ID/log
mkdir -p $CUDA_MPS_PIPE_DIRECTORY
mkdir -p $CUDA_MPS_LOG_DIRECTORY

# Start MPS control daemon
nvidia-cuda-mps-control -d

# Wait for MPS to be ready
sleep 2

export TMPDIR=${SLURM_TMPDIR:-/var/tmp}/plangolin_ipc_${SLURM_JOB_ID}_$SLURM_ARRAY_TASK_ID
mkdir -p $TMPDIR


. /work/rleap1/yannik.hesse/.tmp/plangolin2/.venv/bin/activate
cd /work/rleap1/yannik.hesse/.tmp/plangolin2

# Increase the file descriptor limit
ulimit -n 65536

# Parameters array (to be replaced)
PARAMS_LIST=([PARAMS_LIST])

# Run the Python script with the parameter for this array task
python scripts/train.py ${PARAMS_LIST[$SLURM_ARRAY_TASK_ID]}

# Cleanup tmpdir
rm -rf $TMPDIR

# Stop MPS after job
echo quit | nvidia-cuda-mps-control
