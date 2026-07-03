#!/bin/bash
#SBATCH --job-name=tsp_se_train
#SBATCH --output=logs/%j_%x.out
#SBATCH --error=logs/%j_%x.err
#SBATCH --partition=main
#SBATCH --mem=160G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16

# 1. Ensure required directories exist
mkdir -p ./model
mkdir -p ./logs
mkdir -p ./outputs

# 2. Environment Setup
# Note: Change miniconda3 to anaconda3 if that is what you use on your cluster
source ~/miniconda3/bin/activate linsatnet

# 3. Hardware/Environment Check
echo "Job: $SLURM_JOB_NAME"
echo "Executing: python run_train.py --task StartEnd"
echo "Node: $(hostname)"
echo "GPU Allocated: $CUDA_VISIBLE_DEVICES"

# Force CUDA to trigger an error if the driver isn't responsive
python -c "import torch; assert torch.cuda.is_available(), 'CUDA check failed before execution!'"

# 4. Run the TSP-SE training script
python run_train.py --task StartEnd