#!/bin/bash
#SBATCH -J codellama_steering
#SBATCH --account=coc             # Use your class account
#SBATCH --partition=coc-gpu       # Use the GPU partition
#SBATCH --qos=coc-ice             # Use the student QOS
#SBATCH -N 1
#SBATCH --gres=gpu:1              # Request 1 GPU
#SBATCH --mem-per-gpu=32G         # Request 32GB VRAM
#SBATCH -t 04:00:00               # 4 Hours time limit
#SBATCH -o logs/codellama_%j.out  # Save logs to logs/ folder
#SBATCH -e logs/codellama_%j.err  # Save errors to logs/ folder

# --- 1. SETUP STORAGE (CRITICAL) ---
# Force HuggingFace to use your 300GB scratch drive
export HF_HOME="/home/hice1/$USER/scratch/huggingface"
export TORCH_HOME="/home/hice1/$USER/scratch/torch"
mkdir -p "$HF_HOME" "$TORCH_HOME" "logs" "results"

echo ">>> Job ID: $SLURM_JOB_ID"
echo ">>> Node: $SLURMD_NODENAME"
echo ">>> Cache Dir: $HF_HOME"

# --- 2. ACTIVATE ENVIRONMENT ---
module load anaconda3/2022.05.0.1
# The robust way to initialize conda in a script
CONDA_BASE=$(conda info --base)
source "$CONDA_BASE/etc/profile.d/conda.sh"

# Point to your scratch environment
ENV_PATH="/home/hice1/$USER/scratch/codellama_env"
conda activate "$ENV_PATH"

# --- 3. DIAGNOSTICS ---
echo ">>> Environment Check:"
which python
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()} | Device: {torch.cuda.get_device_name(0)}')"

# --- 4. RUN ANALYSIS ---
echo ">>> Starting CodeLlama Steering & Evaluation..."
# Unbuffered output (-u) ensures logs update in real-time
python -u analysis/codellama_steering.py

echo ">>> Job Finished."