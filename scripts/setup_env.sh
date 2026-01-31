#!/bin/bash

# --- 1. DYNAMIC PATH RESOLUTION ---
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
REQ_FILE="$SCRIPT_DIR/../requirements.txt"

# --- CONFIG ---
ENV_NAME="codellama_env"
# Detect if running on PACE (Scratch) or Local
if [ -d "/home/hice1/$USER/scratch" ]; then
    SCRATCH_DIR="/home/hice1/$USER/scratch"
elif [ -d "$HOME/scratch" ]; then
    SCRATCH_DIR="$HOME/scratch"
else
    echo "!!! CRITICAL ERROR: Scratch directory not found!"
    echo "Please ensure you have a folder at ~/scratch or /home/hice1/$USER/scratch"
    exit 1
fi
ENV_PATH="$SCRATCH_DIR/$ENV_NAME"

# Force Cache (Only useful on Cluster)
export HF_HOME="$SCRATCH_DIR/huggingface"
export TORCH_HOME="$SCRATCH_DIR/torch"
mkdir -p "$HF_HOME" "$TORCH_HOME"

echo ">>> Setting up environment in: $ENV_PATH"

# --- 2. SETUP CONDA ---
# Only load module if on PACE
if command -v module &> /dev/null; then
    module load anaconda3/2022.05.0.1
fi
eval "$(conda shell.bash hook)"

# --- 3. CREATE/UPDATE ENV ---
if [ ! -d "$ENV_PATH" ]; then
    echo ">>> Creating new environment..."
    conda create --prefix "$ENV_PATH" python=3.10 -y
fi

echo ">>> Activating..."
conda activate "$ENV_PATH"

# --- 4. INSTALL REQUIREMENTS ---
if [ -f "$REQ_FILE" ]; then
    echo ">>> Installing dependencies..."
    "$ENV_PATH/bin/pip" install -r "$REQ_FILE"
else
    echo "!!! ERROR: requirements.txt not found at $REQ_FILE"
    exit 1
fi

echo ">>> Setup Complete!"