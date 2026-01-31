# Don't Make LLMs Overthink: Mechanistic Interpretability for Code Generation

**CS 7643 Deep Learning - Fall 2024**  
Rajarshi Ghoshal, Salma E. Abdelhalim, Debadri Basak, Pratibha K. Arora  
Georgia Institute of Technology

## Overview

This repository contains code for our project investigating how prompting strategies affect internal representations in code generation LLMs. Our key finding: Chain-of-Thought (CoT) prompting degrades performance on base (non-instruction-tuned) models by 6.71% on HumanEval (p=0.02).

## Setup

### Requirements
- Python 3.8+
- CUDA-capable GPU with 14GB+ VRAM
- CUDA 12.1+

### Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

**Note:** The `requirements.txt` uses PyTorch with CUDA 12.1. If you have a different CUDA version, adjust the torch installation accordingly.

## Reproducing Results

### Phase A: Layer-wise Probing (Figure 1)

Identifies where prompt-type information emerges in the network (Layer 4).

```bash
python analysis/codellama_tomography.py
```

**Outputs:**
- `results/codellama/tomography.csv` - Probe accuracy per layer
- `checkpoints/probe_layer*.pt` - Trained probe weights

### Phase B: Direct vs CoT Baseline (Table 1, Figure 2)

Compares direct prompting vs Chain-of-Thought on all 164 HumanEval problems.

```bash
python analysis/compare_direct_vs_cot.py
```

**Outputs:**
- `results/codellama/generation.csv` - Per-problem results
- `results/codellama/disagreements.csv` - Problems where strategies differ

**Expected Results:**
- Direct prompting: 31.1% Pass@1
- CoT prompting: 24.4% Pass@1
- Statistical significance: p=0.022 (McNemar's test)

### Phase C: Probe-Guided Strategy Selection (Table 2, Figure 3)

Uses Layer 4 activations to dynamically select prompts.

```bash
python analysis/probe_strategy_selector.py
```

**Outputs:**
- `results/codellama/strategy_selection_*.csv` - Selected strategies per problem

**Expected Results:**
- Probe-guided selection: 34% Pass@1
- Improvement over direct: +4%
- Improvement over CoT: +12%

### Cross-Model Validation: Defects4C (Table 3, Figure 4)

Validates findings on bug repair with Gemma family models.

```bash
cd Codegemma
python generate_inst_based_model.py
python calculate_pass_k.py
```

**Expected Results:**
- Instruction-tuned models outperform base by 6x
- CodeGemma-7B-instruct achieves best performance (6.87% Pass@1)

### Generate Paper Figures

Reproduce all figures from the paper:

```bash
python generate_paper_plots.py
```

**Outputs in `paper_figures/`:**
- `fig1_tomography.pdf` - Emergence curve
- `fig2_baseline.pdf` - Direct vs CoT comparison
- `fig3_strategy_perf.pdf` - Strategy selection results
- `fig4_distribution.pdf` - Strategy distribution
- `fig5_calibration.pdf` - Entropy analysis

## Repository Structure

```
analysis/
├── codellama_tomography.py        # Phase A: Layer-wise probing
├── compare_direct_vs_cot.py       # Phase B: Baseline comparison
├── probe_strategy_selector.py     # Phase C: Strategy selection
├── codet5_tomography.py           # CodeT5 validation
├── self_refinement_optimizer.py   # Negative result: self-refinement
└── activation_evolutionary_optimizer.py  # Negative result: evolutionary optimization

models/
├── codellama/codellama.py         # CodeLlama wrapper with hooks
├── CodeT5/CodeT5.py               # CodeT5 wrapper
└── configs/                       # Model configurations

data_loader/
└── human_eval_python.py           # HumanEval dataset loader

metrics/
└── evaluator.py                   # Pass@k evaluation

Codegemma/
├── generate_inst_based_model.py   # Gemma experiments
└── calculate_pass_k.py            # Pass@k computation

checkpoints/                       # Pre-trained probes
results/                           # Experimental outputs
paper_figures/                     # Generated figures
```

## Key Files

**Model Wrappers:**
- `models/codellama/codellama.py` - Implements activation extraction at arbitrary layers
- `models/basemodel.py` - Abstract base class for all models

**Analysis Scripts:**
- `codellama_tomography.py` - Trains binary probes at each layer, plots emergence
- `compare_direct_vs_cot.py` - Runs HumanEval evaluation, computes statistical tests
- `probe_strategy_selector.py` - Implements dynamic strategy selection using probes

**Evaluation:**
- `metrics/evaluator.py` - Executes generated code against test cases safely

## Using Pre-trained Probes

The `checkpoints/` directory contains pre-trained probes. To use them:

```python
import torch
from models.codellama.codellama import CodeLlamaModel

# Load model and probe
model = CodeLlamaModel("codellama/CodeLlama-7b-hf")
probe = torch.load("checkpoints/probe_layer4_acc0.99.pt")

# Extract Layer 4 activations
activations = model.get_activations(code_string, layer=4)

# Predict strategy effectiveness
prediction = probe(activations)
```

## Runtime Estimates

On NVIDIA A100 GPU:

| Experiment | Time |
|-----------|------|
| Phase A (Probing) | ~5 minutes |
| Phase B (164 problems, per strategy) | ~2 hours |
| Phase C (Strategy selection) | ~30 minutes |
| Full reproduction | ~6 hours |

## Troubleshooting

**CUDA Out of Memory:**
- Ensure GPU has at least 14GB VRAM
- Try reducing batch size in config files

**Import Errors:**
- Verify environment activation: `source venv/bin/activate`
- Check CUDA availability: `python -c "import torch; print(torch.cuda.is_available())"`

**HumanEval Test Failures:**
- Evaluation requires exact string matching
- Check that generated code follows expected format (function definition only)

## Hardware Requirements

- **Minimum:** NVIDIA T4 GPU (16GB VRAM)
- **Recommended:** NVIDIA A100 GPU (40GB VRAM)
- **CPU:** 4+ cores
- **RAM:** 16GB+
- **Storage:** 50GB for models and checkpoints

## Notes

- All experiments use greedy decoding (temperature=0) for reproducibility
- Random seeds are fixed where applicable
- CodeLlama-7b base model is used (not instruction-tuned) for main experiments
- HumanEval problems 0-49 are used for probe training
- Problems 50-99 are held out for Phase C evaluation
- Problems 0-163 (all) are used for Phase B evaluation
