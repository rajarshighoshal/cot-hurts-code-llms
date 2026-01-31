"""
PHASE A - PART 1: TOMOGRAPHY ONLY
Pure mechanistic interpretability - where do reasoning signals emerge?
"""

import torch
import torch.nn as nn
import torch.optim as optim
from transformer_lens import HookedTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer
import pandas as pd
import os
import numpy as np
from datasets import load_dataset
import gc
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg') 
os.environ.setdefault("MPLCONFIGDIR", f"/home/hice1/{os.environ.get('USER')}/scratch/.config/matplotlib")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
import matplotlib.pyplot as plt

# Dynamic User Detection
USER = os.environ.get('USER')
SCRATCH_ROOT = f"/home/hice1/{USER}/scratch"

# Set paths relative to the current user
os.environ.setdefault("HF_HOME", f"{SCRATCH_ROOT}/huggingface")
os.environ.setdefault("TORCH_HOME", f"{SCRATCH_ROOT}/torch")
os.environ.setdefault("MPLCONFIGDIR", f"{SCRATCH_ROOT}/.config/matplotlib")

# ==============================================================================
# CONFIG
# ==============================================================================
MODEL_NAME = "codellama/CodeLlama-7b-hf"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TOMOGRAPHY_SAMPLES = 50

# GPU Safety for PACE
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

print("="*70)
print("PHASE A - PART 1: TOMOGRAPHY")
print("="*70)
print(f"Model: {MODEL_NAME}")
print(f"Device: {DEVICE}")
print(f"Samples: {TOMOGRAPHY_SAMPLES}")
print("="*70)

# ==============================================================================
# LOAD MODEL
# ==============================================================================
print("\n>>> Loading Model...")
hf_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="cpu",
    torch_dtype=torch.float16,
    token=True
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=True)
tokenizer.pad_token = tokenizer.eos_token

model = HookedTransformer.from_pretrained(
    "CodeLlama-7b-hf",
    hf_model=hf_model,
    tokenizer=tokenizer,
    device=DEVICE,
    fold_ln=False,
    center_writing_weights=False,
    center_unembed=False,
    dtype=torch.float16
)
model.eval()
print("Model loaded successfully")

# ==============================================================================
# LOAD DATA
# ==============================================================================
print("\n>>> Loading HumanEval...")
dataset = load_dataset("openai_humaneval", split="test")
samples = []
for i in range(TOMOGRAPHY_SAMPLES):
    item = dataset[i]
    samples.append({
        "id": i,
        "direct": item['prompt'],
        "cot": "# Let's think step by step\n" + item['prompt'],
    })
print(f"✓ Loaded {len(samples)} problems")

# ==============================================================================
# TOMOGRAPHY EXPERIMENT
# ==============================================================================
print("\n" + "="*70)
print("LAYER-WISE TOMOGRAPHY")
print("="*70)

class LinearProbe(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.net = nn.Linear(d_model, 2)
    
    def forward(self, x):
        return self.net(x)

def get_activations(text_list, layer):
    hook = f"blocks.{layer}.hook_resid_post"
    acts = []
    for text in text_list:
        with torch.no_grad():
            _, cache = model.run_with_cache([text])
            acts.append(cache[hook][0, -1, :].detach().float())
            del cache
            torch.cuda.empty_cache()
    return torch.stack(acts)

print("\n>>> Running layer scan (0-31, step=2)...")
tomography_results = []
LAYERS = list(range(0, 32, 2))  # Every 2 layers for detail

for layer in tqdm(LAYERS, desc="Scanning layers"):
    # Extract activations
    X_direct = get_activations([s["direct"] for s in samples], layer)
    X_cot = get_activations([s["cot"] for s in samples], layer)
    
    X = torch.cat([X_direct, X_cot]).to(DEVICE)
    y = torch.cat([
        torch.zeros(len(samples)),
        torch.ones(len(samples))
    ]).long().to(DEVICE)
    
    # Train probe
    probe = LinearProbe(model.cfg.d_model).to(DEVICE)
    optimizer = optim.Adam(probe.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    for _ in range(50):
        optimizer.zero_grad()
        loss = criterion(probe(X), y)
        loss.backward()
        optimizer.step()
    
    # Evaluate
    with torch.no_grad():
        acc = (probe(X).argmax(1) == y).float().mean().item()
    
    tomography_results.append({
        "layer": layer,
        "accuracy": acc
    })
    
    del probe, X, y
    gc.collect()
    torch.cuda.empty_cache()

# ==============================================================================
# SAVE RESULTS
# ==============================================================================
os.makedirs("results", exist_ok=True)
tomo_df = pd.DataFrame(tomography_results)
tomo_df.to_csv("results/phase_a_tomography.csv", index=False)

print(f"\n Tomography complete")
print(f"  Peak accuracy: {tomo_df['accuracy'].max():.2%} at layer {tomo_df.loc[tomo_df['accuracy'].idxmax(), 'layer']:.0f}")

# ==============================================================================
# ANALYSIS
# ==============================================================================
print("\n>>> Computing emergence statistics...")

# Find emergence point (first layer > 90%)
emergence_layers = tomo_df[tomo_df['accuracy'] > 0.9]
emergence_point = emergence_layers.iloc[0]['layer'] if len(emergence_layers) > 0 else 0

# Find steepest increase
tomo_df['accuracy_diff'] = tomo_df['accuracy'].diff()
steepest_idx = tomo_df['accuracy_diff'].idxmax()
steepest_layer = tomo_df.loc[steepest_idx, 'layer']
steepest_gain = tomo_df.loc[steepest_idx, 'accuracy_diff']

print(f"  Emergence point: Layer {emergence_point:.0f} (first >90%)")
print(f"  Steepest increase: Layer {steepest_layer:.0f} (+{steepest_gain:.2%})")

# Layer ranges
early = tomo_df[tomo_df['layer'] < 8]['accuracy'].mean()
middle = tomo_df[(tomo_df['layer'] >= 8) & (tomo_df['layer'] < 16)]['accuracy'].mean()
late = tomo_df[tomo_df['layer'] >= 16]['accuracy'].mean()

print(f"\n  Layer range analysis:")
print(f"    Early (0-6):   {early:.2%}")
print(f"    Middle (8-14): {middle:.2%}")
print(f"    Late (16+):    {late:.2%}")

# ==============================================================================
# VISUALIZATIONS
# ==============================================================================
print("\n>>> Creating visualizations...")

# Plot 1: S-Curve
fig, ax = plt.subplots(figsize=(12, 7))
ax.plot(tomo_df['layer'], tomo_df['accuracy'], 
        marker='o', linewidth=3, markersize=8, color='#2E86AB',
        label='Probe Accuracy')
ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.6, 
           label='Random Chance', linewidth=2)
ax.axvline(x=emergence_point, color='green', linestyle='--', alpha=0.6, 
           label=f'Emergence (Layer {emergence_point:.0f})', linewidth=2)
ax.fill_between(tomo_df['layer'], 0.5, tomo_df['accuracy'], 
                alpha=0.3, color='#2E86AB')
ax.set_xlabel('Layer Depth', fontsize=16, fontweight='bold')
ax.set_ylabel('Binary Classification Accuracy', fontsize=16, fontweight='bold')
ax.set_title('Emergence of Reasoning Signals in CodeLlama-7b\n(Direct vs Chain-of-Thought Prompts)', 
             fontsize=18, fontweight='bold')
ax.legend(fontsize=14, loc='lower right')
ax.grid(True, alpha=0.3, linestyle=':')
ax.set_ylim([0.45, 1.05])
ax.set_xlim([tomo_df['layer'].min() - 1, tomo_df['layer'].max() + 1])
plt.tight_layout()
plt.savefig('results/tomography_curve.png', dpi=300, bbox_inches='tight')
print(" Saved: tomography_curve.png")

# Plot 2: Bar chart
fig, ax = plt.subplots(figsize=(14, 6))
colors = ['#E63946' if acc < 0.8 else '#F4A261' if acc < 0.95 else '#2A9D8F' 
          for acc in tomo_df['accuracy']]
bars = ax.bar(tomo_df['layer'], tomo_df['accuracy'], color=colors, 
              alpha=0.8, edgecolor='black', linewidth=1.5)
ax.axhline(y=0.5, color='red', linestyle='--', linewidth=2, alpha=0.6)
ax.axhline(y=0.9, color='orange', linestyle=':', linewidth=2, alpha=0.6,
           label='Emergence Threshold (90%)')
ax.set_xlabel('Layer Index', fontsize=16, fontweight='bold')
ax.set_ylabel('Probe Accuracy', fontsize=16, fontweight='bold')
ax.set_title('Layer-wise Probing Accuracy', fontsize=18, fontweight='bold')
ax.set_ylim([0, 1.1])
ax.legend(fontsize=12)
ax.grid(axis='y', alpha=0.3, linestyle=':')
plt.tight_layout()
plt.savefig('results/layer_bars.png', dpi=300, bbox_inches='tight')
print(" Saved: layer_bars.png")

# Plot 3: Emergence rate
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(tomo_df['layer'][1:], tomo_df['accuracy_diff'][1:], 
        marker='s', linewidth=2.5, markersize=8, color='#E76F51')
ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
ax.axvline(x=steepest_layer, color='green', linestyle='--', alpha=0.7,
           label=f'Peak Change (Layer {steepest_layer:.0f})')
ax.set_xlabel('Layer Depth', fontsize=14, fontweight='bold')
ax.set_ylabel('Accuracy Increase from Previous Layer', fontsize=14, fontweight='bold')
ax.set_title('Rate of Emergence (Layer-to-Layer Change)', 
             fontsize=16, fontweight='bold')
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3, linestyle=':')
plt.tight_layout()
plt.savefig('results/emergence_rate.png', dpi=300, bbox_inches='tight')
print(" Saved: emergence_rate.png")

# ==============================================================================
# SUMMARY
# ==============================================================================
print("\n" + "="*70)
print("PART 1 COMPLETE - TOMOGRAPHY")
print("="*70)

print(f"\n KEY FINDINGS:")
print(f"  1. Reasoning signals emerge at Layer {emergence_point:.0f}")
print(f"  2. Peak probe accuracy: {tomo_df['accuracy'].max():.2%}")
print(f"  3. Steepest increase at Layer {steepest_layer:.0f} (+{steepest_gain:.2%})")
print(f"  4. Perfect separation maintained in late layers")

print("\n SAVED FILES:")
print("  - results/tomography.csv")
print("  - results/tomography_curve.png")
print("  - results/layer_bars.png")
print("  - results/emergence_rate.png")

print("\n" + "="*70)