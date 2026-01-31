#!/usr/bin/env python3
"""
QUICK DIAGNOSTIC: What is the probe actually detecting?
Run this first before full evaluation.

Usage:
  python diagnose_probe.py --probe-path checkpoints/probe_mbpp_layer4_acc1.00.pt
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformer_lens import HookedTransformer
from datasets import load_dataset
import numpy as np


# Dynamic User Detection
USER = os.environ.get('USER')
SCRATCH_ROOT = f"/home/hice1/{USER}/scratch"

# Set paths relative to the current user
os.environ.setdefault("HF_HOME", f"{SCRATCH_ROOT}/huggingface")
os.environ.setdefault("TORCH_HOME", f"{SCRATCH_ROOT}/torch")
os.environ.setdefault("MPLCONFIGDIR", f"{SCRATCH_ROOT}/.config/matplotlib")

# Config
MODEL_NAME = "codellama/CodeLlama-7b-hf"
PROBE_LAYER = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

class LinearProbe(nn.Module):
    def __init__(self, d_model=4096):
        super().__init__()
        self.net = nn.Linear(d_model, 2)
    def forward(self, x):
        return self.net(x)

def get_score(text, model_tl, probe):
    hook = f"blocks.{PROBE_LAYER}.hook_resid_post"
    with torch.no_grad():
        _, cache = model_tl.run_with_cache([text])
        act = cache[hook][0, -1, :].float().to(DEVICE)
        del cache
        torch.cuda.empty_cache()
        logits = probe(act.unsqueeze(0))
        return torch.softmax(logits, dim=1)[0, 1].item()

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--probe-path', type=str, default='checkpoints/probe_mbpp_layer4_acc1.00.pt')
    args = parser.parse_args()
    
    print("="*60)
    print("PROBE DIAGNOSTIC")
    print("="*60)
    
    # Load model
    print("\n>>> Loading models...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, device_map=DEVICE, torch_dtype=torch.float16, token=True
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=True)
    tokenizer.pad_token = tokenizer.eos_token
    
    model_tl = HookedTransformer.from_pretrained(
        "CodeLlama-7b-hf", hf_model=model, tokenizer=tokenizer,
        device=DEVICE, fold_ln=False, center_writing_weights=False,
        center_unembed=False, dtype=torch.float16
    )
    print("✓ Models loaded")
    
    # Load probe
    print(f"\n>>> Loading probe from {args.probe_path}...")
    checkpoint = torch.load(args.probe_path)
    probe = LinearProbe(model_tl.cfg.d_model).to(DEVICE)
    probe.load_state_dict(checkpoint['model_state_dict'])
    probe.eval()
    print("✓ Probe loaded")
    
    # Load a few problems
    dataset = load_dataset("openai_humaneval", split="test")
    
    # Define strategies
    strategies = {
        "direct": lambda p: p,
        "cot": lambda p: "# Let's think step by step:\n" + p,
        "expert": lambda p: "# Expert Python solution:\n" + p,
        "plan": lambda p: "# Plan:\n# 1. Parse input\n# 2. Process\n# 3. Return\n" + p,
        "simple": lambda p: "# Simple solution:\n" + p,
    }
    
    print("\n" + "="*60)
    print("SCORING 5 PROBLEMS WITH DIFFERENT STRATEGIES")
    print("="*60)
    
    for i in range(5):
        problem = dataset[i]
        base = problem['prompt']
        
        print(f"\n[Problem {i}] {problem['task_id']}")
        print("-" * 40)
        
        scores = {}
        for name, fn in strategies.items():
            scores[name] = get_score(fn(base), model_tl, probe)
        
        # Sort and display
        for name, score in sorted(scores.items(), key=lambda x: -x[1]):
            bar = "█" * int(score * 30)
            print(f"  {name:10s}: {score:.4f} |{bar}")
    
    # Summary stats
    print("\n" + "="*60)
    print("SUMMARY: AVERAGE SCORES ACROSS 20 PROBLEMS")
    print("="*60)
    
    all_scores = {name: [] for name in strategies}
    for i in range(20):
        base = dataset[i]['prompt']
        for name, fn in strategies.items():
            all_scores[name].append(get_score(fn(base), model_tl, probe))
    
    print(f"\n{'Strategy':<12} {'Mean':>8} {'Std':>8}")
    print("-" * 30)
    for name in sorted(all_scores.keys(), key=lambda x: -np.mean(all_scores[x])):
        mean = np.mean(all_scores[name])
        std = np.std(all_scores[name])
        print(f"{name:<12} {mean:>8.4f} {std:>8.4f}")
    
    # Key insight
    direct_mean = np.mean(all_scores['direct'])
    cot_mean = np.mean(all_scores['cot'])
    
    print("\n" + "="*60)
    print("KEY INSIGHT")
    print("="*60)
    print(f"\nDirect avg: {direct_mean:.4f}")
    print(f"CoT avg:    {cot_mean:.4f}")
    print(f"Gap:        {cot_mean - direct_mean:+.4f}")
    
    if cot_mean > direct_mean:
        print("\n→ Probe scores CoT HIGHER than Direct")
        print("→ But CoT HURTS performance (46% vs 60%)")
        print("→ RECOMMENDATION: Try --minimize flag to select LOW-scoring prompts")
    else:
        print("\n→ Probe scores Direct HIGHER")
        print("→ This aligns with performance (Direct > CoT)")
        print("→ RECOMMENDATION: Use default (maximize) selection")
    
    print("\n✓ Done!")

if __name__ == "__main__":
    main()