#!/usr/bin/env python3
"""
PHASE B: ACTIVATION-GUIDED ITERATIVE PROMPT REFINEMENT
Uses MBPP-trained probe + FLAN-T5 meta-model for prompt optimization

Usage:
  # Quick test (10 min)
  python activation_guided_refinement.py --mode quick
  
  # Full training (70 min)
  python activation_guided_refinement.py --mode train
  
  # Full evaluation (4 hours)
  python activation_guided_refinement.py --mode eval
"""

import torch
import torch.nn as nn
import torch.optim as optim
from transformers import AutoModelForCausalLM, AutoTokenizer, T5ForConditionalGeneration
from transformer_lens import HookedTransformer
import pandas as pd
import numpy as np
from datasets import load_dataset
import os
import gc
import json
from tqdm import tqdm
import argparse
from datetime import datetime
import sys

# Dynamic User Detection
USER = os.environ.get('USER')
SCRATCH_ROOT = f"/home/hice1/{USER}/scratch"

# Set paths relative to the current user
os.environ.setdefault("HF_HOME", f"{SCRATCH_ROOT}/huggingface")
os.environ.setdefault("TORCH_HOME", f"{SCRATCH_ROOT}/torch")
os.environ.setdefault("MPLCONFIGDIR", f"{SCRATCH_ROOT}/.config/matplotlib")

# ==============================================================================
# CONFIGURATION
# ==============================================================================

CONFIGS = {
    'quick': {
        'name': 'Quick Test',
        'mbpp_train_samples': 100,
        'mbpp_val_samples': 20,
        'humaneval_test_samples': 5,
        'probe_epochs': 50,
        'max_iterations': 2,
        'target_score': 0.85,
        'save_probe': False,
    },
    'train': {
        'name': 'Full Training',
        'mbpp_train_samples': 300,
        'mbpp_val_samples': 74,
        'humaneval_test_samples': 0,  # No HumanEval testing, just probe training
        'probe_epochs': 150,
        'max_iterations': 3,
        'target_score': 0.85,
        'save_probe': True,
    },
    'eval': {
        'name': 'Full Evaluation',
        'mbpp_train_samples': 300,
        'mbpp_val_samples': 74,
        'humaneval_test_samples': 164,  # Full HumanEval
        'probe_epochs': 150,
        'max_iterations': 3,
        'target_score': 0.85,
        'save_probe': True,
    }
}

# Model configs
MODEL_NAME = "codellama/CodeLlama-7b-hf"
META_MODEL_NAME = "google/flan-t5-base"
PROBE_LAYER = 4  # From Phase A discovery
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# GPU Safety
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

# ==============================================================================
# PROBE MODEL
# ==============================================================================

class LinearProbe(nn.Module):
    """Binary classifier: Direct (0) vs Reasoning-Enhanced (1) prompts"""
    def __init__(self, d_model=4096):
        super().__init__()
        self.net = nn.Linear(d_model, 2)
    
    def forward(self, x):
        return self.net(x)

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

def get_activation_layer4(text, model_tl):
    """Extract activation at Layer 4 for a given text"""
    hook = f"blocks.{PROBE_LAYER}.hook_resid_post"
    with torch.no_grad():
        _, cache = model_tl.run_with_cache([text])
        act = cache[hook][0, -1, :].detach().float().cpu()
        del cache
        torch.cuda.empty_cache()
    return act

def score_prompt(prompt, probe, model_tl):
    """Score prompt quality using probe (returns 0-1, higher = more reasoning)"""
    act = get_activation_layer4(prompt, model_tl).to(DEVICE)
    with torch.no_grad():
        logits = probe(act.unsqueeze(0))
        score = torch.softmax(logits, dim=1)[0, 1].item()
    return score

def refine_with_flan_t5(prompt, meta_model, meta_tokenizer):
    """Use FLAN-T5 to add reasoning structure to prompt - manual greedy decode"""
    
    meta_instruction = f"""Rewrite this Python function prompt to include step-by-step reasoning and planning comments.

Original prompt:
{prompt}

Rewritten prompt with reasoning structure:"""
    
    inputs = meta_tokenizer(
        meta_instruction, 
        return_tensors="pt",
        max_length=512,
        truncation=True
    ).to(DEVICE)
    
    # Manual greedy decode to avoid CUDA bug
    input_ids = inputs["input_ids"]
    attention_mask = inputs.get("attention_mask", None)
    
    # T5 uses encoder-decoder, need to handle differently
    with torch.no_grad():
        encoder_outputs = meta_model.get_encoder()(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Start with decoder start token
        decoder_input_ids = torch.tensor([[meta_model.config.decoder_start_token_id]], device=DEVICE)
        
        max_new_tokens = 150
        for _ in range(max_new_tokens):
            outputs = meta_model(
                encoder_outputs=encoder_outputs,
                decoder_input_ids=decoder_input_ids,
                attention_mask=attention_mask
            )
            
            next_token_logits = outputs.logits[:, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            
            # Check for EOS
            if next_token.item() == meta_tokenizer.eos_token_id:
                break
            
            decoder_input_ids = torch.cat([decoder_input_ids, next_token], dim=-1)
    
    refined = meta_tokenizer.decode(decoder_input_ids[0], skip_special_tokens=True)
    
    # Clean up output
    refined = refined.strip()
    
    # If output is empty or just repeats original, add simple reasoning prefix
    if len(refined) < 10 or refined == prompt.strip():
        return f"# Let's solve this step by step:\n{prompt}"
    
    return refined

def generate_code(prompt, model, tokenizer, max_new_tokens=512):
    """Generate code using manual greedy decode"""
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    input_ids = inputs["input_ids"]
    generated = input_ids.clone()
    
    with torch.no_grad():
        for _ in range(max_new_tokens):
            outputs = model(input_ids=generated)
            logits = outputs.logits
            next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            
            if next_token.item() == tokenizer.eos_token_id:
                break
            
            generated = torch.cat([generated, next_token], dim=1)
            
            # Early stop if next function starts
            decoded = tokenizer.decode(generated[0])
            if '\n\ndef ' in decoded[len(prompt):]:
                break
    
    return tokenizer.decode(generated[0], skip_special_tokens=True)

def extract_function_with_imports(raw_output, prompt, entry_point):
    """Extract function from generated code"""
    
    if raw_output.startswith(prompt):
        code = raw_output[len(prompt):].strip()
    else:
        code = raw_output.strip()
    
    # Handle markdown
    if "```python" in code:
        try:
            code = code.split("```python", 1)[1].split("```", 1)[0].strip()
        except:
            pass
    elif "```" in code:
        try:
            code = code.split("```", 1)[1].split("```", 1)[0].strip()
        except:
            pass
    
    lines = code.split('\n')
    
    # Collect imports
    imports = []
    func_start_idx = None
    
    for i, line in enumerate(lines):
        stripped = line.strip()
        
        if stripped.startswith(('import ', 'from ')):
            imports.append(line)
            continue
        
        if stripped.startswith('def ') and entry_point in stripped:
            func_start_idx = i
            break
    
    if func_start_idx is None:
        # Find any function
        for i, line in enumerate(lines):
            if line.strip().startswith('def '):
                func_start_idx = i
                break
    
    if func_start_idx is None:
        return None
    
    # Extract function body
    func_lines = [lines[func_start_idx]]
    indent_level = len(lines[func_start_idx]) - len(lines[func_start_idx].lstrip())
    
    for line in lines[func_start_idx + 1:]:
        if not line.strip():
            func_lines.append(line)
            continue
        
        curr_indent = len(line) - len(line.lstrip())
        if curr_indent > indent_level:
            func_lines.append(line)
        else:
            break
    
    result_lines = imports + func_lines
    return '\n'.join(result_lines).strip()

def safe_execute(code, test, entry_point):
    """Execute code safely"""
    if code is None:
        return False
    
    try:
        namespace = {}
        exec("from typing import *", namespace)
        exec("import math, re, string, itertools", namespace)
        exec("from collections import Counter, defaultdict, deque", namespace)
        
        exec(code, namespace)
        
        if entry_point not in namespace:
            return False
        
        exec(test, namespace)
        
        candidate = namespace[entry_point]
        check_fn = namespace.get('check')
        if check_fn is None:
            return False
        
        check_fn(candidate)
        return True
        
    except:
        return False

# ==============================================================================
# MAIN PIPELINE
# ==============================================================================

def train_probe_on_mbpp(config, model_tl, meta_model, meta_tokenizer):
    """Train probe to distinguish direct vs reasoning-enhanced prompts using MBPP"""
    
    print("\n" + "="*80)
    print("PHASE 1: PROBE TRAINING ON MBPP")
    print("="*80)
    
    # Load MBPP dataset
    print("\n>>> Loading MBPP dataset...")
    try:
        mbpp = load_dataset("mbpp", "full", split="train")
        print(f"✓ Loaded MBPP: {len(mbpp)} problems")
    except:
        print("✗ Failed to load MBPP. Falling back to synthetic data.")
        return train_probe_synthetic(config, model_tl)
    
    # Sample training data
    n_train = min(config['mbpp_train_samples'], len(mbpp))
    train_indices = np.random.choice(len(mbpp), n_train, replace=False)
    
    print(f"\n>>> Processing {n_train} MBPP problems for probe training...")
    
    # Extract direct prompts
    direct_prompts = []
    for idx in tqdm(train_indices, desc="Extracting direct prompts"):
        problem = mbpp[int(idx)]
        # Use the problem text as base prompt
        prompt = problem['text'] + "\n\ndef solution():\n"
        direct_prompts.append(prompt)
    
    # Generate reasoning-enhanced versions with FLAN-T5
    print("\n>>> Generating reasoning-enhanced versions with FLAN-T5...")
    reasoning_prompts = []
    for prompt in tqdm(direct_prompts, desc="Refining with FLAN-T5"):
        refined = refine_with_flan_t5(prompt, meta_model, meta_tokenizer)
        reasoning_prompts.append(refined)
        
        # Cleanup
        if len(reasoning_prompts) % 50 == 0:
            gc.collect()
            torch.cuda.empty_cache()
    
    # Extract Layer 4 activations
    print("\n>>> Extracting Layer 4 activations...")
    
    X_direct = []
    for prompt in tqdm(direct_prompts, desc="Direct activations"):
        act = get_activation_layer4(prompt, model_tl)
        X_direct.append(act)
    
    X_reasoning = []
    for prompt in tqdm(reasoning_prompts, desc="Reasoning activations"):
        act = get_activation_layer4(prompt, model_tl)
        X_reasoning.append(act)
    
    X = torch.stack(X_direct + X_reasoning).to(DEVICE)
    y = torch.cat([
        torch.zeros(len(X_direct)),
        torch.ones(len(X_reasoning))
    ]).long().to(DEVICE)
    
    # Train probe
    print(f"\n>>> Training probe ({config['probe_epochs']} epochs)...")
    
    probe = LinearProbe(model_tl.cfg.d_model).to(DEVICE)
    optimizer = optim.Adam(probe.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(config['probe_epochs']):
        optimizer.zero_grad()
        logits = probe(X)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            with torch.no_grad():
                acc = (logits.argmax(1) == y).float().mean().item()
                print(f"  Epoch {epoch+1:3d}: loss={loss.item():.4f}, acc={acc:.2%}")
    
    # Final accuracy
    with torch.no_grad():
        final_acc = (probe(X).argmax(1) == y).float().mean().item()
    
    print(f"\n✓ Probe training complete: {final_acc:.2%} accuracy")
    
    # Validation on held-out MBPP data
    if config['mbpp_val_samples'] > 0:
        print(f"\n>>> Validating on {config['mbpp_val_samples']} held-out MBPP problems...")
        
        val_indices = [i for i in range(len(mbpp)) if i not in train_indices]
        val_indices = val_indices[:config['mbpp_val_samples']]
        
        val_direct = []
        val_reasoning = []
        
        for idx in tqdm(val_indices, desc="Validation data"):
            problem = mbpp[int(idx)]
            prompt = problem['text'] + "\n\ndef solution():\n"
            val_direct.append(prompt)
            val_reasoning.append(refine_with_flan_t5(prompt, meta_model, meta_tokenizer))
        
        X_val_direct = torch.stack([get_activation_layer4(p, model_tl) for p in val_direct]).to(DEVICE)
        X_val_reasoning = torch.stack([get_activation_layer4(p, model_tl) for p in val_reasoning]).to(DEVICE)
        
        X_val = torch.cat([X_val_direct, X_val_reasoning])
        y_val = torch.cat([
            torch.zeros(len(val_direct)),
            torch.ones(len(val_reasoning))
        ]).long().to(DEVICE)
        
        with torch.no_grad():
            val_logits = probe(X_val)
            val_acc = (val_logits.argmax(1) == y_val).float().mean().item()
            
            # Confusion matrix
            preds = val_logits.argmax(1).cpu()
            y_val_cpu = y_val.cpu()
            
            tp = ((preds == 1) & (y_val_cpu == 1)).sum().item()
            tn = ((preds == 0) & (y_val_cpu == 0)).sum().item()
            fp = ((preds == 1) & (y_val_cpu == 0)).sum().item()
            fn = ((preds == 0) & (y_val_cpu == 1)).sum().item()
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        print(f"\n✓ Validation Results:")
        print(f"  Accuracy:  {val_acc:.2%}")
        print(f"  Precision: {precision:.2%}")
        print(f"  Recall:    {recall:.2%}")
        print(f"  F1 Score:  {f1:.2%}")
    
    # Save probe if requested
    if config['save_probe']:
        os.makedirs('checkpoints', exist_ok=True)
        checkpoint_path = f"checkpoints/probe_mbpp_layer{PROBE_LAYER}_acc{final_acc:.2f}.pt"
        torch.save({
            'model_state_dict': probe.state_dict(),
            'config': config,
            'accuracy': final_acc,
            'val_accuracy': val_acc if config['mbpp_val_samples'] > 0 else None,
        }, checkpoint_path)
        print(f"\n✓ Probe saved to: {checkpoint_path}")
    
    # Cleanup
    del X, y, X_direct, X_reasoning
    if config['mbpp_val_samples'] > 0:
        del X_val, y_val
    gc.collect()
    torch.cuda.empty_cache()
    
    return probe

def train_probe_synthetic(config, model_tl):
    """Fallback: Train probe on synthetic data if MBPP unavailable"""
    
    print("\n>>> Using synthetic training data (MBPP unavailable)...")
    
    # Generate synthetic prompts
    base_functions = [
        "def add(a, b):",
        "def multiply(x, y):",
        "def sort_list(items):",
        "def find_max(numbers):",
        "def reverse_string(s):",
    ] * 20  # 100 samples
    
    reasoning_prefixes = [
        "# Let's solve this step by step:\n",
        "# Expert solution:\n",
        "# Plan:\n# 1. Process input\n# 2. Compute result\n",
        "# Think carefully:\n",
        "# Approach:\n",
    ] * 20
    
    direct_prompts = base_functions
    reasoning_prompts = [prefix + base for prefix, base in zip(reasoning_prefixes, base_functions)]
    
    # Extract activations
    X_direct = torch.stack([get_activation_layer4(p, model_tl) for p in direct_prompts]).to(DEVICE)
    X_reasoning = torch.stack([get_activation_layer4(p, model_tl) for p in reasoning_prompts]).to(DEVICE)
    
    X = torch.cat([X_direct, X_reasoning])
    y = torch.cat([
        torch.zeros(len(direct_prompts)),
        torch.ones(len(reasoning_prompts))
    ]).long().to(DEVICE)
    
    # Train probe
    probe = LinearProbe(model_tl.cfg.d_model).to(DEVICE)
    optimizer = optim.Adam(probe.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(config['probe_epochs']):
        optimizer.zero_grad()
        loss = criterion(probe(X), y)
        loss.backward()
        optimizer.step()
    
    with torch.no_grad():
        acc = (probe(X).argmax(1) == y).float().mean().item()
    
    print(f"✓ Probe trained on synthetic data: {acc:.2%} accuracy")
    
    return probe

def test_on_humaneval(config, probe, model, tokenizer, model_tl, meta_model, meta_tokenizer):
    """Test iterative refinement on HumanEval"""
    
    if config['humaneval_test_samples'] == 0:
        print("\n⊘ Skipping HumanEval testing (samples=0)")
        return None
    
    print("\n" + "="*80)
    print("PHASE 2: ITERATIVE REFINEMENT ON HUMANEVAL")
    print("="*80)
    
    # Load HumanEval
    print("\n>>> Loading HumanEval dataset...")
    dataset = load_dataset("openai_humaneval", split="test")
    n_test = min(config['humaneval_test_samples'], len(dataset))
    problems = [dataset[i] for i in range(n_test)]
    print(f"✓ Testing on {n_test} problems")
    
    print(f"\n>>> Running iterative refinement...")
    print(f"  Max iterations: {config['max_iterations']}")
    print(f"  Target score: {config['target_score']}\n")
    
    results = []
    
    for idx, problem in enumerate(tqdm(problems, desc="Optimizing prompts")):
        base_prompt = problem['prompt']
        
        # Track refinement history
        history = []
        current_prompt = base_prompt
        best_prompt = base_prompt
        best_score = score_prompt(base_prompt, probe, model_tl)
        
        history.append({
            'iteration': 0,
            'prompt': base_prompt,
            'score': best_score,
            'is_best': True
        })
        
        # Iterative refinement
        for iteration in range(1, config['max_iterations'] + 1):
            # Check if target reached
            if best_score >= config['target_score']:
                break
            
            # Refine with FLAN-T5
            current_prompt = refine_with_flan_t5(current_prompt, meta_model, meta_tokenizer)
            current_score = score_prompt(current_prompt, probe, model_tl)
            
            is_best = current_score > best_score
            if is_best:
                best_score = current_score
                best_prompt = current_prompt
            
            history.append({
                'iteration': iteration,
                'prompt': current_prompt,
                'score': current_score,
                'is_best': is_best
            })
        
        # Generate code with best prompt
        raw_output = generate_code(best_prompt, model, tokenizer)
        code = extract_function_with_imports(raw_output, best_prompt, problem['entry_point'])
        passed = safe_execute(code, problem['test'], problem['entry_point'])
        
        results.append({
            'problem_id': idx,
            'task_id': problem['task_id'],
            'initial_score': history[0]['score'],
            'final_score': best_score,
            'num_iterations': len(history),
            'probe_guided_passed': passed,
            'score_improvement': best_score - history[0]['score'],
            'reached_target': best_score >= config['target_score'],
        })
        
        # Print progress for first few
        if idx < 3 or (idx + 1) % 10 == 0:
            print(f"\nProblem {idx} [{problem['task_id']}]:")
            for h in history:
                marker = "✓" if h['is_best'] else " "
                target = "TARGET" if h['score'] >= config['target_score'] else ""
                print(f"  {marker} Iter {h['iteration']}: score={h['score']:.3f} {target}")
            print(f"  → Generated: {'PASSED ✓' if passed else 'FAILED ✗'}")
        
        # Cleanup
        if (idx + 1) % 10 == 0:
            gc.collect()
            torch.cuda.empty_cache()
    
    # Save results
    os.makedirs('results', exist_ok=True)
    results_df = pd.DataFrame(results)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = f"results/refinement_{config['name'].lower().replace(' ', '_')}_{timestamp}.csv"
    results_df.to_csv(results_file, index=False)
    
    # Compute statistics
    pass_rate = results_df['probe_guided_passed'].mean()
    avg_iterations = results_df['num_iterations'].mean()
    avg_score_improvement = results_df['score_improvement'].mean()
    reached_target_pct = results_df['reached_target'].mean()
    
    print("\n" + "="*80)
    print("RESULTS")
    print("="*80)
    print(f"\nProbe-Guided Pass@1: {pass_rate:.2%} ({results_df['probe_guided_passed'].sum()}/{len(results_df)})")
    print(f"\nRefinement Statistics:")
    print(f"  Avg iterations:         {avg_iterations:.2f}")
    print(f"  Avg score improvement:  {avg_score_improvement:+.3f}")
    print(f"  Problems reaching target: {int(results_df['reached_target'].sum())}/{len(results_df)} ({reached_target_pct:.1%})")
    
    print(f"\n✓ Results saved to: {results_file}")
    
    return results_df

def main():
    parser = argparse.ArgumentParser(description='Phase B: Activation-Guided Prompt Refinement')
    parser.add_argument('--mode', type=str, choices=['quick', 'train', 'eval'], default='quick',
                       help='Run mode: quick (10min test), train (70min probe training), eval (4hr full eval)')
    parser.add_argument('--load-probe', type=str, default=None,
                       help='Path to pre-trained probe checkpoint (optional)')
    
    args = parser.parse_args()
    config = CONFIGS[args.mode]
    
    print("="*80)
    print(f"PHASE B: {config['name'].upper()}")
    print("="*80)
    print(f"Mode: {args.mode}")
    print(f"MBPP training samples: {config['mbpp_train_samples']}")
    print(f"HumanEval test samples: {config['humaneval_test_samples']}")
    print(f"Probe layer: {PROBE_LAYER}")
    print(f"Device: {DEVICE}")
    print("="*80)
    
    # Load models
    print("\n>>> Loading CodeLlama-7b...")
    hf_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map=DEVICE,
        torch_dtype=torch.float16,
        token=True,
        low_cpu_mem_usage=True
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=True)
    tokenizer.pad_token = tokenizer.eos_token
    hf_model.eval()
    print("✓ CodeLlama loaded")
    
    print("\n>>> Loading TransformerLens wrapper...")
    model_tl = HookedTransformer.from_pretrained(
        "CodeLlama-7b-hf",
        hf_model=hf_model,
        tokenizer=tokenizer,
        device=DEVICE,
        fold_ln=False,
        center_writing_weights=False,
        center_unembed=False,
        dtype=torch.float16
    )
    model_tl.eval()
    print("✓ TransformerLens loaded")
    
    print("\n>>> Loading FLAN-T5-base...")
    meta_model = T5ForConditionalGeneration.from_pretrained(
        META_MODEL_NAME,
        device_map=DEVICE,
        torch_dtype=torch.float16
    )
    meta_tokenizer = AutoTokenizer.from_pretrained(META_MODEL_NAME)
    meta_model.eval()
    print("✓ FLAN-T5 loaded")
    
    # Train or load probe
    probe_path = args.load_probe
    
    # Auto-detect checkpoint in eval mode
    if not probe_path and args.mode == 'eval':
        checkpoint_dir = 'checkpoints'
        if os.path.exists(checkpoint_dir):
            checkpoints = [f for f in os.listdir(checkpoint_dir) if f.startswith('probe_mbpp_layer4')]
            if checkpoints:
                # Use most recent checkpoint (highest accuracy)
                checkpoints.sort(reverse=True)
                probe_path = os.path.join(checkpoint_dir, checkpoints[0])
                print(f"\n>>> Auto-detected checkpoint: {probe_path}")
    
    if probe_path:
        print(f"\n>>> Loading pre-trained probe from {probe_path}...")
        checkpoint = torch.load(probe_path)
        probe = LinearProbe(model_tl.cfg.d_model).to(DEVICE)
        probe.load_state_dict(checkpoint['model_state_dict'])
        probe.eval()
        print(f"✓ Probe loaded (accuracy: {checkpoint.get('accuracy', 'N/A')})")
    else:
        probe = train_probe_on_mbpp(config, model_tl, meta_model, meta_tokenizer)
    
    # Test on HumanEval
    if config['humaneval_test_samples'] > 0:
        test_on_humaneval(config, probe, hf_model, tokenizer, model_tl, meta_model, meta_tokenizer)
    
    print("\n" + "="*80)
    print("✓ COMPLETE")
    print("="*80)

if __name__ == "__main__":
    main()