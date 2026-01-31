#!/usr/bin/env python3
"""
PROBE-BASED PROMPT STRATEGY SELECTOR

The simple approach that actually works:
1. Train probe on Pass/Fail data (what activations → success)
2. For each problem, score multiple fixed prompt strategies
3. Select strategy with highest probe score
4. Generate code with selected strategy
5. Compare: Probe-Selected vs Direct vs CoT vs Random

Key insight: Let the model's internal representations tell us 
which prompt style will work, rather than assuming CoT always helps.

Usage:
  python probe_strategy_selector.py                # Full run (50 problems)
  python probe_strategy_selector.py --test 10     # Quick test
  python probe_strategy_selector.py --resume       # Resume from checkpoint
"""

import torch
import torch.nn as nn
import torch.optim as optim
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformer_lens import HookedTransformer
import pandas as pd
import numpy as np
from datasets import load_dataset
import os
import gc
import json
import re
from tqdm import tqdm
from datetime import datetime
from typing import List
import argparse
import random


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

MODEL_NAME = "codellama/CodeLlama-7b-hf"
PROBE_LAYER = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Test settings
TEST_OFFSET = 50  # Start from problem 50 (0-49 used for training)
DEFAULT_TEST_PROBLEMS = 50

# Paths
CHECKPOINT_PATH = "checkpoints/strategy_selector_progress.json"
PROBE_PATH = "checkpoints/probe_strategy_layer4.pt"
RESULTS_DIR = "results"

# GPU Safety for PACE
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

# ==============================================================================
# PROMPT STRATEGIES
# ==============================================================================

STRATEGIES = {
    "direct": lambda p: p,
    
    "cot": lambda p: "# Let's think step by step:\n" + p,
    
    "expert": lambda p: "# Expert Python solution:\n" + p,
    
    "plan": lambda p: "# Plan:\n# 1. Understand the problem\n# 2. Handle edge cases\n# 3. Implement solution\n" + p,
    
    "simple": lambda p: "# Keep it simple and clean:\n" + p,
    
    "careful": lambda p: "# Be careful with edge cases:\n" + p,
}

STRATEGY_NAMES = list(STRATEGIES.keys())

# ==============================================================================
# PROBE MODEL
# ==============================================================================

class LinearProbe(nn.Module):
    """Binary classifier: Fail (0) vs Pass (1)"""
    def __init__(self, d_model=4096):
        super().__init__()
        self.net = nn.Linear(d_model, 2)
    
    def forward(self, x):
        return self.net(x)

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

def get_activation(text, model_tl, layer=PROBE_LAYER):
    """Extract activation at specified layer (last token)"""
    hook = f"blocks.{layer}.hook_resid_post"
    with torch.no_grad():
        _, cache = model_tl.run_with_cache([text])
        act = cache[hook][0, -1, :].detach().float().cpu()
        del cache
        torch.cuda.empty_cache()
    return act

def score_prompt(prompt, probe, model_tl):
    """Score prompt using probe. Higher = more likely to pass."""
    act = get_activation(prompt, model_tl).to(DEVICE)
    with torch.no_grad():
        logits = probe(act.unsqueeze(0))
        score = torch.softmax(logits, dim=1)[0, 1].item()  # P(pass)
    return score

def generate_code(prompt, model, tokenizer, max_new_tokens=512):
    """Generate code using manual greedy decode"""
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(DEVICE)
    generated = input_ids.clone()
    
    eos_id = tokenizer.eos_token_id
    
    model.eval()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            outputs = model(input_ids=generated)
            logits = outputs.logits
            next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)
            
            if next_token.item() == eos_id:
                break
    
    return tokenizer.decode(generated[0], skip_special_tokens=True)

def extract_function_with_imports(generated_text: str, entry_name: str, max_import_lookback_lines: int = 20) -> str:
    """
    Robust extractor (from codellama_generation.py)
    """
    text = generated_text.replace("\r\n", "\n")
    lines = text.splitlines()

    def_idx = None
    for i, ln in enumerate(lines):
        stripped = ln.lstrip()
        if stripped.startswith(f"def {entry_name}(") or stripped.startswith(f"async def {entry_name}("):
            def_idx = i
            break

    if def_idx is None:
        for i, ln in enumerate(lines):
            if ln.startswith("def ") or ln.startswith("async def "):
                def_idx = i
                break

    if def_idx is None:
        return text

    start_idx = def_idx
    for j in range(def_idx - 1, max(def_idx - 6, -1) - 1, -1):
        if lines[j].lstrip().startswith("@"):
            start_idx = j
        elif lines[j].strip() == "":
            start_idx = j
            continue
        else:
            break

    func_block_lines: List[str] = []
    func_block_lines.append(lines[def_idx])
    body_indent = None
    for ln in lines[def_idx + 1: def_idx + 50]:
        if ln.strip() == "":
            func_block_lines.append(ln)
            continue
        if ln.startswith(" ") or ln.startswith("\t"):
            if body_indent is None:
                m = re.match(r"^(\s+)", ln)
                body_indent = m.group(1) if m else None
            func_block_lines.append(ln)
        else:
            break
    func_block = "\n".join(func_block_lines)

    imports: List[str] = []
    prefix_lines = lines[:start_idx]
    for ln in reversed(prefix_lines[-max_import_lookback_lines:]):
        s = ln.strip()
        if s.startswith("from ") or s.startswith("import "):
            imports.insert(0, ln)
        elif s == "":
            continue
        else:
            break
    header = "\n".join(imports)
    if header:
        header = header.rstrip() + "\n\n"

    result = header + func_block

    if func_block.strip() == "" or len(func_block.strip()) < 5:
        return text
    if re.fullmatch(r"(\s*(from\s+\S+|import\s+\S+)\s*\n?)+", result.strip()):
        return text

    return result

def safe_execute(generated_code, test_code, entry_name):
    """Execute the generated code + HumanEval test code."""
    local_env = {}

    try:
        exec(generated_code, local_env)
        exec(test_code, local_env)

        candidate = local_env.get(entry_name, None)
        if candidate is None:
            return {"passed": False, "error": f"Function {entry_name} not defined"}

        check_fn = local_env.get("check", None)
        if check_fn is None:
            return {"passed": False, "error": "check() not defined in test"}

        check_fn(candidate)
        return {"passed": True}

    except Exception as e:
        return {"passed": False, "error": str(e)}

# ==============================================================================
# PROBE TRAINING
# ==============================================================================

def train_probe(model_tl, data_path="./results/generation.csv"):
    """Train probe on Pass/Fail data"""
    
    print("\n" + "="*70)
    print("PHASE 1: TRAINING PROBE")
    print("="*70)
    
    print(f"\n>>> Loading {data_path}...")
    df = pd.read_csv(data_path)
    print(f"✓ Loaded {len(df)} problems")
    
    print(">>> Loading HumanEval prompts...")
    dataset = load_dataset("openai_humaneval", split="test")
    
    activations = []
    labels = []
    
    print("\n>>> Extracting Layer 4 activations...")
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing"):
        problem = dataset[int(row['id'])]
        base_prompt = problem['prompt']
        
        # Direct prompt
        direct_act = get_activation(base_prompt, model_tl)
        direct_pass = row['direct_pass']
        activations.append(direct_act)
        labels.append(1 if direct_pass else 0)
        
        # CoT prompt
        cot_prompt = "# Let's think step by step:\n" + base_prompt
        cot_act = get_activation(cot_prompt, model_tl)
        cot_pass = row['cot_pass']
        activations.append(cot_act)
        labels.append(1 if cot_pass else 0)
    
    X = torch.stack(activations).to(DEVICE)
    y = torch.tensor(labels).long().to(DEVICE)
    
    n_pass = y.sum().item()
    n_fail = len(y) - n_pass
    print(f"\n✓ Extracted {len(y)} samples")
    print(f"  Passing: {n_pass} ({100*n_pass/len(y):.1f}%)")
    print(f"  Failing: {n_fail} ({100*n_fail/len(y):.1f}%)")
    
    print("\n>>> Training probe (200 epochs)...")
    probe = LinearProbe(X.shape[1]).to(DEVICE)
    optimizer = optim.Adam(probe.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(200):
        optimizer.zero_grad()
        logits = probe(X)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 50 == 0 or epoch == 0:
            with torch.no_grad():
                acc = (logits.argmax(1) == y).float().mean().item()
                print(f"  Epoch {epoch+1:3d}: loss={loss.item():.4f}, acc={acc:.2%}")
    
    with torch.no_grad():
        final_acc = (probe(X).argmax(1) == y).float().mean().item()
    
    print(f"\n✓ Probe trained: {final_acc:.2%} accuracy")
    
    os.makedirs("checkpoints", exist_ok=True)
    torch.save({
        'model_state_dict': probe.state_dict(),
        'accuracy': final_acc,
        'd_model': X.shape[1]
    }, PROBE_PATH)
    print(f"✓ Saved to: {PROBE_PATH}")
    
    return probe

# ==============================================================================
# CHECKPOINTING
# ==============================================================================

def save_checkpoint(results, last_idx):
    """Save progress checkpoint"""
    os.makedirs("checkpoints", exist_ok=True)
    checkpoint = {
        'last_completed': last_idx,
        'results': results,
        'timestamp': datetime.now().isoformat()
    }
    with open(CHECKPOINT_PATH, 'w') as f:
        json.dump(checkpoint, f, indent=2)

def load_checkpoint():
    """Load checkpoint if exists"""
    if os.path.exists(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH, 'r') as f:
            return json.load(f)
    return None

# ==============================================================================
# MAIN EVALUATION
# ==============================================================================

def run_evaluation(model, tokenizer, model_tl, probe, n_problems=50, resume=False):
    """
    For each problem:
    1. Score all strategies with probe
    2. Select highest-scoring strategy
    3. Generate code
    4. Compare to Direct, CoT, and Random selection
    """
    
    print("\n" + "="*70)
    print("PHASE 2: STRATEGY SELECTION EVALUATION")
    print("="*70)
    print(f"Strategies: {STRATEGY_NAMES}")
    print(f"Test problems: {TEST_OFFSET} to {TEST_OFFSET + n_problems - 1}")
    print("="*70)
    
    # Load dataset
    dataset = load_dataset("openai_humaneval", split="test")
    test_problems = [dataset[i] for i in range(TEST_OFFSET, min(TEST_OFFSET + n_problems, len(dataset)))]
    
    # Check for resume
    results = []
    start_idx = 0
    
    if resume and os.path.exists(CHECKPOINT_PATH):
        checkpoint = load_checkpoint()
        if checkpoint:
            print(f"\n>>> Found checkpoint: {len(checkpoint['results'])} problems completed")
            response = input("Resume? (y/n): ").strip().lower()
            if response == 'y':
                results = checkpoint['results']
                start_idx = checkpoint['last_completed'] + 1
                print(f"✓ Resuming from problem {start_idx}")
    
    # Track statistics
    strategy_selections = {name: 0 for name in STRATEGY_NAMES}
    
    print("\n>>> Running evaluation...")
    
    for idx in range(start_idx, len(test_problems)):
        problem = test_problems[idx]
        base_prompt = problem['prompt']
        entry_point = problem['entry_point']
        test = problem['test']
        
        # Score all strategies
        strategy_scores = {}
        for name, transform in STRATEGIES.items():
            modified = transform(base_prompt)
            score = score_prompt(modified, probe, model_tl)
            strategy_scores[name] = score
        
        # Select best strategy (probe-guided)
        best_strategy = max(strategy_scores, key=strategy_scores.get)
        best_score = strategy_scores[best_strategy]
        strategy_selections[best_strategy] += 1
        
        # Also track worst strategy for comparison
        worst_strategy = min(strategy_scores, key=strategy_scores.get)
        
        # Random strategy (for baseline)
        random_strategy = random.choice(STRATEGY_NAMES)
        
        # Generate with probe-selected strategy
        selected_prompt = STRATEGIES[best_strategy](base_prompt)
        selected_output = generate_code(selected_prompt, model, tokenizer)
        selected_code = extract_function_with_imports(selected_output, entry_point)
        selected_result = safe_execute(selected_code, test, entry_point)
        selected_passed = selected_result["passed"]
        
        # Generate with Direct (baseline)
        direct_prompt = STRATEGIES["direct"](base_prompt)
        direct_output = generate_code(direct_prompt, model, tokenizer)
        direct_code = extract_function_with_imports(direct_output, entry_point)
        direct_result = safe_execute(direct_code, test, entry_point)
        direct_passed = direct_result["passed"]
        
        # Generate with CoT (baseline)
        cot_prompt = STRATEGIES["cot"](base_prompt)
        cot_output = generate_code(cot_prompt, model, tokenizer)
        cot_code = extract_function_with_imports(cot_output, entry_point)
        cot_result = safe_execute(cot_code, test, entry_point)
        cot_passed = cot_result["passed"]
        
        # Generate with Random strategy (baseline)
        random_prompt = STRATEGIES[random_strategy](base_prompt)
        random_output = generate_code(random_prompt, model, tokenizer)
        random_code = extract_function_with_imports(random_output, entry_point)
        random_result = safe_execute(random_code, test, entry_point)
        random_passed = random_result["passed"]
        
        # Record result
        result = {
            'problem_id': TEST_OFFSET + idx,
            'task_id': problem['task_id'],
            'selected_strategy': best_strategy,
            'selected_score': best_score,
            'direct_score': strategy_scores['direct'],
            'cot_score': strategy_scores['cot'],
            'score_spread': best_score - strategy_scores[worst_strategy],
            'probe_selected_passed': selected_passed,
            'direct_passed': direct_passed,
            'cot_passed': cot_passed,
            'random_strategy': random_strategy,
            'random_passed': random_passed,
        }
        results.append(result)
        
        # Progress output
        n_completed = len(results)
        probe_rate = sum(r['probe_selected_passed'] for r in results) / n_completed
        direct_rate = sum(r['direct_passed'] for r in results) / n_completed
        cot_rate = sum(r['cot_passed'] for r in results) / n_completed
        
        print(f"\n[{idx}] {problem['task_id']}")
        print(f"  Scores: {' | '.join(f'{k}:{v:.3f}' for k,v in sorted(strategy_scores.items(), key=lambda x:-x[1]))}")
        print(f"  Selected: {best_strategy} (score={best_score:.3f})")
        print(f"  Results: Probe={selected_passed} | Direct={direct_passed} | CoT={cot_passed}")
        print(f"  Running: Probe {probe_rate:.1%} | Direct {direct_rate:.1%} | CoT {cot_rate:.1%}")
        
        # Checkpoint every 5 problems
        if n_completed % 5 == 0:
            save_checkpoint(results, idx)
            print(f"  💾 Checkpoint saved ({n_completed}/{len(test_problems)} problems)")
        
        # Cleanup
        gc.collect()
        torch.cuda.empty_cache()
    
    # Final results
    results_df = pd.DataFrame(results)
    
    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = f"{RESULTS_DIR}/strategy_selection_{timestamp}.csv"
    results_df.to_csv(results_file, index=False)
    
    # Summary statistics
    probe_rate = results_df['probe_selected_passed'].mean()
    direct_rate = results_df['direct_passed'].mean()
    cot_rate = results_df['cot_passed'].mean()
    random_rate = results_df['random_passed'].mean()
    
    print("\n" + "="*70)
    print("FINAL RESULTS")
    print("="*70)
    
    print(f"\n{'Method':<25} {'Pass@1':<12} {'Count'}")
    print("-" * 50)
    print(f"{'Direct (baseline)':<25} {direct_rate:.2%}        {results_df['direct_passed'].sum()}/{len(results_df)}")
    print(f"{'CoT (baseline)':<25} {cot_rate:.2%}        {results_df['cot_passed'].sum()}/{len(results_df)}")
    print(f"{'Random Selection':<25} {random_rate:.2%}        {results_df['random_passed'].sum()}/{len(results_df)}")
    print(f"{'Probe-Selected (ours)':<25} {probe_rate:.2%}        {results_df['probe_selected_passed'].sum()}/{len(results_df)}")
    
    print(f"\n📊 Improvement over Direct: {(probe_rate - direct_rate)*100:+.2f}%")
    print(f"📊 Improvement over CoT:    {(probe_rate - cot_rate)*100:+.2f}%")
    print(f"📊 Improvement over Random: {(probe_rate - random_rate)*100:+.2f}%")
    
    print(f"\n📈 Strategy Selection Distribution:")
    for name in sorted(strategy_selections, key=strategy_selections.get, reverse=True):
        count = strategy_selections[name]
        pct = count / len(results) * 100
        bar = "█" * int(pct / 2)
        print(f"  {name:<10}: {count:3d} ({pct:5.1f}%) {bar}")
    
    # Analysis: When did probe selection help?
    probe_only = ((results_df['probe_selected_passed'] == True) & 
                  (results_df['direct_passed'] == False)).sum()
    direct_only = ((results_df['probe_selected_passed'] == False) & 
                   (results_df['direct_passed'] == True)).sum()
    both_pass = ((results_df['probe_selected_passed'] == True) & 
                 (results_df['direct_passed'] == True)).sum()
    both_fail = ((results_df['probe_selected_passed'] == False) & 
                 (results_df['direct_passed'] == False)).sum()
    
    print(f"\n🔍 Probe vs Direct Analysis:")
    print(f"  Both pass:       {both_pass}")
    print(f"  Both fail:       {both_fail}")
    print(f"  Probe wins:      {probe_only} (probe passes, direct fails)")
    print(f"  Direct wins:     {direct_only} (direct passes, probe fails)")
    
    print(f"\n✓ Results saved to: {results_file}")
    
    # Cleanup checkpoint
    if os.path.exists(CHECKPOINT_PATH):
        os.remove(CHECKPOINT_PATH)
        print("✓ Checkpoint cleaned up")
    
    return results_df

# ==============================================================================
# MAIN
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description='Probe-Based Strategy Selector')
    parser.add_argument('--test', type=int, default=DEFAULT_TEST_PROBLEMS,
                       help='Number of test problems')
    parser.add_argument('--resume', action='store_true',
                       help='Resume from checkpoint')
    args = parser.parse_args()
    
    print("="*70)
    print("PROBE-BASED PROMPT STRATEGY SELECTOR")
    print("="*70)
    print(f"Device: {DEVICE}")
    print(f"Strategies: {len(STRATEGIES)} options")
    print(f"Test problems: {args.test}")
    print("="*70)
    
    # Load CodeLlama
    print("\n>>> Loading CodeLlama-7b...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map=DEVICE,
        torch_dtype=torch.float16,
        token=True,
        low_cpu_mem_usage=True
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=True)
    tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    print("✓ CodeLlama loaded")
    
    # Load TransformerLens
    print("\n>>> Loading TransformerLens wrapper...")
    model_tl = HookedTransformer.from_pretrained(
        "CodeLlama-7b-hf",
        hf_model=model,
        tokenizer=tokenizer,
        device=DEVICE,
        fold_ln=False,
        center_writing_weights=False,
        center_unembed=False,
        dtype=torch.float16
    )
    model_tl.eval()
    print("✓ TransformerLens loaded")
    
    # Load or train probe
    if os.path.exists(PROBE_PATH):
        print(f"\n>>> Loading probe from {PROBE_PATH}...")
        checkpoint = torch.load(PROBE_PATH)
        probe = LinearProbe(checkpoint.get('d_model', 4096)).to(DEVICE)
        probe.load_state_dict(checkpoint['model_state_dict'])
        probe.eval()
        print(f"✓ Probe loaded (accuracy: {checkpoint.get('accuracy', 'N/A'):.2%})")
    else:
        probe = train_probe(model_tl)
    
    # Run evaluation
    run_evaluation(model, tokenizer, model_tl, probe, 
                  n_problems=args.test, resume=args.resume)
    
    print("\n" + "="*70)
    print("✓ COMPLETE")
    print("="*70)

if __name__ == "__main__":
    main()
