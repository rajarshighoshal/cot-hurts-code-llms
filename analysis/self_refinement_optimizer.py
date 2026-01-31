#!/usr/bin/env python3
"""
SELF-REFINEMENT PROMPT OPTIMIZER

CodeLlama refines its own prompts, guided by activation-based probe.
Uses beam search: Generate variations → Score → Keep best → Refine further

Usage:
  python self_refinement_optimizer.py                    # Fresh start
  python self_refinement_optimizer.py --resume           # Resume from checkpoint
  python self_refinement_optimizer.py --test-problems 10 # Quick test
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
from tqdm import tqdm
import argparse
from datetime import datetime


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

# Beam search settings
ROUND1_VARIATIONS = 4
ROUND1_KEEP = 2
ROUND2_PER_CANDIDATE = 2
TEMPERATURES = [0.6, 0.8, 1.0, 1.2]  # For diversity

# Paths
CHECKPOINT_PATH = "checkpoints/self_refinement_progress.json"
PROBE_PATH = "checkpoints/probe_selfrefinement_layer4.pt"
RESULTS_DIR = "results"

# GPU Safety for PACE
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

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
# CORE FUNCTIONS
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

def generate_with_temperature(prompt, model, tokenizer, max_new_tokens=100, temperature=1.0):
    """Generate completion with temperature sampling"""
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    input_ids = inputs["input_ids"]
    generated = input_ids.clone()
    
    with torch.no_grad():
        for _ in range(max_new_tokens):
            outputs = model(input_ids=generated)
            logits = outputs.logits[:, -1, :] / temperature
            
            if temperature < 0.1:
                # Greedy
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                # Sample
                probs = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            
            if next_token.item() == tokenizer.eos_token_id:
                break
            
            generated = torch.cat([generated, next_token], dim=1)
            
            # Stop at newline after some content (for comment generation)
            decoded = tokenizer.decode(generated[0][input_ids.shape[1]:])
            if '\n' in decoded and len(decoded.strip()) > 10:
                break
    
    return tokenizer.decode(generated[0], skip_special_tokens=True)

def generate_code(prompt, model, tokenizer, max_new_tokens=512):
    """Generate code using manual greedy decode (matches codellama_generation.py)"""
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
            
            # Stop on EOS
            if next_token.item() == eos_id:
                break
    
    return tokenizer.decode(generated[0], skip_special_tokens=True)

def self_refine_prompt(base_prompt, model, tokenizer, temperature=1.0):
    """
    Use CodeLlama to generate a refined version of the prompt.
    Uses completion-style prompting to add helpful comments.
    """
    
    # Meta-prompt: Show CodeLlama the pattern of adding planning comments
    meta_prompt = f'''# Example: Adding a planning comment to help solve the problem

# Original:
def multiply(a, b):
    """Multiply two numbers."""

# With planning comment:
# Plan: Take two inputs and return their product
def multiply(a, b):
    """Multiply two numbers."""

# Original:
def reverse_string(s):
    """Reverse a string."""

# With planning comment:
# Approach: Convert to list, reverse, join back
def reverse_string(s):
    """Reverse a string."""

# Original:
{base_prompt}
# With planning comment:
'''
    
    # Generate the planning comment
    output = generate_with_temperature(meta_prompt, model, tokenizer, 
                                       max_new_tokens=60, temperature=temperature)
    
    # Extract just the generated part
    generated_part = output[len(meta_prompt):].strip()
    
    # Clean up: get just the comment line(s)
    lines = generated_part.split('\n')
    comment_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith('#'):
            comment_lines.append(stripped)
        elif stripped.startswith('def '):
            break  # Stop when we hit the function
        elif len(comment_lines) > 0:
            break  # Stop after comments end
    
    # If we got valid comments, prepend them to base prompt
    if comment_lines:
        refined = '\n'.join(comment_lines) + '\n' + base_prompt
    else:
        # Fallback: use a simple prefix
        fallback_prefixes = [
            "# Let's solve this step by step:",
            "# Think carefully about edge cases:",
            "# Plan the solution first:",
            "# Consider the requirements:",
        ]
        import random
        refined = random.choice(fallback_prefixes) + '\n' + base_prompt
    
    return refined

def extract_function_with_imports(generated_text: str, entry_name: str, max_import_lookback_lines: int = 20) -> str:
    """
    Robust extractor (from codellama_generation.py):
      - Prefer def <entry_name>(...) exactly
      - Fallback to first top-level def if entry_name not found
      - Include decorators immediately above def
      - Capture full indented block after def (function body)
      - Prepend nearby import lines (up to max_import_lookback_lines)
      - If extraction yields only imports or empty, return full generated_text as fallback
    """
    import re
    from typing import List
    
    text = generated_text.replace("\r\n", "\n")
    lines = text.splitlines()

    # Helper: find def index matching entry_name exactly
    def_idx = None
    for i, ln in enumerate(lines):
        stripped = ln.lstrip()
        if stripped.startswith(f"def {entry_name}(") or stripped.startswith(f"async def {entry_name}("):
            def_idx = i
            break

    # Fallback: first top-level def (no indent) if exact not found
    if def_idx is None:
        for i, ln in enumerate(lines):
            if ln.startswith("def ") or ln.startswith("async def "):
                def_idx = i
                break

    if def_idx is None:
        # No def found at all — return full text as fallback
        return text

    # If there are decorators immediately above, include them
    start_idx = def_idx
    for j in range(def_idx - 1, max(def_idx - 6, -1) - 1, -1):  # look up to 5 lines for decorators/imports
        if lines[j].lstrip().startswith("@"):
            start_idx = j
        elif lines[j].strip() == "":
            # allow blank lines between decorators and def, but don't go past non-decorator lines
            start_idx = j
            continue
        else:
            break

    # Capture function block: include the def line and all subsequent lines indented or blank
    func_block_lines: List[str] = []
    func_block_lines.append(lines[def_idx])
    # Determine indentation level of function body by looking at next non-blank line after def
    body_indent = None
    for ln in lines[def_idx + 1: def_idx + 50]:  # limit search to next 50 lines
        if ln.strip() == "":
            func_block_lines.append(ln)
            continue
        # if line starts with whitespace, capture indent
        if ln.startswith(" ") or ln.startswith("\t"):
            # record indent for body if not seen
            if body_indent is None:
                # count leading spaces/tabs
                m = re.match(r"^(\s+)", ln)
                body_indent = m.group(1) if m else None
            func_block_lines.append(ln)
        else:
            # reached next top-level statement -> stop
            break
    func_block = "\n".join(func_block_lines)

    # Look backwards for import lines (up to max_import_lookback_lines)
    imports: List[str] = []
    prefix_lines = lines[:start_idx]
    for ln in reversed(prefix_lines[-max_import_lookback_lines:]):
        s = ln.strip()
        if s.startswith("from ") or s.startswith("import "):
            imports.insert(0, ln)
        elif s == "":
            # allow blank lines between imports and def
            continue
        else:
            # stop at first non-import, non-blank line
            break
    header = "\n".join(imports)
    if header:
        header = header.rstrip() + "\n\n"

    result = header + func_block

    # Defensive fallback: if result is empty or only imports, return full text
    if func_block.strip() == "" or len(func_block.strip()) < 5:
        return text
    # If result contains only imports (no def), fallback too
    if re.fullmatch(r"(\s*(from\s+\S+|import\s+\S+)\s*\n?)+", result.strip()):
        return text

    return result


def safe_execute(generated_code, test_code, entry_name):
    """
    Execute the generated code + HumanEval test code.
    Then call check(<entrypoint>) exactly like HumanEval expects.
    Returns dict with 'passed' boolean.
    """
    local_env = {}

    try:
        # Load generated code
        exec(generated_code, local_env)

        # Load test code
        exec(test_code, local_env)

        # Get the function defined by the model
        candidate = local_env.get(entry_name, None)
        if candidate is None:
            return {"passed": False, "error": f"Function {entry_name} not defined"}

        # Get original HumanEval check() function
        check_fn = local_env.get("check", None)
        if check_fn is None:
            return {"passed": False, "error": "check() not defined in test"}

        # Run test
        check_fn(candidate)
        return {"passed": True}

    except Exception as e:
        return {"passed": False, "error": str(e)}

# ==============================================================================
# BEAM SEARCH REFINEMENT
# ==============================================================================

def beam_search_refine(base_prompt, model, tokenizer, probe, model_tl):
    """
    Beam search refinement:
    Round 1: Generate 4 variations → Score → Keep top 2
    Round 2: For each top 2, generate 2 more → Score all → Keep top 1
    """
    
    # Track all candidates with scores
    initial_score = score_prompt(base_prompt, probe, model_tl)
    
    # Round 1: Generate ROUND1_VARIATIONS variations
    round1_candidates = [(base_prompt, initial_score)]  # Include original
    
    for i, temp in enumerate(TEMPERATURES[:ROUND1_VARIATIONS]):
        try:
            refined = self_refine_prompt(base_prompt, model, tokenizer, temperature=temp)
            score = score_prompt(refined, probe, model_tl)
            round1_candidates.append((refined, score))
        except Exception as e:
            # If generation fails, skip
            continue
    
    # Keep top ROUND1_KEEP
    round1_candidates.sort(key=lambda x: x[1], reverse=True)
    top_candidates = round1_candidates[:ROUND1_KEEP]
    
    # Round 2: For each top candidate, generate ROUND2_PER_CANDIDATE more
    round2_candidates = []
    
    for candidate_prompt, candidate_score in top_candidates:
        round2_candidates.append((candidate_prompt, candidate_score))  # Keep original
        
        for j in range(ROUND2_PER_CANDIDATE):
            try:
                temp = TEMPERATURES[j % len(TEMPERATURES)]
                refined = self_refine_prompt(candidate_prompt, model, tokenizer, temperature=temp)
                score = score_prompt(refined, probe, model_tl)
                round2_candidates.append((refined, score))
            except:
                continue
    
    # Select best
    round2_candidates.sort(key=lambda x: x[1], reverse=True)
    best_prompt, best_score = round2_candidates[0]
    
    return {
        'best_prompt': best_prompt,
        'best_score': best_score,
        'initial_score': initial_score,
        'num_candidates_evaluated': len(round1_candidates) + len(round2_candidates),
        'improved': best_score > initial_score
    }

# ==============================================================================
# PROBE TRAINING
# ==============================================================================

def train_probe_from_data(model_tl, data_path="./results/generation.csv"):
    """Train probe on existing Pass/Fail data"""
    
    print("\n" + "="*70)
    print("TRAINING PROBE FROM PASS/FAIL DATA")
    print("="*70)
    
    # Load data
    print(f"\n>>> Loading {data_path}...")
    df = pd.read_csv(data_path)
    print(f"✓ Loaded {len(df)} problems")
    
    # Load HumanEval for prompts
    print(">>> Loading HumanEval prompts...")
    dataset = load_dataset("openai_humaneval", split="test")
    
    # Collect activations and labels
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
    
    # Train probe
    print("\n>>> Training probe...")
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
    
    # Final accuracy
    with torch.no_grad():
        final_acc = (probe(X).argmax(1) == y).float().mean().item()
    
    print(f"\n✓ Probe trained: {final_acc:.2%} accuracy")
    
    # Save probe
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

def run_evaluation(model, tokenizer, model_tl, probe, n_problems=50, start_idx=0, resume_results=None):
    """Run beam search refinement evaluation on HumanEval"""
    
    print("\n" + "="*70)
    print("SELF-REFINEMENT EVALUATION")
    print("="*70)
    print(f"Problems: {n_problems}")
    print(f"Beam search: {ROUND1_VARIATIONS} → top {ROUND1_KEEP} → {ROUND2_PER_CANDIDATE} each")
    print("="*70)
    
    # Load dataset
    dataset = load_dataset("openai_humaneval", split="test")
    
    # Use problems 50-99 (unseen during probe training on 0-49)
    TEST_OFFSET = 50
    test_problems = [dataset[i] for i in range(TEST_OFFSET, min(TEST_OFFSET + n_problems, len(dataset)))]
    print(f"Testing on problems {TEST_OFFSET}-{TEST_OFFSET + len(test_problems) - 1} (unseen during training)")
    
    # Initialize results
    results = resume_results if resume_results else []
    
    # Statistics tracking
    evolved_passes = sum(1 for r in results if r.get('evolved_passed', False))
    direct_passes = sum(1 for r in results if r.get('direct_passed', False))
    
    # Process problems
    for idx in range(start_idx, len(test_problems)):
        problem = test_problems[idx]
        base_prompt = problem['prompt']
        entry_point = problem['entry_point']
        test = problem['test']
        
        print(f"\n[Problem {idx}] {problem['task_id']}")
        
        # Beam search refinement
        refinement = beam_search_refine(base_prompt, model, tokenizer, probe, model_tl)
        
        # Generate code with refined prompt
        evolved_output = generate_code(refinement['best_prompt'], model, tokenizer)
        evolved_code = extract_function_with_imports(evolved_output, entry_point)
        evolved_result = safe_execute(evolved_code, test, entry_point)
        evolved_passed = evolved_result["passed"]
        
        # Generate baseline (direct)
        direct_output = generate_code(base_prompt, model, tokenizer)
        direct_code = extract_function_with_imports(direct_output, entry_point)
        direct_result = safe_execute(direct_code, test, entry_point)
        direct_passed = direct_result["passed"]
        
        # Update stats
        if evolved_passed:
            evolved_passes += 1
        if direct_passed:
            direct_passes += 1
        
        n_completed = len(results) + 1
        
        # Record result
        result = {
            'problem_id': TEST_OFFSET + idx,  # Actual HumanEval problem number
            'task_id': problem['task_id'],
            'initial_score': refinement['initial_score'],
            'final_score': refinement['best_score'],
            'score_delta': refinement['best_score'] - refinement['initial_score'],
            'num_candidates': refinement['num_candidates_evaluated'],
            'evolved_passed': evolved_passed,
            'direct_passed': direct_passed,
            'best_prompt_preview': refinement['best_prompt'][:200]  # First 200 chars
        }
        results.append(result)
        
        # Progress output
        delta = refinement['best_score'] - refinement['initial_score']
        delta_str = f"+{delta:.3f}" if delta >= 0 else f"{delta:.3f}"
        print(f"  Initial: {refinement['initial_score']:.3f} → Final: {refinement['best_score']:.3f} ({delta_str})")
        print(f"  Evolved: {'PASS ✓' if evolved_passed else 'FAIL ✗'}  |  Direct: {'PASS ✓' if direct_passed else 'FAIL ✗'}")
        print(f"  Running: Evolved {100*evolved_passes/n_completed:.1f}% vs Direct {100*direct_passes/n_completed:.1f}%")
        
        # Checkpoint every 5 problems
        if n_completed % 5 == 0:
            save_checkpoint(results, idx)
            print(f"  💾 Checkpoint saved ({n_completed} problems)")
        
        # Cleanup
        gc.collect()
        torch.cuda.empty_cache()
    
    # Final save
    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = f"{RESULTS_DIR}/self_refinement_{timestamp}.csv"
    
    results_df = pd.DataFrame(results)
    results_df.to_csv(results_file, index=False)
    
    # Summary
    print("\n" + "="*70)
    print("FINAL RESULTS")
    print("="*70)
    
    evolved_rate = results_df['evolved_passed'].mean()
    direct_rate = results_df['direct_passed'].mean()
    avg_delta = results_df['score_delta'].mean()
    improved_pct = (results_df['score_delta'] > 0).mean()
    
    print(f"\n{'Method':<20} {'Pass@1':<12} {'Count'}")
    print("-" * 45)
    print(f"{'Direct (baseline)':<20} {direct_rate:.2%}        {results_df['direct_passed'].sum()}/{len(results_df)}")
    print(f"{'Self-Refined':<20} {evolved_rate:.2%}        {results_df['evolved_passed'].sum()}/{len(results_df)}")
    
    print(f"\nImprovement: {(evolved_rate - direct_rate)*100:+.2f}%")
    print(f"\nRefinement Statistics:")
    print(f"  Avg score delta: {avg_delta:+.4f}")
    print(f"  Problems improved: {improved_pct:.1%}")
    
    print(f"\n✓ Results saved to: {results_file}")
    
    # Clean up checkpoint
    if os.path.exists(CHECKPOINT_PATH):
        os.remove(CHECKPOINT_PATH)
        print("✓ Checkpoint cleaned up")
    
    return results_df

# ==============================================================================
# MAIN
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description='Self-Refinement Prompt Optimizer')
    parser.add_argument('--test-problems', type=int, default=50,
                       help='Number of problems to test')
    parser.add_argument('--resume', action='store_true',
                       help='Resume from checkpoint')
    parser.add_argument('--probe-path', type=str, default=PROBE_PATH,
                       help='Path to trained probe (will train if not found)')
    args = parser.parse_args()
    
    print("="*70)
    print("SELF-REFINEMENT PROMPT OPTIMIZER")
    print("="*70)
    print(f"Device: {DEVICE}")
    print(f"Test problems: {args.test_problems}")
    print(f"Beam search: {ROUND1_VARIATIONS} → {ROUND1_KEEP} → {ROUND2_PER_CANDIDATE}")
    print("="*70)
    
    # Check for resume
    start_idx = 0
    resume_results = None
    
    if args.resume or os.path.exists(CHECKPOINT_PATH):
        checkpoint = load_checkpoint()
        if checkpoint:
            print(f"\n>>> Found checkpoint: {checkpoint['last_completed']+1} problems completed")
            response = input("Resume from checkpoint? (y/n): ").strip().lower()
            if response == 'y':
                start_idx = checkpoint['last_completed'] + 1
                resume_results = checkpoint['results']
                print(f"✓ Resuming from problem {start_idx}")
    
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
    if os.path.exists(args.probe_path):
        print(f"\n>>> Loading probe from {args.probe_path}...")
        checkpoint = torch.load(args.probe_path)
        probe = LinearProbe(checkpoint.get('d_model', 4096)).to(DEVICE)
        probe.load_state_dict(checkpoint['model_state_dict'])
        probe.eval()
        print(f"✓ Probe loaded (accuracy: {checkpoint.get('accuracy', 'N/A'):.2%})")
    else:
        print(f"\n>>> Probe not found, training from data...")
        probe = train_probe_from_data(model_tl)
    
    # Run evaluation
    run_evaluation(
        model, tokenizer, model_tl, probe,
        n_problems=args.test_problems,
        start_idx=start_idx,
        resume_results=resume_results
    )
    
    print("\n" + "="*70)
    print("✓ COMPLETE")
    print("="*70)

if __name__ == "__main__":
    main()
