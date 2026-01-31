#!/usr/bin/env python3
"""
ACTIVATION-GUIDED EVOLUTIONARY PROMPT OPTIMIZER

1. Learn from Pass/Fail data: What Layer 4 activations lead to success?
2. Train probe: Passing activations (1) vs Failing activations (0)
3. Use FLAN-T5 to generate prompt variations
4. Evolve prompts toward "good" activation patterns
5. Test on new problems

Usage:
  python activation_evolutionary_optimizer.py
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
from tqdm import tqdm
import json
from datetime import datetime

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
META_MODEL_NAME = "google/flan-t5-base"
PROBE_LAYER = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Evolutionary parameters
N_VARIATIONS = 8  # Generate 8 variations per prompt
N_GENERATIONS = 3  # Evolve for 3 generations
POPULATION_SIZE = 3  # Keep top 3 each generation
TEST_PROBLEMS = 50  # Test on 50 new problems

# Generation
MAX_NEW_TOKENS = 512

# GPU Safety
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

print("="*80)
print("ACTIVATION-GUIDED EVOLUTIONARY PROMPT OPTIMIZER")
print("="*80)
print(f"Device: {DEVICE}")
print(f"Variations per prompt: {N_VARIATIONS}")
print(f"Generations: {N_GENERATIONS}")
print(f"Test problems: {TEST_PROBLEMS}")
print("="*80)

# ==============================================================================
# MODELS
# ==============================================================================

class LinearProbe(nn.Module):
    """Binary classifier: Failing (0) vs Passing (1) activations"""
    def __init__(self, d_model=4096):
        super().__init__()
        self.net = nn.Linear(d_model, 2)
    
    def forward(self, x):
        return self.net(x)

def get_activation_layer4(text, model_tl):
    """Extract Layer 4 activation"""
    hook = f"blocks.{PROBE_LAYER}.hook_resid_post"
    with torch.no_grad():
        _, cache = model_tl.run_with_cache([text])
        act = cache[hook][0, -1, :].detach().float().cpu()
        del cache
        torch.cuda.empty_cache()
    return act

def score_prompt(prompt, probe, model_tl):
    """Score prompt quality - higher = more likely to pass"""
    act = get_activation_layer4(prompt, model_tl).to(DEVICE)
    with torch.no_grad():
        logits = probe(act.unsqueeze(0))
        score = torch.softmax(logits, dim=1)[0, 1].item()  # P(pass)
    return score

# ==============================================================================
# GENERATION & EXECUTION
# ==============================================================================

def generate_code(prompt, model, tokenizer):
    """Generate code using manual greedy decode (matches codellama_generation.py)"""
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(DEVICE)
    generated = input_ids.clone()
    
    eos_id = tokenizer.eos_token_id
    
    model.eval()
    with torch.no_grad():
        for _ in range(MAX_NEW_TOKENS):
            outputs = model(input_ids=generated)
            logits = outputs.logits
            next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)
            
            # Stop on EOS
            if next_token.item() == eos_id:
                break
    
    return tokenizer.decode(generated[0], skip_special_tokens=True)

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
# FLAN-T5 PROMPT GENERATION
# ==============================================================================

def generate_prompt_variation(base_prompt, meta_model, meta_tokenizer, temperature=0.9):
    """Generate a variation of the prompt using FLAN-T5"""
    
    meta_instruction = f"""Rewrite this Python function prompt to make it clearer and more effective for code generation. Keep the function signature and docstring structure.

Original:
{base_prompt}

Improved version:"""
    
    inputs = meta_tokenizer(
        meta_instruction,
        return_tensors="pt",
        max_length=512,
        truncation=True
    ).to(DEVICE)
    
    # Manual decode with temperature
    input_ids = inputs["input_ids"]
    attention_mask = inputs.get("attention_mask", None)
    
    with torch.no_grad():
        encoder_outputs = meta_model.get_encoder()(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        decoder_input_ids = torch.tensor([[meta_model.config.decoder_start_token_id]], device=DEVICE)
        
        for _ in range(150):
            outputs = meta_model(
                encoder_outputs=encoder_outputs,
                decoder_input_ids=decoder_input_ids,
                attention_mask=attention_mask
            )
            
            next_token_logits = outputs.logits[:, -1, :] / temperature
            probs = torch.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            if next_token.item() == meta_tokenizer.eos_token_id:
                break
            
            decoder_input_ids = torch.cat([decoder_input_ids, next_token], dim=-1)
    
    refined = meta_tokenizer.decode(decoder_input_ids[0], skip_special_tokens=True)
    refined = refined.strip()
    
    # Fallback if generation fails
    if len(refined) < 20 or refined == base_prompt.strip():
        prefixes = [
            "# Efficient solution:\n",
            "# Clean implementation:\n",
            "# Optimized approach:\n",
            "# Robust solution:\n",
        ]
        return np.random.choice(prefixes) + base_prompt
    
    return refined

# ==============================================================================
# PHASE 1: TRAIN PROBE FROM EXISTING DATA
# ==============================================================================

def train_probe_from_data(generation_csv, model_tl):
    """Train probe on existing Pass/Fail data"""
    
    print("\n" + "="*80)
    print("PHASE 1: TRAINING PROBE FROM EXISTING DATA")
    print("="*80)
    
    # Load data
    print(f"\n>>> Loading {generation_csv}...")
    df = pd.read_csv(generation_csv)
    print(f"✓ Loaded {len(df)} problems")
    
    # Load HumanEval to get prompts
    print("\n>>> Loading HumanEval prompts...")
    dataset = load_dataset("openai_humaneval", split="test")
    
    # Extract activations for all prompts
    print("\n>>> Extracting Layer 4 activations...")
    
    activations = []
    labels = []
    
    for idx in tqdm(range(len(df)), desc="Processing"):
        problem = dataset[int(df.iloc[idx]['id'])]
        base_prompt = problem['prompt']
        
        # Direct prompt
        direct_pass = df.iloc[idx]['direct_pass']
        direct_act = get_activation_layer4(base_prompt, model_tl)
        activations.append(direct_act)
        labels.append(1 if direct_pass else 0)
        
        # CoT prompt
        cot_prompt = "# Let's think step by step:\n" + base_prompt
        cot_pass = df.iloc[idx]['cot_pass']
        cot_act = get_activation_layer4(cot_prompt, model_tl)
        activations.append(cot_act)
        labels.append(1 if cot_pass else 0)
    
    X = torch.stack(activations).to(DEVICE)
    y = torch.tensor(labels).long().to(DEVICE)
    
    # Statistics
    n_pass = (y == 1).sum().item()
    n_fail = (y == 0).sum().item()
    
    print(f"\n✓ Extracted {len(activations)} samples")
    print(f"  Passing: {n_pass} ({n_pass/len(y):.1%})")
    print(f"  Failing: {n_fail} ({n_fail/len(y):.1%})")
    
    # Train probe
    print(f"\n>>> Training probe...")
    
    probe = LinearProbe(model_tl.cfg.d_model).to(DEVICE)
    optimizer = optim.Adam(probe.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(200):
        optimizer.zero_grad()
        logits = probe(X)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 40 == 0 or epoch == 0:
            with torch.no_grad():
                acc = (logits.argmax(1) == y).float().mean().item()
                print(f"  Epoch {epoch+1:3d}: loss={loss.item():.4f}, acc={acc:.2%}")
    
    # Final metrics
    with torch.no_grad():
        final_logits = probe(X)
        final_acc = (final_logits.argmax(1) == y).float().mean().item()
    
    print(f"\n✓ Probe trained: {final_acc:.2%} accuracy")
    
    # Save probe
    os.makedirs('checkpoints', exist_ok=True)
    checkpoint_path = f"checkpoints/probe_evolutionary_layer{PROBE_LAYER}_acc{final_acc:.2f}.pt"
    torch.save({
        'model_state_dict': probe.state_dict(),
        'accuracy': final_acc,
    }, checkpoint_path)
    print(f"✓ Saved to: {checkpoint_path}")
    
    return probe

# ==============================================================================
# PHASE 2: EVOLUTIONARY OPTIMIZATION
# ==============================================================================

def evolve_prompt(base_prompt, probe, model_tl, meta_model, meta_tokenizer):
    """Evolve prompt using activation-guided selection"""
    
    population = [base_prompt]
    history = []
    
    for generation in range(N_GENERATIONS):
        # Generate variations
        candidates = []
        
        for parent in population:
            for _ in range(N_VARIATIONS // len(population)):
                # Use different temperatures for diversity
                temp = np.random.uniform(0.7, 1.2)
                variation = generate_prompt_variation(parent, meta_model, meta_tokenizer, temp)
                score = score_prompt(variation, probe, model_tl)
                candidates.append((variation, score))
        
        # Sort by score
        candidates.sort(key=lambda x: -x[1])
        
        # Keep top performers
        population = [c[0] for c in candidates[:POPULATION_SIZE]]
        best_score = candidates[0][1]
        
        history.append({
            'generation': generation,
            'best_score': best_score,
            'best_prompt': population[0]
        })
    
    return population[0], history  # Return best prompt

# ==============================================================================
# PHASE 3: EVALUATION
# ==============================================================================

def evaluate_on_humaneval(probe, codellama, tokenizer, model_tl, meta_model, meta_tokenizer, resume_from=None):
    """Evaluate evolutionary optimizer on HumanEval with checkpointing"""
    
    print("\n" + "="*80)
    print("PHASE 2: EVOLUTIONARY OPTIMIZATION & EVALUATION")
    print("="*80)
    
    # Load HumanEval
    print("\n>>> Loading HumanEval test set...")
    dataset = load_dataset("openai_humaneval", split="test")
    
    # Use problems 50-100 (unseen during probe training)
    test_problems = [dataset[i] for i in range(50, min(50 + TEST_PROBLEMS, len(dataset)))]
    print(f"✓ Testing on {len(test_problems)} problems (indices 50-{49+len(test_problems)})")
    
    # Check for existing checkpoint
    checkpoint_file = 'checkpoints/evolutionary_progress.json'
    results = []
    start_idx = 0
    
    if resume_from and os.path.exists(resume_from):
        print(f"\n>>> Resuming from checkpoint: {resume_from}")
        with open(resume_from, 'r') as f:
            checkpoint_data = json.load(f)
            results = checkpoint_data['results']
            start_idx = checkpoint_data['last_completed'] + 1
        print(f"✓ Loaded {len(results)} completed problems, resuming from problem {start_idx}")
    elif os.path.exists(checkpoint_file):
        print(f"\n>>> Found existing checkpoint: {checkpoint_file}")
        response = input("Resume from checkpoint? (y/n): ")
        if response.lower() == 'y':
            with open(checkpoint_file, 'r') as f:
                checkpoint_data = json.load(f)
                results = checkpoint_data['results']
                start_idx = checkpoint_data['last_completed'] + 1
            print(f"✓ Resuming from problem {start_idx}")
    
    print("\n>>> Running evolutionary optimization...")
    
    for idx in range(start_idx, len(test_problems)):
        problem = test_problems[idx]
        base_prompt = problem['prompt']
        
        # Evolve prompt
        optimized_prompt, history = evolve_prompt(
            base_prompt, probe, model_tl, meta_model, meta_tokenizer
        )
        
        # Generate with optimized prompt
        raw_output = generate_code(optimized_prompt, codellama, tokenizer)
        code = extract_function_with_imports(raw_output, problem['entry_point'])
        result = safe_execute(code, problem['test'], problem['entry_point'])
        evolved_passed = result["passed"]
        
        # Also test with direct baseline
        raw_direct = generate_code(base_prompt, codellama, tokenizer)
        code_direct = extract_function_with_imports(raw_direct, problem['entry_point'])
        result_direct = safe_execute(code_direct, problem['test'], problem['entry_point'])
        direct_passed = result_direct["passed"]
        
        results.append({
            'problem_id': 50 + idx,
            'task_id': problem['task_id'],
            'initial_score': history[0]['best_score'],
            'final_score': history[-1]['best_score'],
            'score_improvement': history[-1]['best_score'] - history[0]['best_score'],
            'evolved_passed': evolved_passed,
            'direct_passed': direct_passed,
        })
        
        # Progress
        if idx < 3 or (idx + 1) % 10 == 0:
            print(f"\nProblem {idx} [{problem['task_id']}]:")
            print(f"  Initial score: {history[0]['best_score']:.3f}")
            print(f"  Final score:   {history[-1]['best_score']:.3f} ({history[-1]['best_score'] - history[0]['best_score']:+.3f})")
            print(f"  Evolved: {'PASS ✓' if evolved_passed else 'FAIL ✗'}")
            print(f"  Direct:  {'PASS ✓' if direct_passed else 'FAIL ✗'}")
            
            # Show running stats
            completed = len(results)
            evolved_so_far = sum(r['evolved_passed'] for r in results) / completed
            direct_so_far = sum(r['direct_passed'] for r in results) / completed
            print(f"  Running: Evolved {evolved_so_far:.1%} vs Direct {direct_so_far:.1%}")
        
        # Save checkpoint every 5 problems
        if (idx + 1) % 5 == 0:
            os.makedirs('checkpoints', exist_ok=True)
            checkpoint_data = {
                'last_completed': idx,
                'results': results,
                'timestamp': datetime.now().isoformat()
            }
            with open(checkpoint_file, 'w') as f:
                json.dump(checkpoint_data, f, indent=2)
            print(f"  💾 Checkpoint saved ({idx + 1}/{len(test_problems)} problems)")
        
        # Cleanup
        if (idx + 1) % 10 == 0:
            gc.collect()
            torch.cuda.empty_cache()
    
    # Remove checkpoint file when complete
    if os.path.exists(checkpoint_file):
        os.remove(checkpoint_file)
        print(f"\n✓ Removed checkpoint file (run complete)")
    
    return pd.DataFrame(results)

# ==============================================================================
# MAIN
# ==============================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', type=str, default=None, 
                       help='Path to checkpoint file to resume from')
    args = parser.parse_args()
    
    # Load models
    print("\n>>> Loading CodeLlama-7b...")
    codellama = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, device_map=DEVICE, torch_dtype=torch.float16, token=True, low_cpu_mem_usage=True
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=True)
    tokenizer.pad_token = tokenizer.eos_token
    codellama.eval()
    print("✓ CodeLlama loaded")
    
    print("\n>>> Loading TransformerLens...")
    model_tl = HookedTransformer.from_pretrained(
        "CodeLlama-7b-hf", hf_model=codellama, tokenizer=tokenizer, device=DEVICE,
        fold_ln=False, center_writing_weights=False, center_unembed=False, dtype=torch.float16
    )
    model_tl.eval()
    print("✓ TransformerLens loaded")
    
    print("\n>>> Loading FLAN-T5-base...")
    meta_model = T5ForConditionalGeneration.from_pretrained(
        META_MODEL_NAME, device_map=DEVICE, torch_dtype=torch.float16
    )
    meta_tokenizer = AutoTokenizer.from_pretrained(META_MODEL_NAME)
    meta_model.eval()
    print("✓ FLAN-T5 loaded")
    
    # Phase 1: Train probe (skip if resuming with existing probe)
    probe_checkpoint = 'checkpoints/probe_evolutionary_layer4_acc0.76.pt'
    if args.resume and os.path.exists(probe_checkpoint):
        print(f"\n>>> Loading existing probe: {probe_checkpoint}")
        checkpoint = torch.load(probe_checkpoint)
        probe = LinearProbe(model_tl.cfg.d_model).to(DEVICE)
        probe.load_state_dict(checkpoint['model_state_dict'])
        probe.eval()
        print(f"✓ Probe loaded (accuracy: {checkpoint.get('accuracy', 'N/A')})")
    else:
        probe = train_probe_from_data('./results/generation.csv', model_tl)
    
    # Phase 2: Evolutionary optimization
    results_df = evaluate_on_humaneval(
        probe, codellama, tokenizer, model_tl, meta_model, meta_tokenizer, 
        resume_from=args.resume
    )
    
    # Save results
    os.makedirs('results', exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = f"results/evolutionary_optimization_{timestamp}.csv"
    results_df.to_csv(results_file, index=False)
    
    # Analysis
    evolved_rate = results_df['evolved_passed'].mean()
    direct_rate = results_df['direct_passed'].mean()
    improvement = evolved_rate - direct_rate
    
    avg_score_gain = results_df['score_improvement'].mean()
    
    print("\n" + "="*80)
    print("FINAL RESULTS")
    print("="*80)
    print(f"\n📊 Performance:")
    print(f"  Direct (Baseline):     {direct_rate:.2%} ({results_df['direct_passed'].sum()}/{len(results_df)})")
    print(f"  Evolved (Ours):        {evolved_rate:.2%} ({results_df['evolved_passed'].sum()}/{len(results_df)})")
    print(f"  Improvement:           {improvement:+.2%} ({improvement*100:+.1f} percentage points)")
    
    print(f"\n📈 Activation Scores:")
    print(f"  Avg score improvement: {avg_score_gain:+.3f}")
    print(f"  Problems improved:     {(results_df['score_improvement'] > 0).sum()}/{len(results_df)}")
    
    print(f"\n✓ Results saved to: {results_file}")
    
    print("\n" + "="*80)
    print("✓ COMPLETE")
    print("="*80)

if __name__ == "__main__":
    main()
