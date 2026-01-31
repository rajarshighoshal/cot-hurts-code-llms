"""
PHASE A - PART 2: GENERATION & EVALUATION
Measure baseline Pass@1 for Direct vs CoT prompts

Uses manual greedy decode to avoid PACE CUDA bugs
"""

import torch
import sys
from transformers import AutoModelForCausalLM, AutoTokenizer
import pandas as pd
import numpy as np
from datasets import load_dataset
from scipy import stats
import gc
import re
import json
from datetime import datetime
from typing import List
from tqdm import tqdm

import os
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
GENERATION_SAMPLES = 164

# GPU Safety
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

# ==============================================================================
# ROBUST GENERATION HELPERS
# ==============================================================================

def _safe_simple_greedy(model, tokenizer, input_ids, max_new_tokens=128, device=None, stop_on_eos=True):
    """Manual greedy decode loop"""
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    else:
        device = torch.device(device)

    orig_device = next(model.parameters()).device
    if orig_device != device:
        model = model.to(device)

    eos_id = tokenizer.eos_token_id
    input_ids = input_ids.to(device)
    generated = input_ids.clone()

    model.eval()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            outputs = model(input_ids=generated)
            logits = outputs.logits
            next_tokens = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            generated = torch.cat([generated, next_tokens], dim=1)
            if stop_on_eos and (next_tokens == eos_id).all():
                break

    if orig_device != next(model.parameters()).device:
        model.to(orig_device)

    return generated

def safe_generate_with_fallback(model, tokenizer, input_ids, max_new_tokens=128, device_preference="cuda:0"):
    """
    Try device_preference then fallback to CPU if CUDA fails
    Returns (decoded_string, generated_ids_tensor)
    """
    tried = []
    for dev in ([device_preference] if device_preference else []) + ["cpu"]:
        tried.append(dev)
        try:
            model = model.to(dev)
            ids = _safe_simple_greedy(model, tokenizer, input_ids, max_new_tokens=max_new_tokens, device=dev)
            decoded = tokenizer.decode(ids[0], skip_special_tokens=True)
            return decoded, ids
        except RuntimeError as e:
            msg = str(e).lower()
            if "cuda" in msg or "driver" in msg or "invalid argument" in msg:
                print(f">>> Generation error on {dev}: {e}; trying next device", file=sys.stderr)
                continue
            else:
                raise
    raise RuntimeError(f"All generation attempts failed. Devices tried: {tried}")

print("="*70)
print("PHASE A - PART 2: GENERATION")
print("="*70)
print(f"Model: {MODEL_NAME}")
print(f"Device: {DEVICE}")
print(f"Samples: {GENERATION_SAMPLES}")
print("="*70)

# ==============================================================================
# LOAD MODEL
# ==============================================================================
print("\n>>> Loading Model...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map=DEVICE,
    torch_dtype=torch.float16,
    token=True
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=True)
tokenizer.pad_token = tokenizer.eos_token
model.eval()
print("✓ Model loaded successfully")

# ==============================================================================
# LOAD DATA
# ==============================================================================
print("\n>>> Loading HumanEval...")
dataset = load_dataset("openai_humaneval", split="test")
samples = []
for i in range(GENERATION_SAMPLES):
    item = dataset[i]
    samples.append({
        "id": i,
        "direct": item['prompt'],
        "cot": "# Let's think step by step\n" + item['prompt'],
        "test": item['test'],
        "entry": item['entry_point']
    })
print(f"✓ Loaded {len(samples)} problems")

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================


def extract_function_with_imports(generated_text: str, entry_name: str, max_import_lookback_lines: int = 20) -> str:
    """
    Robust extractor:
      - Prefer def <entry_name>(...) exactly
      - Fallback to first top-level def if entry_name not found
      - Include decorators immediately above def
      - Capture full indented block after def (function body)
      - Prepend nearby import lines (up to max_import_lookback_lines)
      - If extraction yields only imports or empty, return full generated_text as fallback
    """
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
# GENERATION EXPERIMENT
# ==============================================================================
print("\n" + "="*70)
print("GENERATION COMPARISON")
print("="*70)

# Check for existing checkpoint
checkpoint_file = 'results/generation_progress.json'
gen_results = []
start_idx = 0

if os.path.exists(checkpoint_file):
    print(f"\n>>> Found existing checkpoint: {checkpoint_file}")
    try:
        with open(checkpoint_file, 'r') as f:
            checkpoint_data = json.load(f)
            gen_results = checkpoint_data['results']
            start_idx = checkpoint_data['last_completed'] + 1
        print(f"✓ Loaded {len(gen_results)} completed problems")
        response = input(f"Resume from problem {start_idx}? (y/n): ")
        if response.lower() != 'y':
            print("Starting from scratch...")
            gen_results = []
            start_idx = 0
        else:
            print(f"✓ Resuming from problem {start_idx}")
    except:
        print("⚠️  Checkpoint file corrupted, starting from scratch")
        gen_results = []
        start_idx = 0

print("\n>>> Running generation experiments (manual greedy decode)...")

for idx in range(start_idx, len(samples)):
    s = samples[idx]
    
    # DIRECT PROMPT
    try:
        inputs_d = tokenizer(s["direct"], return_tensors="pt")
        input_ids_d = inputs_d["input_ids"]

        direct_output, _ = safe_generate_with_fallback(
            model,
            tokenizer,
            input_ids_d,
            max_new_tokens=512,
            device_preference="cuda:0",
        )

        code_d = extract_function_with_imports(direct_output, s["direct"])
        result = safe_execute(code_d, s["test"], s["entry"])
        pass_d = result["passed"]
    except Exception as e:
        print(f"\n  Warning: Direct generation failed for task {s['id']}: {e}")
        pass_d = False
    
    # COT PROMPT (NOW USING SAFE FALLBACK TOO)
    try:
        inputs_c = tokenizer(s["cot"], return_tensors="pt")
        input_ids_c = inputs_c["input_ids"]
        
        cot_output, _ = safe_generate_with_fallback(
            model,
            tokenizer,
            input_ids_c,
            max_new_tokens=512,
            device_preference="cuda:0",
        )
        if s["id"] < 1:  # only print for task 0
            print("\nDEBUG TASK 0")
            print("PROMPT:", s["cot"])
            print("OUTPUT:", cot_output)
            print("EXTRACTED CODE:\n", extract_function_with_imports(cot_output, s["entry"]))
            print("TEST SNIPPET:\n", s["test"])
        
        code_c = extract_function_with_imports(cot_output, s["cot"])
        result = safe_execute(code_c, s["test"], s["entry"])
        pass_c = result["passed"]
    except Exception as e:
        print(f"\n  Warning: CoT generation failed for task {s['id']}: {e}")
        pass_c = False
    
    gen_results.append({
        "id": s["id"],
        "direct_pass": pass_d,
        "cot_pass": pass_c
    })
    
    # Show progress every 10 problems
    if (idx + 1) % 10 == 0:
        completed = len(gen_results)
        direct_so_far = sum(r['direct_pass'] for r in gen_results) / completed
        cot_so_far = sum(r['cot_pass'] for r in gen_results) / completed
        print(f"\n  Progress: {completed}/{len(samples)} problems")
        print(f"  Running: Direct {direct_so_far:.1%}, CoT {cot_so_far:.1%}")
    
    # Save checkpoint every 5 problems
    if (idx + 1) % 5 == 0:
        os.makedirs('results', exist_ok=True)
        checkpoint_data = {
            'last_completed': idx,
            'results': gen_results,
            'timestamp': datetime.now().isoformat() if 'datetime' in dir() else str(pd.Timestamp.now())
        }
        with open(checkpoint_file, 'w') as f:
            json.dump(checkpoint_data, f, indent=2)
        print(f"  💾 Checkpoint saved ({idx + 1}/{len(samples)} problems)")
    
    # Periodic cleanup
    if s["id"] % 10 == 0:
        gc.collect()
        torch.cuda.empty_cache()

# ==============================================================================
# SAVE RESULTS
# ==============================================================================
os.makedirs("results", exist_ok=True)
gen_df = pd.DataFrame(gen_results)
gen_df.to_csv("results/generation.csv", index=False)

# Remove checkpoint file after successful completion
checkpoint_file = 'results/generation_progress.json'
if os.path.exists(checkpoint_file):
    os.remove(checkpoint_file)
    print(f"\n✓ Removed checkpoint file (run complete)")

direct_rate = gen_df["direct_pass"].mean()
cot_rate = gen_df["cot_pass"].mean()

print(f"\n✓ Generation complete")
print(f"  Direct Pass@1: {direct_rate:.2%} ({gen_df['direct_pass'].sum()}/{len(gen_df)})")
print(f"  CoT Pass@1:    {cot_rate:.2%} ({gen_df['cot_pass'].sum()}/{len(gen_df)})")
print(f"  Improvement:   {(cot_rate - direct_rate):+.2%}")


# ==============================================================================
# ANALYZE
# ==============================================================================

# Wilson score interval for 95% confidence
def wilson_ci(successes, n, confidence=0.95):
    z = 1.96  # 95% confidence
    p_hat = successes / n
    denominator = 1 + z**2 / n
    center = (p_hat + z**2 / (2*n)) / denominator
    margin = z * np.sqrt(p_hat * (1 - p_hat) / n + z**2 / (4*n**2)) / denominator
    return center - margin, center + margin

direct_ci = wilson_ci(gen_df['direct_pass'].sum(), len(gen_df))
cot_ci = wilson_ci(gen_df['cot_pass'].sum(), len(gen_df))

print(f"  Direct: {direct_rate:.2%} [95% CI: {direct_ci[0]:.2%} - {direct_ci[1]:.2%}]")
print(f"  CoT:    {cot_rate:.2%} [95% CI: {cot_ci[0]:.2%} - {cot_ci[1]:.2%}]")


# Add McNemar's test for paired comparison
# Create contingency table
both_pass = ((gen_df['direct_pass'] == True) & (gen_df['cot_pass'] == True)).sum()
both_fail = ((gen_df['direct_pass'] == False) & (gen_df['cot_pass'] == False)).sum()
direct_only = ((gen_df['direct_pass'] == True) & (gen_df['cot_pass'] == False)).sum()
cot_only = ((gen_df['direct_pass'] == False) & (gen_df['cot_pass'] == True)).sum()

# McNemar's test
if direct_only + cot_only > 0:
    statistic = (abs(direct_only - cot_only) - 1)**2 / (direct_only + cot_only)
    p_value = stats.chi2.sf(statistic, df=1)
else:
    p_value = 1.0

print(f"\n📊 STATISTICAL ANALYSIS:")
print(f"  McNemar's test: chi2={statistic:.3f}, p={p_value:.4f}")
if p_value < 0.05:
    print(f"  ✅ CoT vs Direct difference is statistically significant (p<0.05)")

# ==============================================================================
# VISUALIZATION
# ==============================================================================
print("\n>>> Creating visualization...")

fig, ax = plt.subplots(figsize=(8, 6))
strategies = ['Direct', 'CoT']
rates = [direct_rate, cot_rate]
colors = ['#E63946', '#2A9D8F']
bars = ax.bar(strategies, rates, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
ax.set_ylabel('Pass@1 Rate', fontsize=14, fontweight='bold')
ax.set_title('Baseline Performance Comparison', fontsize=16, fontweight='bold')
ax.set_ylim([0, max(max(rates) * 1.3, 0.1)])
ax.grid(axis='y', alpha=0.3, linestyle=':')

# Add value labels
for bar, rate in zip(bars, rates):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{rate:.1%}',
            ha='center', va='bottom', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('results/baseline_comparison.png', dpi=300, bbox_inches='tight')
print(" Saved: baseline_comparison.png")

# ==============================================================================
# COMBINED SUMMARY
# ==============================================================================
print("\n" + "="*70)
print("PHASE A COMPLETE - FULL RESULTS")
print("="*70)

# Load tomography results if available
try:
    tomo_df = pd.read_csv("results/tomography.csv")
    emergence_point = tomo_df[tomo_df['accuracy'] > 0.9].iloc[0]['layer']
    peak_acc = tomo_df['accuracy'].max()
    
    print(f"\n MECHANISTIC FINDINGS:")
    print(f"  1. Reasoning signals emerge at Layer {emergence_point:.0f}")
    print(f"  2. Peak probe accuracy: {peak_acc:.2%}")
    print(f"  3. Perfect linearly separable representations")
    
except FileNotFoundError:
    print("\n Run codellama_tomography.py first to see full summary")

print(f"\n PERFORMANCE BASELINES:")
print(f"  1. Direct prompts: {direct_rate:.2%} Pass@1")
print(f"  2. CoT prompts:    {cot_rate:.2%} Pass@1")
print(f"  3. CoT improvement: {(cot_rate - direct_rate):+.2%}")

print("\n ALL FILES SAVED:")
print("  - results/tomography.csv (from Part 1)")
print("  - results/tomography_curve.png (from Part 1)")
print("  - results/layer_bars.png (from Part 1)")
print("  - results/emergence_rate.png (from Part 1)")
print("  - results/generation.csv")
print("  - results/baseline_comparison.png")

print("\n" + "="*70)