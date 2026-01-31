#!/usr/bin/env python3
"""
Quick diagnostic: What's going wrong?
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, T5ForConditionalGeneration
from datasets import load_dataset
import sys

# Dynamic User Detection
USER = os.environ.get('USER')
SCRATCH_ROOT = f"/home/hice1/{USER}/scratch"

# Set paths relative to the current user
os.environ.setdefault("HF_HOME", f"{SCRATCH_ROOT}/huggingface")
os.environ.setdefault("TORCH_HOME", f"{SCRATCH_ROOT}/torch")
os.environ.setdefault("MPLCONFIGDIR", f"{SCRATCH_ROOT}/.config/matplotlib")

MODEL_NAME = "codellama/CodeLlama-7b-hf"
META_MODEL_NAME = "google/flan-t5-base"
DEVICE = "cuda"

torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

print("Loading models...")
meta_model = T5ForConditionalGeneration.from_pretrained(META_MODEL_NAME, device_map=DEVICE, torch_dtype=torch.float16)
meta_tokenizer = AutoTokenizer.from_pretrained(META_MODEL_NAME)

dataset = load_dataset("openai_humaneval", split="test")
problem = dataset[50]  # First test problem

base_prompt = problem['prompt']

print("\n" + "="*80)
print("ORIGINAL PROMPT:")
print("="*80)
print(base_prompt[:500])

# Try generating variation
meta_instruction = f"""Rewrite this Python function prompt to make it clearer and more effective for code generation. Keep the function signature and docstring structure.

Original:
{base_prompt}

Improved version:"""

inputs = meta_tokenizer(meta_instruction, return_tensors="pt", max_length=512, truncation=True).to(DEVICE)

# Manual decode
encoder_outputs = meta_model.get_encoder()(input_ids=inputs["input_ids"], attention_mask=inputs.get("attention_mask"))
decoder_input_ids = torch.tensor([[meta_model.config.decoder_start_token_id]], device=DEVICE)

for _ in range(150):
    outputs = meta_model(encoder_outputs=encoder_outputs, decoder_input_ids=decoder_input_ids, attention_mask=inputs.get("attention_mask"))
    next_token_logits = outputs.logits[:, -1, :] / 0.9
    probs = torch.softmax(next_token_logits, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1)
    if next_token.item() == meta_tokenizer.eos_token_id:
        break
    decoder_input_ids = torch.cat([decoder_input_ids, next_token], dim=-1)

refined = meta_tokenizer.decode(decoder_input_ids[0], skip_special_tokens=True)

print("\n" + "="*80)
print("FLAN-T5 OUTPUT:")
print("="*80)
print(refined[:500])

print("\n" + "="*80)
print("ANALYSIS:")
print("="*80)
print(f"Original length: {len(base_prompt)} chars")
print(f"Refined length: {len(refined)} chars")
print(f"Has 'def' in output: {'def' in refined}")
print(f"Has function signature: {problem['entry_point'] in refined}")

if len(refined) < 50:
    print("\n⚠️  PROBLEM: Output too short - FLAN-T5 is not preserving the prompt!")
    
if 'def' not in refined:
    print("\n⚠️  PROBLEM: No function definition - prompt structure lost!")
    
print("\n💡 RECOMMENDATION:")
print("FLAN-T5 is probably destroying the prompt structure.")
print("Solution: Use simple prefix addition instead of rewriting.")
