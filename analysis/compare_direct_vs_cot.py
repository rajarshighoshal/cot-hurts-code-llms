#!/usr/bin/env python3
"""
Robust comparison of Direct vs CoT disagreements.

- Loads generation.csv (pass/fail)
- Loads codellama_failures.csv (raw outputs keyed by id and type=Direct/CoT)
- Merges and prints examples where Direct passes & CoT fails and vice-versa
- Writes results/disagreements.csv
"""
import pandas as pd
import os
from pathlib import Path

# Helper to try several likely paths
def find_file(names):
    for n in names:
        p = Path(n)
        if p.exists():
            return p
    return None

# Try common locations
gen_path = find_file([
    "results/generation.csv",
    "generation.csv",
    "analysis/generation.csv",
    "/mnt/data/generation.csv",
    "./results/generation.csv"
])
fail_path = find_file([
    "results/codellama_failures.csv",
    "codellama_failures.csv",
    "analysis/codellama_failures.csv",
    "/mnt/data/codellama_failures.csv"
])

if gen_path is None:
    raise FileNotFoundError("Could not find generation.csv. Expected at results/generation.csv or generation.csv")

print("Using generation file:", gen_path)
gen = pd.read_csv(gen_path)

# Normalize id column name
if "task_id" in gen.columns:
    id_col = "task_id"
elif "id" in gen.columns:
    id_col = "id"
else:
    # If neither present, try first column
    id_col = gen.columns[0]
    print("Warning: no 'id' or 'task_id' column found. Using", id_col)

# Expect boolean columns for direct/cot pass; try common alternatives
for col in ["direct_pass", "Direct_ok", "Direct_pass", "direct_ok"]:
    if col in gen.columns:
        direct_col = col
        break
else:
    raise KeyError("Could not find a Direct pass column (looked for direct_pass, Direct_ok, Direct_pass) in generation.csv. Columns: " + ", ".join(gen.columns))

for col in ["cot_pass", "CoT_ok", "CoT_pass", "cot_ok"]:
    if col in gen.columns:
        cot_col = col
        break
else:
    raise KeyError("Could not find a CoT pass column (looked for cot_pass, CoT_ok, CoT_pass) in generation.csv. Columns: " + ", ".join(gen.columns))

# Coerce booleans
def to_bool_series(s):
    if s.dtype == bool:
        return s
    return s.astype(str).str.lower().isin(["true", "1", "yes", "y"])

gen[direct_col] = to_bool_series(gen[direct_col])
gen[cot_col] = to_bool_series(gen[cot_col])

# Load failures/raw outputs if available
raws = None
if fail_path is not None:
    print("Using failures file:", fail_path)
    raws = pd.read_csv(fail_path)
    # Expect columns: id, type, raw (type likely 'Direct' or 'CoT')
    # Normalize column names
    colmap = {c.lower(): c for c in raws.columns}
    # rename common names to canonical
    rename = {}
    if "id" not in raws.columns and "task_id" in raws.columns:
        rename["task_id"] = "id"
    if "raw" not in raws.columns:
        # try to guess a column with long text
        longcols = [c for c in raws.columns if raws[c].astype(str).map(len).mean() > 50]
        if longcols:
            rename[longcols[0]] = "raw"
    if "type" not in raws.columns:
        # try to find 'kind' or 'source'
        for alt in ["kind", "source"]:
            if alt in raws.columns:
                rename[alt] = "type"
                break
    if rename:
        raws = raws.rename(columns=rename)

    # Ensure lowercase type values like 'Direct'/'CoT'
    if "type" in raws.columns:
        raws["type_norm"] = raws["type"].astype(str).str.strip().str.lower()
    else:
        raws["type_norm"] = "direct"

    # Pivot so we have one row per id with direct_output and cot_output
    # Make id column name match gen id col name
    if "id" not in raws.columns and id_col in raws.columns:
        raws = raws.rename(columns={id_col: "id"})
    elif "id" not in raws.columns and "task_id" in raws.columns:
        raws = raws.rename(columns={"task_id": "id"})

    # Force 'raw' present
    if "raw" not in raws.columns:
        # try to find long text col
        textcols = [c for c in raws.columns if raws[c].astype(str).map(len).mean() > 50]
        if textcols:
            raws = raws.rename(columns={textcols[0]: "raw"})
        else:
            raws["raw"] = ""

    # lowercase type mapping to standardized names
    def map_type(t):
        t = str(t).lower()
        if "direct" in t:
            return "direct_output"
        if "cot" in t or "chain" in t:
            return "cot_output"
        return "other_output"

    raws["out_col"] = raws["type_norm"].map(map_type)

    # Keep only id, out_col, raw
    raws = raws[["id", "out_col", "raw"]]

    # pivot
    raws_pivot = raws.pivot_table(index="id", columns="out_col", values="raw", aggfunc=lambda x: " ".join(x.astype(str)))
    raws_pivot = raws_pivot.reset_index()
else:
    print("No failures/raw outputs file found. Proceeding with generation.csv only.")
    raws_pivot = pd.DataFrame()

# Merge gen + raws_pivot
# ensure gen id col is named 'id' for merge
gen_merge = gen.copy()
if id_col != "id":
    gen_merge = gen_merge.rename(columns={id_col: "id"})

merged = gen_merge.merge(raws_pivot, on="id", how="left")

# For convenience create prompt and outputs columns if missing
if "prompt" not in merged.columns:
    merged["prompt"] = merged.get("prompt", "")
if "direct_output" not in merged.columns:
    merged["direct_output"] = merged.get("direct_output", "")
if "cot_output" not in merged.columns:
    merged["cot_output"] = merged.get("cot_output", "")

# Now compute disagreements
direct_good_cot_bad = merged[(merged[direct_col] == True) & (merged[cot_col] == False)]
cot_good_direct_bad = merged[(merged[direct_col] == False) & (merged[cot_col] == True)]

print("\n=== Summary ===")
print(f"Total tasks: {len(merged)}")
print(f"Direct pass & CoT fail: {len(direct_good_cot_bad)}")
print(f"CoT pass & Direct fail: {len(cot_good_direct_bad)}")

out_dir = Path("results")
out_dir.mkdir(exist_ok=True)
disagree_path = out_dir / "disagreements.csv"

# Save disagreements for inspection
if len(direct_good_cot_bad) + len(cot_good_direct_bad) > 0:
    rows = []
    for _, r in direct_good_cot_bad.iterrows():
        rows.append({
            "id": r["id"],
            "case": "Direct_pass_CoT_fail",
            "prompt": r.get("prompt", ""),
            "direct_output": r.get("direct_output", ""),
            "cot_output": r.get("cot_output", ""),
        })
    for _, r in cot_good_direct_bad.iterrows():
        rows.append({
            "id": r["id"],
            "case": "CoT_pass_Direct_fail",
            "prompt": r.get("prompt", ""),
            "direct_output": r.get("direct_output", ""),
            "cot_output": r.get("cot_output", ""),
        })
    pd.DataFrame(rows).to_csv(disagree_path, index=False)
    print("Wrote disagreements to:", disagree_path)

# Print a few human-readable examples
N_PRINT = 10
print("\n--- Examples where CoT hurts (Direct OK, CoT FAIL) ---")
for _, r in direct_good_cot_bad.head(N_PRINT).iterrows():
    print(f"\nTASK ID: {r['id']}")
    print("PROMPT (truncated):", str(r.get("prompt",""))[:400])
    print("\nDIRECT OUTPUT (truncated):")
    print(str(r.get("direct_output",""))[:800])
    print("\nCOT OUTPUT (truncated):")
    print(str(r.get("cot_output",""))[:1200])
    print("-" * 50)

print("\n--- Examples where CoT helps (CoT OK, Direct FAIL) ---")
for _, r in cot_good_direct_bad.head(N_PRINT).iterrows():
    print(f"\nTASK ID: {r['id']}")
    print("PROMPT (truncated):", str(r.get("prompt",""))[:400])
    print("\nDIRECT OUTPUT (truncated):")
    print(str(r.get("direct_output",""))[:800])
    print("\nCOT OUTPUT (truncated):")
    print(str(r.get("cot_output",""))[:1200])
    print("-" * 50)

print("\nDone.")
