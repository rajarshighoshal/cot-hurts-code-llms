import pandas as pd, numpy as np
df = pd.read_csv("results/phase_b_refinement_quick_test_20251202_091623.csv")
print("Initial mean score:", df['initial_score'].mean())
print("Final mean score:", df['final_score'].mean())
corr = np.corrcoef(df['final_score'], df['probe_guided_passed'].astype(int))[0,1]
print("Correlation(final_score, passed):", corr)
