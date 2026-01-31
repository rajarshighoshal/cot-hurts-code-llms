✓ Generation complete
  Direct Pass@1: 31.10% (51/164)
  CoT Pass@1:    24.39% (40/164)
  Improvement:   -6.71%
  Direct: 31.10% [95% CI: 24.51% - 38.55%]
  CoT:    24.39% [95% CI: 18.45% - 31.50%]

📊 STATISTICAL ANALYSIS:
  McNemar's test: chi2=5.263, p=0.0218
  ✅ CoT vs Direct difference is statistically significant (p<0.05)

>>> Creating visualization...
 Saved: baseline_comparison.png

======================================================================
PHASE A COMPLETE - FULL RESULTS
======================================================================

 MECHANISTIC FINDINGS:
  1. Reasoning signals emerge at Layer 4
  2. Peak probe accuracy: 100.00%
  3. Perfect linearly separable representations

 PERFORMANCE BASELINES:
  1. Direct prompts: 31.10% Pass@1
  2. CoT prompts:    24.39% Pass@1
  3. CoT improvement: -6.71%

 ALL FILES SAVED:
  - results/tomography.csv (from Part 1)
  - results/tomography_curve.png (from Part 1)
  - results/layer_bars.png (from Part 1)
  - results/emergence_rate.png (from Part 1)
  - results/generation.csv
  - results/baseline_comparison.png

