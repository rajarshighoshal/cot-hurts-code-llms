import numpy as np

def calculate_pass_at_k(n, c, k):
    """
    Standard Pass@k formula (HumanEval).
    n: total samples
    c: correct samples
    k: k-value
    """
    if n - c < k:
        return 1.0
    return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))

def evaluate_generations(results_list, k_values=[1, 10]):
    """
    Generic evaluator for any model output.
    results_list = [{'task_id': '...', 'passed': True/False}, ...]
    """
    task_stats = {}
    for res in results_list:
        tid = res['task_id']
        if tid not in task_stats: task_stats[tid] = {'n': 0, 'c': 0}
        task_stats[tid]['n'] += 1
        if res['passed']: task_stats[tid]['c'] += 1
            
    final_metrics = {}
    for k in k_values:
        scores = []
        for tid, stats in task_stats.items():
            if stats['n'] >= k:
                scores.append(calculate_pass_at_k(stats['n'], stats['c'], k))
        final_metrics[f"pass@{k}"] = np.mean(scores) if scores else 0.0
        
    return final_metrics