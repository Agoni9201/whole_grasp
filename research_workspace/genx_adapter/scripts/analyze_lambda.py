#!/usr/bin/env python3
"""Extract validation-only metrics and plot lambda curves."""
import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

metrics_path = Path('genx_adapter/outputs/round2/best_inference_20261125/evaluation/metrics.json')
output_dir = Path('genx_adapter/outputs/round2/lambda_analysis')
output_dir.mkdir(exist_ok=True)

data = json.load(metrics_path.open())

# Filter validation only
validation = [r for r in data['runs'] if r['split'] == 'validation']

# Group by method and strength
methods = {}
for record in validation:
    method = record['method']
    strength = record['strength']
    key = f"{method}@{strength}"
    
    if key not in methods:
        methods[key] = {
            'all128_table': [], 'all128_ik': [], 'all128_joint': [],
            'top40_table': [], 'top40_ik': [], 'top40_joint': [],
            'top1_feasible': [], 'diversity_deg': [], 'genx_score': []
        }
    
    methods[key]['all128_table'].append(record['all128']['table_pass_rate'])
    methods[key]['all128_ik'].append(record['all128']['endpoint_ik_pass_rate'])
    methods[key]['all128_joint'].append(record['all128']['joint_pass_rate'])
    methods[key]['top40_table'].append(record['top40']['table_pass_rate'])
    methods[key]['top40_ik'].append(record['top40']['endpoint_ik_pass_rate'])
    methods[key]['top40_joint'].append(record['top40']['joint_pass_rate'])
    methods[key]['top1_feasible'].append(1.0 if record['top40']['feasible_at_1'] else 0.0)
    methods[key]['diversity_deg'].append(record['top40']['rotation_diversity_median_deg'])
    methods[key]['genx_score'].append(record['top40']['genx_score_top1'])

# Average across seeds
results = {}
for key, values in methods.items():
    results[key] = {k: np.mean(v) for k, v in values.items()}

# Plot curves
strengths = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

for method_name, color in [('E2', 'blue'), ('E3', 'red')]:
    method_results = {s: results.get(f"{method_name}@{s}", {}) for s in strengths}
    
    # Top-40 table pass rate
    axes[0,0].plot(strengths, [method_results[s].get('top40_table', 0) for s in strengths], 
                   marker='o', label=method_name, color=color)
    axes[0,0].set_title('Top-40 Table Pass Rate')
    axes[0,0].set_xlabel('Lambda')
    axes[0,0].set_ylabel('Rate')
    axes[0,0].legend()
    axes[0,0].grid(True)
    
    # Top-40 joint pass rate
    axes[0,1].plot(strengths, [method_results[s].get('top40_joint', 0) for s in strengths],
                   marker='o', label=method_name, color=color)
    axes[0,1].set_title('Top-40 Joint Feasible Rate')
    axes[0,1].set_xlabel('Lambda')
    axes[0,1].set_ylabel('Rate')
    axes[0,1].legend()
    axes[0,1].grid(True)
    
    # Top-1 feasible rate
    axes[0,2].plot(strengths, [method_results[s].get('top1_feasible', 0) for s in strengths],
                   marker='o', label=method_name, color=color)
    axes[0,2].set_title('Top-1 Feasible Rate')
    axes[0,2].set_xlabel('Lambda')
    axes[0,2].set_ylabel('Rate')
    axes[0,2].legend()
    axes[0,2].grid(True)
    
    # Diversity
    axes[1,0].plot(strengths, [method_results[s].get('diversity_deg', 0) for s in strengths],
                   marker='o', label=method_name, color=color)
    axes[1,0].set_title('Rotation Diversity (degrees)')
    axes[1,0].set_xlabel('Lambda')
    axes[1,0].set_ylabel('Median Degree')
    axes[1,0].legend()
    axes[1,0].grid(True)
    
    # GenX score
    axes[1,1].plot(strengths, [method_results[s].get('genx_score', 0) for s in strengths],
                   marker='o', label=method_name, color=color)
    axes[1,1].set_title('GenX Top-1 Score')
    axes[1,1].set_xlabel('Lambda')
    axes[1,1].set_ylabel('Score')
    axes[1,1].legend()
    axes[1,1].grid(True)
    
    # All-128 joint rate
    axes[1,2].plot(strengths, [method_results[s].get('all128_joint', 0) for s in strengths],
                   marker='o', label=method_name, color=color)
    axes[1,2].set_title('All-128 Joint Feasible Rate')
    axes[1,2].set_xlabel('Lambda')
    axes[1,2].set_ylabel('Rate')
    axes[1,2].legend()
    axes[1,2].grid(True)

plt.tight_layout()
plt.savefig(output_dir / 'lambda_curves.png', dpi=300)
print(f"Saved: {output_dir / 'lambda_curves.png'}")

# Print summary table
print("\n=== Validation Summary (5 radish scenes, 3 seeds averaged) ===\n")
print(f"{'Method':<10} {'Lambda':<8} {'Top40_Table':<12} {'Top40_Joint':<12} {'Top1_Feas':<10} {'Diversity':<10} {'GenX_Score':<10}")
print("-" * 80)
for method_name in ['E2', 'E3']:
    for s in strengths:
        key = f"{method_name}@{s}"
        if key in results:
            r = results[key]
            print(f"{method_name:<10} {s:<8.2f} {r['top40_table']:<12.3f} {r['top40_joint']:<12.3f} "
                  f"{r['top1_feasible']:<10.3f} {r['diversity_deg']:<10.1f} {r['genx_score']:<10.3f}")

# Save to JSON
with (output_dir / 'validation_summary.json').open('w') as f:
    json.dump(results, f, indent=2)
print(f"\nSaved: {output_dir / 'validation_summary.json'}")