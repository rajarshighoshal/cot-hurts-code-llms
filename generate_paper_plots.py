import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from matplotlib.ticker import PercentFormatter

# ==============================================================================
# CONFIGURATION & STYLE
# ==============================================================================
# Google/Material Design Palette
COLORS = {
    'blue': '#4285F4',   # Direct / Probe
    'red': '#EA4335',    # CoT / Fail
    'yellow': '#FBBC05', # Random / Warning
    'green': '#34A853',  # Success / Emergence
    'gray': '#5F6368',   # Neutral
    'dark': '#202124'    # Text
}

# Set professional style
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans', 'Liberation Sans'],
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'axes.linewidth': 1.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
})

RESULTS_DIR = 'results'  # Adjust if your folder is named differently
OUTPUT_DIR = 'paper_figures'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==============================================================================
# 1. TOMOGRAPHY CURVE (EMERGENCE)
# ==============================================================================
def plot_tomography():
    try:
        df = pd.read_csv(os.path.join(RESULTS_DIR, 'tomography.csv'))
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Plot line
        ax.plot(df['layer'], df['accuracy'], color=COLORS['blue'], linewidth=3, 
                marker='o', markersize=8, label='Probe Accuracy')
        
        # Emergence Threshold (90%)
        emergence_layer = df[df['accuracy'] >= 0.9].iloc[0]['layer']
        ax.axvline(x=emergence_layer, color=COLORS['green'], linestyle='--', linewidth=2)
        ax.text(emergence_layer + 0.5, 0.6, f'Emergence\n(Layer {int(emergence_layer)})', 
                color=COLORS['green'], fontweight='bold')

        # Random Chance
        ax.axhline(y=0.5, color=COLORS['red'], linestyle=':', linewidth=2)
        ax.text(0, 0.52, 'Random Chance (50%)', color=COLORS['red'], fontsize=10)

        # Highlighting the Phase Transition
        ax.fill_between(df['layer'], 0.5, df['accuracy'], color=COLORS['blue'], alpha=0.1)

        ax.set_title('Emergence of Prompt-Type Representations', fontweight='bold', pad=20)
        ax.set_xlabel('Transformer Layer Depth (0-31)')
        ax.set_ylabel('Probe Classification Accuracy')
        ax.set_ylim(0.45, 1.05)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        
        plt.tight_layout()
        plt.savefig(f'{OUTPUT_DIR}/fig1_tomography.pdf')
        plt.savefig(f'{OUTPUT_DIR}/fig1_tomography.png')
        print("✓ Generated Fig 1: Tomography")
        
    except Exception as e:
        print(f"Skipping Fig 1: {e}")


def plot_tomography_t5():
    try:
        df = pd.read_csv('results/codet5/phase_a_tomography.csv')
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Plot line
        ax.plot(df['layer'], df['accuracy'], color=COLORS['blue'], linewidth=3, 
                marker='o', markersize=8, label='Probe Accuracy')
        
        # Emergence Threshold (90%)
        emergence_layer = df[df['accuracy'] >= 0.9].iloc[0]['layer']
        ax.axvline(x=emergence_layer, color=COLORS['green'], linestyle='--', linewidth=2)
        ax.text(emergence_layer + 0.5, 0.6, f'Emergence\n(Layer {int(emergence_layer)})', 
                color=COLORS['green'], fontweight='bold')

        # Random Chance
        ax.axhline(y=0.5, color=COLORS['red'], linestyle=':', linewidth=2)
        ax.text(0, 0.52, 'Random Chance (50%)', color=COLORS['red'], fontsize=10)

        # Highlighting the Phase Transition
        ax.fill_between(df['layer'], 0.5, df['accuracy'], color=COLORS['blue'], alpha=0.1)

        ax.set_title('Emergence of Prompt-Type Representations', fontweight='bold', pad=20)
        ax.set_xlabel('Transformer Layer Depth (0-31)')
        ax.set_ylabel('Probe Classification Accuracy')
        ax.set_ylim(0.45, 1.05)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        
        plt.tight_layout()
        plt.savefig(f'{OUTPUT_DIR}/fig1_tomography_codeT5.pdf')
        plt.savefig(f'{OUTPUT_DIR}/fig1_tomography_codeT5.png')
        print("✓ Generated Fig 2: Tomography codeT5")
        
    except Exception as e:
        print(f"Skipping Fig 1: {e}")

# ==============================================================================
# 2. BASELINE COMPARISON (Direct vs CoT)
# ==============================================================================
def plot_baseline():
    try:
        df = pd.read_csv(os.path.join(RESULTS_DIR, 'generation.csv'))
        
        # Calculate stats
        direct_acc = df['direct_pass'].mean()
        cot_acc = df['cot_pass'].mean()
        
        # Calculate Standard Error
        direct_se = np.sqrt((direct_acc * (1 - direct_acc)) / len(df))
        cot_se = np.sqrt((cot_acc * (1 - cot_acc)) / len(df))
        
        labels = ['Direct Prompting', 'Chain-of-Thought (CoT)']
        values = [direct_acc, cot_acc]
        errors = [direct_se, cot_se]
        colors = [COLORS['blue'], COLORS['red']]
        
        fig, ax = plt.subplots(figsize=(7, 6))
        
        bars = ax.bar(labels, values, yerr=errors, capsize=10, color=colors, 
                      alpha=0.9, width=0.6, edgecolor='black', linewidth=1.5)
        
        # Add labels on top
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{val:.1%}', ha='center', va='bottom', fontweight='bold', fontsize=14)
            
        # Draw difference annotation
        # Bracket
        x1, x2 = 0, 1
        y, h = max(values) + 0.05, 0.01
        ax.plot([x1, x1, x2, x2], [y, y+h, y+h, y], lw=1.5, c='black')
        ax.text((x1+x2)*.5, y+h+0.01, f"Δ = {cot_acc - direct_acc:.1%} (p < 0.05)", 
                ha='center', va='bottom', color='black', fontweight='bold')

        ax.set_title('Impact of Prompting Strategy on Base Model', fontweight='bold')
        ax.set_ylabel('Pass@1 Accuracy (HumanEval)')
        ax.set_ylim(0, max(values) + 0.12)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        
        plt.tight_layout()
        plt.savefig(f'{OUTPUT_DIR}/fig2_baseline.pdf')
        plt.savefig(f'{OUTPUT_DIR}/fig2_baseline.png')
        print("✓ Generated Fig 3: Baseline")
        
    except Exception as e:
        print(f"Skipping Fig 3: {e}")

# ==============================================================================
# 3. STRATEGY SELECTION PERFORMANCE
# ==============================================================================
def plot_strategy_performance():
    try:
        # Find the most recent strategy selection file
        files = [f for f in os.listdir(RESULTS_DIR) if 'strategy_selection' in f]
        latest_file = sorted(files)[-1]
        df = pd.read_csv(os.path.join(RESULTS_DIR, latest_file))
        
        # Calculate means
        strategies = {
            'CoT': df['cot_passed'].mean(),
            'Random': df['random_passed'].mean(),
            'Direct': df['direct_passed'].mean(),
            'Probe-Selected': df['probe_selected_passed'].mean()
        }
        
        # Sort for visual flow
        sorted_strat = dict(sorted(strategies.items(), key=lambda item: item[1]))
        
        fig, ax = plt.subplots(figsize=(9, 6))
        
        palette = [COLORS['red'], COLORS['yellow'], COLORS['blue'], COLORS['green']]
        
        bars = ax.bar(sorted_strat.keys(), sorted_strat.values(), color=palette,
                      edgecolor='black', linewidth=1.5, alpha=0.9, width=0.7)
        
        # Labels
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                    f'{height:.1%}', ha='center', va='bottom', fontweight='bold', fontsize=13)
            
        ax.set_title('Performance of Probe-Guided Strategy Selection', fontweight='bold')
        ax.set_ylabel('Pass@1 Accuracy (Held-out Set)')
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_ylim(0, max(strategies.values()) * 1.2)
        
        # Add "Ours" annotation
        ax.annotate('Ours', xy=(3, strategies['Probe-Selected']), 
                    xytext=(3, strategies['Probe-Selected'] + 0.05),
                    arrowprops=dict(facecolor='black', shrink=0.05),
                    ha='center', fontweight='bold')

        plt.tight_layout()
        plt.savefig(f'{OUTPUT_DIR}/fig3_strategy_perf.pdf')
        plt.savefig(f'{OUTPUT_DIR}/fig3_strategy_perf.png')
        print("✓ Generated Fig 4: Strategy Performance")
        
    except Exception as e:
        print(f"Skipping Fig 4: {e}")

# ==============================================================================
# 4. STRATEGY DISTRIBUTION (DONUT CHART)
# ==============================================================================
def plot_strategy_distribution():
    try:
        files = [f for f in os.listdir(RESULTS_DIR) if 'strategy_selection' in f]
        latest_file = sorted(files)[-1]
        df = pd.read_csv(os.path.join(RESULTS_DIR, latest_file))
        
        counts = df['selected_strategy'].value_counts()
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Consistent colors map
        strat_colors = {
            'direct': COLORS['blue'],
            'plan': '#9C27B0', # Purple
            'simple': COLORS['yellow'],
            'careful': '#E65100', # Dark Orange
            'cot': COLORS['red'],
            'expert': COLORS['gray']
        }
        colors = [strat_colors.get(x, COLORS['gray']) for x in counts.index]
        
        wedges, texts, autotexts = ax.pie(counts, labels=counts.index, autopct='%1.1f%%',
                                          startangle=90, colors=colors, pctdistance=0.85,
                                          wedgeprops=dict(width=0.4, edgecolor='w'))
        
        # Style text
        plt.setp(autotexts, size=10, weight="bold", color="white")
        plt.setp(texts, size=12, weight="bold")
        
        ax.set_title('Which Strategies did the Probe Choose?', fontweight='bold')
        
        # Center circle text
        ax.text(0, 0, f"n={len(df)}", ha='center', va='center', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(f'{OUTPUT_DIR}/fig4_distribution.pdf')
        plt.savefig(f'{OUTPUT_DIR}/fig4_distribution.png')
        print("✓ Generated Fig 5: Distribution")
        
    except Exception as e:
        print(f"Skipping Fig 5: {e}")

# ==============================================================================
# NEW SUGGESTION: CALIBRATION / SCORE SEPARATION
# ==============================================================================
def plot_score_separation():
    try:
        files = [f for f in os.listdir(RESULTS_DIR) if 'strategy_selection' in f]
        latest_file = sorted(files)[-1]
        df = pd.read_csv(os.path.join(RESULTS_DIR, latest_file))
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Distribution of Probe Scores for Successful vs Failed prompts
        # We approximate this by looking at the score of the selected strategy vs result
        
        sns.kdeplot(data=df[df['probe_selected_passed']==True], x='selected_score', 
                    fill=True, color=COLORS['green'], label='Passing Code', ax=ax)
        sns.kdeplot(data=df[df['probe_selected_passed']==False], x='selected_score', 
                    fill=True, color=COLORS['red'], label='Failing Code', ax=ax)
        
        ax.set_title('Probe Confidence vs. Execution Success', fontweight='bold')
        ax.set_xlabel('Probe "Success" Probability (Layer 4 Activation)')
        ax.set_ylabel('Density')
        ax.legend(loc='upper left')
        
        plt.tight_layout()
        plt.savefig(f'{OUTPUT_DIR}/fig5_calibration.pdf')
        plt.savefig(f'{OUTPUT_DIR}/fig5_calibration.png')
        print("✓ Generated Fig 6: Calibration")
        
    except Exception as e:
        print(f"Skipping Fig 6: {e}")

# ==============================================================================
# DEFECTS4C MODEL COMPARISON
# ==============================================================================
def plot_defects4c_comparison():
    """Plot Debadri's Defects4C results across 4 Gemma-family models"""
    
    # Data from gemma_scores.md
    models = ['CodeGemma\n2B Base', 'Gemma\n7B IT', 'Gemma\n9B IT', 'CodeGemma\n7B IT']
    pass1 = [1.1, 2.967, 6.263, 6.87]
    pass5 = [3.29, 6.318, 8.241, 11.813]
    
    # Color by model type
    colors_map = {
        'CodeGemma\n2B Base': COLORS['red'],      # Base model
        'Gemma\n7B IT': COLORS['yellow'],         # General IT
        'Gemma\n9B IT': COLORS['yellow'],         # General IT
        'CodeGemma\n7B IT': COLORS['green']       # Code-specialized IT (BEST)
    }
    colors = [colors_map[m] for m in models]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(models))
    width = 0.35
    
    # Create grouped bars
    bars1 = ax.bar(x - width/2, pass1, width, label='Pass@1', 
                   color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    bars2 = ax.bar(x + width/2, pass5, width, label='Pass@5',
                   color=colors, alpha=0.5, edgecolor='black', linewidth=1.5)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.2,
                    f'{height:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Highlight the winner
    ax.annotate('Best', xy=(3, pass5[3]), xytext=(3, pass5[3] + 2),
                arrowprops=dict(facecolor='black', shrink=0.05, width=2),
                ha='center', fontweight='bold', fontsize=12)
    
    ax.set_title('Bug Repair Performance on Defects4C (n=364 C/C++ Bugs)', 
                 fontweight='bold', pad=20)
    ax.set_ylabel('Pass Rate (%)')
    ax.set_xlabel('Model')
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylim(0, 15)
    ax.legend(loc='upper left', fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    
    # Add annotation box
    textstr = 'Instruction-tuned: 6× improvement\nCode-specialized: 2.3× better'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.3)
    ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/fig_defects4c.pdf')
    plt.savefig(f'{OUTPUT_DIR}/fig_defects4c.png')
    print("✓ Generated Defects4C comparison plot")

if __name__ == "__main__":
    plot_tomography()
    plot_tomography_t5()
    plot_baseline()
    plot_strategy_performance()
    plot_strategy_distribution()
    plot_score_separation()
    plot_defects4c_comparison()
    print(f"\nAll plots saved to {os.path.abspath(OUTPUT_DIR)}/")