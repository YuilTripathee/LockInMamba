#!/usr/bin/env python3
"""
Compare MK2 with MK1 Baseline
Loads MK1 results and compares with MK2
"""

import json
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict


def load_mk1_results():
    """Load MK1 results if available"""
    mk1_path = os.path.join('..', 'MK1', 'outputs', 'results.json')
    if os.path.exists(mk1_path):
        with open(mk1_path, 'r') as f:
            return json.load(f)
    return None


def load_mk2_results():
    """Load MK2 results"""
    # Try multiple possible paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    possible_paths = [
        os.path.join(script_dir, 'outputs', 'results.json'),
        os.path.join('outputs', 'results.json'),
        'outputs/results.json',
        os.path.join(script_dir, 'outputs', 'final', 'results.json')
    ]
    
    for mk2_path in possible_paths:
        if os.path.exists(mk2_path):
            with open(mk2_path, 'r') as f:
                return json.load(f)
    
    raise FileNotFoundError(f"MK2 results not found. Tried: {possible_paths}")


def compare_models(mk1_results, mk2_results):
    """Compare MK1 and MK2 results"""
    print("="*80)
    print("MK1 vs MK2 Comparison")
    print("="*80)
    
    comparison = {
        'mk1': {},
        'mk2': {},
        'improvement': {}
    }
    
    if mk1_results:
        mk1_acc = mk1_results.get('test_accuracy', 0)
        mk1_f1_weighted = mk1_results.get('test_f1_weighted', 0)
        mk1_f1_macro = mk1_results.get('test_f1_macro', 0)
        
        comparison['mk1'] = {
            'accuracy': mk1_acc,
            'f1_weighted': mk1_f1_weighted,
            'f1_macro': mk1_f1_macro
        }
        
        print("\nMK1 (XGBoost/Random Forest):")
        print(f"  Accuracy: {mk1_acc*100:.2f}%")
        print(f"  F1 (weighted): {mk1_f1_weighted:.4f}")
        print(f"  F1 (macro): {mk1_f1_macro:.4f}")
    else:
        print("\n⚠️  MK1 results not found")
        print("  MK1 results should be in ../MK1/outputs/results.json")
        return comparison
    
    mk2_acc = mk2_results['test_accuracy']
    mk2_f1_weighted = mk2_results['test_f1_weighted']
    mk2_f1_macro = mk2_results['test_f1_macro']
    
    comparison['mk2'] = {
        'accuracy': mk2_acc,
        'f1_weighted': mk2_f1_weighted,
        'f1_macro': mk2_f1_macro
    }
    
    print("\nMK2 (Deep Learning):")
    print(f"  Accuracy: {mk2_acc*100:.2f}%")
    print(f"  F1 (weighted): {mk2_f1_weighted:.4f}")
    print(f"  F1 (macro): {mk2_f1_macro:.4f}")
    
    if mk1_results:
        acc_improvement = (mk2_acc - mk1_acc) * 100
        f1_weighted_improvement = (mk2_f1_weighted - mk1_f1_weighted) * 100
        f1_macro_improvement = (mk2_f1_macro - mk1_f1_macro) * 100
        
        comparison['improvement'] = {
            'accuracy': acc_improvement,
            'f1_weighted': f1_weighted_improvement,
            'f1_macro': f1_macro_improvement
        }
        
        print("\n" + "="*80)
        print("Improvement (MK2 - MK1):")
        print("="*80)
        print(f"  Accuracy: {acc_improvement:+.2f}%")
        print(f"  F1 (weighted): {f1_weighted_improvement:+.4f}")
        print(f"  F1 (macro): {f1_macro_improvement:+.4f}")
    
    return comparison


def visualize_comparison(comparison, save_path):
    """Visualize comparison between MK1 and MK2"""
    if not comparison.get('mk1'):
        print("⚠️  Cannot visualize: MK1 results not available")
        return
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    metrics = ['accuracy', 'f1_weighted', 'f1_macro']
    metric_names = ['Accuracy', 'F1 (Weighted)', 'F1 (Macro)']
    
    for i, (metric, name) in enumerate(zip(metrics, metric_names)):
        ax = axes[i]
        
        mk1_val = comparison['mk1'][metric]
        mk2_val = comparison['mk2'][metric]
        
        bars = ax.bar(['MK1', 'MK2'], [mk1_val, mk2_val], 
                     color=['#FF6B6B', '#4ECDC4'])
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}',
                   ha='center', va='bottom')
        
        # Add improvement arrow
        improvement = comparison['improvement'][metric]
        if improvement > 0:
            ax.annotate(f'+{improvement:.4f}', 
                       xy=(1, mk2_val), xytext=(0.5, (mk1_val + mk2_val)/2),
                       arrowprops=dict(arrowstyle='->', color='green', lw=2),
                       fontsize=12, color='green', weight='bold')
        
        ax.set_ylabel(name)
        ax.set_title(f'{name} Comparison')
        ax.set_ylim([0, max(mk1_val, mk2_val) * 1.2])
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    
    print(f"✅ Comparison visualization saved to {save_path}")


def main():
    print("="*80)
    print("MK1 vs MK2 Baseline Comparison")
    print("="*80)
    
    # Load results
    mk1_results = load_mk1_results()
    mk2_results = load_mk2_results()
    
    # Compare
    comparison = compare_models(mk1_results, mk2_results)
    
    # Visualize
    if comparison.get('mk1'):
        output_dir = os.path.join('outputs', 'baseline_comparison')
        os.makedirs(output_dir, exist_ok=True)
        
        visualize_comparison(
            comparison,
            os.path.join(output_dir, 'mk1_vs_mk2_comparison.png')
        )
        
        # Save comparison
        with open(os.path.join(output_dir, 'comparison.json'), 'w') as f:
            json.dump(comparison, f, indent=2)
        
        print(f"\n✅ Comparison complete! Results saved to {output_dir}")
    else:
        print("\n⚠️  MK1 results not found. Please ensure MK1 has been trained.")
        print("   Expected path: ../MK1/outputs/results.json")


if __name__ == '__main__':
    main()
