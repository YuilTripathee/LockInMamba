#!/usr/bin/env python3
"""
Generate ablation study summary from checkpoints
"""

import json
import os
import glob
import torch

def generate_summary():
    results = []
    base_dir = os.path.join(os.path.dirname(__file__), 'outputs', 'ablation')
    
    if not os.path.exists(base_dir):
        print(f"Error: Ablation directory not found: {base_dir}")
        print("Training may still be in progress. Check ablation_training.log for status.")
        return
    
    for variant_dir in glob.glob(os.path.join(base_dir, '*')):
        variant_name = os.path.basename(variant_dir)
        checkpoint_dir = os.path.join(variant_dir, 'checkpoints')
        checkpoint_files = glob.glob(os.path.join(checkpoint_dir, 'best_model_*.pth'))
        
        if checkpoint_files:
            checkpoint = torch.load(checkpoint_files[0], map_location='cpu')
            results.append({
                'variant': variant_name,
                'epoch': checkpoint.get('epoch', 0),
                'val_f1_macro': float(checkpoint.get('val_f1_macro', 0.0)),
                'val_accuracy': float(checkpoint.get('val_accuracy', 0.0)),
                'use_mamba': checkpoint.get('use_mamba', False),
                'use_gru': checkpoint.get('use_gru', False)
            })
        else:
            print(f"Warning: No checkpoint found for {variant_name}")

    if not results:
        print("No results found. Training may still be in progress.")
        return

    # Sort by F1 score
    results.sort(key=lambda x: x['val_f1_macro'], reverse=True)

    print('='*80)
    print('ABLATION STUDY RESULTS SUMMARY')
    print('='*80)
    print(f"{'Variant':<25} {'Epoch':<8} {'Val F1':<12} {'Val Acc':<12} {'Components':<20}")
    print('-'*80)
    for r in results:
        components = []
        if r['use_mamba']:
            components.append('Mamba2')
        if r['use_gru']:
            components.append('GRU+Att')
        comp_str = ', '.join(components) if components else 'Baseline (1D CNN)'
        print(f"{r['variant']:<25} {r['epoch']:<8} {r['val_f1_macro']:<12.4f} {r['val_accuracy']:<12.4f} {comp_str:<20}")

    print('='*80)
    if results:
        print(f"Best Model: {results[0]['variant']} (F1: {results[0]['val_f1_macro']:.4f}, Acc: {results[0]['val_accuracy']:.4f})")
    print('='*80)

    # Save to JSON
    summary_file = os.path.join(os.path.dirname(__file__), 'outputs', 'ablation_summary.json')
    os.makedirs(os.path.dirname(summary_file), exist_ok=True)
    with open(summary_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nSummary saved to: {summary_file}')

if __name__ == "__main__":
    generate_summary()
