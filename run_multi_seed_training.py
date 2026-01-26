#!/usr/bin/env python3
"""
Multi-Seed Training Wrapper for MK2 Baseline

Runs training with multiple random seeds to assess model stability and variance.
Saves individual results and aggregates statistics.
"""

import os
import sys
import subprocess
import json
import numpy as np
from datetime import datetime
from pathlib import Path
import shutil
from typing import Dict, List, Any
import argparse


def run_training_with_seed(seed: int, base_dir: str, output_base: str) -> Dict[str, Any]:
    """
    Run training with a specific random seed.
    
    Args:
        seed: Random seed to use
        base_dir: Base directory of the project
        output_base: Base output directory
    
    Returns:
        Dictionary with results and metadata
    """
    print(f"\n{'='*80}")
    print(f"Training with Random Seed: {seed}")
    print(f"{'='*80}")
    
    # Create seed-specific output directory
    seed_output_dir = os.path.join(output_base, f"seed_{seed}")
    os.makedirs(seed_output_dir, exist_ok=True)
    
    # Set environment variable for random seed
    env = os.environ.copy()
    env['PYTHONHASHSEED'] = str(seed)
    
    # Modify the training script to use this seed
    # We'll pass seed as command line argument or modify config
    # For now, we'll modify the script temporarily or use environment variable
    
    # Run training script
    train_script = os.path.join(base_dir, "train_mk2_baseline.py")
    
    # Create a temporary config override script
    config_override = f"""
import sys
sys.path.insert(0, '{base_dir}')

# Override Config class to use custom seed
from train_mk2_baseline import Config as OriginalConfig

class Config(OriginalConfig):
    RANDOM_SEED = {seed}
    OUTPUT_DIR = '{seed_output_dir}'
    CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, 'checkpoints')
    LOG_DIR = os.path.join(OUTPUT_DIR, 'logs')
"""
    
    # Save config override
    config_override_file = os.path.join(seed_output_dir, "config_override.py")
    with open(config_override_file, 'w') as f:
        f.write(config_override)
    
    # Actually, let's modify the approach - we'll patch the Config class directly
    # by modifying the script temporarily or using a better method
    
    # Better approach: Create a wrapper that imports and modifies Config
    wrapper_script = f"""
import sys
import os
sys.path.insert(0, '{base_dir}')

# Set random seed before importing anything
import random
import numpy as np
import torch
random.seed({seed})
np.random.seed({seed})
torch.manual_seed({seed})
if torch.cuda.is_available():
    torch.cuda.manual_seed({seed})
    torch.cuda.manual_seed_all({seed})
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Now import and modify Config
import train_mk2_baseline

# Override Config attributes
train_mk2_baseline.Config.RANDOM_SEED = {seed}
train_mk2_baseline.Config.OUTPUT_DIR = '{seed_output_dir}'
train_mk2_baseline.Config.CHECKPOINT_DIR = os.path.join(train_mk2_baseline.Config.OUTPUT_DIR, 'checkpoints')
train_mk2_baseline.Config.LOG_DIR = os.path.join(train_mk2_baseline.Config.OUTPUT_DIR, 'logs')

# Run main
if __name__ == '__main__':
    train_mk2_baseline.main()
"""
    
    wrapper_file = os.path.join(seed_output_dir, f"train_seed_{seed}.py")
    with open(wrapper_file, 'w') as f:
        f.write(wrapper_script)
    
    # Run the wrapper script
    try:
        result = subprocess.run(
            [sys.executable, wrapper_file],
            cwd=base_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=7200  # 2 hour timeout
        )
        
        if result.returncode != 0:
            print(f"  ❌ Training failed with seed {seed}")
            print(f"  Error: {result.stderr}")
            return {
                'seed': seed,
                'status': 'failed',
                'error': result.stderr,
                'stdout': result.stdout
            }
        
        # Load results
        results_file = os.path.join(seed_output_dir, 'results.json')
        if os.path.exists(results_file):
            with open(results_file, 'r') as f:
                results = json.load(f)
            
            results['seed'] = seed
            results['status'] = 'success'
            results['output_dir'] = seed_output_dir
            
            print(f"  ✅ Training completed with seed {seed}")
            print(f"  Test Accuracy: {results.get('test_accuracy', 'N/A'):.4f}")
            print(f"  Test F1 (macro): {results.get('test_f1_macro', 'N/A'):.4f}")
            
            return results
        else:
            print(f"  ⚠️  Training completed but results.json not found")
            return {
                'seed': seed,
                'status': 'completed_no_results',
                'output_dir': seed_output_dir
            }
            
    except subprocess.TimeoutExpired:
        print(f"  ❌ Training timed out with seed {seed}")
        return {
            'seed': seed,
            'status': 'timeout'
        }
    except Exception as e:
        print(f"  ❌ Training failed with seed {seed}: {e}")
        return {
            'seed': seed,
            'status': 'error',
            'error': str(e)
        }


def aggregate_results(all_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Aggregate results from multiple seeds.
    
    Args:
        all_results: List of result dictionaries from each seed
    
    Returns:
        Aggregated statistics
    """
    successful_results = [r for r in all_results if r.get('status') == 'success']
    
    if len(successful_results) == 0:
        return {
            'status': 'no_successful_runs',
            'total_runs': len(all_results)
        }
    
    # Extract metrics
    accuracies = [r['test_accuracy'] for r in successful_results]
    f1_weighted = [r['test_f1_weighted'] for r in successful_results]
    f1_macro = [r['test_f1_macro'] for r in successful_results]
    test_losses = [r['test_loss'] for r in successful_results]
    val_losses = [r.get('best_val_loss', 0) for r in successful_results]
    
    # Calculate overfitting ratios
    overfit_ratios = []
    for r in successful_results:
        val_loss = r.get('best_val_loss', 0)
        if val_loss > 0:
            overfit_ratios.append(r['test_loss'] / val_loss)
    
    aggregated = {
        'total_runs': len(all_results),
        'successful_runs': len(successful_results),
        'failed_runs': len(all_results) - len(successful_results),
        'seeds_used': [r['seed'] for r in successful_results],
        'metrics': {
            'test_accuracy': {
                'mean': float(np.mean(accuracies)),
                'std': float(np.std(accuracies)),
                'min': float(np.min(accuracies)),
                'max': float(np.max(accuracies)),
                'values': accuracies
            },
            'test_f1_weighted': {
                'mean': float(np.mean(f1_weighted)),
                'std': float(np.std(f1_weighted)),
                'min': float(np.min(f1_weighted)),
                'max': float(np.max(f1_weighted)),
                'values': f1_weighted
            },
            'test_f1_macro': {
                'mean': float(np.mean(f1_macro)),
                'std': float(np.std(f1_macro)),
                'min': float(np.min(f1_macro)),
                'max': float(np.max(f1_macro)),
                'values': f1_macro
            },
            'test_loss': {
                'mean': float(np.mean(test_losses)),
                'std': float(np.std(test_losses)),
                'min': float(np.min(test_losses)),
                'max': float(np.max(test_losses)),
                'values': test_losses
            },
            'val_loss': {
                'mean': float(np.mean(val_losses)),
                'std': float(np.std(val_losses)),
                'min': float(np.min(val_losses)),
                'max': float(np.max(val_losses)),
                'values': val_losses
            }
        }
    }
    
    if overfit_ratios:
        aggregated['metrics']['overfitting_ratio'] = {
            'mean': float(np.mean(overfit_ratios)),
            'std': float(np.std(overfit_ratios)),
            'min': float(np.min(overfit_ratios)),
            'max': float(np.max(overfit_ratios)),
            'values': overfit_ratios
        }
    
    return aggregated


def print_summary(aggregated: Dict[str, Any], all_results: List[Dict[str, Any]]):
    """Print summary of multi-seed training results."""
    print("\n" + "="*80)
    print("MULTI-SEED TRAINING SUMMARY")
    print("="*80)
    
    print(f"\nTotal Runs: {aggregated['total_runs']}")
    print(f"Successful Runs: {aggregated['successful_runs']}")
    print(f"Failed Runs: {aggregated['failed_runs']}")
    print(f"Seeds Used: {aggregated['seeds_used']}")
    
    if aggregated.get('status') == 'no_successful_runs':
        print("\n❌ No successful runs!")
        return
    
    metrics = aggregated['metrics']
    
    print("\n" + "-"*80)
    print("TEST ACCURACY")
    print("-"*80)
    acc = metrics['test_accuracy']
    print(f"  Mean: {acc['mean']:.4f} ± {acc['std']:.4f}")
    print(f"  Range: [{acc['min']:.4f}, {acc['max']:.4f}]")
    print(f"  Values: {[f'{v:.4f}' for v in acc['values']]}")
    
    print("\n" + "-"*80)
    print("TEST F1 (MACRO)")
    print("-"*80)
    f1_macro = metrics['test_f1_macro']
    print(f"  Mean: {f1_macro['mean']:.4f} ± {f1_macro['std']:.4f}")
    print(f"  Range: [{f1_macro['min']:.4f}, {f1_macro['max']:.4f}]")
    print(f"  Values: {[f'{v:.4f}' for v in f1_macro['values']]}")
    
    print("\n" + "-"*80)
    print("TEST F1 (WEIGHTED)")
    print("-"*80)
    f1_weighted = metrics['test_f1_weighted']
    print(f"  Mean: {f1_weighted['mean']:.4f} ± {f1_weighted['std']:.4f}")
    print(f"  Range: [{f1_weighted['min']:.4f}, {f1_weighted['max']:.4f}]")
    print(f"  Values: {[f'{v:.4f}' for v in f1_weighted['values']]}")
    
    if 'overfitting_ratio' in metrics:
        print("\n" + "-"*80)
        print("OVERFITTING RATIO")
        print("-"*80)
        overfit = metrics['overfitting_ratio']
        print(f"  Mean: {overfit['mean']:.2f}x ± {overfit['std']:.2f}x")
        print(f"  Range: [{overfit['min']:.2f}x, {overfit['max']:.2f}x]")
        print(f"  Values: {[f'{v:.2f}x' for v in overfit['values']]}")
    
    print("\n" + "-"*80)
    print("INDIVIDUAL RUN RESULTS")
    print("-"*80)
    for result in all_results:
        seed = result['seed']
        status = result.get('status', 'unknown')
        if status == 'success':
            acc = result.get('test_accuracy', 0)
            f1_m = result.get('test_f1_macro', 0)
            print(f"  Seed {seed:3d}: Acc={acc:.4f}, F1_macro={f1_m:.4f} ✅")
        else:
            print(f"  Seed {seed:3d}: {status.upper()} ❌")
    
    print("\n" + "="*80)


def main():
    parser = argparse.ArgumentParser(description='Multi-seed training for MK2 Baseline')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 456, 789, 999],
                        help='Random seeds to use (default: 42, 123, 456, 789, 999)')
    parser.add_argument('--num-seeds', type=int, default=5,
                        help='Number of random seeds to use (default: 5)')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Base output directory (default: outputs/multi_seed)')
    parser.add_argument('--base-dir', type=str, default=None,
                        help='Base directory of MK2 project (default: current directory)')
    
    args = parser.parse_args()
    
    # Determine base directory
    if args.base_dir:
        base_dir = args.base_dir
    else:
        base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Determine output directory
    if args.output_dir:
        output_base = args.output_dir
    else:
        output_base = os.path.join(base_dir, 'outputs', 'multi_seed')
    
    os.makedirs(output_base, exist_ok=True)
    
    # Determine seeds
    if args.seeds and len(args.seeds) > 0:
        seeds = args.seeds
    else:
        # Generate random seeds
        import random
        random.seed(42)  # Seed for generating seeds
        seeds = [random.randint(1, 10000) for _ in range(args.num_seeds)]
    
    print("="*80)
    print("MULTI-SEED TRAINING FOR MK2 BASELINE")
    print("="*80)
    print(f"\nBase Directory: {base_dir}")
    print(f"Output Directory: {output_base}")
    print(f"Seeds: {seeds}")
    print(f"Total Runs: {len(seeds)}")
    
    # Run training for each seed
    all_results = []
    for seed in seeds:
        result = run_training_with_seed(seed, base_dir, output_base)
        all_results.append(result)
    
    # Aggregate results
    aggregated = aggregate_results(all_results)
    
    # Save aggregated results
    summary_file = os.path.join(output_base, 'multi_seed_summary.json')
    with open(summary_file, 'w') as f:
        json.dump({
            'aggregated': aggregated,
            'individual_results': all_results,
            'timestamp': datetime.now().isoformat()
        }, f, indent=2)
    
    # Print summary
    print_summary(aggregated, all_results)
    
    print(f"\n✓ Results saved to: {summary_file}")
    print(f"✓ Individual results in: {output_base}/seed_*/")
    print("="*80)


if __name__ == '__main__':
    main()
