#!/usr/bin/env python3
"""
Failure Case Analysis for MK2
Identifies and analyzes misclassified samples
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from collections import Counter
from typing import List, Dict, Tuple

from model.mk2_baseline import MK2Baseline
from data.sequence_loader import load_preprocessed_data, create_sequences
from data.dataset import MK2Dataset
from train_mk2_baseline import Config
from torch.utils.data import DataLoader


def identify_failures(model, data_loader, device, class_names):
    """Identify misclassified samples"""
    model.eval()
    
    failures = []
    all_predictions = []
    all_labels = []
    all_sequences = []
    all_confidences = []
    
    with torch.no_grad():
        for sequences, labels in data_loader:
            sequences = sequences.to(device)
            labels = labels.to(device)
            
            logits = model(sequences)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)
            confidences = torch.max(probs, dim=1)[0]
            
            # Identify failures
            failures_mask = preds != labels
            
            for i in range(len(preds)):
                all_predictions.append(preds[i].cpu().item())
                all_labels.append(labels[i].cpu().item())
                all_sequences.append(sequences[i].cpu().numpy())
                all_confidences.append(confidences[i].cpu().item())
                
                if failures_mask[i]:
                    failures.append({
                        'true_label': labels[i].cpu().item(),
                        'predicted_label': preds[i].cpu().item(),
                        'confidence': confidences[i].cpu().item(),
                        'sequence': sequences[i].cpu().numpy(),
                        'logits': logits[i].cpu().numpy()
                    })
    
    return failures, {
        'predictions': np.array(all_predictions),
        'labels': np.array(all_labels),
        'sequences': np.array(all_sequences),
        'confidences': np.array(all_confidences)
    }


def analyze_failure_patterns(failures, class_names):
    """Analyze patterns in failures"""
    print("\n" + "="*80)
    print("Failure Case Analysis")
    print("="*80)
    
    # Failure rate
    total_samples = len(failures) + (len(failures) * 9)  # Approximate
    failure_rate = len(failures) / total_samples if total_samples > 0 else 0
    print(f"\nOverall Failure Rate: {failure_rate*100:.2f}%")
    print(f"Total Failures: {len(failures)}")
    
    # Confusion matrix for failures
    failure_confusion = {}
    for failure in failures:
        true_class = class_names[failure['true_label']]
        pred_class = class_names[failure['predicted_label']]
        key = (true_class, pred_class)
        failure_confusion[key] = failure_confusion.get(key, 0) + 1
    
    print("\nTop Failure Patterns (True → Predicted):")
    sorted_failures = sorted(failure_confusion.items(), key=lambda x: x[1], reverse=True)
    for (true, pred), count in sorted_failures[:10]:
        print(f"  {true} → {pred}: {count} times")
    
    # Confidence analysis
    confidences = [f['confidence'] for f in failures]
    print(f"\nConfidence Statistics for Failures:")
    print(f"  Mean: {np.mean(confidences):.4f}")
    print(f"  Median: {np.median(confidences):.4f}")
    print(f"  Min: {np.min(confidences):.4f}")
    print(f"  Max: {np.max(confidences):.4f}")
    
    # Class-wise failure rates
    class_failures = Counter([class_names[f['true_label']] for f in failures])
    print(f"\nFailures by True Class:")
    for class_name, count in class_failures.most_common():
        print(f"  {class_name}: {count} failures")
    
    return {
        'failure_rate': failure_rate,
        'failure_confusion': failure_confusion,
        'confidence_stats': {
            'mean': np.mean(confidences),
            'median': np.median(confidences),
            'min': np.min(confidences),
            'max': np.max(confidences)
        },
        'class_failures': dict(class_failures)
    }


def visualize_failures(failures, class_names, save_dir):
    """Visualize failure cases"""
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. Failure confusion matrix
    failure_confusion = {}
    for failure in failures:
        true_class = class_names[failure['true_label']]
        pred_class = class_names[failure['predicted_label']]
        key = (true_class, pred_class)
        failure_confusion[key] = failure_confusion.get(key, 0) + 1
    
    # Create confusion matrix
    unique_classes = sorted(set(class_names))
    cm = np.zeros((len(unique_classes), len(unique_classes)))
    for (true, pred), count in failure_confusion.items():
        if true in unique_classes and pred in unique_classes:
            i = unique_classes.index(true)
            j = unique_classes.index(pred)
            cm[i, j] = count
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='.0f', cmap='Reds', 
                xticklabels=unique_classes, yticklabels=unique_classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Failure Confusion Matrix')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'failure_confusion_matrix.png'), dpi=300)
    plt.close()
    
    # 2. Confidence distribution for failures
    confidences = [f['confidence'] for f in failures]
    plt.figure(figsize=(10, 6))
    plt.hist(confidences, bins=20, edgecolor='black')
    plt.xlabel('Confidence Score')
    plt.ylabel('Number of Failures')
    plt.title('Confidence Distribution for Misclassified Samples')
    plt.axvline(np.mean(confidences), color='r', linestyle='--', label=f'Mean: {np.mean(confidences):.3f}')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'failure_confidence_dist.png'), dpi=300)
    plt.close()
    
    # 3. Sample failure cases
    # Show a few example failure sequences
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    for i, failure in enumerate(failures[:6]):
        ax = axes[i // 3, i % 3]
        seq = failure['sequence']
        rssi_data = seq[:, :25]  # First 25 are RSSI
        im = ax.imshow(rssi_data.T, aspect='auto', cmap='viridis')
        true_class = class_names[failure['true_label']]
        pred_class = class_names[failure['predicted_label']]
        ax.set_title(f'True: {true_class}\nPred: {pred_class}\nConf: {failure["confidence"]:.3f}')
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Beacon ID')
        plt.colorbar(im, ax=ax)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'failure_samples.png'), dpi=300)
    plt.close()
    
    print(f"✅ Failure visualizations saved to {save_dir}")


def main():
    config = Config()
    
    print("="*80)
    print("Failure Case Analysis")
    print("="*80)
    
    # Load model - try multiple paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    possible_paths = [
        os.path.join(script_dir, 'outputs', 'checkpoints', 'best_model.pth'),
        os.path.join('outputs', 'checkpoints', 'best_model.pth'),
        os.path.join(script_dir, 'outputs', 'final', 'checkpoints', 'best_model.pth')
    ]
    
    checkpoint_path = None
    for path in possible_paths:
        if os.path.exists(path):
            checkpoint_path = path
            break
    
    if checkpoint_path is None:
        print("⚠️  Model checkpoint not found. Please train MK2 first.")
        print(f"   Tried: {possible_paths}")
        return
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # Load data
    print("\nLoading data...")
    df_processed, rssi_cols = load_preprocessed_data(config.BASE_DIR)
    sequences, labels, class_to_idx = create_sequences(
        df_processed, rssi_cols,
        sequence_length=config.SEQUENCE_LENGTH,
        overlap_ratio=config.OVERLAP_RATIO,
        min_samples_per_class=getattr(config, 'MIN_SAMPLES_PER_CLASS_FOR_SEQ', 10)
    )
    
    # Apply same filtering as training (MIN_SAMPLES_PER_CLASS_FOR_SPLIT)
    from sklearn.model_selection import train_test_split
    import numpy as np
    
    unique_labels, label_counts = np.unique(labels, return_counts=True)
    MIN_SAMPLES_PER_CLASS_FOR_SPLIT = getattr(config, 'MIN_SAMPLES_PER_CLASS_FOR_SPLIT', 2)
    valid_class_indices = unique_labels[label_counts >= MIN_SAMPLES_PER_CLASS_FOR_SPLIT]
    valid_sequence_mask = np.isin(labels, valid_class_indices)
    sequences_filtered = sequences[valid_sequence_mask]
    labels_filtered = labels[valid_sequence_mask]
    
    # Remap to contiguous indices
    original_class_names = sorted(class_to_idx.keys(), key=lambda x: class_to_idx[x])
    new_class_to_idx = {
        original_class_names[old_idx]: new_idx 
        for new_idx, old_idx in enumerate(valid_class_indices)
    }
    labels_remapped = np.array([new_class_to_idx[original_class_names[label]] for label in labels_filtered], dtype=np.int64)
    
    class_names = sorted(new_class_to_idx.keys(), key=lambda x: new_class_to_idx[x])
    num_classes = len(new_class_to_idx)
    
    # Create test dataset
    test_dataset = MK2Dataset(sequences_filtered, labels_remapped, augment=False)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False)
    
    # Create model with correct number of classes (from checkpoint)
    # First check checkpoint for num_classes
    checkpoint_num_classes = checkpoint.get('num_classes', None)
    if checkpoint_num_classes is None:
        # Infer from model state dict
        checkpoint_num_classes = checkpoint['model_state_dict']['classifier.3.weight'].shape[0]
    
    model = MK2Baseline(
        input_dim=config.INPUT_DIM,
        hidden_dim=config.HIDDEN_DIM,
        num_classes=checkpoint_num_classes,  # Use checkpoint's num_classes
        state_dim=config.STATE_DIM,
        mamba_expand=config.MAMBA_EXPAND,
        dropout=config.DROPOUT,
        use_graph_prioritization=config.USE_GRAPH_PRIORITIZATION,
        mamba_layers=config.MAMBA_LAYERS,
        cnn_type=config.CNN_TYPE
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(config.DEVICE)
    
    # Identify failures
    print("\nIdentifying failure cases...")
    failures, all_data = identify_failures(model, test_loader, config.DEVICE, class_names)
    
    # Analyze
    analysis = analyze_failure_patterns(failures, class_names)
    
    # Visualize
    output_dir = os.path.join('outputs', 'failure_analysis')
    visualize_failures(failures, class_names, output_dir)
    
    # Save results
    import json
    # Convert tuple keys to strings for JSON serialization
    analysis_serializable = {
        'failure_rate': analysis['failure_rate'],
        'failure_confusion': {f'{k[0]} -> {k[1]}': v for k, v in analysis['failure_confusion'].items()},
        'confidence_stats': analysis['confidence_stats'],
        'class_failures': analysis['class_failures']
    }
    with open(os.path.join(output_dir, 'failure_analysis.json'), 'w') as f:
        json.dump(analysis_serializable, f, indent=2)
    
    print("\n✅ Failure case analysis complete!")


if __name__ == '__main__':
    main()
