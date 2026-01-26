#!/usr/bin/env python3
"""
Feature Importance Analysis for MK2
Analyzes which features contribute most to predictions
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from typing import List, Dict

from model.mk2_baseline import MK2Baseline
from data.sequence_loader import load_preprocessed_data, create_sequences
from data.dataset import MK2Dataset
from train_mk2_baseline import Config
from torch.utils.data import DataLoader


def compute_feature_importance(model, data_loader, device, feature_names):
    """Compute feature importance using gradient-based method"""
    model.train()  # Need train mode for gradients with LSTM
    
    # Store gradients for each feature
    feature_gradients = {name: [] for name in feature_names}
    
    for sequences, labels in data_loader:
        sequences = sequences.to(device)
        labels = labels.to(device)
        
        sequences.requires_grad = True
        
        # Forward pass
        logits = model(sequences)
        
        # Get predicted class
        preds = torch.argmax(logits, dim=1)
        
        # Compute gradients for each sample
        for i in range(len(preds)):
            # Zero gradients first
            if sequences.grad is not None:
                sequences.grad.zero_()
            
            # Get gradient for predicted class
            logits[i, preds[i]].backward(retain_graph=True)
            
            # Get gradients
            if sequences.grad is not None:
                grads = sequences.grad[i].abs().mean(dim=0).cpu().numpy()  # Average over time
                
                # Store gradients
                for j, name in enumerate(feature_names):
                    if j < len(grads):
                        feature_gradients[name].append(grads[j])
            
            # Zero gradients for next iteration
            if sequences.grad is not None:
                sequences.grad.zero_()
    
    # Compute average importance (convert to Python float for JSON)
    feature_importance = {
        name: float(np.mean(grads)) for name, grads in feature_gradients.items()
    }
    
    return feature_importance


def visualize_feature_importance(feature_importance, save_path):
    """Visualize feature importance"""
    # Sort by importance
    sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
    
    # Get top 20
    top_features = sorted_features[:20]
    
    # Create visualization
    fig, ax = plt.subplots(figsize=(12, 8))
    
    names = [f[0] for f in top_features]
    importances = [f[1] for f in top_features]
    
    ax.barh(range(len(names)), importances)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel('Importance Score')
    ax.set_title('Top 20 Most Important Features')
    ax.invert_yaxis()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    
    print(f"✅ Feature importance visualization saved to {save_path}")


def analyze_rssi_importance(feature_importance):
    """Analyze importance of RSSI features vs engineered features"""
    rssi_features = [f for f in feature_importance.keys() if f.startswith('RSSI_')]
    engineered_features = [f for f in feature_importance.keys() if not f.startswith('RSSI_')]
    
    rssi_importance = np.mean([feature_importance[f] for f in rssi_features])
    engineered_importance = np.mean([feature_importance[f] for f in engineered_features])
    
    print("\nFeature Type Importance:")
    print(f"  RSSI Features (25): {rssi_importance:.6f}")
    print(f"  Engineered Features (40): {engineered_importance:.6f}")
    
    return {
        'rssi_importance': rssi_importance,
        'engineered_importance': engineered_importance
    }


def main():
    config = Config()
    
    print("="*80)
    print("Feature Importance Analysis")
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
    
    # Get num_classes from checkpoint
    checkpoint_num_classes = checkpoint.get('num_classes', None)
    if checkpoint_num_classes is None:
        checkpoint_num_classes = checkpoint['model_state_dict']['classifier.3.weight'].shape[0]
    
    # Load data
    print("\nLoading data...")
    df_processed, rssi_cols = load_preprocessed_data(config.BASE_DIR)
    sequences, labels, class_to_idx = create_sequences(
        df_processed, rssi_cols,
        sequence_length=config.SEQUENCE_LENGTH,
        overlap_ratio=config.OVERLAP_RATIO,
        min_samples_per_class=getattr(config, 'MIN_SAMPLES_PER_CLASS_FOR_SEQ', 10)
    )
    
    # Apply same filtering as training
    from sklearn.model_selection import train_test_split
    import numpy as np
    
    unique_labels, label_counts = np.unique(labels, return_counts=True)
    MIN_SAMPLES_PER_CLASS_FOR_SPLIT = getattr(config, 'MIN_SAMPLES_PER_CLASS_FOR_SPLIT', 2)
    valid_class_indices = unique_labels[label_counts >= MIN_SAMPLES_PER_CLASS_FOR_SPLIT]
    valid_sequence_mask = np.isin(labels, valid_class_indices)
    sequences_filtered = sequences[valid_sequence_mask]
    labels_filtered = labels[valid_sequence_mask]
    
    original_class_names = sorted(class_to_idx.keys(), key=lambda x: class_to_idx[x])
    new_class_to_idx = {
        original_class_names[old_idx]: new_idx 
        for new_idx, old_idx in enumerate(valid_class_indices)
    }
    labels_remapped = np.array([new_class_to_idx[original_class_names[label]] for label in labels_filtered], dtype=np.int64)
    
    # Get feature names
    feature_names = rssi_cols  # 65 features total
    
    # Create test dataset (use last 200 samples)
    test_size = min(200, len(sequences_filtered))
    test_dataset = MK2Dataset(sequences_filtered[-test_size:], labels_remapped[-test_size:], augment=False)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False)
    
    # Create model with checkpoint's num_classes
    model = MK2Baseline(
        input_dim=config.INPUT_DIM,
        hidden_dim=config.HIDDEN_DIM,
        num_classes=checkpoint_num_classes,
        state_dim=config.STATE_DIM,
        mamba_expand=config.MAMBA_EXPAND,
        dropout=config.DROPOUT,
        use_graph_prioritization=config.USE_GRAPH_PRIORITIZATION,
        mamba_layers=config.MAMBA_LAYERS,
        cnn_type=config.CNN_TYPE
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(config.DEVICE)
    
    # Compute feature importance
    print("\nComputing feature importance...")
    feature_importance = compute_feature_importance(model, test_loader, config.DEVICE, feature_names)
    
    # Visualize
    output_dir = os.path.join('outputs', 'feature_analysis')
    os.makedirs(output_dir, exist_ok=True)
    
    visualize_feature_importance(
        feature_importance,
        os.path.join(output_dir, 'feature_importance.png')
    )
    
    # Analyze
    analyze_rssi_importance(feature_importance)
    
    # Save results
    import json
    with open(os.path.join(output_dir, 'feature_importance.json'), 'w') as f:
        json.dump(feature_importance, f, indent=2)
    
    print("\n✅ Feature importance analysis complete!")


if __name__ == '__main__':
    main()
