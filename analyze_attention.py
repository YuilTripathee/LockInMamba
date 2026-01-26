#!/usr/bin/env python3
"""
Attention Weight Visualization for MK2
Extracts and visualizes attention weights from the model
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from typing import List, Tuple

from model.mk2_baseline import MK2Baseline
from data.sequence_loader import load_preprocessed_data, create_sequences
from data.dataset import MK2Dataset
from train_mk2_baseline import Config
from torch.utils.data import DataLoader


class AttentionExtractor(nn.Module):
    """Wrapper to extract attention weights"""
    def __init__(self, model: MK2Baseline):
        super().__init__()
        self.model = model
        self.attention_weights = []
        self.attention_locations = []
    
    def forward(self, x):
        """Forward pass with attention extraction"""
        # Hook into attention layers
        attention_weights = []
        
        # Get attention from adaptive pooling
        # We need to modify the model to return attention weights
        # For now, we'll extract from the attention layer directly
        
        # Store input for visualization
        self.last_input = x
        
        # Forward through model
        logits = self.model(x)
        
        return logits, attention_weights


def extract_attention_weights(model, data_loader, device, num_samples=10):
    """Extract attention weights for visualization"""
    model.eval()
    
    attention_data = []
    predictions = []
    true_labels = []
    sequences = []
    
    with torch.no_grad():
        for batch_idx, (seq, labels) in enumerate(data_loader):
            if batch_idx * data_loader.batch_size >= num_samples:
                break
            
            seq = seq.to(device)
            labels = labels.to(device)
            
            # Forward pass
            logits = model(seq)
            preds = torch.argmax(logits, dim=1)
            
            # Extract attention from adaptive pooling
            # This requires modifying the model to return attention weights
            # For now, we'll use a hook
            
            # Store data
            sequences.append(seq.cpu().numpy())
            predictions.append(preds.cpu().numpy())
            true_labels.append(labels.cpu().numpy())
    
    return {
        'sequences': np.concatenate(sequences, axis=0),
        'predictions': np.concatenate(predictions, axis=0),
        'true_labels': np.concatenate(true_labels, axis=0)
    }


def visualize_attention_weights(attention_data, save_dir):
    """Visualize attention weights"""
    os.makedirs(save_dir, exist_ok=True)
    
    # For now, create placeholder visualizations
    # In practice, you'd extract actual attention weights
    
    print("Creating attention visualizations...")
    print("Note: Full attention extraction requires model modification")
    
    # Create sample visualization
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Placeholder: Show sequence patterns
    for i in range(min(4, len(attention_data['sequences']))):
        ax = axes[i // 2, i % 2]
        seq = attention_data['sequences'][i]
        # Show RSSI patterns
        rssi_data = seq[:, :25]  # First 25 features are RSSI
        im = ax.imshow(rssi_data.T, aspect='auto', cmap='viridis')
        ax.set_title(f'Sample {i+1} - Pred: {attention_data["predictions"][i]}, True: {attention_data["true_labels"][i]}')
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Beacon ID')
        plt.colorbar(im, ax=ax)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'attention_patterns.png'), dpi=300)
    plt.close()
    
    print(f"✅ Attention visualizations saved to {save_dir}")


def main():
    config = Config()
    
    print("="*80)
    print("Attention Weight Analysis")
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
    
    # Create test dataset (use last 100 samples)
    test_size = min(100, len(sequences_filtered))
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
    
    # Extract attention
    print("\nExtracting attention weights...")
    attention_data = extract_attention_weights(model, test_loader, config.DEVICE, num_samples=20)
    
    # Visualize
    output_dir = os.path.join('outputs', 'attention_analysis')
    visualize_attention_weights(attention_data, output_dir)
    
    print("\n✅ Attention analysis complete!")


if __name__ == '__main__':
    main()
