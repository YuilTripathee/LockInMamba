#!/usr/bin/env python3
"""
Training script for MK5 ablation studies
Trains three variants: Baseline, +Mamba2, +GRU+Att
"""

import sys
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split

# Add current directory (MK5) FIRST, then MK4 to path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
mk4_dir = os.path.join(parent_dir, 'MK4')

# MK5 must come first to import its own model module
sys.path.insert(0, current_dir)
# Then add MK4 for training functions
sys.path.insert(1, mk4_dir)

# Import from MK4 (for training functions) - need to import from full path
import importlib.util
mk4_train_spec = importlib.util.spec_from_file_location("train_mk4", os.path.join(mk4_dir, "train_mk4_full_dataset.py"))
mk4_train = importlib.util.module_from_spec(mk4_train_spec)
sys.modules['train_mk4_full_dataset'] = mk4_train
mk4_train_spec.loader.exec_module(mk4_train)

# Now import everything we need
Config = mk4_train.Config
load_preprocessed_data = mk4_train.load_preprocessed_data
create_sequences = mk4_train.create_sequences
MK2Dataset = mk4_train.MK2Dataset
train_epoch = mk4_train.train_epoch
validate = mk4_train.validate
plot_training_curves = mk4_train.plot_training_curves
compute_class_weights = mk4_train.compute_class_weights

# Import MK5 ablation model (from current directory)
from model import MK5Ablation


def train_ablation_variant(variant_name, cnn_type, use_mamba, use_gru, seed=42):
    """Train a single ablation variant"""
    print("\n" + "="*80)
    print(f"Training Ablation Variant: {variant_name}")
    print("="*80)
    print(f"  CNN Type: {cnn_type}")
    print(f"  use_mamba: {use_mamba}")
    print(f"  use_gru: {use_gru}")
    print(f"  seed: {seed}")
    print("="*80)
    
    config = Config()
    config.RANDOM_SEED = seed
    
    # Create output directories
    variant_dir = os.path.join(config.OUTPUT_DIR, 'ablation', variant_name)
    os.makedirs(variant_dir, exist_ok=True)
    config.CHECKPOINT_DIR = os.path.join(variant_dir, 'checkpoints')
    config.SEED_RESULTS_DIR = os.path.join(variant_dir, 'results')
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(config.SEED_RESULTS_DIR, exist_ok=True)
    
    # Load data
    print("\nLoading data...")
    df, feature_cols = load_preprocessed_data(config.BASE_DIR)
    
    # Create sequences
    print("Creating sequences...")
    sequences, labels, class_to_idx = create_sequences(
        df, feature_cols,
        sequence_length=config.SEQUENCE_LENGTH,
        overlap_ratio=config.OVERLAP_RATIO
    )
    
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    
    # Filter classes
    print("Filtering classes...")
    unique_labels, label_counts = np.unique(labels, return_counts=True)
    min_samples_for_split = 2
    valid_class_mask = np.isin(labels, unique_labels[label_counts >= min_samples_for_split])
    sequences_filtered = sequences[valid_class_mask]
    labels_filtered = labels[valid_class_mask]
    
    valid_classes = unique_labels[label_counts >= min_samples_for_split]
    new_class_to_idx = {idx_to_class[i]: new_idx for new_idx, i in enumerate(valid_classes)}
    new_idx_to_class = {new_idx: idx_to_class[i] for new_idx, i in enumerate(valid_classes)}
    label_remap = {old_idx: new_idx for new_idx, old_idx in enumerate(valid_classes)}
    labels_remapped = np.array([label_remap[label] for label in labels_filtered])
    
    config.NUM_CLASSES = len(valid_classes)
    
    # Train/val split
    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(
        sequences_filtered, labels_remapped,
        test_size=config.VAL_SIZE,
        random_state=seed,
        stratify=labels_remapped
    )
    
    print(f"  Train: {len(X_train)}, Val: {len(X_val)}")
    
    # Create data loaders
    train_dataset = MK2Dataset(X_train, y_train, augment=config.USE_AUGMENTATION)
    val_dataset = MK2Dataset(X_val, y_val, augment=False)
    
    if config.USE_WEIGHTED_LOSS:
        from train_mk4_full_dataset import compute_class_weights
        class_weights = compute_class_weights(y_train)
        sample_weights = class_weights[y_train]
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights))
        train_loader = DataLoader(
            train_dataset, batch_size=config.BATCH_SIZE,
            sampler=sampler, num_workers=0, pin_memory=True
        )
    else:
        train_loader = DataLoader(
            train_dataset, batch_size=config.BATCH_SIZE,
            shuffle=True, num_workers=0, pin_memory=True
        )
    
    val_loader = DataLoader(
        val_dataset, batch_size=config.BATCH_SIZE,
        shuffle=False, num_workers=0, pin_memory=True
    )
    
    # Create model
    print("\nCreating model...")
    model = MK5Ablation(
        input_dim=config.INPUT_DIM,
        hidden_dim=config.HIDDEN_DIM,
        num_classes=config.NUM_CLASSES,
        state_dim=config.STATE_DIM,
        mamba_expand=config.MAMBA_EXPAND,
        dropout=config.DROPOUT,
        mamba_layers=config.MAMBA_LAYERS,
        gru_layers=config.GRU_LAYERS,
        attention_heads=config.ATTENTION_HEADS,
        cnn_type=cnn_type,
        use_mamba=use_mamba,
        use_gru=use_gru
    ).to(config.DEVICE)
    
    model_info = model.get_model_info()
    print(f"\nModel Info:")
    for key, value in model_info.items():
        print(f"  {key}: {value}")
    
    # Training setup
    if config.USE_WEIGHTED_LOSS:
        class_weights = compute_class_weights(y_train)
        class_weights_tensor = torch.FloatTensor(class_weights).to(config.DEVICE)
        criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    else:
        criterion = nn.CrossEntropyLoss()
    
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.7, patience=15, min_lr=1e-6
    )
    
    scaler = torch.amp.GradScaler('cuda') if config.USE_AMP else None
    
    # Training loop (simplified - use same structure as train_mk4_full_dataset)
    # For now, just call the existing train_for_seed function but with MK5Ablation model
    # We'll need to modify it slightly or create a wrapper
    
    print("\nTraining...")
    best_val_f1_macro = 0.0
    best_epoch = 0
    patience_counter = 0
    
    train_losses = []
    val_losses = []
    val_accuracies = []
    val_f1_macro = []
    learning_rates = []
    
    # Create class names list from index to class mapping
    class_names = [new_idx_to_class[i] for i in range(config.NUM_CLASSES)]
    
    for epoch in range(1, config.NUM_EPOCHS + 1):
        # Train
        train_loss, train_acc, train_f1_m, train_error = train_epoch(
            model, train_loader, criterion, optimizer, config.DEVICE, scaler, config
        )
        
        # Validate
        val_loss, val_acc, val_f1_w, val_f1_m, val_error = validate(
            model, val_loader, criterion, config.DEVICE, class_names
        )
        
        scheduler.step(val_f1_m)
        current_lr = optimizer.param_groups[0]['lr']
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)
        val_f1_macro.append(val_f1_m)
        learning_rates.append(current_lr)
        
        # Check for best model
        if val_f1_m > best_val_f1_macro:
            best_val_f1_macro = val_f1_m
            best_epoch = epoch
            patience_counter = 0
            
            # Save checkpoint
            checkpoint_path = os.path.join(config.CHECKPOINT_DIR, f'best_model_{variant_name}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_f1_macro': val_f1_m,
                'val_accuracy': val_acc,
                'variant_name': variant_name,
                'use_mamba': use_mamba,
                'use_gru': use_gru,
                'class_to_idx': new_class_to_idx,
                'config': config.__dict__
            }, checkpoint_path)
        else:
            patience_counter += 1
        
        # Print progress
        if epoch % 10 == 0 or epoch == 1:
            acc_gap = train_acc - val_acc
            f1_gap = train_f1_m - val_f1_m
            print(f"Epoch {epoch:3d}/{config.NUM_EPOCHS} | "
                  f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                  f"Acc Gap: {acc_gap:+.4f} | F1 Gap: {f1_gap:+.4f} | "
                  f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | "
                  f"Train F1: {train_f1_m:.4f} | Val F1 (macro): {val_f1_m:.4f} | "
                  f"LR: {current_lr:.2e}")
        
        # Early stopping
        if patience_counter >= config.EARLY_STOPPING_PATIENCE:
            print(f"\nEarly stopping at epoch {epoch}")
            break
    
    # Plot training curves
    plot_training_curves(
        train_losses, val_losses, val_accuracies, val_f1_macro, learning_rates,
        os.path.join(variant_dir, 'training_curves.png'),
        best_epoch=best_epoch
    )
    
    print(f"\n{'='*80}")
    print(f"{variant_name} Results:")
    print(f"  Best Epoch: {best_epoch}")
    print(f"  Best Val F1 (macro): {best_val_f1_macro:.4f}")
    print(f"  Best Val Accuracy: {val_accuracies[best_epoch-1]:.4f}")
    print(f"{'='*80}")
    
    return {
        'variant_name': variant_name,
        'best_epoch': best_epoch,
        'best_val_f1_macro': best_val_f1_macro,
        'best_val_accuracy': val_accuracies[best_epoch-1] if best_epoch > 0 else 0.0,
        'cnn_type': cnn_type,
        'use_mamba': use_mamba,
        'use_gru': use_gru
    }


def main():
    """Train all ablation variants"""
    seed = 42
    
    # New ablation variants: Compare 1D vs 2D CNN, then show progression with 2D CNN
    variants = [
        ("Baseline_1D", '1d', False, False),  # 1D CNN → Pooling
        ("Baseline_2D", '2d', False, False),  # 2D CNN → Pooling (compare 1D vs 2D)
        ("Ablation_1", '2d', True, False),   # 2D CNN → Mamba2 → Pooling
        ("Ablation_2_Full", '2d', True, True),  # 2D CNN → Mamba2 → GRU+Att → Pooling
    ]
    
    results = []
    for variant_name, cnn_type, use_mamba, use_gru in variants:
        result = train_ablation_variant(variant_name, cnn_type, use_mamba, use_gru, seed)
        results.append(result)
    
    # Summary
    print("\n" + "="*80)
    print("ABLATION STUDY SUMMARY")
    print("="*80)
    print(f"{'Variant':<25} {'CNN Type':<10} {'Val F1 (macro)':<18} {'Val Accuracy':<15}")
    print("-"*70)
    for r in results:
        print(f"{r['variant_name']:<25} {r['cnn_type']:<10} {r['best_val_f1_macro']:<18.4f} {r['best_val_accuracy']:<15.4f}")
    print("="*80)
    
    # Calculate improvements
    baseline_1d = next(r for r in results if r['variant_name'] == 'Baseline_1D')
    baseline_2d = next(r for r in results if r['variant_name'] == 'Baseline_2D')
    ablation_1 = next(r for r in results if r['variant_name'] == 'Ablation_1')
    ablation_2 = next(r for r in results if r['variant_name'] == 'Ablation_2_Full')
    
    print("\nIMPROVEMENTS:")
    print(f"  2D CNN over 1D CNN: +{(baseline_2d['best_val_f1_macro'] - baseline_1d['best_val_f1_macro'])*100:.2f}% F1, +{(baseline_2d['best_val_accuracy'] - baseline_1d['best_val_accuracy'])*100:.2f}% Acc")
    print(f"  +Mamba2 over 2D Baseline: +{(ablation_1['best_val_f1_macro'] - baseline_2d['best_val_f1_macro'])*100:.2f}% F1, +{(ablation_1['best_val_accuracy'] - baseline_2d['best_val_accuracy'])*100:.2f}% Acc")
    print(f"  +GRU+Att over +Mamba2: +{(ablation_2['best_val_f1_macro'] - ablation_1['best_val_f1_macro'])*100:.2f}% F1, +{(ablation_2['best_val_accuracy'] - ablation_1['best_val_accuracy'])*100:.2f}% Acc")
    print(f"  Full over 1D Baseline: +{(ablation_2['best_val_f1_macro'] - baseline_1d['best_val_f1_macro'])*100:.2f}% F1, +{(ablation_2['best_val_accuracy'] - baseline_1d['best_val_accuracy'])*100:.2f}% Acc")


if __name__ == "__main__":
    main()
