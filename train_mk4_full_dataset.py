#!/usr/bin/env python3
"""
Training Script for MK4 - Full Dataset Training for Challenge Submission
- Uses full dataset for training/validation (no test split)
- Implements Leave-One-Day-Out or Stratified Random Split for validation
- Runs 5 random seeds and tracks best validation scores
- Saves best model per seed for final submission selection
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
from typing import Dict, Any, List, Tuple, Optional
import time
from tqdm import tqdm
import argparse
from datetime import datetime

from model.mk2_baseline import MK2Baseline
from data.sequence_loader import load_preprocessed_data, create_sequences
from data.dataset import MK2Dataset


# Configuration
class Config:
    # Data
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    SEQUENCE_LENGTH = 64
    OVERLAP_RATIO = 0.75
    VAL_SIZE = 0.15  # For stratified random split (15% validation, 85% training)
    VALIDATION_STRATEGY = 'stratified'  # 'stratified' or 'leave_one_day_out'
    RANDOM_SEED = 42
    
    # Model (MK2-style: 64 hidden dim with 2 Mamba layers vs 128 with 1 layer)
    # Mamba2 constraint: d_ssm = hidden_dim * expand must be divisible by headdim (64)
    # Valid hidden_dims with expand=2: 32, 64, 96, 128, etc. (multiples of 32)
    INPUT_DIM = 64
    HIDDEN_DIM = 64  # 64 with 2 layers vs 128 with 1 layer (similar capacity, different distribution)
    NUM_CLASSES = 21  # Will be set dynamically
    STATE_DIM = 16
    MAMBA_EXPAND = 2  # Integer to satisfy Mamba2's d_ssm % headdim == 0 constraint
    DROPOUT = 0.2  # Reduced from 0.2
    MAMBA_LAYERS = 2  # Restore to 2 layers (MK2 style)
    CNN_TYPE = '2d'
    GRU_LAYERS = 1  # Keep at 1 layer (reduced from MK2's 2)
    ATTENTION_HEADS = 4  # Restore to 4 heads (MK2 style)
    
    # Training
    BATCH_SIZE = 32  # Reduced for more gradient updates per epoch (better for small dataset)
    NUM_EPOCHS = 300  # Increased epochs for more learning opportunities
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 2e-4  # Restore MK2 value
    GRADIENT_CLIP = 0.5
    USE_AMP = True
    PREFETCH_FACTOR = 2  # Prefetch batches for better GPU utilization
    PERSISTENT_WORKERS = True  # Keep workers alive between epochs
    
    # Loss Function
    LOSS_TYPE = 'cross_entropy'
    USE_WEIGHTED_LOSS = True
    FOCAL_GAMMA = 2.0
    LABEL_SMOOTHING = 0.0
    
    # Data Augmentation
    USE_AUGMENTATION = True
    NOISE_STD = 0.5
    DROPOUT_PROB = 0.1
    SCALE_RANGE = (0.95, 1.05)
    
    # Early Stopping
    EARLY_STOPPING_PATIENCE = 100
    EARLY_STOPPING_MIN_DELTA = 1e-4
    
    # Device
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Output
    OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'outputs')
    CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, 'checkpoints')
    LOG_DIR = os.path.join(OUTPUT_DIR, 'logs')
    SEED_RESULTS_DIR = os.path.join(OUTPUT_DIR, 'seed_results')


class FocalLoss(nn.Module):
    """Focal Loss for class imbalance"""
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce_loss)
        pt = torch.clamp(pt, min=1e-8, max=1.0 - 1e-8)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        focal_loss = torch.clamp(focal_loss, min=1e-8, max=10.0)
        return focal_loss.mean()


def compute_class_weights(labels):
    """Compute inverse frequency class weights"""
    unique_labels, counts = np.unique(labels, return_counts=True)
    total = len(labels)
    weights = total / (len(unique_labels) * counts)
    weight_dict = {label: weight for label, weight in zip(unique_labels, weights)}
    weight_array = np.array([weight_dict[label] for label in sorted(unique_labels)])
    return torch.FloatTensor(weight_array)


def get_date_from_sequences(df, sequences_indices):
    """Extract dates from original dataframe for Leave-One-Day-Out validation"""
    # This assumes we can map sequence indices back to original timestamps
    # For now, we'll use stratified split, but this function is here for future use
    pass


def create_train_val_split(sequences, labels, df_original, sequence_indices, config, strategy='stratified'):
    """
    Create train/val split using specified strategy.
    
    Args:
        sequences: Sequence array
        labels: Label array
        df_original: Original dataframe with timestamps
        sequence_indices: Indices mapping sequences back to original dataframe rows
        config: Config object
        strategy: 'stratified' or 'leave_one_day_out'
    
    Returns:
        X_train, X_val, y_train, y_val
    """
    if strategy == 'stratified':
        # Stratified random split
        try:
            X_train, X_val, y_train, y_val = train_test_split(
                sequences, labels,
                test_size=config.VAL_SIZE,
                random_state=config.RANDOM_SEED,
                stratify=labels
            )
        except ValueError as e:
            print(f"  Warning: Stratified split failed ({e}), using non-stratified split")
            X_train, X_val, y_train, y_val = train_test_split(
                sequences, labels,
                test_size=config.VAL_SIZE,
                random_state=config.RANDOM_SEED,
                stratify=None
            )
        return X_train, X_val, y_train, y_val
    
    elif strategy == 'leave_one_day_out':
        # Leave-One-Day-Out cross-validation
        # Extract dates from original dataframe
        if 'timestamp' in df_original.columns and sequence_indices is not None:
            df_original['date'] = pd.to_datetime(df_original['timestamp']).dt.date
            unique_dates = sorted(df_original['date'].unique())
            print(f"  Found {len(unique_dates)} unique dates: {unique_dates}")
            
            # Use the last day as validation
            val_date = unique_dates[-1]
            print(f"  Using {val_date} as validation date")
            
            # Map sequences back to dates
            val_mask = np.array([df_original.iloc[sequence_indices[i]]['date'] == val_date 
                                for i in range(len(sequences))])
            train_mask = ~val_mask
            
            X_train = sequences[train_mask]
            X_val = sequences[val_mask]
            y_train = labels[train_mask]
            y_val = labels[val_mask]
            
            print(f"  Train: {len(X_train)} sequences")
            print(f"  Val: {len(X_val)} sequences")
            
            return X_train, X_val, y_train, y_val
        else:
            print("  Warning: Leave-One-Day-Out requires timestamp column and sequence indices")
            print("  Falling back to stratified split")
            return create_train_val_split(sequences, labels, df_original, None, config, 'stratified')
    
    else:
        raise ValueError(f"Unknown validation strategy: {strategy}")


def train_epoch(model, train_loader, criterion, optimizer, device, scaler, config):
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    
    # Use tqdm only if there are many batches, otherwise it's overhead
    use_tqdm = len(train_loader) > 10
    iterator = tqdm(train_loader, desc="Training", leave=False) if use_tqdm else train_loader
    
    for sequences, labels in iterator:
        sequences = sequences.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        optimizer.zero_grad(set_to_none=True)  # Faster than zero_grad()
        
        if config.USE_AMP:
            with torch.amp.autocast('cuda'):
                logits = model(sequences)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRADIENT_CLIP)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(sequences)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRADIENT_CLIP)
            optimizer.step()
        
        total_loss += loss.item()
        # Track predictions for metric calculation
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(train_loader)
    train_acc = accuracy_score(all_labels, all_preds)
    train_f1_macro = f1_score(all_labels, all_preds, average='macro')
    train_error_rate = 1.0 - train_acc
    
    return avg_loss, train_acc, train_f1_macro, train_error_rate


def validate(model, val_loader, criterion, device, class_names):
    """Validate model"""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    
    # Use tqdm only if there are many batches
    use_tqdm = len(val_loader) > 10
    iterator = tqdm(val_loader, desc="Validating", leave=False) if use_tqdm else val_loader
    
    with torch.no_grad():
        for sequences, labels in iterator:
            sequences = sequences.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            logits = model(sequences)
            loss = criterion(logits, labels)
            
            preds = torch.argmax(logits, dim=1)
            
            total_loss += loss.item()
            # Keep predictions on GPU until end, then move to CPU in batch
            all_preds.append(preds)
            all_labels.append(labels)
    
    # Concatenate on GPU then move to CPU once
    all_preds = torch.cat(all_preds).cpu().numpy()
    all_labels = torch.cat(all_labels).cpu().numpy()
    
    avg_loss = total_loss / len(val_loader)
    accuracy = accuracy_score(all_labels, all_preds)
    f1_weighted = f1_score(all_labels, all_preds, average='weighted')
    f1_macro = f1_score(all_labels, all_preds, average='macro')
    error_rate = 1.0 - accuracy
    
    return avg_loss, accuracy, f1_weighted, f1_macro, error_rate


def train_for_seed(seed, config, sequences, labels, df_original, class_to_idx, idx_to_class):
    """Train model for a single seed"""
    print(f"\n{'='*80}")
    print(f"Training with seed: {seed}")
    print(f"{'='*80}")
    
    # Set random seed
    config.RANDOM_SEED = seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    
    # Create train/val split
    print(f"\nCreating train/val split (strategy: {config.VALIDATION_STRATEGY})...")
    X_train, X_val, y_train, y_val = create_train_val_split(
        sequences, labels, df_original, None, config, config.VALIDATION_STRATEGY
    )
    
    print(f"  Train: {len(X_train)}")
    print(f"  Val: {len(X_val)}")
    
    # Create datasets
    train_dataset = MK2Dataset(
        X_train, y_train,
        augment=config.USE_AUGMENTATION,
        noise_std=config.NOISE_STD,
        dropout_prob=config.DROPOUT_PROB,
        scale_range=config.SCALE_RANGE
    )
    val_dataset = MK2Dataset(X_val, y_val, augment=False)
    
    # Create data loaders with optimized settings for GPU utilization
    num_workers = min(8, os.cpu_count() or 1)  # Use more workers if available
    
    if config.USE_WEIGHTED_LOSS:
        class_weights = compute_class_weights(y_train)
        sample_weights = class_weights[y_train]
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights))
        train_loader = DataLoader(
            train_dataset, batch_size=config.BATCH_SIZE,
            sampler=sampler, 
            num_workers=num_workers, 
            pin_memory=True,
            prefetch_factor=config.PREFETCH_FACTOR if num_workers > 0 else None,
            persistent_workers=config.PERSISTENT_WORKERS if num_workers > 0 else False
        )
    else:
        train_loader = DataLoader(
            train_dataset, batch_size=config.BATCH_SIZE,
            shuffle=True, 
            num_workers=num_workers, 
            pin_memory=True,
            prefetch_factor=config.PREFETCH_FACTOR if num_workers > 0 else None,
            persistent_workers=config.PERSISTENT_WORKERS if num_workers > 0 else False
        )
    
    val_loader = DataLoader(
        val_dataset, batch_size=config.BATCH_SIZE,
        shuffle=False, 
        num_workers=num_workers, 
        pin_memory=True,
        prefetch_factor=config.PREFETCH_FACTOR if num_workers > 0 else None,
        persistent_workers=config.PERSISTENT_WORKERS if num_workers > 0 else False
    )
    
    # Initialize model
    model = MK2Baseline(
        input_dim=config.INPUT_DIM,
        hidden_dim=config.HIDDEN_DIM,
        num_classes=config.NUM_CLASSES,
        state_dim=config.STATE_DIM,
        mamba_expand=config.MAMBA_EXPAND,
        dropout=config.DROPOUT,
        mamba_layers=config.MAMBA_LAYERS,
        cnn_type=config.CNN_TYPE,
        gru_layers=getattr(config, 'GRU_LAYERS', 2),  # Default to 2 if not set
        attention_heads=getattr(config, 'ATTENTION_HEADS', 4)  # Default to 4 if not set
    ).to(config.DEVICE)
    
    # Print model size info
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    train_samples = len(X_train)
    params_per_sample = num_params / train_samples if train_samples > 0 else 0
    print(f"\nModel Info:")
    print(f"  Total Parameters: {num_params:,}")
    print(f"  Training Samples: {train_samples:,}")
    print(f"  Parameters per Sample: {params_per_sample:.1f}")
    if params_per_sample > 100:
        print(f"  ⚠️  WARNING: Model may be too large for dataset (>{params_per_sample:.0f} params/sample)")
    print(f"  Hidden Dim: {config.HIDDEN_DIM}, Mamba Layers: {config.MAMBA_LAYERS}, Dropout: {config.DROPOUT}")
    
    # Loss function
    if config.LOSS_TYPE == 'focal':
        if config.USE_WEIGHTED_LOSS:
            class_weights_tensor = class_weights.to(config.DEVICE)
            criterion = FocalLoss(alpha=class_weights_tensor, gamma=config.FOCAL_GAMMA)
        else:
            criterion = FocalLoss(gamma=config.FOCAL_GAMMA)
    else:
        if config.USE_WEIGHTED_LOSS:
            class_weights_tensor = class_weights.to(config.DEVICE)
            criterion = nn.CrossEntropyLoss(weight=class_weights_tensor, label_smoothing=config.LABEL_SMOOTHING)
        else:
            criterion = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)
    
    # Optimizer and scheduler
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.7, patience=15
    )
    
    scaler = torch.amp.GradScaler('cuda') if config.USE_AMP else None
    
    # Training loop
    best_val_f1 = 0.0
    best_val_f1_macro = 0.0
    best_epoch = 0
    patience_counter = 0
    best_checkpoint_filename = None
    
    train_losses = []
    train_accuracies = []
    train_f1_macro = []
    train_error_rates = []
    val_losses = []
    val_accuracies = []
    val_f1_weighted = []
    val_f1_macro = []
    val_error_rates = []
    learning_rates = []
    
    class_names = [idx_to_class[i] for i in range(config.NUM_CLASSES)]
    
    print(f"\nStarting training for seed {seed}...")
    print(f"  Device: {config.DEVICE}")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    print(f"  Classes: {config.NUM_CLASSES}")
    
    for epoch in range(1, config.NUM_EPOCHS + 1):
        # Train
        train_loss, train_acc, train_f1_m, train_error = train_epoch(model, train_loader, criterion, optimizer, config.DEVICE, scaler, config)
        
        # Validate
        val_loss, val_acc, val_f1_w, val_f1_m, val_error = validate(model, val_loader, criterion, config.DEVICE, class_names)
        
        # Learning rate scheduling
        scheduler.step(val_f1_m)  # Use macro F1 for scheduling
        current_lr = optimizer.param_groups[0]['lr']
        
        # Track metrics
        train_losses.append(train_loss)
        train_accuracies.append(train_acc)
        train_f1_macro.append(train_f1_m)
        train_error_rates.append(train_error)
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)
        val_f1_weighted.append(val_f1_w)
        val_f1_macro.append(val_f1_m)
        val_error_rates.append(val_error)
        learning_rates.append(current_lr)
        
        # Check for best model (using macro F1 as primary metric)
        if val_f1_m > best_val_f1_macro:
            best_val_f1_macro = val_f1_m
            best_val_f1 = val_f1_w
            best_epoch = epoch
            patience_counter = 0
            
            # Calculate gaps at best epoch
            best_acc_gap = train_acc - val_acc
            best_f1_gap = train_f1_m - val_f1_m
            
            # Save best model with descriptive filename
            checkpoint_filename = f'best_model_seed_{seed}_ep{epoch}_f1{val_f1_m:.4f}_acc{val_acc:.4f}.pth'
            checkpoint_path = os.path.join(config.CHECKPOINT_DIR, checkpoint_filename)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1_macro': val_f1_m,
                'val_f1_weighted': val_f1_w,
                'val_accuracy': val_acc,
                'val_loss': val_loss,
                'train_accuracy': train_acc,
                'train_f1_macro': train_f1_m,
                'train_loss': train_loss,
                'acc_gap': best_acc_gap,
                'f1_gap': best_f1_gap,
                'seed': seed,
                'class_to_idx': class_to_idx,
                'config': config.__dict__
            }, checkpoint_path)
            
            # Track the checkpoint filename
            best_checkpoint_filename = checkpoint_filename
            
            # Also save a simple reference file for easy loading (try symlink, fallback to copy)
            simple_checkpoint_path = os.path.join(config.CHECKPOINT_DIR, f'best_model_seed_{seed}.pth')
            try:
                if os.path.exists(simple_checkpoint_path) or os.path.islink(simple_checkpoint_path):
                    os.remove(simple_checkpoint_path)
                os.symlink(checkpoint_filename, simple_checkpoint_path)
            except (OSError, AttributeError):
                # Fallback: copy the file if symlink fails (e.g., on Windows or permission issues)
                import shutil
                shutil.copy2(checkpoint_path, simple_checkpoint_path)
        else:
            patience_counter += 1
        
        # Calculate gaps (train - val) for F1 and accuracy
        acc_gap = train_acc - val_acc
        f1_gap = train_f1_m - val_f1_m
        
        # Calculate overfitting ratios (both loss-based and error-rate-based)
        overfit_ratio_loss = val_loss / train_loss if train_loss > 0 else float('inf')
        overfit_ratio_error = val_error / train_error if train_error > 0 else float('inf')
        
        # Print progress
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}/{config.NUM_EPOCHS} | "
                  f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                  f"Acc Gap: {acc_gap:+.4f} | F1 Gap: {f1_gap:+.4f} | "
                  f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | "
                  f"Train F1: {train_f1_m:.4f} | Val F1 (macro): {val_f1_m:.4f} | "
                  f"LR: {current_lr:.2e}")
        
        # Early stopping
        if patience_counter >= config.EARLY_STOPPING_PATIENCE:
            print(f"\nEarly stopping at epoch {epoch} (patience: {config.EARLY_STOPPING_PATIENCE})")
            print(f"Best epoch: {best_epoch} with Val F1 (macro): {best_val_f1_macro:.4f}")
            break
    
    # Final validation on best model
    print(f"\nLoading best model from epoch {best_epoch}...")
    if best_checkpoint_filename:
        checkpoint_path = os.path.join(config.CHECKPOINT_DIR, best_checkpoint_filename)
    else:
        checkpoint_path = os.path.join(config.CHECKPOINT_DIR, f'best_model_seed_{seed}.pth')
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    final_val_loss, final_val_acc, final_val_f1_w, final_val_f1_m, final_val_error = validate(
        model, val_loader, criterion, config.DEVICE, class_names
    )
    
    # Calculate final overfitting ratios (both loss-based and error-rate-based)
    best_train_loss = train_losses[best_epoch - 1] if best_epoch > 0 else train_losses[-1]
    best_train_error = train_error_rates[best_epoch - 1] if best_epoch > 0 else train_error_rates[-1]
    best_train_acc = train_accuracies[best_epoch - 1] if best_epoch > 0 else train_accuracies[-1]
    best_train_f1 = train_f1_macro[best_epoch - 1] if best_epoch > 0 else train_f1_macro[-1]
    
    # Calculate gaps at best epoch
    best_acc_gap = checkpoint.get('acc_gap', best_train_acc - checkpoint['val_accuracy'])
    best_f1_gap = checkpoint.get('f1_gap', best_train_f1 - best_val_f1_macro)
    
    # Loss-based overfit ratio
    final_overfit_ratio_loss = final_val_loss / best_train_loss if best_train_loss > 0 else float('inf')
    best_overfit_ratio_loss = checkpoint['val_loss'] / best_train_loss if best_train_loss > 0 else float('inf')
    
    # Error-rate-based overfit ratio (more interpretable for classification)
    final_overfit_ratio_error = final_val_error / best_train_error if best_train_error > 0 else float('inf')
    best_overfit_ratio_error = (1.0 - checkpoint['val_accuracy']) / best_train_error if best_train_error > 0 else float('inf')
    
    # Calculate parameter counts
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    params_per_sample = num_params / len(X_train) if len(X_train) > 0 else 0
    
    # Save results
    results = {
        'seed': seed,
        'best_epoch': best_epoch,
        'best_val_f1_macro': float(best_val_f1_macro),
        'best_val_f1_weighted': float(best_val_f1),
        'best_val_accuracy': float(checkpoint['val_accuracy']),
        'best_val_loss': float(checkpoint['val_loss']),
        'best_train_accuracy': float(best_train_acc),
        'best_train_f1_macro': float(checkpoint.get('train_f1_macro', train_f1_macro[best_epoch - 1] if best_epoch > 0 else 0.0)),
        'best_train_loss': float(best_train_loss),
        'best_acc_gap': float(best_acc_gap),
        'best_f1_gap': float(best_f1_gap),
        'best_overfit_ratio_loss': float(best_overfit_ratio_loss),
        'best_overfit_ratio_error': float(best_overfit_ratio_error),
        'final_val_f1_macro': float(final_val_f1_m),
        'final_val_f1_weighted': float(final_val_f1_w),
        'final_val_accuracy': float(final_val_acc),
        'final_val_loss': float(final_val_loss),
        'final_overfit_ratio_loss': float(final_overfit_ratio_loss),
        'final_overfit_ratio_error': float(final_overfit_ratio_error),
        'total_epochs': epoch,
        'train_size': len(X_train),
        'val_size': len(X_val),
        'num_classes': config.NUM_CLASSES,
        'num_parameters': int(num_params),
        'parameters_per_sample': float(params_per_sample),
        'checkpoint_filename': best_checkpoint_filename if best_checkpoint_filename else f'best_model_seed_{seed}.pth'
    }
    
    results_file = os.path.join(config.SEED_RESULTS_DIR, f'results_seed_{seed}.json')
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Plot training curves
    plot_training_curves(
        train_losses, val_losses, val_accuracies, val_f1_macro, learning_rates,
        os.path.join(config.SEED_RESULTS_DIR, f'training_curves_seed_{seed}.png'),
        best_epoch=best_epoch
    )
    
    print(f"\n{'='*80}")
    print(f"Seed {seed} Results:")
    print(f"  Best Epoch: {best_epoch}")
    print(f"  Best Train Acc: {best_train_acc:.4f} | Best Val Acc: {checkpoint['val_accuracy']:.4f} | Gap: {best_acc_gap:+.4f}")
    print(f"  Best Train F1 (macro): {checkpoint.get('train_f1_macro', train_f1_macro[best_epoch - 1] if best_epoch > 0 else 0.0):.4f} | Best Val F1 (macro): {best_val_f1_macro:.4f} | Gap: {best_f1_gap:+.4f}")
    print(f"  Best Val F1 (weighted): {best_val_f1:.4f}")
    print(f"  Final Val F1 (macro): {final_val_f1_m:.4f}")
    print(f"  Model Parameters: {num_params:,} ({params_per_sample:.1f} per sample)")
    print(f"{'='*80}")
    
    # Cleanup dataloader workers to prevent hanging (after all validation is done)
    import gc
    del train_loader
    del val_loader
    gc.collect()
    # Give workers a moment to shut down
    import time
    time.sleep(0.5)
    
    return results


def plot_training_curves(
    train_losses, val_losses, val_accuracies, val_f1s, learning_rates,
    save_path, best_epoch=None
):
    """Plot training curves"""
    epochs = range(1, len(train_losses) + 1)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('MK4 Training Curves', fontsize=16, fontweight='bold')
    
    # Loss curves
    ax1 = axes[0, 0]
    ax1.plot(epochs, train_losses, label='Train Loss', linewidth=2, color='blue', alpha=0.7)
    ax1.plot(epochs, val_losses, label='Val Loss', linewidth=2, color='red', alpha=0.7)
    if best_epoch is not None:
        ax1.axvline(x=best_epoch, color='green', linestyle='--', linewidth=2, label=f'Best Epoch ({best_epoch})')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy curve
    ax2 = axes[0, 1]
    ax2.plot(epochs, val_accuracies, label='Val Accuracy', linewidth=2, color='green', alpha=0.7)
    if best_epoch is not None:
        ax2.axvline(x=best_epoch, color='green', linestyle='--', linewidth=2, label=f'Best Epoch ({best_epoch})')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Validation Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 1])
    
    # F1 Score curve
    ax3 = axes[1, 0]
    ax3.plot(epochs, val_f1s, label='Val F1 (macro)', linewidth=2, color='purple', alpha=0.7)
    if best_epoch is not None:
        ax3.axvline(x=best_epoch, color='green', linestyle='--', linewidth=2, label=f'Best Epoch ({best_epoch})')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('F1 Score')
    ax3.set_title('Validation F1 Score (Macro)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim([0, 1])
    
    # Learning rate schedule
    ax4 = axes[1, 1]
    ax4.plot(epochs, learning_rates, label='Learning Rate', linewidth=2, color='orange', alpha=0.7)
    if best_epoch is not None:
        ax4.axvline(x=best_epoch, color='green', linestyle='--', linewidth=2, label=f'Best Epoch ({best_epoch})')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Learning Rate')
    ax4.set_title('Learning Rate Schedule')
    ax4.set_yscale('log')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def check_test_timeline(test_file, df_train):
    """Check if test file timeline matches or is subset of training data"""
    print("\n" + "="*80)
    print("Checking Test File Timeline vs Training Data")
    print("="*80)
    
    # Load test file
    df_test = pd.read_csv(test_file)
    df_test['timestamp'] = pd.to_datetime(df_test['timestamp'])
    
    # Get training data timestamps
    if 'timestamp' in df_train.columns:
        df_train['timestamp'] = pd.to_datetime(df_train['timestamp'])
        
        train_start = df_train['timestamp'].min()
        train_end = df_train['timestamp'].max()
        test_start = df_test['timestamp'].min()
        test_end = df_test['timestamp'].max()
        
        print(f"Training data range: {train_start} to {train_end}")
        print(f"Test data range: {test_start} to {test_end}")
        
        # Check overlap
        if test_start >= train_start and test_end <= train_end:
            print("✓ Test data is a subset of training data timeline")
            overlap = True
        elif test_start < train_start or test_end > train_end:
            print("⚠️  Test data extends beyond training data timeline")
            print(f"  Test starts before training: {test_start < train_start}")
            print(f"  Test ends after training: {test_end > train_end}")
            overlap = False
        else:
            print("⚠️  Test data timeline does not overlap with training data")
            overlap = False
        
        # Check unique dates
        train_dates = set(df_train['timestamp'].dt.date.unique())
        test_dates = set(df_test['timestamp'].dt.date.unique())
        
        print(f"\nTraining unique dates: {len(train_dates)}")
        print(f"Test unique dates: {len(test_dates)}")
        print(f"Overlapping dates: {len(train_dates & test_dates)}")
        
        if train_dates & test_dates:
            print(f"  Overlapping dates: {sorted(train_dates & test_dates)}")
        if test_dates - train_dates:
            print(f"  Test-only dates: {sorted(test_dates - train_dates)}")
        
        return overlap, train_dates, test_dates
    else:
        print("⚠️  No timestamp column in training data")
        return None, None, None


def main():
    parser = argparse.ArgumentParser(description="Train MK4 model with full dataset")
    parser.add_argument("--seeds", type=int, nargs='+', default=[42, 123, 456, 789, 2024],
                        help="Random seeds to use (default: 42, 123, 456, 789, 2024)")
    parser.add_argument("--validation", type=str, default='stratified',
                        choices=['stratified', 'leave_one_day_out'],
                        help="Validation strategy (default: stratified)")
    args = parser.parse_args()
    
    config = Config()
    config.VALIDATION_STRATEGY = args.validation
    
    # Create output directories
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(config.LOG_DIR, exist_ok=True)
    os.makedirs(config.SEED_RESULTS_DIR, exist_ok=True)
    
    print("="*80)
    print("MK4 Full Dataset Training for Challenge Submission")
    print("="*80)
    print(f"Validation Strategy: {config.VALIDATION_STRATEGY}")
    print(f"Seeds: {args.seeds}")
    print(f"Device: {config.DEVICE}")
    if torch.cuda.is_available():
        print(f"CUDA: {torch.cuda.get_device_name(0)}")
    print("="*80)
    
    # Load data
    print("\nLoading data...")
    df, feature_cols = load_preprocessed_data(config.BASE_DIR)
    
    # Check test file timeline
    test_file = os.path.join(
        config.BASE_DIR, '01B_ABC2026_Challenge-2026',
        'ABC2026 Sozolab Challenge', 'BLE_Test_predict.csv'
    )
    if os.path.exists(test_file):
        check_test_timeline(test_file, df)
    else:
        print(f"\n⚠️  Test file not found: {test_file}")
    
    # Create sequences
    print("\nCreating sequences...")
    sequences, labels, class_to_idx = create_sequences(
        df, feature_cols,
        sequence_length=config.SEQUENCE_LENGTH,
        overlap_ratio=config.OVERLAP_RATIO
    )
    
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    
    print(f"\nDataset Info:")
    print(f"  Sequences: {len(sequences)}")
    print(f"  Sequence Shape: {sequences.shape}")
    print(f"  Classes: {len(class_to_idx)}")
    print(f"  Features: {len(feature_cols)}")
    
    # Filter classes with too few samples
    print("\nFiltering classes for stratified splitting...")
    unique_labels, label_counts = np.unique(labels, return_counts=True)
    min_samples_for_split = 2
    
    valid_class_mask = np.isin(labels, unique_labels[label_counts >= min_samples_for_split])
    sequences_filtered = sequences[valid_class_mask]
    labels_filtered = labels[valid_class_mask]
    
    print(f"  Original sequences: {len(sequences)}")
    print(f"  After filtering: {len(sequences_filtered)}")
    
    # Update class mapping
    valid_classes = unique_labels[label_counts >= min_samples_for_split]
    new_class_to_idx = {idx_to_class[i]: new_idx for new_idx, i in enumerate(valid_classes)}
    label_remap = {old_idx: new_idx for new_idx, old_idx in enumerate(valid_classes)}
    labels_remapped = np.array([label_remap[label] for label in labels_filtered])
    
    config.NUM_CLASSES = len(valid_classes)
    
    print(f"  Final classes: {config.NUM_CLASSES}")
    
    # Train for each seed
    all_results = []
    for seed in args.seeds:
        results = train_for_seed(
            seed, config, sequences_filtered, labels_remapped,
            df, new_class_to_idx, {v: k for k, v in new_class_to_idx.items()}
        )
        all_results.append(results)
    
    # Summary of all seeds
    print("\n" + "="*80)
    print("SUMMARY: All Seeds")
    print("="*80)
    print(f"{'Seed':<8} {'Best Epoch':<12} {'Val F1 (macro)':<18} {'Val Acc':<12} {'Acc Gap':<10} {'F1 Gap':<10} {'Params':<12}")
    print("-"*90)
    
    best_seed = None
    best_f1_macro = 0.0
    
    for result in all_results:
        seed = result['seed']
        epoch = result['best_epoch']
        f1_m = result['best_val_f1_macro']
        acc = result['best_val_accuracy']
        acc_gap = result.get('best_acc_gap', 0.0)
        f1_gap = result.get('best_f1_gap', 0.0)
        num_params = result.get('num_parameters', 0)
        params_str = f"{num_params/1e6:.2f}M" if num_params > 0 else "N/A"
        
        print(f"{seed:<8} {epoch:<12} {f1_m:<18.4f} {acc:<12.4f} {acc_gap:<10.4f} {f1_gap:<10.4f} {params_str:<12}")
        
        if f1_m > best_f1_macro:
            best_f1_macro = f1_m
            best_seed = seed
    
    print("-"*80)
    print(f"\n✓ Best seed: {best_seed} with Val F1 (macro): {best_f1_macro:.4f}")
    best_result = next(r for r in all_results if r['seed'] == best_seed)
    best_checkpoint = best_result.get('checkpoint_filename', f'best_model_seed_{best_seed}.pth')
    print(f"  Use checkpoint: {os.path.join(config.CHECKPOINT_DIR, best_checkpoint)}")
    
    # Save summary
    summary = {
        'best_seed': int(best_seed),
        'best_val_f1_macro': float(best_f1_macro),
        'all_results': all_results,
        'timestamp': datetime.now().isoformat()
    }
    
    summary_file = os.path.join(config.OUTPUT_DIR, 'multi_seed_summary.json')
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n✓ Summary saved to: {summary_file}")
    print("="*80)


if __name__ == "__main__":
    main()
