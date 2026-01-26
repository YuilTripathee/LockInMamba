#!/usr/bin/env python3
"""
Training Script for MK2 Baseline Model (Phase 1)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
from typing import Dict, Any, List, Tuple
import time
from tqdm import tqdm

from model.mk2_baseline import MK2Baseline
from data.sequence_loader import load_preprocessed_data, create_sequences
from data.dataset import MK2Dataset


# Configuration
class Config:
    # Data
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    SEQUENCE_LENGTH = 64  # Reduced from 128 to get more sequences from small dataset
    OVERLAP_RATIO = 0.75  # Increased overlap from 0.5 to 0.75 to create more sequences
    TEST_SIZE = 0.3
    VAL_SIZE = 0.15  # Of training data
    RANDOM_SEED = 42
    
    # Model
    INPUT_DIM = 64  # Reduced from 65 (removed minute feature to prevent data leakage)
    HIDDEN_DIM = 128  # Mamba2 dim: 128, GRU will be 256 (bidirectional, no projection needed)
    NUM_CLASSES = 21  # Will be set dynamically
    STATE_DIM = 16
    MAMBA_EXPAND = 1.5
    DROPOUT = 0.15  # Increased from 0.15 to reduce overfitting
    MAMBA_LAYERS = 2  # Keep 2 layers - was working
    CNN_TYPE = '2d'  # '1d' or '2d' - 2D CNN for spatio-temporal patterns
    
    # Training
    BATCH_SIZE = 64  # Increased to better utilize GPU (was 32)
    NUM_EPOCHS = 200  # With early stopping (patience=15), will stop early if converged
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 2e-4  # Increased from 1e-4 to reduce overfitting
    GRADIENT_CLIP = 0.5
    USE_AMP = True  # Mixed precision
    
    # Loss Function Configuration
    # Options: 'cross_entropy' or 'focal'
    # - 'cross_entropy': Standard CrossEntropyLoss (with optional class weights)
    # - 'focal': Focal Loss (better for class imbalance and hard examples)
    # Focal Loss can help with overfitting by focusing on hard examples
    LOSS_TYPE = 'cross_entropy'  # Reverted: Focal Loss was causing model collapse
    USE_WEIGHTED_LOSS = True  # Use class weights (works with both loss types)
    FOCAL_GAMMA = 2.0  # Focal Loss focusing parameter (higher = more focus on hard examples)
    LABEL_SMOOTHING = 0.0  # Disabled - set to 0.1 to enable label smoothing
    
    # Data Augmentation
    USE_AUGMENTATION = True
    NOISE_STD = 0.5  # Reduced from 1.0 - RSSI values are in range -100 to 0, so 1.0 is too high
    DROPOUT_PROB = 0.1
    SCALE_RANGE = (0.95, 1.05)
    
    # Early Stopping
    EARLY_STOPPING_PATIENCE = 50  # Increased patience for small dataset - allows more learning time
    EARLY_STOPPING_MIN_DELTA = 1e-4
    
    
    # Device
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Output
    OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'outputs')
    CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, 'checkpoints')
    LOG_DIR = os.path.join(OUTPUT_DIR, 'logs')


class FocalLoss(nn.Module):
    """Focal Loss for class imbalance"""
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, inputs, targets):
        # Improved Focal Loss with better numerical stability
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce_loss)
        # Clamp pt to prevent numerical issues
        pt = torch.clamp(pt, min=1e-8, max=1.0 - 1e-8)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        # Clamp final loss to prevent extreme values
        focal_loss = torch.clamp(focal_loss, min=1e-8, max=10.0)
        return focal_loss.mean()


def compute_class_weights(labels: np.ndarray) -> torch.Tensor:
    """Compute class weights for weighted loss"""
    unique, counts = np.unique(labels, return_counts=True)
    total = len(labels)
    weights = total / (len(unique) * counts)
    weights = weights / weights.sum() * len(unique)  # Normalize
    
    # Create weight tensor - labels should be contiguous 0, 1, 2, ...
    # Map from label value to weight
    max_label = int(unique.max())
    weight_tensor = torch.zeros(max_label + 1)
    
    for idx, label in enumerate(unique):
        label_int = int(label)
        weight_tensor[label_int] = weights[idx]
    
    return weight_tensor


def train_epoch(model, train_loader, criterion, optimizer, device, use_amp, gradient_clip, scaler=None):
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    # Verify device (device can be string 'cuda' or torch.device)
    device_obj = torch.device(device) if isinstance(device, str) else device
    if device_obj.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError("CUDA device specified but CUDA not available!")
    
    for sequences, labels in tqdm(train_loader, desc="Training", leave=False):
        sequences = sequences.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        # Verify tensors are on correct device (only first batch)
        if num_batches == 0:
            print(f"  Batch device check: sequences={sequences.device}, labels={labels.device}, model={next(model.parameters()).device}")
        
        optimizer.zero_grad()
        
        if use_amp and scaler is not None:
            # Use new API for autocast (fixes deprecation warning)
            try:
                with torch.amp.autocast('cuda'):
                    logits = model(sequences)
                    loss = criterion(logits, labels)
            except AttributeError:
                # Fallback for older PyTorch versions
                with torch.cuda.amp.autocast():
                    logits = model(sequences)
                    loss = criterion(logits, labels)
            
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(sequences)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / num_batches


def validate(model, val_loader, criterion, device):
    """Validate model"""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for sequences, labels in tqdm(val_loader, desc="Validating", leave=False):
            sequences = sequences.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            logits = model(sequences)
            loss = criterion(logits, labels)
            
            preds = torch.argmax(logits, dim=1)
            
            total_loss += loss.item()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(val_loader)
    accuracy = accuracy_score(all_labels, all_preds)
    f1_weighted = f1_score(all_labels, all_preds, average='weighted')
    f1_macro = f1_score(all_labels, all_preds, average='macro')
    
    return avg_loss, accuracy, f1_weighted, f1_macro


def test(model, test_loader, criterion, device, class_names):
    """Test model"""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for sequences, labels in tqdm(test_loader, desc="Testing", leave=False):
            sequences = sequences.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            logits = model(sequences)
            loss = criterion(logits, labels)
            
            preds = torch.argmax(logits, dim=1)
            
            total_loss += loss.item()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(test_loader)
    accuracy = accuracy_score(all_labels, all_preds)
    f1_weighted = f1_score(all_labels, all_preds, average='weighted')
    f1_macro = f1_score(all_labels, all_preds, average='macro')
    
    # Get unique classes in test set
    all_labels_array = np.array(all_labels)
    all_preds_array = np.array(all_preds)
    unique_labels = np.unique(all_labels_array)
    unique_preds = np.unique(all_preds_array)
    all_unique = np.unique(np.concatenate([unique_labels, unique_preds]))
    
    # Filter class_names to only include classes present in test set
    filtered_class_names = [class_names[i] for i in all_unique if i < len(class_names)]
    
    # Classification report - specify labels to handle missing classes
    if len(filtered_class_names) == len(all_unique):
        report = classification_report(
            all_labels_array, all_preds_array, 
            labels=list(all_unique),
            target_names=filtered_class_names,
            output_dict=True
        )
    else:
        # Fallback if class names don't match
        report = classification_report(
            all_labels_array, all_preds_array, 
            labels=list(all_unique),
            output_dict=True
        )
        filtered_class_names = [f'Class {i}' for i in all_unique]
    
    # Confusion matrix - specify labels to include all classes
    cm = confusion_matrix(all_labels_array, all_preds_array, labels=list(all_unique))
    
    return avg_loss, accuracy, f1_weighted, f1_macro, report, cm, filtered_class_names


def plot_confusion_matrix(cm, class_names, save_path):
    """Plot confusion matrix"""
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_training_curves(
    train_losses, val_losses, val_accuracies, val_f1s, learning_rates,
    save_path, best_epoch=None
):
    """
    Plot training curves: loss, accuracy, F1, and learning rate.
    
    Args:
        train_losses: List of training losses per epoch
        val_losses: List of validation losses per epoch
        val_accuracies: List of validation accuracies per epoch
        val_f1s: List of validation F1 scores (weighted) per epoch
        learning_rates: List of learning rates per epoch
        save_path: Path to save the figure
        best_epoch: Epoch with best validation loss (optional)
    """
    epochs = range(1, len(train_losses) + 1)
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('MK2 Baseline Training Curves', fontsize=16, fontweight='bold')
    
    # 1. Loss curves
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
    
    # 2. Accuracy curve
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
    
    # 3. F1 Score curve
    ax3 = axes[1, 0]
    ax3.plot(epochs, val_f1s, label='Val F1 (weighted)', linewidth=2, color='purple', alpha=0.7)
    if best_epoch is not None:
        ax3.axvline(x=best_epoch, color='green', linestyle='--', linewidth=2, label=f'Best Epoch ({best_epoch})')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('F1 Score')
    ax3.set_title('Validation F1 Score (Weighted)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim([0, 1])
    
    # 4. Learning rate schedule
    ax4 = axes[1, 1]
    ax4.plot(epochs, learning_rates, label='Learning Rate', linewidth=2, color='orange', alpha=0.7)
    if best_epoch is not None:
        ax4.axvline(x=best_epoch, color='green', linestyle='--', linewidth=2, label=f'Best Epoch ({best_epoch})')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Learning Rate')
    ax4.set_title('Learning Rate Schedule')
    ax4.set_yscale('log')  # Log scale for better visualization
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Training curves saved to {save_path}")


def main():
    config = Config()
    
    # Create output directories
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(config.LOG_DIR, exist_ok=True)
    
    print("="*80)
    print("MK2 Baseline Training (Phase 1)")
    print("="*80)
    
    # Verify CUDA availability
    if torch.cuda.is_available():
        print(f"✓ CUDA available: {torch.cuda.get_device_name(0)}")
        print(f"✓ CUDA device count: {torch.cuda.device_count()}")
        print(f"✓ Current device: {torch.cuda.current_device()}")
        print(f"✓ Device: {config.DEVICE}")
    else:
        print("⚠️  CUDA not available, using CPU")
        print(f"  Device: {config.DEVICE}")
    
    print(f"Sequence Length: {config.SEQUENCE_LENGTH}")
    print(f"Batch Size: {config.BATCH_SIZE}")
    print(f"Learning Rate: {config.LEARNING_RATE}")
    print(f"Loss Type: {config.LOSS_TYPE}")
    if config.LOSS_TYPE == 'focal':
        print(f"Focal Gamma: {config.FOCAL_GAMMA}")
    print(f"Dropout: {config.DROPOUT}")
    print(f"Weight Decay: {config.WEIGHT_DECAY}")
    print(f"Mamba Layers: {config.MAMBA_LAYERS}")
    print(f"CNN Type: {config.CNN_TYPE.upper()}")
    print(f"Loss Type: {config.LOSS_TYPE}")
    if config.LOSS_TYPE == 'focal':
        print(f"Focal Gamma: {config.FOCAL_GAMMA}")
    print("="*80)
    
    # Load data
    print("\nLoading data...")
    df, feature_cols = load_preprocessed_data(config.BASE_DIR)
    
    # Create sequences
    print("\nCreating sequences...")
    sequences, labels, class_to_idx = create_sequences(
        df, feature_cols,
        sequence_length=config.SEQUENCE_LENGTH,
        overlap_ratio=config.OVERLAP_RATIO
    )
    
    # Store original class mapping
    original_num_classes = len(class_to_idx)
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    
    print(f"\nDataset Info (before filtering):")
    print(f"  Sequences: {len(sequences)}")
    print(f"  Sequence Shape: {sequences.shape}")
    print(f"  Classes: {original_num_classes}")
    print(f"  Features: {len(feature_cols)}")
    
    # Filter out classes with too few samples for stratified splitting
    print("\nFiltering classes for stratified splitting...")
    unique_labels, label_counts = np.unique(labels, return_counts=True)
    min_samples_for_split = 2  # Need at least 2 samples per class for stratified split
    
    valid_class_mask = np.isin(labels, unique_labels[label_counts >= min_samples_for_split])
    sequences_filtered = sequences[valid_class_mask]
    labels_filtered = labels[valid_class_mask]
    
    print(f"  Original sequences: {len(sequences)}")
    print(f"  After filtering (min {min_samples_for_split} samples per class): {len(sequences_filtered)}")
    print(f"  Removed {len(sequences) - len(sequences_filtered)} sequences from rare classes")
    
    # Update class_to_idx to only include valid classes
    valid_classes = unique_labels[label_counts >= min_samples_for_split]
    new_class_to_idx = {class_name: new_idx for new_idx, class_name in enumerate([idx_to_class[i] for i in valid_classes])}
    # Remap labels to new indices
    label_remap = {old_idx: new_idx for new_idx, old_idx in enumerate(valid_classes)}
    labels_remapped = np.array([label_remap[label] for label in labels_filtered])
    
    config.NUM_CLASSES = len(valid_classes)
    class_names = [idx_to_class[i] for i in valid_classes]
    
    print(f"  Final classes: {config.NUM_CLASSES}")
    
    # Train/Val/Test split
    print("\nSplitting data (Train/Val/Test)...")
    try:
        X_train, X_temp, y_train, y_temp = train_test_split(
            sequences_filtered, labels_remapped,
            test_size=(config.TEST_SIZE + config.VAL_SIZE),
            random_state=config.RANDOM_SEED,
            stratify=labels_remapped
        )
        
        val_size_adjusted = config.VAL_SIZE / (config.TEST_SIZE + config.VAL_SIZE)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=(1 - val_size_adjusted),
            random_state=config.RANDOM_SEED,
            stratify=y_temp
        )
    except ValueError as e:
        print(f"  Warning: Stratified split failed ({e}), using non-stratified split")
        X_train, X_temp, y_train, y_temp = train_test_split(
            sequences_filtered, labels_remapped,
            test_size=(config.TEST_SIZE + config.VAL_SIZE),
            random_state=config.RANDOM_SEED,
            stratify=None
        )
        
        val_size_adjusted = config.VAL_SIZE / (config.TEST_SIZE + config.VAL_SIZE)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=(1 - val_size_adjusted),
            random_state=config.RANDOM_SEED,
            stratify=None
        )
    
    print(f"  Train: {len(X_train)}")
    print(f"  Val: {len(X_val)}")
    print(f"  Test: {len(X_test)}")
    
    # Create datasets
    train_dataset = MK2Dataset(
            X_train, y_train,
            augment=config.USE_AUGMENTATION,
            noise_std=config.NOISE_STD,
            dropout_prob=config.DROPOUT_PROB,
            scale_range=config.SCALE_RANGE
        )
    val_dataset = MK2Dataset(X_val, y_val, augment=False)
    test_dataset = MK2Dataset(X_test, y_test, augment=False)
    
    # Create data loaders
    if config.USE_WEIGHTED_LOSS:
        class_weights = compute_class_weights(y_train)
        sample_weights = class_weights[y_train]
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights))
        train_loader = DataLoader(
            train_dataset, batch_size=config.BATCH_SIZE,
            sampler=sampler, num_workers=4, pin_memory=True
        )
    else:
        train_loader = DataLoader(
            train_dataset, batch_size=config.BATCH_SIZE,
            shuffle=True, num_workers=4, pin_memory=True
        )
    
    val_loader = DataLoader(
        val_dataset, batch_size=config.BATCH_SIZE,
        shuffle=False, num_workers=4, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=config.BATCH_SIZE,
        shuffle=False, num_workers=4, pin_memory=True
    )
    
    # Create model
    print("\nCreating model...")
    model = MK2Baseline(
        input_dim=config.INPUT_DIM,
        hidden_dim=config.HIDDEN_DIM,
        num_classes=config.NUM_CLASSES,
        state_dim=config.STATE_DIM,
        mamba_expand=config.MAMBA_EXPAND,
        dropout=config.DROPOUT,
        mamba_layers=config.MAMBA_LAYERS,
        cnn_type=config.CNN_TYPE
    )
    
    model_info = model.get_model_info()
    print(f"\nModel Info:")
    for key, value in model_info.items():
        print(f"  {key}: {value}")
    
    model = model.to(config.DEVICE)
    
    # Verify model is on correct device
    print(f"\nModel device check:")
    print(f"  Model parameters on: {next(model.parameters()).device}")
    if torch.cuda.is_available():
        print(f"  CUDA memory allocated: {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB")
        print(f"  CUDA memory reserved: {torch.cuda.memory_reserved(0) / 1024**2:.2f} MB")
    
    # Loss function - Easy to switch between CrossEntropy and Focal Loss
    if config.LOSS_TYPE == 'focal':
        # Focal Loss: Focuses on hard examples, can help with overfitting
        class_weights = compute_class_weights(y_train).to(config.DEVICE) if config.USE_WEIGHTED_LOSS else None
        criterion = FocalLoss(alpha=class_weights, gamma=config.FOCAL_GAMMA)
        print(f"\nUsing Focal Loss (gamma={config.FOCAL_GAMMA})")
        if config.USE_WEIGHTED_LOSS:
            print("  With class weights for handling imbalance")
    elif config.LOSS_TYPE == 'cross_entropy':
        # CrossEntropyLoss: Standard classification loss
        if config.USE_WEIGHTED_LOSS:
            class_weights = compute_class_weights(y_train).to(config.DEVICE)
            criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=config.LABEL_SMOOTHING)
            if config.LABEL_SMOOTHING > 0:
                print(f"\nUsing Weighted Cross-Entropy Loss (Label Smoothing: {config.LABEL_SMOOTHING})")
            else:
                print("\nUsing Weighted Cross-Entropy Loss")
        else:
            criterion = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)
            if config.LABEL_SMOOTHING > 0:
                print(f"\nUsing Cross-Entropy Loss (Label Smoothing: {config.LABEL_SMOOTHING})")
            else:
                print("\nUsing Cross-Entropy Loss")
    else:
        raise ValueError(f"Unknown LOSS_TYPE: {config.LOSS_TYPE}. Use 'cross_entropy' or 'focal'")
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )
    
    # Scheduler - Less aggressive: higher patience, gentler factor
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.7, patience=15, min_lr=1e-6
    )
    
    # Training loop
    print("\n" + "="*80)
    print("Training")
    print("="*80)
    
    best_val_loss = float('inf')
    best_val_f1 = 0.0
    best_epoch = 0
    patience_counter = 0
    train_losses = []
    val_losses = []
    val_accuracies = []
    val_f1s = []
    learning_rates = []
    
    # Use new API for GradScaler (fixes deprecation warning)
    if config.USE_AMP:
        try:
            scaler = torch.amp.GradScaler('cuda')
        except AttributeError:
            # Fallback for older PyTorch versions
            scaler = torch.cuda.amp.GradScaler()
    else:
        scaler = None
    
    for epoch in range(config.NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{config.NUM_EPOCHS}")
        
        # Train
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer,
            config.DEVICE, config.USE_AMP, config.GRADIENT_CLIP, scaler
        )
        
        # Validate
        val_loss, val_acc, val_f1_weighted, val_f1_macro = validate(
            model, val_loader, criterion, config.DEVICE
        )
        
        # Scheduler step
        scheduler.step(val_loss)
        
        # Logging
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)
        val_f1s.append(val_f1_weighted)
        learning_rates.append(optimizer.param_groups[0]['lr'])
        
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss: {val_loss:.4f}")
        print(f"  Val Acc: {val_acc:.4f}")
        print(f"  Val F1 (weighted): {val_f1_weighted:.4f}")
        print(f"  Val F1 (macro): {val_f1_macro:.4f}")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.2e}")
        
        # Debug: Check for NaN/Inf and gradient issues (every 10 epochs)
        if epoch == 0 or (epoch + 1) % 10 == 0:
            # Check for NaN in model parameters
            has_nan = any(torch.isnan(p).any() for p in model.parameters() if p.requires_grad)
            if has_nan:
                print(f"  ⚠️  WARNING: NaN detected in model parameters!")
            
            # Check gradient norms
            total_norm = 0.0
            param_count = 0
            for p in model.parameters():
                if p.grad is not None:
                    param_norm = p.grad.data.norm(2)
                    total_norm += param_norm.item() ** 2
                    param_count += 1
            if param_count > 0:
                total_norm = total_norm ** (1. / 2)
                print(f"  Gradient norm: {total_norm:.4f}")
        
        # Early stopping
        if val_loss < best_val_loss - config.EARLY_STOPPING_MIN_DELTA:
            best_val_loss = val_loss
            best_val_f1 = val_f1_weighted
            best_epoch = epoch + 1
            patience_counter = 0
            
            # Save checkpoint
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_f1': val_f1_weighted,
                'class_to_idx': new_class_to_idx
            }
            torch.save(checkpoint, os.path.join(config.CHECKPOINT_DIR, 'best_model.pth'))
            print(f"  ✓ Saved checkpoint (Val Loss: {val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= config.EARLY_STOPPING_PATIENCE:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break
    
    # Load best model
    print("\nLoading best model for testing...")
    checkpoint = torch.load(os.path.join(config.CHECKPOINT_DIR, 'best_model.pth'))
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Test
    print("\n" + "="*80)
    print("Testing")
    print("="*80)
    
    test_loss, test_acc, test_f1_weighted, test_f1_macro, test_report, test_cm, test_class_names = test(
        model, test_loader, criterion, config.DEVICE, class_names
    )
    
    print(f"\nTest Results:")
    print(f"  Loss: {test_loss:.4f}")
    print(f"  Accuracy: {test_acc:.4f}")
    print(f"  F1 (weighted): {test_f1_weighted:.4f}")
    print(f"  F1 (macro): {test_f1_macro:.4f}")
    
    # Calculate overfitting ratio
    if best_val_loss > 0:
        overfit_ratio = test_loss / best_val_loss
        print(f"  Overfitting Ratio: {overfit_ratio:.2f}x (Test Loss / Val Loss)")
        if overfit_ratio > 2.0:
            print(f"    ⚠️  SIGNIFICANT OVERFITTING (ratio > 2.0)")
        elif overfit_ratio > 1.5:
            print(f"    ⚠️  MODERATE OVERFITTING (ratio > 1.5)")
        elif overfit_ratio > 1.2:
            print(f"    ⚠️  MILD OVERFITTING (ratio > 1.2)")
        else:
            print(f"    ✅ GOOD GENERALIZATION (ratio < 1.2)")
    else:
        print(f"  Overfitting Ratio: N/A (Val Loss = {best_val_loss:.4f})")
    
    # Save results
    results = {
        'test_loss': test_loss,
        'test_accuracy': test_acc,
        'test_f1_weighted': test_f1_weighted,
        'test_f1_macro': test_f1_macro,
        'classification_report': test_report,
        'best_val_loss': best_val_loss,
        'best_val_f1': best_val_f1
    }
    
    with open(os.path.join(config.OUTPUT_DIR, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    # Plot confusion matrix
    plot_confusion_matrix(
        test_cm, test_class_names,
        os.path.join(config.OUTPUT_DIR, 'confusion_matrix.png')
    )
    
    # Plot training curves
    plot_training_curves(
        train_losses, val_losses, val_accuracies, val_f1s, learning_rates,
        os.path.join(config.OUTPUT_DIR, 'training_curves.png'),
        best_epoch=best_epoch
    )
    
    print(f"\nResults saved to {config.OUTPUT_DIR}")
    print(f"  - Training curves: training_curves.png")
    print(f"  - Confusion matrix: confusion_matrix.png")
    print(f"  - Results JSON: results.json")
    print(f"  - Best model checkpoint: checkpoints/best_model.pth")
    print("="*80)


if __name__ == '__main__':
    main()
