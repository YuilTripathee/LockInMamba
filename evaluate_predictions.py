#!/usr/bin/env python3
"""
Evaluation Script for Test Predictions
Calculates evaluation metrics if ground truth labels are available.

Usage:
    python evaluate_predictions.py <predictions.csv> <ground_truth.csv>
    
Example:
    python evaluate_predictions.py BLE_Test_predict_predicted.csv ground_truth.csv
"""

import pandas as pd
import numpy as np
import sys
import os
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns


def load_predictions(pred_file: str) -> pd.DataFrame:
    """Load predictions file."""
    print(f"Loading predictions from: {pred_file}")
    df = pd.read_csv(pred_file)
    
    # Handle column name variations
    if 'location' in df.columns:
        pred_col = 'location'
    elif 'Location' in df.columns:
        pred_col = 'Location'
        df = df.rename(columns={'Location': 'location'})
    else:
        raise ValueError("No 'location' or 'Location' column found in predictions file")
    
    print(f"  Loaded {len(df)} predictions")
    print(f"  Prediction column: {pred_col}")
    
    return df


def load_ground_truth(gt_file: str) -> pd.DataFrame:
    """Load ground truth file."""
    print(f"\nLoading ground truth from: {gt_file}")
    df = pd.read_csv(gt_file)
    
    # Handle column name variations
    if 'location' in df.columns:
        gt_col = 'location'
    elif 'Location' in df.columns:
        gt_col = 'Location'
        df = df.rename(columns={'Location': 'location'})
    else:
        raise ValueError("No 'location' or 'Location' column found in ground truth file")
    
    print(f"  Loaded {len(df)} ground truth labels")
    print(f"  Ground truth column: {gt_col}")
    
    return df


def merge_predictions_and_ground_truth(
    df_pred: pd.DataFrame,
    df_gt: pd.DataFrame,
    merge_on: list = ['user_id', 'timestamp']
) -> pd.DataFrame:
    """Merge predictions and ground truth on common columns."""
    print(f"\nMerging predictions and ground truth on: {merge_on}")
    
    # Process timestamps for matching
    if 'timestamp' in merge_on:
        df_pred = df_pred.copy()
        df_gt = df_gt.copy()
        df_pred['timestamp'] = pd.to_datetime(df_pred['timestamp'])
        df_gt['timestamp'] = pd.to_datetime(df_gt['timestamp'])
        df_pred['timestamp_rounded'] = df_pred['timestamp'].dt.round('1s')
        df_gt['timestamp_rounded'] = df_gt['timestamp'].dt.round('1s')
        merge_on_actual = [col if col != 'timestamp' else 'timestamp_rounded' for col in merge_on]
    else:
        merge_on_actual = merge_on
    
    # Merge
    df_merged = pd.merge(
        df_pred,
        df_gt,
        on=merge_on_actual,
        how='inner',
        suffixes=('_pred', '_gt')
    )
    
    print(f"  Merged {len(df_merged)} matching records")
    print(f"  Predictions: {len(df_pred)}, Ground truth: {len(df_gt)}")
    
    return df_merged


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Calculate evaluation metrics."""
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'f1_macro': f1_score(y_true, y_pred, average='macro'),
        'f1_weighted': f1_score(y_true, y_pred, average='weighted'),
        'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
        'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
        'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0),
    }
    
    return metrics


def plot_confusion_matrix(cm: np.ndarray, class_names: list, save_path: str):
    """Plot confusion matrix."""
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': 'Count'}
    )
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('True', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  ✓ Confusion matrix saved to: {save_path}")
    plt.close()


def main():
    if len(sys.argv) < 3:
        print("Usage: python evaluate_predictions.py <predictions.csv> <ground_truth.csv>")
        print("\nExample:")
        print("  python evaluate_predictions.py BLE_Test_predict_predicted.csv ground_truth.csv")
        sys.exit(1)
    
    pred_file = sys.argv[1]
    gt_file = sys.argv[2]
    
    if not os.path.exists(pred_file):
        print(f"ERROR: Predictions file not found: {pred_file}")
        sys.exit(1)
    
    if not os.path.exists(gt_file):
        print(f"ERROR: Ground truth file not found: {gt_file}")
        print("\nNote: Ground truth labels are typically not provided for challenge test sets.")
        print("Evaluation metrics can only be calculated if ground truth is available.")
        sys.exit(1)
    
    print("="*80)
    print("EVALUATION METRICS CALCULATION")
    print("="*80)
    
    # Load data
    df_pred = load_predictions(pred_file)
    df_gt = load_ground_truth(gt_file)
    
    # Merge
    df_merged = merge_predictions_and_ground_truth(df_pred, df_gt)
    
    if len(df_merged) == 0:
        print("\n⚠️  ERROR: No matching records found between predictions and ground truth!")
        print("  Check that timestamps and user_ids match.")
        sys.exit(1)
    
    # Extract labels
    y_true = df_merged['location_gt'].values
    y_pred = df_merged['location_pred'].values
    
    # Remove any NaN values
    valid_mask = ~(pd.isna(y_true) | pd.isna(y_pred))
    y_true = y_true[valid_mask]
    y_pred = y_pred[valid_mask]
    
    if len(y_true) == 0:
        print("\n⚠️  ERROR: No valid labels after removing NaN values!")
        sys.exit(1)
    
    print(f"\n  Valid predictions: {len(y_true)}")
    
    # Calculate metrics
    print("\n" + "="*80)
    print("CALCULATING METRICS")
    print("="*80)
    
    metrics = calculate_metrics(y_true, y_pred)
    
    # Print metrics
    print("\nEvaluation Metrics:")
    print("-" * 80)
    print(f"  Accuracy:        {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"  F1 (Macro):       {metrics['f1_macro']:.4f}")
    print(f"  F1 (Weighted):   {metrics['f1_weighted']:.4f}")
    print(f"  Precision (Macro):   {metrics['precision_macro']:.4f}")
    print(f"  Precision (Weighted): {metrics['precision_weighted']:.4f}")
    print(f"  Recall (Macro):       {metrics['recall_macro']:.4f}")
    print(f"  Recall (Weighted):    {metrics['recall_weighted']:.4f}")
    
    # Classification report
    print("\n" + "="*80)
    print("CLASSIFICATION REPORT")
    print("="*80)
    class_names = sorted(list(set(y_true) | set(y_pred)))
    report = classification_report(
        y_true, y_pred,
        target_names=class_names,
        output_dict=False,
        zero_division=0
    )
    print(report)
    
    # Confusion matrix
    print("\n" + "="*80)
    print("CONFUSION MATRIX")
    print("="*80)
    cm = confusion_matrix(y_true, y_pred, labels=class_names)
    print(f"\nConfusion Matrix ({len(class_names)} classes):")
    print(cm)
    
    # Plot confusion matrix
    output_dir = os.path.dirname(pred_file) or '.'
    cm_path = os.path.join(output_dir, 'test_confusion_matrix.png')
    plot_confusion_matrix(cm, class_names, cm_path)
    
    # Save metrics to file
    metrics_file = os.path.join(output_dir, 'test_evaluation_metrics.json')
    import json
    with open(metrics_file, 'w') as f:
        json.dump({
            'metrics': metrics,
            'n_samples': len(y_true),
            'n_classes': len(class_names),
            'classes': class_names
        }, f, indent=2)
    print(f"\n  ✓ Metrics saved to: {metrics_file}")
    
    print("\n" + "="*80)
    print("EVALUATION COMPLETE!")
    print("="*80)


if __name__ == '__main__':
    main()
