#!/usr/bin/env python3
"""
MK2 Test Data Prediction Script
Predicts location labels (lowercase) for test BLE data using trained MK2 deep learning model

Usage:
    python predict_test_mk2.py <checkpoint_path> <test_file.csv> [--output output.csv]
    
Example:
    python predict_test_mk2.py outputs/saved_checkpoints/best_model_seed42_20260120_002504.pth \
        ../../01B_ABC2026_Challenge-2026/ABC2026\ Sozolab\ Challenge/BLE_Test_predict.csv
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import os
import sys
import json
import argparse
from pathlib import Path
from typing import Tuple, Dict
import warnings
warnings.filterwarnings('ignore')

from model.mk2_baseline import MK2Baseline
from data.sequence_loader import load_preprocessed_data  # For feature engineering functions
from data.dataset import MK2Dataset


# MAC addresses to beacon ID mapping (same as training)
MAC_LIST = [
    'F7:7F:78:76:7E:F3',  # 1
    'C6:CD:5E:3D:2F:BB',  # 2
    'D6:F4:3A:79:74:63',  # 3
    'C9:17:55:E2:3E:0E',  # 4
    'CA:60:AB:EE:EC:7F',  # 5
    'D6:51:7F:AB:0E:29',  # 6
    'CC:54:33:F6:A7:90',  # 7
    'EB:20:56:87:04:5A',  # 8
    'EE:E7:46:DC:19:6F',  # 9
    'C8:5B:BF:37:07:A0',  # 10
    'D7:26:F6:A3:44:D2',  # 11
    'DD:83:B0:27:FD:36',  # 12
    'E5:CD:4A:36:87:06',  # 13
    'DC:22:B8:17:4E:B5',  # 14
    'E6:F3:93:A8:9E:22',  # 15
    'F0:4C:5A:3C:8D:9E',  # 16
    'D8:9A:2B:4E:1F:7C',  # 17
    'E8:7D:1A:5B:2C:8D',  # 18
    'C7:3E:9F:6A:1D:4E',  # 19
    'D5:8C:2E:7B:3F:9A',  # 20
    'E9:1B:4D:8C:2E:5F',  # 21
    'C4:7A:3F:9D:1E:6B',  # 22
    'E6:F3:93:A8:9E:22',  # 23
    'D3:6C:8E:2A:4F:7B',  # 24
    'F1:5D:9C:3B:2E:8A'   # 25
]

# Mapping: numeric beacon ID (from test file) -> MAC address -> RSSI column name
# Test file uses numeric IDs (1-25), we need to map to RSSI_1, RSSI_2, ..., RSSI_25
BEACON_ID_TO_RSSI_COL = {i: f'RSSI_{i}' for i in range(1, 26)}


def load_and_process_test_data(test_file: str) -> pd.DataFrame:
    """
    Load and process test BLE data.
    
    Test file format:
    - Columns: user_id, timestamp, mac address, RSSI, power
    - mac address: numeric beacon ID (1-25), not MAC address
    - timestamp: format '2023-04-14 10:01:40'
    
    Returns:
        DataFrame with RSSI columns (RSSI_1 to RSSI_25) and timestamps
    """
    print("="*80)
    print("Loading and Processing Test Data")
    print("="*80)
    
    # Load test data
    print(f"Loading test data from: {test_file}")
    df_test = pd.read_csv(test_file)
    
    # Handle column name variations
    if 'mac address' in df_test.columns:
        df_test = df_test.rename(columns={'mac address': 'beacon_id'})
    elif 'mac_address' in df_test.columns:
        df_test = df_test.rename(columns={'mac_address': 'beacon_id'})
    
    print(f"  Loaded {len(df_test)} rows")
    print(f"  Columns: {list(df_test.columns)}")
    
    # Process timestamps
    print("\nProcessing timestamps...")
    df_test['timestamp'] = pd.to_datetime(df_test['timestamp'], errors='coerce')
    df_test = df_test.dropna(subset=['timestamp'])
    df_test = df_test.sort_values('timestamp').reset_index(drop=True)
    print(f"  Valid timestamps: {len(df_test)}")
    
    # Convert beacon_id to numeric (test file uses numeric IDs 1-25)
    df_test['beacon_id'] = pd.to_numeric(df_test['beacon_id'], errors='coerce')
    df_test = df_test[df_test['beacon_id'].notna()].copy()
    df_test = df_test[df_test['beacon_id'].between(1, 25)].copy()
    df_test['beacon_id'] = df_test['beacon_id'].astype(int)
    print(f"  Records with valid beacon IDs (1-25): {len(df_test)}")
    
    # Aggregate RSSI by timestamp and beacon (take mean if multiple readings)
    print("\nAggregating RSSI by timestamp and beacon...")
    df_agg = df_test.groupby(['timestamp', 'beacon_id'])['RSSI'].mean().reset_index()
    
    # Create pivot table: one row per timestamp, one column per beacon
    print("Creating pivot table (one column per beacon)...")
    df_pivot = df_agg.pivot_table(
        index='timestamp',
        columns='beacon_id',
        values='RSSI',
        aggfunc='mean'
    ).reset_index()
    
    # Rename columns to RSSI_1, RSSI_2, ..., RSSI_25
    # IMPORTANT: Test file beacon IDs should directly map to RSSI columns
    # Training uses: MAC address -> beacon ID (1-25 as string) -> RSSI_1 to RSSI_25
    # Test uses: beacon ID (1-25 as numeric) -> RSSI_1 to RSSI_25
    df_pivot = df_pivot.rename(columns={i: f'RSSI_{i}' for i in range(1, 26) if i in df_pivot.columns})
    
    # Fill missing beacon columns with 0 (same as training - NOT -100!)
    # Training initializes RSSI columns with 0, then fills with actual values
    for i in range(1, 26):
        col = f'RSSI_{i}'
        if col not in df_pivot.columns:
            df_pivot[col] = 0.0  # Match training: use 0, not -100
        else:
            df_pivot[col] = df_pivot[col].fillna(0.0)  # Match training: use 0, not -100
    
    # Ensure columns are in correct order
    rssi_cols = [f'RSSI_{i}' for i in range(1, 26)]
    df_pivot = df_pivot[['timestamp'] + rssi_cols]
    
    # Round timestamps to nearest second
    df_pivot['timestamp'] = pd.to_datetime(df_pivot['timestamp']).dt.round('1s')
    
    print(f"  Processed data shape: {df_pivot.shape}")
    print(f"  Time range: {df_pivot['timestamp'].min()} to {df_pivot['timestamp'].max()}")
    
    return df_pivot


def engineer_features(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """
    Engineer features from RSSI data (same as training).
    
    Args:
        df: DataFrame with RSSI_1 to RSSI_25 columns and timestamp
        feature_cols: List of feature column names from training (for reference)
    
    Returns:
        DataFrame with engineered features (64 features total)
    """
    print("\n" + "="*80)
    print("Engineering Features")
    print("="*80)
    
    df = df.copy()
    timestamps = pd.to_datetime(df['timestamp'])
    
    # RSSI columns (25 features)
    rssi_cols = [f'RSSI_{i}' for i in range(1, 26)]
    rssi_data = df[rssi_cols].values
    
    # 1. Time-based features (6 features - removed minute)
    print("  Adding time-based features...")
    df['hour'] = timestamps.dt.hour
    df['day_of_week'] = timestamps.dt.dayofweek
    df['day_of_month'] = timestamps.dt.day
    df['is_weekend'] = (timestamps.dt.dayofweek >= 5).astype(int)
    df['hour_sin'] = np.sin(2 * np.pi * timestamps.dt.hour / 24)
    df['hour_cos'] = np.cos(2 * np.pi * timestamps.dt.hour / 24)
    
    # 2. Aggregate statistical features (9 features)
    print("  Adding aggregate statistical features...")
    df['rssi_mean'] = np.mean(rssi_data, axis=1)
    df['rssi_std'] = np.std(rssi_data, axis=1)
    df['rssi_min'] = np.min(rssi_data, axis=1)
    df['rssi_max'] = np.max(rssi_data, axis=1)
    df['rssi_median'] = np.median(rssi_data, axis=1)
    df['rssi_range'] = df['rssi_max'] - df['rssi_min']
    df['rssi_q25'] = np.percentile(rssi_data, 25, axis=1)
    df['rssi_q75'] = np.percentile(rssi_data, 75, axis=1)
    df['rssi_iqr'] = df['rssi_q75'] - df['rssi_q25']
    
    # 3. Signal quality features (4 features) - match training logic
    print("  Adding signal quality features...")
    # Training uses: beacons_detected = sum(rssi != 0)
    # This counts beacons with non-zero RSSI (0 means no signal in training)
    df['beacons_detected'] = np.sum(rssi_data != 0, axis=1)  # Match training: != 0
    df['beacons_detected_ratio'] = df['beacons_detected'] / 25.0
    df['strong_signals'] = np.sum(rssi_data > -70, axis=1)
    df['weak_signals'] = np.sum((rssi_data <= -70) & (rssi_data != 0), axis=1)  # Match training
    
    # 4. Top beacon features (15 features) - for top 5 beacons
    # Top beacons from training: RSSI_12, RSSI_23, RSSI_14, RSSI_13, RSSI_1
    top_beacons = ['RSSI_12', 'RSSI_23', 'RSSI_14', 'RSSI_13', 'RSSI_1']
    print("  Adding top beacon features...")
    for beacon_col in top_beacons:
        if beacon_col in df.columns:
            df[f'{beacon_col}_rel_mean'] = df[beacon_col] - df['rssi_mean']
            df[f'{beacon_col}_is_strong'] = (df[beacon_col] > -70).astype(int)
            df[f'{beacon_col}_is_detected'] = (df[beacon_col] != 0).astype(int)  # Match training: != 0
    
    # 5. Spatial pattern features (5 features)
    print("  Adding spatial pattern features...")
    df['closest_beacon_rssi'] = np.max(rssi_data, axis=1)
    df['closest_beacon_id'] = np.argmax(rssi_data, axis=1) + 1
    df['rssi_variance'] = np.var(rssi_data, axis=1)
    # Use pandas for skewness/kurtosis (same as training)
    rssi_df = pd.DataFrame(rssi_data)
    df['rssi_skewness'] = rssi_df.skew(axis=1).values
    df['rssi_kurtosis'] = rssi_df.kurtosis(axis=1).values
    
    # Select feature columns (same order as training)
    # Expected: 25 RSSI + 6 time + 9 aggregate + 4 quality + 15 top + 5 spatial = 64 features
    feature_cols_ordered = (
        rssi_cols +  # 25
        ['hour', 'day_of_week', 'day_of_month', 'is_weekend', 'hour_sin', 'hour_cos'] +  # 6
        ['rssi_mean', 'rssi_std', 'rssi_min', 'rssi_max', 'rssi_median', 'rssi_range', 
         'rssi_q25', 'rssi_q75', 'rssi_iqr'] +  # 9
        ['beacons_detected', 'beacons_detected_ratio', 'strong_signals', 'weak_signals'] +  # 4
        [f'{b}_rel_mean' for b in top_beacons] +  # 5
        [f'{b}_is_strong' for b in top_beacons] +  # 5
        [f'{b}_is_detected' for b in top_beacons] +  # 5
        ['closest_beacon_rssi', 'closest_beacon_id', 'rssi_variance', 'rssi_skewness', 'rssi_kurtosis']  # 5
    )
    
    # Filter to only columns that exist
    available_cols = [col for col in feature_cols_ordered if col in df.columns]
    df_features = df[['timestamp'] + available_cols].copy()
    
    print(f"  Engineered {len(available_cols)} features")
    print(f"  Feature columns: {available_cols[:5]}... (showing first 5)")
    
    return df_features, available_cols


def create_test_sequences(df: pd.DataFrame, feature_cols: list, sequence_length: int = 64) -> np.ndarray:
    """
    Create sequences from test data using sliding window.
    
    Args:
        df: DataFrame with features and timestamp
        feature_cols: List of feature column names
        sequence_length: Length of each sequence (default: 64)
    
    Returns:
        Array of shape (n_sequences, sequence_length, n_features)
    """
    print("\n" + "="*80)
    print("Creating Sequences")
    print("="*80)
    
    # Extract feature values
    X = df[feature_cols].values
    
    # Create sequences with sliding window (no overlap for test - predict each timestamp once)
    sequences = []
    for i in range(len(X) - sequence_length + 1):
        seq = X[i:i+sequence_length]
        sequences.append(seq)
    
    sequences = np.array(sequences)
    print(f"  Created {len(sequences)} sequences")
    print(f"  Sequence shape: {sequences.shape}")
    
    return sequences


def load_model_checkpoint(checkpoint_path: str, device: str = 'cuda') -> Tuple[MK2Baseline, Dict]:
    """
    Load model from checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        device: Device to load model on
    
    Returns:
        Tuple of (model, checkpoint_info)
    """
    print("="*80)
    print("Loading Model Checkpoint")
    print("="*80)
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    print(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Get model configuration from checkpoint
    class_to_idx = checkpoint.get('class_to_idx', {})
    num_classes = len(class_to_idx)
    
    # Create model with same architecture as training
    # These should match training config
    model = MK2Baseline(
        input_dim=64,  # 64 features (removed minute)
        hidden_dim=128,
        num_classes=num_classes,
        state_dim=16,
        mamba_expand=1.5,
        dropout=0.15,
        mamba_layers=2,
        cnn_type='2d'
    )
    
    # Load state dict
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"  ✓ Model loaded successfully")
    print(f"  Number of classes: {num_classes}")
    print(f"  Classes: {list(class_to_idx.keys())[:5]}... (showing first 5)")
    
    return model, checkpoint


def predict_sequences(model: MK2Baseline, sequences: np.ndarray, device: str = 'cuda', 
                     batch_size: int = 64) -> np.ndarray:
    """
    Make predictions on sequences.
    
    Args:
        model: Trained model
        sequences: Array of shape (n_sequences, seq_len, n_features)
        device: Device to run inference on
        batch_size: Batch size for inference
    
    Returns:
        Array of predicted class indices
    """
    print("\n" + "="*80)
    print("Making Predictions")
    print("="*80)
    
    model.eval()
    all_predictions = []
    
    # Process in batches
    n_batches = (len(sequences) + batch_size - 1) // batch_size
    print(f"Processing {len(sequences)} sequences in {n_batches} batches...")
    
    with torch.no_grad():
        for i in range(0, len(sequences), batch_size):
            batch = sequences[i:i+batch_size]
            batch_tensor = torch.FloatTensor(batch).to(device)
            
            # Forward pass
            logits = model(batch_tensor)
            preds = torch.argmax(logits, dim=1)
            
            all_predictions.extend(preds.cpu().numpy())
            
            if (i // batch_size + 1) % 10 == 0:
                print(f"  Processed {i+batch_size}/{len(sequences)} sequences...")
    
    predictions = np.array(all_predictions)
    print(f"  ✓ Predicted {len(predictions)} sequences")
    
    return predictions


def map_predictions_to_timestamps(df: pd.DataFrame, sequences: np.ndarray, 
                                  predictions: np.ndarray, sequence_length: int = 64) -> pd.DataFrame:
    """
    Map sequence predictions back to timestamps.
    
    Since we use sliding window, each timestamp (except first sequence_length-1) 
    gets a prediction. We'll use the prediction from the sequence ending at that timestamp.
    
    Args:
        df: Original dataframe with timestamps
        sequences: Array of sequences
        predictions: Array of predictions
        sequence_length: Length of sequences
    
    Returns:
        DataFrame with predictions mapped to timestamps
    """
    print("\n" + "="*80)
    print("Mapping Predictions to Timestamps")
    print("="*80)
    
    # Each sequence corresponds to timestamps [i, i+1, ..., i+sequence_length-1]
    # We'll assign the prediction to the LAST timestamp in each sequence
    # This gives us predictions for timestamps [sequence_length-1, ..., len(df)-1]
    
    df_result = df.copy()
    df_result['predicted_location_idx'] = np.nan
    
    # Map predictions to timestamps
    for seq_idx, pred in enumerate(predictions):
        # Sequence starts at seq_idx, ends at seq_idx + sequence_length - 1
        timestamp_idx = seq_idx + sequence_length - 1
        if timestamp_idx < len(df_result):
            df_result.loc[timestamp_idx, 'predicted_location_idx'] = pred
    
    # For timestamps without predictions (first sequence_length-1), use first prediction
    if df_result['predicted_location_idx'].isna().sum() > 0:
        first_pred = predictions[0] if len(predictions) > 0 else 0
        df_result['predicted_location_idx'] = df_result['predicted_location_idx'].fillna(first_pred)
        print(f"  Filled {df_result['predicted_location_idx'].isna().sum()} missing predictions with first prediction")
    
    print(f"  ✓ Mapped predictions to {len(df_result)} timestamps")
    print(f"  Predictions distribution:")
    print(df_result['predicted_location_idx'].value_counts().head(10))
    
    return df_result


def save_predictions(df_test_original: pd.DataFrame, df_predictions: pd.DataFrame, 
                    class_to_idx: Dict, output_file: str):
    """
    Save predictions to output file in challenge format.
    
    Args:
        df_test_original: Original test dataframe (with all rows)
        df_predictions: DataFrame with predictions mapped to timestamps
        class_to_idx: Class name to index mapping
        output_file: Output file path
    """
    print("\n" + "="*80)
    print("Saving Predictions")
    print("="*80)
    
    # Create reverse mapping: index -> class name
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    
    # Convert predicted indices to class names
    df_predictions['predicted_location'] = df_predictions['predicted_location_idx'].map(idx_to_class)
    
    # Create timestamp to location mapping
    location_map = df_predictions.set_index('timestamp')['predicted_location'].to_dict()
    
    # Map to original test data
    df_test_original = df_test_original.copy()
    df_test_original['timestamp'] = pd.to_datetime(df_test_original['timestamp'])
    df_test_original['timestamp_rounded'] = df_test_original['timestamp'].dt.round('1s')
    
    # Map locations (use lowercase 'location')
    df_test_original['location'] = df_test_original['timestamp_rounded'].map(location_map)
    
    # Forward fill for any missing predictions
    if df_test_original['location'].isna().sum() > 0:
        df_test_original['location'] = df_test_original['location'].ffill().bfill()
        print(f"  Filled {df_test_original['location'].isna().sum()} missing predictions")
    
    # Prepare output (keep original columns + location)
    output_cols = ['user_id', 'timestamp', 'mac address', 'RSSI', 'power', 'location']
    # Handle column name variations
    if 'mac address' not in df_test_original.columns and 'mac_address' in df_test_original.columns:
        df_test_original = df_test_original.rename(columns={'mac_address': 'mac address'})
    
    available_cols = [col for col in output_cols if col in df_test_original.columns]
    df_output = df_test_original[available_cols].copy()
    
    # Save to file
    df_output.to_csv(output_file, index=False)
    print(f"  ✓ Predictions saved to: {output_file}")
    print(f"  Total rows: {len(df_output)}")
    print(f"  Rows with predictions: {df_output['location'].notna().sum()}")
    
    # Print prediction distribution
    print("\n  Prediction distribution:")
    print(df_output['location'].value_counts().head(10))


def main():
    parser = argparse.ArgumentParser(description='Predict locations for test BLE data using MK2 model')
    parser.add_argument('checkpoint', type=str, help='Path to model checkpoint (.pth file)')
    parser.add_argument('test_file', type=str, help='Path to test CSV file (BLE_Test_predict.csv)')
    parser.add_argument('--output', type=str, default=None, help='Output file path (default: test_file_predicted.csv)')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use (cuda or cpu)')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size for inference')
    parser.add_argument('--sequence-length', type=int, default=64, help='Sequence length (default: 64)')
    
    args = parser.parse_args()
    
    # Set device
    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        print("⚠️  CUDA not available, using CPU")
        device = 'cpu'
    
    print("="*80)
    print("MK2 Test Data Prediction")
    print("="*80)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Test File: {args.test_file}")
    print(f"Device: {device}")
    print("="*80)
    
    # Load model
    model, checkpoint = load_model_checkpoint(args.checkpoint, device)
    class_to_idx = checkpoint.get('class_to_idx', {})
    
    # Load and process test data
    df_test_original = pd.read_csv(args.test_file)
    df_processed = load_and_process_test_data(args.test_file)
    
    # Engineer features
    df_features, feature_cols = engineer_features(df_processed, [])
    
    # Verify feature count matches model input
    if len(feature_cols) != 64:
        print(f"⚠️  Warning: Expected 64 features, got {len(feature_cols)}")
        print(f"  This may cause issues. Features: {feature_cols[:10]}...")
    
    # Create sequences
    sequences = create_test_sequences(df_features, feature_cols, args.sequence_length)
    
    # Make predictions
    predictions = predict_sequences(model, sequences, device, args.batch_size)
    
    # Map predictions to timestamps
    df_predictions = map_predictions_to_timestamps(df_features, sequences, predictions, args.sequence_length)
    
    # Save predictions
    output_file = args.output or args.test_file.replace('.csv', '_predicted.csv')
    save_predictions(df_test_original, df_predictions, class_to_idx, output_file)
    
    print("\n" + "="*80)
    print("PREDICTION COMPLETE!")
    print("="*80)
    print(f"Output file: {output_file}")
    print("="*80)


if __name__ == '__main__':
    main()
