#!/usr/bin/env python3
"""
Generate predictions for test file using best model from multi-seed training.
Loads the best checkpoint based on validation F1 (macro) score.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import os
import json
import argparse
from typing import Dict, Tuple
from tqdm import tqdm

from model.mk2_baseline import MK2Baseline
from data.sequence_loader import load_preprocessed_data, create_sequences


def load_and_process_test_data(test_file: str, feature_cols: list) -> pd.DataFrame:
    """
    Load and process test data to match training data format.
    
    Args:
        test_file: Path to test CSV file
        feature_cols: List of feature column names from training
    
    Returns:
        Processed dataframe with features
    """
    print(f"Loading test data from: {test_file}")
    df_test = pd.read_csv(test_file)
    
    print(f"  Original test data shape: {df_test.shape}")
    
    # Handle both 'mac address' and 'mac_address' column names
    mac_col = 'mac address' if 'mac address' in df_test.columns else 'mac_address'
    
    # Convert timestamp
    df_test['timestamp'] = pd.to_datetime(df_test['timestamp'])
    
    # Round timestamps to nearest second for consistency
    df_test['timestamp_rounded'] = df_test['timestamp'].dt.round('1s')
    
    # Create pivot table: one row per timestamp, one column per beacon
    print("  Creating pivot table...")
    
    # Initialize RSSI columns with 0 (no signal) to match training
    rssi_cols = [f'RSSI_{i}' for i in range(1, 26)]
    df_pivot = df_test.groupby(['timestamp_rounded', mac_col])['RSSI'].mean().reset_index()
    df_pivot = df_pivot.pivot_table(
        index='timestamp_rounded',
        columns=mac_col,
        values='RSSI',
        aggfunc='mean',
        fill_value=0.0
    )
    
    # Rename columns to RSSI_1, RSSI_2, etc.
    # Test file uses numeric beacon IDs (1-25) directly
    column_mapping = {}
    for col in df_pivot.columns:
        if str(col).isdigit():
            beacon_id = int(col)
            if 1 <= beacon_id <= 25:
                column_mapping[col] = f'RSSI_{beacon_id}'
    
    df_pivot = df_pivot.rename(columns=column_mapping)
    
    # Fill missing beacon columns with 0 (no signal) to match training
    for i in range(1, 26):
        col = f'RSSI_{i}'
        if col not in df_pivot.columns:
            df_pivot[col] = 0.0
        else:
            df_pivot[col] = df_pivot[col].fillna(0.0)
    
    # Ensure columns are in correct order
    df_pivot = df_pivot[[f'RSSI_{i}' for i in range(1, 26)]]
    
    # Reset index to get timestamp as column
    df_pivot = df_pivot.reset_index()
    df_pivot = df_pivot.rename(columns={'timestamp_rounded': 'timestamp'})
    
    print(f"  Pivot table shape: {df_pivot.shape}")
    
    # Feature engineering (same as training)
    print("  Engineering features...")
    
    # Time-based features
    timestamps = pd.to_datetime(df_pivot['timestamp'])
    df_pivot['hour'] = timestamps.dt.hour
    df_pivot['day_of_week'] = timestamps.dt.dayofweek
    df_pivot['day_of_month'] = timestamps.dt.day
    df_pivot['is_weekend'] = (timestamps.dt.dayofweek >= 5).astype(int)
    df_pivot['hour_sin'] = np.sin(2 * np.pi * df_pivot['hour'] / 24)
    df_pivot['hour_cos'] = np.cos(2 * np.pi * df_pivot['hour'] / 24)
    
    # Aggregate statistics
    rssi_data = df_pivot[rssi_cols].values
    df_pivot['rssi_mean'] = np.mean(rssi_data, axis=1)
    df_pivot['rssi_std'] = np.std(rssi_data, axis=1)
    df_pivot['rssi_min'] = np.min(rssi_data, axis=1)
    df_pivot['rssi_max'] = np.max(rssi_data, axis=1)
    df_pivot['rssi_median'] = np.median(rssi_data, axis=1)
    df_pivot['rssi_range'] = df_pivot['rssi_max'] - df_pivot['rssi_min']
    df_pivot['rssi_q25'] = np.percentile(rssi_data, 25, axis=1)
    df_pivot['rssi_q75'] = np.percentile(rssi_data, 75, axis=1)
    df_pivot['rssi_iqr'] = df_pivot['rssi_q75'] - df_pivot['rssi_q25']
    
    # Signal quality
    df_pivot['beacons_detected'] = np.sum(rssi_data != 0, axis=1)
    df_pivot['beacons_detected_ratio'] = df_pivot['beacons_detected'] / len(rssi_cols)
    df_pivot['strong_signals'] = np.sum(rssi_data > -70, axis=1)
    df_pivot['weak_signals'] = np.sum((rssi_data <= -70) & (rssi_data != 0), axis=1)
    
    # Top beacon features
    top_beacons = ['RSSI_12', 'RSSI_23', 'RSSI_14', 'RSSI_13', 'RSSI_1']
    for beacon_col in top_beacons:
        if beacon_col in df_pivot.columns:
            df_pivot[f'{beacon_col}_rel_mean'] = df_pivot[beacon_col] - df_pivot['rssi_mean']
            df_pivot[f'{beacon_col}_is_strong'] = (df_pivot[beacon_col] > -70).astype(int)
            df_pivot[f'{beacon_col}_is_detected'] = (df_pivot[beacon_col] != 0).astype(int)
    
    # Spatial features
    df_pivot['closest_beacon_rssi'] = df_pivot['rssi_max']
    df_pivot['closest_beacon_id'] = np.argmax(rssi_data, axis=1) + 1
    df_pivot['rssi_variance'] = np.var(rssi_data, axis=1)
    df_pivot['rssi_skewness'] = pd.DataFrame(rssi_data).skew(axis=1).values
    df_pivot['rssi_kurtosis'] = pd.DataFrame(rssi_data).kurtosis(axis=1).values
    
    # Sort by timestamp
    df_pivot = df_pivot.sort_values('timestamp').reset_index(drop=True)
    
    print(f"  Final processed shape: {df_pivot.shape}")
    
    return df_pivot


def create_sequences_for_prediction(df: pd.DataFrame, feature_cols: list, sequence_length: int = 64) -> np.ndarray:
    """
    Create sequences from test data for prediction.
    Uses sliding window with overlap.
    """
    print(f"Creating sequences (length={sequence_length})...")
    
    sequences = []
    num_features = len(feature_cols)
    
    # Extract feature values
    feature_data = df[feature_cols].values
    
    # Create sequences with sliding window
    for i in range(len(feature_data) - sequence_length + 1):
        seq = feature_data[i:i + sequence_length]
        sequences.append(seq)
    
    # If we don't have enough data, pad the last sequence
    if len(sequences) == 0 and len(feature_data) > 0:
        # Pad with last value
        last_seq = feature_data[-sequence_length:]
        if len(last_seq) < sequence_length:
            padding = np.tile(feature_data[-1:], (sequence_length - len(last_seq), 1))
            last_seq = np.vstack([padding, last_seq])
        sequences.append(last_seq)
    
    sequences = np.array(sequences)
    print(f"  Created {len(sequences)} sequences")
    
    return sequences


def predict(model, sequences, device, batch_size=64):
    """Generate predictions for sequences"""
    model.eval()
    all_preds = []
    
    # Create batches
    num_batches = (len(sequences) + batch_size - 1) // batch_size
    
    with torch.no_grad():
        for i in tqdm(range(num_batches), desc="Predicting"):
            start_idx = i * batch_size
            end_idx = min(start_idx + batch_size, len(sequences))
            
            batch_sequences = sequences[start_idx:end_idx]
            batch_tensor = torch.FloatTensor(batch_sequences).to(device)
            
            logits = model(batch_tensor)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
    
    return np.array(all_preds)


def save_predictions(df_test_original: pd.DataFrame, df_predictions: pd.DataFrame,
                     class_to_idx: Dict, output_file: str):
    """
    Save predictions to CSV file matching the original test file format.
    """
    print(f"Saving predictions to: {output_file}")
    
    # Create reverse mapping
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    
    # Map predictions to class names
    predictions = df_predictions['prediction'].values
    location_names = [idx_to_class.get(pred, 'Unknown') for pred in predictions]
    
    # Create mapping from timestamp_rounded to location
    location_map = dict(zip(df_predictions['timestamp_rounded'], location_names))
    
    # Map predictions back to original test file
    df_test_original['location'] = df_test_original['timestamp_rounded'].map(location_map)
    
    # Forward fill and backward fill for missing predictions
    if df_test_original['location'].isna().sum() > 0:
        df_test_original['location'] = df_test_original['location'].ffill().bfill()
        print(f"  Filled {df_test_original['location'].isna().sum()} missing predictions")
    
    # Select output columns (matching original format)
    output_cols = ['user_id', 'timestamp', 'mac address', 'RSSI', 'power', 'location']
    if 'mac address' not in df_test_original.columns:
        output_cols[2] = 'mac_address'
    
    df_output = df_test_original[output_cols].copy()
    
    # Save
    df_output.to_csv(output_file, index=False)
    print(f"  Saved {len(df_output)} predictions")
    
    # Print statistics
    print(f"\nPrediction Statistics:")
    print(f"  Total predictions: {len(df_output)}")
    location_counts = df_output['location'].value_counts()
    print(f"  Location distribution:")
    for loc, count in location_counts.items():
        print(f"    {loc}: {count} ({100*count/len(df_output):.2f}%)")


def load_best_model(checkpoint_dir: str, summary_file: str, device: str, seed: int = None) -> Tuple[torch.nn.Module, Dict]:
    """
    Load the best model based on validation F1 (macro) score or specified seed.
    
    Args:
        checkpoint_dir: Directory containing checkpoints
        summary_file: Path to multi_seed_summary.json
        device: Device to load model on
        seed: Optional seed to use (default: best seed from summary)
    
    Returns:
        model, class_to_idx
    """
    print("Loading best model...")
    
    # Load summary to find best seed
    with open(summary_file, 'r') as f:
        summary = json.load(f)
    
    if seed is None:
        best_seed = summary['best_seed']
        best_f1 = summary['best_val_f1_macro']
        print(f"  Using best seed from summary: {best_seed}")
        print(f"  Best Val F1 (macro): {best_f1:.4f}")
    else:
        best_seed = seed
        # Find this seed's results
        seed_results = next((r for r in summary['all_results'] if r['seed'] == seed), None)
        if seed_results:
            best_f1 = seed_results['best_val_f1_macro']
            print(f"  Using specified seed: {best_seed}")
            print(f"  Val F1 (macro): {best_f1:.4f}")
        else:
            print(f"  Warning: Seed {seed} not found in summary, proceeding anyway...")
    
    # Load checkpoint - try to find the actual checkpoint filename from results
    # First try the simple reference file
    simple_checkpoint_path = os.path.join(checkpoint_dir, f'best_model_seed_{best_seed}.pth')
    
    # If that doesn't exist, try to find the actual checkpoint file
    if not os.path.exists(simple_checkpoint_path):
        # Look for checkpoint files matching the seed
        import glob
        pattern = os.path.join(checkpoint_dir, f'best_model_seed_{best_seed}_*.pth')
        matching_files = glob.glob(pattern)
        if matching_files:
            checkpoint_path = matching_files[0]  # Use the first match
            print(f"  Found checkpoint: {checkpoint_path}")
        else:
            raise FileNotFoundError(f"Checkpoint not found for seed {best_seed}")
    else:
        checkpoint_path = simple_checkpoint_path
    
    print(f"  Loading checkpoint: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Get model config
    config_dict = checkpoint['config']
    class_to_idx = checkpoint['class_to_idx']
    
    # Initialize model
    model = MK2Baseline(
        input_dim=config_dict['INPUT_DIM'],
        hidden_dim=config_dict['HIDDEN_DIM'],
        num_classes=config_dict['NUM_CLASSES'],
        state_dim=config_dict['STATE_DIM'],
        mamba_expand=config_dict['MAMBA_EXPAND'],
        dropout=config_dict['DROPOUT'],
        mamba_layers=config_dict['MAMBA_LAYERS'],
        cnn_type=config_dict['CNN_TYPE']
    ).to(device)
    
    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"  Model loaded successfully")
    print(f"  Epoch: {checkpoint['epoch']}")
    print(f"  Val F1 (macro): {checkpoint['val_f1_macro']:.4f}")
    
    return model, class_to_idx


def main():
    parser = argparse.ArgumentParser(description="Generate predictions for test file using best model")
    parser.add_argument("--checkpoint_dir", type=str, default=None,
                        help="Directory containing checkpoints (default: outputs/checkpoints)")
    parser.add_argument("--summary_file", type=str, default=None,
                        help="Path to multi_seed_summary.json (default: outputs/multi_seed_summary.json)")
    parser.add_argument("--test_file", type=str, default=None,
                        help="Path to test CSV file")
    parser.add_argument("--output_file", type=str, default=None,
                        help="Output CSV file path")
    parser.add_argument("--device", type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help="Device to use (default: cuda if available)")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size for prediction (default: 64)")
    parser.add_argument("--sequence_length", type=int, default=64,
                        help="Sequence length (default: 64)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Specific seed to use (default: best seed from summary)")
    args = parser.parse_args()
    
    # Set default paths
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    if args.checkpoint_dir is None:
        args.checkpoint_dir = os.path.join(os.path.dirname(__file__), 'outputs', 'checkpoints')
    
    if args.summary_file is None:
        args.summary_file = os.path.join(os.path.dirname(__file__), 'outputs', 'multi_seed_summary.json')
    
    if args.test_file is None:
        args.test_file = os.path.join(
            base_dir, '01B_ABC2026_Challenge-2026',
            'ABC2026 Sozolab Challenge', 'BLE_Test_predict.csv'
        )
    
    if args.output_file is None:
        args.output_file = os.path.join(os.path.dirname(__file__), 'BLE_Test_predict_predicted.csv')
    
    print("="*80)
    print("MK4 Test Prediction")
    print("="*80)
    print(f"Device: {args.device}")
    print(f"Test file: {args.test_file}")
    print(f"Output file: {args.output_file}")
    print("="*80)
    
    # Load best model (use seed 999 as specified)
    model, class_to_idx = load_best_model(args.checkpoint_dir, args.summary_file, args.device, seed=args.seed if args.seed else 999)
    
    # Load training data to get feature columns (for consistency)
    print("\nLoading training data to get feature columns...")
    df_train, feature_cols = load_preprocessed_data(base_dir)
    print(f"  Feature columns: {len(feature_cols)}")
    
    # Load and process test data
    print("\nProcessing test data...")
    df_test_original = pd.read_csv(args.test_file)
    df_test_processed = load_and_process_test_data(args.test_file, feature_cols)
    
    # Create sequences
    sequences = create_sequences_for_prediction(df_test_processed, feature_cols, args.sequence_length)
    
    # Generate predictions
    print("\nGenerating predictions...")
    predictions = predict(model, sequences, args.device, args.batch_size)
    
    # Create predictions dataframe
    df_predictions = pd.DataFrame({
        'timestamp_rounded': df_test_processed['timestamp'].values[:len(predictions)],
        'prediction': predictions
    })
    
    # Save predictions
    save_predictions(df_test_original, df_predictions, class_to_idx, args.output_file)
    
    print("\n" + "="*80)
    print("✓ Prediction complete!")
    print("="*80)


if __name__ == "__main__":
    main()
