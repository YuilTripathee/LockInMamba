#!/usr/bin/env python3
"""
Sequence Loader for MK2
Creates sequences from preprocessed MK1 data with sliding windows
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional
import os


def load_preprocessed_data(base_dir: str) -> Tuple[pd.DataFrame, list]:
    """
    Load preprocessed data from MK1 training script.
    
    This function replicates the data loading and feature engineering from MK1,
    then creates sequences for deep learning.
    
    Args:
        base_dir: Base directory of ABC2026 project
    
    Returns:
        Tuple of (dataframe with features, list of feature column names)
    """
    # Define paths (same as MK1)
    CHALLENGE_DIR = os.path.join(base_dir, '01B_ABC2026_Challenge-2026', 'ABC2026 Sozolab Challenge')
    BLE_DATA_DIR = os.path.join(CHALLENGE_DIR, 'Dataset', 'BLE Data')
    LABELS_FILE = os.path.join(CHALLENGE_DIR, 'Dataset', '5f_label_loc_train.csv')
    
    # Beacon mapping: MAC addresses to beacon IDs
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
    
    MIN_SAMPLES_PER_CLASS = 10
    
    def load_ble_data(ble_data_dir):
        """
        Load and process BLE data (memory-efficient version).
        Processes files in chunks and filters early to avoid OOM.
        """
        import glob
        
        all_files = glob.glob(os.path.join(ble_data_dir, '*.csv'))
        print(f"Found {len(all_files)} BLE CSV files")
        
        # Pre-filter: time range and user_id
        start_time = pd.to_datetime('2023-04-10T13:00:00.000+0900', format='%Y-%m-%dT%H:%M:%S.%f%z')
        finish_time = pd.to_datetime('2023-04-13T17:29:59.999+0900', format='%Y-%m-%dT%H:%M:%S.%f%z')
        
        # Process files in chunks to avoid memory issues
        chunk_size = 400  # Process 400 files at a time (increased from 100 for faster processing)
        all_chunks = []
        
        for chunk_idx in range(0, len(all_files), chunk_size):
            chunk_files = all_files[chunk_idx:chunk_idx + chunk_size]
            print(f"  Processing files {chunk_idx+1}-{min(chunk_idx+chunk_size, len(all_files))}...")
            
            chunk_data = []
            for csv_file in chunk_files:
                try:
                    df = pd.read_csv(
                        csv_file,
                        names=['user_id', 'timestamp', 'name', 'mac address', 'RSSI', 'power']
                    )
                    
                    # Early filtering: user_id and time range (before adding to list)
                    if len(df) > 0:
                        # Filter user_id first (cheap operation)
                        df = df[df['user_id'] == 90].copy()
                        
                        if len(df) > 0:
                            # Process timestamps
                            try:
                                df['timestamp'] = pd.to_datetime(
                                    pd.to_datetime(df['timestamp'], format='%Y-%m-%dT%H:%M:%S.%f%z', errors='coerce')
                                    .dt.strftime('%Y-%m-%dT%H:%M:%S%z'),
                                    format='%Y-%m-%dT%H:%M:%S%z',
                                    errors='coerce'
                                )
                                
                                # Filter time range
                                df = df[
                                    (df['timestamp'] >= start_time) & 
                                    (df['timestamp'] <= finish_time) &
                                    (df['timestamp'].notna())
                                ].copy()
                                
                                # Filter for known beacons only
                                if len(df) > 0:
                                    df = df[df['mac address'].isin(MAC_LIST)].copy()
                                    
                                    if len(df) > 0:
                                        chunk_data.append(df)
                            except Exception as e:
                                # Skip files with timestamp parsing errors
                                continue
                except Exception as e:
                    # Skip problematic files
                    continue
            
            # Concatenate chunk and filter again
            if chunk_data:
                chunk_df = pd.concat(chunk_data, ignore_index=True)
                del chunk_data  # Free memory
                
                # Further filtering
                chunk_df = chunk_df[chunk_df['mac address'].isin(MAC_LIST)].copy()
                
                if len(chunk_df) > 0:
                    all_chunks.append(chunk_df)
                    del chunk_df  # Free memory after appending
        
        # Final concatenation
        if not all_chunks:
            raise ValueError("No BLE data found after filtering!")
        
        print(f"  Concatenating {len(all_chunks)} chunks...")
        df_ble = pd.concat(all_chunks, ignore_index=True)
        del all_chunks  # Free memory
        
        print(f"Total BLE records after filtering: {len(df_ble)}")
        
        # Sort by timestamp
        df_ble = df_ble.sort_values(by='timestamp').reset_index(drop=True)
        
        # Create beacon ID mapping
        rssi_list = [str(i+1) for i in range(25)]  # ['1','2',...,'25']
        mac_to_beacon = {mac: rssi_list[i] for i, mac in enumerate(MAC_LIST)}
        
        # Replace MAC addresses with beacon IDs
        df_ble['beacon_id'] = df_ble['mac address'].map(mac_to_beacon)
        df_ble = df_ble[df_ble['beacon_id'].notna()].copy()
        
        # Format timestamp for processing
        df_ble['timestamp'] = pd.to_datetime(df_ble['timestamp']).dt.tz_localize(None)
        df_ble = df_ble.sort_values(by=['timestamp']).reset_index(drop=True)
        
        # Create pivot table with RSSI columns per beacon
        print("Creating pivot table (one column per beacon)...")
        
        # Initialize RSSI columns with zeros
        for beacon_id in rssi_list:
            df_ble[f'RSSI_{beacon_id}'] = 0
        
        # Copy RSSI values to respective columns
        for beacon_id in rssi_list:
            condition = df_ble['beacon_id'] == beacon_id
            df_ble.loc[condition, f'RSSI_{beacon_id}'] = df_ble.loc[condition, 'RSSI']
        
        # Aggregate by timestamp (take mean if multiple readings per timestamp)
        print("Aggregating RSSI values by timestamp...")
        rssi_cols = [f'RSSI_{i}' for i in rssi_list]
        agg_dict = {col: 'mean' for col in rssi_cols}
        agg_dict['timestamp'] = 'first'
        
        df_ble_pivot = df_ble.groupby('timestamp', as_index=False).agg(agg_dict)
        
        # Round timestamps to nearest second for synchronization
        df_ble_pivot['timestamp'] = pd.to_datetime(df_ble_pivot['timestamp']).dt.round('1s')
        print(f"BLE data shape after processing: {df_ble_pivot.shape}")
        
        return df_ble_pivot, rssi_cols
    
    def assign_label(timestamp, labels_df):
        """Assign label based on timestamp intervals"""
        mask = (labels_df['started_at'] <= timestamp) & (timestamp <= labels_df['finished_at'])
        matching_labels = labels_df[mask]
        if len(matching_labels) > 0:
            return matching_labels.iloc[0]['room']
        return None
    
    # Load BLE data
    print("Loading BLE data...")
    df_ble, rssi_cols = load_ble_data(BLE_DATA_DIR)
    
    # Fix: Create RSSI columns properly
    rssi_cols = [f'RSSI_{i}' for i in range(1, 26)]
    for i, mac in enumerate(MAC_LIST, 1):
        if f'RSSI_{i}' not in df_ble.columns:
            df_ble[f'RSSI_{i}'] = 0.0
    
    # Load labels
    print("Loading labels...")
    df_labels = pd.read_csv(LABELS_FILE)
    
    # Process labels (same as MK1)
    if 'Unnamed: 0' in df_labels.columns:
        df_labels = df_labels.drop(columns=['Unnamed: 0'])
    if 'Unnamed: 0.1' in df_labels.columns:
        df_labels = df_labels.drop(columns=['Unnamed: 0.1'])
    
    df_labels["finished_at"] = pd.to_datetime(df_labels["finished_at"]).dt.tz_convert("Asia/Tokyo").dt.tz_localize(None)
    df_labels["started_at"] = pd.to_datetime(df_labels["started_at"]).dt.tz_convert("Asia/Tokyo").dt.tz_localize(None)
    df_labels = df_labels.sort_values(by='started_at').reset_index(drop=True)
    df_labels = df_labels[df_labels['user_id'] == 97].copy()
    df_labels = df_labels[pd.notnull(df_labels['started_at'])].copy()
    df_labels = df_labels[pd.notnull(df_labels['finished_at'])].copy()
    
    if 'deleted_at' in df_labels.columns:
        deleted_mask = df_labels["deleted_at"].notna()
        df_labels = df_labels[~deleted_mask].copy()
    
    df_labels = df_labels[df_labels['activity'] == 'Location'].copy()
    columns_to_drop = ['activity', 'deleted_at', 'updated_at']
    df_labels = df_labels.drop(columns=[col for col in columns_to_drop if col in df_labels.columns])
    df_labels = df_labels[df_labels['floor'] == '5th'].copy()
    
    # Synchronize
    df_ble['location_label'] = df_ble['timestamp'].apply(
        lambda ts: assign_label(ts, df_labels)
    )
    df = df_ble[df_ble['location_label'].notna()].copy()
    
    # Label mapping (same as MK1)
    label_mapping = {
        'Cafeteria A': 'Cafeteria', 'Cafeteria B': 'Cafeteria',
        'Cafeteria C': 'Cafeteria', 'Cafeteria D': 'Cafeteria', 'cafeteria': 'Cafeteria',
        'Office Large': 'Office', 'Office Small': 'Office',
        'cleaning': 'Clean Room', 'Clean 9': 'Clean Room', 'Clean Room': 'Clean Room',
        'Bathroom': 'Toilet',
        'nurse station': 'Nurse Station',
        'Nurse Room': 'Nurse Station'
    }
    df['location_label'] = df['location_label'].replace(label_mapping)
    
    # Filter 5th floor
    def is_5th_floor(label):
        label_str = str(label)
        if not label_str.isdigit():
            return True
        if label_str.startswith('5'):
            return True
        return False
    
    df = df[df['location_label'].apply(is_5th_floor)].copy()
    
    # Remove Unknown and classes with too few samples
    df = df[df['location_label'] != 'Unknown'].copy()
    class_counts = df['location_label'].value_counts()
    valid_classes = class_counts[class_counts >= MIN_SAMPLES_PER_CLASS].index
    df = df[df['location_label'].isin(valid_classes)].copy()
    
    # Feature engineering (same as MK1)
    X = df[rssi_cols].copy()
    y = df['location_label'].copy()
    
    # Time-based features (coarse only - removed minute to prevent data leakage)
    if 'timestamp' in df.columns:
        timestamps = pd.to_datetime(df['timestamp'])
        X['hour'] = timestamps.dt.hour
        # X['minute'] = timestamps.dt.minute  # REMOVED: Too fine-grained, potential data leakage
        X['day_of_week'] = timestamps.dt.dayofweek
        X['day_of_month'] = timestamps.dt.day
        X['is_weekend'] = (timestamps.dt.dayofweek >= 5).astype(int)
        X['hour_sin'] = np.sin(2 * np.pi * X['hour'] / 24)
        X['hour_cos'] = np.cos(2 * np.pi * X['hour'] / 24)
    
    # Aggregate statistics
    rssi_data = X[rssi_cols].values
    X['rssi_mean'] = np.mean(rssi_data, axis=1)
    X['rssi_std'] = np.std(rssi_data, axis=1)
    X['rssi_min'] = np.min(rssi_data, axis=1)
    X['rssi_max'] = np.max(rssi_data, axis=1)
    X['rssi_median'] = np.median(rssi_data, axis=1)
    X['rssi_range'] = X['rssi_max'] - X['rssi_min']
    X['rssi_q25'] = np.percentile(rssi_data, 25, axis=1)
    X['rssi_q75'] = np.percentile(rssi_data, 75, axis=1)
    X['rssi_iqr'] = X['rssi_q75'] - X['rssi_q25']
    
    # Signal quality
    X['beacons_detected'] = np.sum(rssi_data != 0, axis=1)
    X['beacons_detected_ratio'] = X['beacons_detected'] / len(rssi_cols)
    X['strong_signals'] = np.sum(rssi_data > -70, axis=1)
    X['weak_signals'] = np.sum((rssi_data <= -70) & (rssi_data != 0), axis=1)
    
    # Top beacon features
    top_beacons = ['RSSI_12', 'RSSI_23', 'RSSI_14', 'RSSI_13', 'RSSI_1']
    for beacon_col in top_beacons:
        if beacon_col in X.columns:
            X[f'{beacon_col}_rel_mean'] = X[beacon_col] - X['rssi_mean']
            X[f'{beacon_col}_is_strong'] = (X[beacon_col] > -70).astype(int)
            X[f'{beacon_col}_is_detected'] = (X[beacon_col] != 0).astype(int)
    
    # Spatial features
    X['closest_beacon_rssi'] = X['rssi_max']
    X['closest_beacon_id'] = np.argmax(rssi_data, axis=1) + 1
    X['rssi_variance'] = np.var(rssi_data, axis=1)
    X['rssi_skewness'] = pd.DataFrame(rssi_data).skew(axis=1).values
    X['rssi_kurtosis'] = pd.DataFrame(rssi_data).kurtosis(axis=1).values
    
    # Combine features and labels
    df_final = X.copy()
    df_final['location_label'] = y.values
    df_final['timestamp'] = df['timestamp'].values
    
    # Sort by timestamp
    df_final = df_final.sort_values('timestamp').reset_index(drop=True)
    
    # Get feature columns (exclude label and timestamp)
    feature_cols = [col for col in df_final.columns if col not in ['location_label', 'timestamp']]
    
    print(f"Loaded {len(df_final)} samples with {len(feature_cols)} features")
    print(f"Classes: {df_final['location_label'].nunique()}")
    
    return df_final, feature_cols


def create_sequences(
    df: pd.DataFrame,
    feature_cols: list,
    sequence_length: int = 128,
    overlap_ratio: float = 0.5,
    min_samples_per_class: int = 10
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create sequences from dataframe using sliding windows.
    
    Args:
        df: DataFrame with features and labels
        feature_cols: List of feature column names
        sequence_length: Length of each sequence (default: 128)
        overlap_ratio: Overlap ratio between sequences (default: 0.5)
        min_samples_per_class: Minimum samples per class (default: 10)
    
    Returns:
        Tuple of (sequences, labels, class_to_idx)
    """
    # Group by location label
    sequences = []
    labels = []
    
    # Create label encoder
    unique_labels = sorted(df['location_label'].unique())
    class_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
    
    print(f"Creating sequences with length={sequence_length}, overlap={overlap_ratio}...")
    
    for label in unique_labels:
        label_df = df[df['location_label'] == label].copy()
        
        if len(label_df) < min_samples_per_class:
            continue
        
        # Sort by timestamp
        label_df = label_df.sort_values('timestamp').reset_index(drop=True)
        
        # Extract features
        features = label_df[feature_cols].values
        
        # Create sliding windows
        step_size = max(1, int(sequence_length * (1 - overlap_ratio)))
        
        for start_idx in range(0, len(features) - sequence_length + 1, step_size):
            end_idx = start_idx + sequence_length
            sequence = features[start_idx:end_idx]
            
            # Pad if necessary (shouldn't happen, but safety check)
            if len(sequence) < sequence_length:
                padding = np.zeros((sequence_length - len(sequence), len(feature_cols)))
                sequence = np.vstack([sequence, padding])
            
            sequences.append(sequence)
            labels.append(class_to_idx[label])
    
    sequences = np.array(sequences, dtype=np.float32)
    labels = np.array(labels, dtype=np.int64)
    
    print(f"Created {len(sequences)} sequences")
    print(f"Sequence shape: {sequences.shape}")
    print(f"Label distribution:")
    unique = np.unique(labels)
    counts = np.bincount(labels.astype(np.int64))
    for label_idx, count in zip(unique, counts[unique.astype(int)]):
        label_name = [k for k, v in class_to_idx.items() if v == label_idx][0]
        print(f"  {label_name}: {count}")
    
    return sequences, labels, class_to_idx
