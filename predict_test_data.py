"""
ABC2026 Test Data Prediction Script - MK1
Predicts Location labels for test BLE data

IMPORTANT: Run with mamba conda environment activated:
    conda activate mamba
    python predict_test_data.py <test_data_file.csv>
"""

import pandas as pd
import numpy as np
import os
import sys
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(MODEL_DIR, 'model_mk1.pkl')

# MAC addresses of the 25 beacons (must match training)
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
    'EA:09:20:80:D6:44',  # 15
    'E6:99:D1:EC:C6:81',  # 16
    'F6:DA:97:C7:D5:28',  # 17
    'EA:66:A1:12:2C:F4',  # 18
    'C9:EA:57:8B:0F:80',  # 19
    'D6:7C:1D:2C:2A:0A',  # 20
    'DA:E1:70:5F:44:97',  # 21
    'DD:10:10:F6:4F:27',  # 22
    'E6:F3:93:A8:9E:22',  # 23
    'E6:60:05:1F:88:F9',  # 24
    'D4:33:FD:F4:C2:A8'   # 25
]

# ============================================================================
# STEP 1: LOAD MODEL
# ============================================================================
print("="*60)
print("STEP 1: Loading Trained Model")
print("="*60)

if not os.path.exists(MODEL_FILE):
    print(f"ERROR: Model file not found: {MODEL_FILE}")
    print("Please train the model first using train_from_processed.py")
    sys.exit(1)

clf = joblib.load(MODEL_FILE)
print(f"✓ Model loaded from: {MODEL_FILE}")
print(f"  Model type: {type(clf).__name__}")

# ============================================================================
# STEP 2: LOAD TEST DATA
# ============================================================================
print("\n" + "="*60)
print("STEP 2: Loading Test Data")
print("="*60)

if len(sys.argv) < 2:
    print("Usage: python predict_test_data.py <test_data_file.csv>")
    print("\nExample:")
    print("  python predict_test_data.py test_ble_data.csv")
    sys.exit(1)

test_file = sys.argv[1]
if not os.path.exists(test_file):
    print(f"ERROR: Test file not found: {test_file}")
    sys.exit(1)

print(f"Loading test data from: {test_file}")

# Load test data (expected format: user_id, timestamp, name, mac address, RSSI, power)
df_test = pd.read_csv(test_file, names=['user_id', 'timestamp', 'name', 'mac_address', 'RSSI', 'power'])
print(f"✓ Loaded {len(df_test)} rows")

# ============================================================================
# STEP 3: PROCESS TEST DATA (Same as training pipeline)
# ============================================================================
print("\n" + "="*60)
print("STEP 3: Processing Test Data")
print("="*60)

# Process timestamps
print("Processing timestamps...")
df_test['timestamp'] = pd.to_datetime(df_test['timestamp'], format='%Y-%m-%dT%H:%M:%S.%f%z', errors='coerce')
df_test = df_test.dropna(subset=['timestamp'])
df_test['timestamp'] = df_test['timestamp'].dt.tz_convert('Asia/Tokyo').dt.tz_localize(None)
df_test = df_test.sort_values('timestamp').reset_index(drop=True)

# Filter for only MAC addresses in our beacon list
df_test = df_test[df_test['mac_address'].isin(MAC_LIST)].copy()
print(f"Records after filtering for known beacons: {len(df_test)}")

# Aggregate RSSI by timestamp and beacon (take mean if multiple readings)
print("Aggregating RSSI values by timestamp and beacon...")
df_test_agg = df_test.groupby(['timestamp', 'mac_address'])['RSSI'].mean().reset_index()

# Pivot to create columns for each beacon
print("Creating pivot table (one column per beacon)...")
df_test_pivot = df_test_agg.pivot_table(
    index='timestamp',
    columns='mac_address',
    values='RSSI',
    aggfunc='mean'
).reset_index()

# Fill missing values with -100 (no signal)
for mac in MAC_LIST:
    if mac not in df_test_pivot.columns:
        df_test_pivot[mac] = -100.0
    else:
        df_test_pivot[mac] = df_test_pivot[mac].fillna(-100.0)

# Round timestamps to nearest second for consistency
df_test_pivot['timestamp'] = df_test_pivot['timestamp'].dt.round('1S')
print(f"Processed test data shape: {df_test_pivot.shape}")

# ============================================================================
# STEP 4: PREPARE FEATURES
# ============================================================================
print("\n" + "="*60)
print("STEP 4: Preparing Features")
print("="*60)

# Features: all beacon RSSI values (same order as training)
X_test = df_test_pivot[MAC_LIST].copy()
print(f"Feature shape: {X_test.shape}")
print(f"Features: {list(X_test.columns)}")

# ============================================================================
# STEP 5: PREDICT LOCATIONS
# ============================================================================
print("\n" + "="*60)
print("STEP 5: Predicting Locations")
print("="*60)

print("Running predictions...")
y_pred = clf.predict(X_test)
print(f"✓ Predicted {len(y_pred)} locations")

# Add predictions to dataframe
df_test_pivot['Location'] = y_pred

# Show prediction distribution
print("\nPrediction distribution:")
print(df_test_pivot['Location'].value_counts().head(10))

# ============================================================================
# STEP 6: MAP PREDICTIONS BACK TO ORIGINAL TEST DATA
# ============================================================================
print("\n" + "="*60)
print("STEP 6: Mapping Predictions to Original Test Data")
print("="*60)

# Create a mapping from timestamp to location
df_test['timestamp_rounded'] = pd.to_datetime(df_test['timestamp']).dt.round('1S')
location_map = df_test_pivot.set_index('timestamp')['Location'].to_dict()

# Map locations to original test data
# Convert timestamp_rounded to match the index type
df_test['Location'] = df_test['timestamp_rounded'].map(location_map)

# Fill any missing predictions (if timestamps don't match exactly)
if df_test['Location'].isna().sum() > 0:
    print(f"Warning: {df_test['Location'].isna().sum()} rows without predictions")
    # Use forward fill for missing values
    df_test['Location'] = df_test['Location'].ffill().bfill()

print(f"✓ Mapped predictions to {len(df_test)} original rows")

# ============================================================================
# STEP 7: SAVE RESULTS
# ============================================================================
print("\n" + "="*60)
print("STEP 7: Saving Results")
print("="*60)

# Prepare output: keep original columns + add Location
output_cols = ['user_id', 'timestamp', 'name', 'mac_address', 'RSSI', 'power', 'Location']
df_output = df_test[output_cols].copy()

# Save to file
output_file = test_file.replace('.csv', '_with_predictions.csv')
if output_file == test_file:
    output_file = test_file.replace('.csv', '_predicted.csv')

df_output.to_csv(output_file, index=False)
print(f"✓ Predictions saved to: {output_file}")
print(f"  Total rows: {len(df_output)}")
print(f"  Rows with predictions: {df_output['Location'].notna().sum()}")

# Also create a summary
summary_file = output_file.replace('.csv', '_summary.txt')
with open(summary_file, 'w') as f:
    f.write("="*60 + "\n")
    f.write("PREDICTION SUMMARY\n")
    f.write("="*60 + "\n\n")
    f.write(f"Input file: {test_file}\n")
    f.write(f"Output file: {output_file}\n")
    f.write(f"Total rows: {len(df_output)}\n")
    f.write(f"Rows with predictions: {df_output['Location'].notna().sum()}\n\n")
    f.write("Location Distribution:\n")
    f.write("-" * 60 + "\n")
    f.write(df_output['Location'].value_counts().to_string())
    f.write("\n\n")
    f.write("Top 10 Most Predicted Locations:\n")
    f.write("-" * 60 + "\n")
    f.write(df_output['Location'].value_counts().head(10).to_string())

print(f"✓ Summary saved to: {summary_file}")

print("\n" + "="*60)
print("PREDICTION COMPLETE!")
print("="*60)
print(f"\nOutput file: {output_file}")
print(f"Summary file: {summary_file}")
