"""
ABC2026 Model Training Script - MK1
Trains Random Forest model on raw BLE data and location labels

Based on notebooks:
- 1_Label location_train.ipynb (label preprocessing)
- 2_BLE_train data_5f.ipynb (BLE data preprocessing)

IMPORTANT: Run with mamba conda environment activated:
    conda activate mamba
    python train_model.py
"""

import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score, accuracy_score, confusion_matrix
from scipy.stats import randint, uniform
import warnings
warnings.filterwarnings('ignore')
import time

# ============================================================================
# CONFIGURATION - Using Challenge Data Folder
# ============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHALLENGE_DIR = os.path.join(BASE_DIR, '01B_ABC2026_Challenge-2026', 'ABC2026 Sozolab Challenge')
BLE_DATA_DIR = os.path.join(CHALLENGE_DIR, 'Dataset', 'BLE Data')
LABELS_FILE = os.path.join(CHALLENGE_DIR, 'Dataset', '5f_label_loc_train.csv')

RANDOM_SEED = 42
TEST_SIZE = 0.3  # 70/30 split
MIN_SAMPLES_PER_CLASS = 10
TUNE_HYPERPARAMETERS = True  # Set to False to skip tuning and use default params
SCALE_FEATURES = False  # Set to True to normalize features (optional for tree models)

# GPU Configuration
USE_GPU = True  # Set to False to force CPU
MODEL_TYPE = 'xgboost'  # Options: 'xgboost' (GPU-accelerated), 'random_forest' (CPU multi-threaded), 'auto'

# GPU acceleration support - Initialize at startup
GPU_AVAILABLE = False
XGBOOST_AVAILABLE = False

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import torch
    GPU_AVAILABLE = torch.cuda.is_available() if USE_GPU else False
except:
    GPU_AVAILABLE = False

# Auto-select best model
if MODEL_TYPE == 'auto':
    if XGBOOST_AVAILABLE and GPU_AVAILABLE:
        MODEL_TYPE = 'xgboost'
    elif XGBOOST_AVAILABLE:
        MODEL_TYPE = 'xgboost'  # XGBoost CPU is still faster than RF
    else:
        MODEL_TYPE = 'random_forest'

# Print GPU status
print("="*60)
print("GPU CONFIGURATION")
print("="*60)
if GPU_AVAILABLE:
    print(f"✓ CUDA available: {torch.cuda.get_device_name(0)}")
    print(f"✓ Model: {MODEL_TYPE.upper()} with GPU acceleration")
elif XGBOOST_AVAILABLE:
    print("→ CPU mode: XGBoost (faster than Random Forest)")
    print(f"→ Model: {MODEL_TYPE.upper()}")
else:
    print("→ CPU mode: Random Forest (multi-threaded)")
    print(f"→ Model: {MODEL_TYPE.upper()}")
print("="*60)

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
# STEP 1: LOAD AND PROCESS BLE DATA
# ============================================================================
print("="*60)
print("STEP 1: Loading BLE Data")
print("="*60)

def load_ble_data(ble_dir):
    """
    Load all BLE CSV files and concatenate them
    Based on Notebook 2: 2_BLE_train data_5f.ipynb
    """
    csv_files = [f for f in os.listdir(ble_dir) if f.endswith('.csv')]
    print(f"Found {len(csv_files)} BLE CSV files")
    
    # Load all CSV files (Notebook 2 approach)
    csv_data = []
    for csv_file in csv_files:
        file_path = os.path.join(ble_dir, csv_file)
        try:
            df = pd.read_csv(file_path, names=['user_id', 'timestamp', 'name', 'mac address', 'RSSI', 'power'])
            csv_data.append(df)
        except Exception as e:
            print(f"Warning: Could not load {csv_file}: {e}")
    
    if not csv_data:
        raise ValueError("No BLE data files found!")
    
    # Concatenate all data (Notebook 2 approach)
    df_ble = csv_data[0]
    for i in range(1, len(csv_data)):
        df_ble = pd.concat([df_ble, csv_data[i]], ignore_index=True)
    
    print(f"Total BLE records: {len(df_ble)}")
    
    # Sort by timestamp (Notebook 2 approach)
    df_ble = df_ble.sort_values(by='timestamp').reset_index(drop=True)
    
    # Process timestamps (Notebook 2 approach)
    print("\nProcessing timestamps...")
    df_ble['timestamp'] = pd.to_datetime(
        pd.to_datetime(df_ble['timestamp'], format='%Y-%m-%dT%H:%M:%S.%f%z').dt.strftime('%Y-%m-%dT%H:%M:%S%z'),
        format='%Y-%m-%dT%H:%M:%S%z'
    )
    
    # Filter time range (Notebook 2: April 10, 2023 13:00 to April 13, 2023 17:29)
    start = pd.to_datetime('2023-04-10T13:00:00.000+0900', format='%Y-%m-%dT%H:%M:%S.%f%z')
    finish = pd.to_datetime('2023-04-13T17:29:59.999+0900', format='%Y-%m-%dT%H:%M:%S.%f%z')
    df_ble = df_ble[(df_ble["timestamp"] >= start) & (df_ble["timestamp"] <= finish)].copy()
    
    # Remove 'name' column (Notebook 2 approach)
    if 'name' in df_ble.columns:
        df_ble = df_ble.drop(columns=['name'])
    
    # Filter for user ID 90 (caregiver) - Notebook 2 approach
    df_ble = df_ble[df_ble['user_id'] == 90].copy()
    print(f"Records for user ID 90 after time filtering: {len(df_ble)}")
    
    # Filter for only MAC addresses in our beacon list
    df_ble = df_ble[df_ble['mac address'].isin(MAC_LIST)].copy()
    print(f"Records after filtering for known beacons: {len(df_ble)}")
    
    # Create beacon ID mapping (Notebook 2 approach: MAC -> beacon ID 1-25)
    rssi_list = [str(i+1) for i in range(25)]  # ['1','2',...,'25']
    mac_to_beacon = {mac: rssi_list[i] for i, mac in enumerate(MAC_LIST)}
    
    # Replace MAC addresses with beacon IDs (Notebook 2 approach)
    df_ble['beacon_id'] = df_ble['mac address'].map(mac_to_beacon)
    df_ble = df_ble[df_ble['beacon_id'].notna()].copy()
    
    # Format timestamp for processing (Notebook 2 approach)
    df_ble['timestamp'] = pd.to_datetime(df_ble['timestamp'], format='%Y-%m-%d %H:%M:%S.%f').dt.tz_localize(None)
    df_ble = df_ble.sort_values(by=['timestamp']).reset_index(drop=True)
    
    # Create pivot table with RSSI columns per beacon (Notebook 2 approach)
    print("\nCreating pivot table (one column per beacon)...")
    
    # Initialize RSSI columns with zeros (Notebook 2 approach)
    df_ble_pivot = df_ble.copy()
    for beacon_id in rssi_list:
        df_ble_pivot[f'RSSI_{beacon_id}'] = 0
    
    # Copy RSSI values to respective columns (Notebook 2 approach)
    for beacon_id in rssi_list:
        condition = df_ble_pivot['beacon_id'] == beacon_id
        df_ble_pivot.loc[condition, f'RSSI_{beacon_id}'] = df_ble_pivot.loc[condition, 'RSSI']
    
    # Aggregate by timestamp (take mean if multiple readings per timestamp)
    print("Aggregating RSSI values by timestamp...")
    rssi_cols = [f'RSSI_{i}' for i in rssi_list]
    agg_dict = {col: 'mean' for col in rssi_cols}
    agg_dict['timestamp'] = 'first'
    
    df_ble_pivot = df_ble_pivot.groupby('timestamp', as_index=False).agg(agg_dict)
    
    # Round timestamps to nearest second for synchronization
    df_ble_pivot['timestamp'] = pd.to_datetime(df_ble_pivot['timestamp']).dt.round('1S')
    print(f"BLE data shape after processing: {df_ble_pivot.shape}")
    
    return df_ble_pivot, rssi_cols

df_ble_pivot, rssi_cols = load_ble_data(BLE_DATA_DIR)

# ============================================================================
# STEP 2: LOAD AND PROCESS LABELS
# Based on Notebook 1: 1_Label location_train.ipynb
# ============================================================================
print("\n" + "="*60)
print("STEP 2: Loading and Cleaning Location Labels")
print("="*60)

df_labels = pd.read_csv(LABELS_FILE)
print(f"Total label records: {len(df_labels)}")

# Drop extra index columns if present (Notebook 1 approach)
if 'Unnamed: 0' in df_labels.columns:
    df_labels = df_labels.drop(columns=['Unnamed: 0'])
if 'Unnamed: 0.1' in df_labels.columns:
    df_labels = df_labels.drop(columns=['Unnamed: 0.1'])

# Process timestamps (Notebook 1 approach)
df_labels["finished_at"] = pd.to_datetime(df_labels["finished_at"]).dt.tz_convert("Asia/Tokyo").dt.tz_localize(None)
df_labels["started_at"] = pd.to_datetime(df_labels["started_at"]).dt.tz_convert("Asia/Tokyo").dt.tz_localize(None)

# Sort by started_at (Notebook 1 approach)
df_labels = df_labels.sort_values(by='started_at').reset_index(drop=True)

# Filter for user ID 97 (location labeler) - Notebook 1 approach
df_labels = df_labels[df_labels['user_id'] == 97].copy()
print(f"Labels for user ID 97: {len(df_labels)}")

# Clean data: drop nulls (Notebook 1 approach)
# Drop no start time
df_labels = df_labels[pd.notnull(df_labels['started_at'])].copy()
# Drop no end time (no duration)
df_labels = df_labels[pd.notnull(df_labels['finished_at'])].copy()

# Filter out deleted entries (Notebook 1 approach)
if 'deleted_at' in df_labels.columns:
    deleted_mask = df_labels["deleted_at"].notna()
    df_labels = df_labels[~deleted_mask].copy()
    print(f"Labels after removing deleted entries: {len(df_labels)}")

# Filter to only location labels (Notebook 1 approach)
df_labels = df_labels[df_labels['activity'] == 'Location'].copy()
print(f"Location labels: {len(df_labels)}")

# Drop extra columns (Notebook 1 approach)
columns_to_drop = ['activity', 'deleted_at', 'updated_at']
df_labels = df_labels.drop(columns=[col for col in columns_to_drop if col in df_labels.columns])

# Filter 5th floor only
df_labels = df_labels[df_labels['floor'] == '5th'].copy()
print(f"5th floor location labels: {len(df_labels)}")

# Add duration column (Notebook 1 approach)
df_labels["started_at"] = pd.to_datetime(df_labels["started_at"])
df_labels["finished_at"] = pd.to_datetime(df_labels["finished_at"])
duration = df_labels["finished_at"] - df_labels["started_at"]
df_labels["duration"] = duration
df_labels["duration_min"] = duration.dt.total_seconds() / 60

print(f"Final cleaned labels: {len(df_labels)}")
print(f"Rooms: {df_labels['room'].value_counts().shape[0]} unique rooms")

# ============================================================================
# STEP 3: SYNCHRONIZE BLE DATA WITH LABELS
# ============================================================================
print("\n" + "="*60)
print("STEP 3: Synchronizing BLE Data with Labels")
print("="*60)

# Create label intervals
def assign_label(timestamp, labels_df):
    """Assign label based on timestamp intervals"""
    mask = (labels_df['started_at'] <= timestamp) & (timestamp <= labels_df['finished_at'])
    matching_labels = labels_df[mask]
    if len(matching_labels) > 0:
        # If multiple matches, take the first one
        return matching_labels.iloc[0]['room']
    return None

print("Assigning labels to BLE timestamps...")
df_ble_pivot['location_label'] = df_ble_pivot['timestamp'].apply(
    lambda ts: assign_label(ts, df_labels)
)

# Remove rows without labels
df_ble_pivot = df_ble_pivot[df_ble_pivot['location_label'].notna()].copy()
print(f"Records with labels: {len(df_ble_pivot)}")

# Ensure we have the RSSI columns
if not all(col in df_ble_pivot.columns for col in rssi_cols):
    missing_cols = [col for col in rssi_cols if col not in df_ble_pivot.columns]
    print(f"Warning: Missing RSSI columns: {missing_cols}")
    for col in missing_cols:
        df_ble_pivot[col] = 0.0

# ============================================================================
# STEP 4: DATA CLEANING AND LABEL ENGINEERING
# ============================================================================
print("\n" + "="*60)
print("STEP 4: Data Cleaning and Label Engineering")
print("="*60)

df = df_ble_pivot.copy()

# Ensure timestamp is preserved for feature engineering
if 'timestamp' not in df.columns and 'timestamp' in df_ble_pivot.columns:
    df['timestamp'] = df_ble_pivot['timestamp'].values

# Filter 5th floor only (room numbers starting with 5 or named rooms)
def is_5th_floor(label):
    label_str = str(label)
    if not label_str.isdigit():
        return True
    if label_str.startswith('5'):
        return True
    return False

df = df[df['location_label'].apply(is_5th_floor)].copy()
print(f"After 5th floor filter: {len(df)}")

# Label mapping
label_mapping = {
    'Cafeteria A': 'Cafeteria', 'Cafeteria B': 'Cafeteria',
    'Cafeteria C': 'Cafeteria', 'Cafeteria D': 'Cafeteria', 'cafeteria': 'Cafeteria',
    'Office Large': 'Office', 'Office Small': 'Office',
    'cleaning': 'Clean Room', 'Clean 9': 'Clean Room', 'Clean Room': 'Clean Room',
    'Bathroom': 'Toilet',
    'nurse station': 'Nurse Station',
    'Nurse Room': 'Nurse Station'  # Merge similar labels
}

df['location_label'] = df['location_label'].replace(label_mapping)

# Remove Unknown and classes with too few samples
df = df[df['location_label'] != 'Unknown'].copy()
class_counts = df['location_label'].value_counts()
valid_classes = class_counts[class_counts >= MIN_SAMPLES_PER_CLASS].index
df = df[df['location_label'].isin(valid_classes)].copy()

print(f"Final dataset shape: {df.shape}")
print(f"Target classes: {sorted(df['location_label'].unique())}")
print(f"\nClass distribution:")
print(df['location_label'].value_counts().sort_index())

# ============================================================================
# STEP 5: FEATURE ENGINEERING
# ============================================================================
print("\n" + "="*60)
print("STEP 5: Feature Engineering")
print("="*60)

# Start with RSSI values
X = df[rssi_cols].copy()
y = df['location_label'].copy()

print(f"Initial feature shape: {X.shape}")

# ============================================================================
# 5.1: TIME-BASED FEATURES (from timestamp)
# ============================================================================
print("\nExtracting time-based features...")
if 'timestamp' in df.columns:
    timestamps = pd.to_datetime(df['timestamp'])
    
    # Time features (following relabeling paper)
    X['hour'] = timestamps.dt.hour  # 0-23
    X['minute'] = timestamps.dt.minute  # 0-59
    X['day_of_week'] = timestamps.dt.dayofweek  # 0=Monday, 6=Sunday
    X['day_of_month'] = timestamps.dt.day  # 1-31
    X['is_weekend'] = (timestamps.dt.dayofweek >= 5).astype(int)  # 0 or 1
    
    # Cyclical encoding for hour (sin/cos)
    X['hour_sin'] = np.sin(2 * np.pi * X['hour'] / 24)
    X['hour_cos'] = np.cos(2 * np.pi * X['hour'] / 24)
    
    print(f"  Added time features: hour, minute, day_of_week, day_of_month, is_weekend, hour_sin, hour_cos")
else:
    print("  Warning: No timestamp column found, skipping time features")

# ============================================================================
# 5.2: STATISTICAL FEATURES FROM RSSI VALUES
# ============================================================================
print("\nExtracting statistical features from RSSI values...")

# Aggregate statistics across all 25 beacons
rssi_data = X[rssi_cols].values

# Overall statistics
X['rssi_mean'] = np.mean(rssi_data, axis=1)
X['rssi_std'] = np.std(rssi_data, axis=1)
X['rssi_min'] = np.min(rssi_data, axis=1)
X['rssi_max'] = np.max(rssi_data, axis=1)
X['rssi_median'] = np.median(rssi_data, axis=1)
X['rssi_range'] = X['rssi_max'] - X['rssi_min']
X['rssi_q25'] = np.percentile(rssi_data, 25, axis=1)
X['rssi_q75'] = np.percentile(rssi_data, 75, axis=1)
X['rssi_iqr'] = X['rssi_q75'] - X['rssi_q25']

print(f"  Added aggregate statistics: mean, std, min, max, median, range, q25, q75, iqr")

# Signal quality features
# Count of beacons detected (non-zero RSSI values)
X['beacons_detected'] = np.sum(rssi_data != 0, axis=1)
X['beacons_detected_ratio'] = X['beacons_detected'] / 25.0

# Strong signal count (RSSI > -70 dBm)
X['strong_signals'] = np.sum(rssi_data > -70, axis=1)
X['weak_signals'] = np.sum((rssi_data < -90) & (rssi_data != 0), axis=1)

print(f"  Added signal quality: beacons_detected, beacons_detected_ratio, strong_signals, weak_signals")

# ============================================================================
# 5.3: BEACON-SPECIFIC STATISTICAL FEATURES (Top N beacons only to avoid explosion)
# ============================================================================
print("\nExtracting statistical features for top important beacons...")

# Get top 5 most important beacons from previous training (or use all if first time)
top_beacons = ['RSSI_12', 'RSSI_23', 'RSSI_14', 'RSSI_13', 'RSSI_1']  # Top 5 from feature importance

# For each top beacon, add rolling statistics if we have temporal data
# Since we have single timestamps, we'll compute relative statistics
for beacon_col in top_beacons:
    if beacon_col in X.columns:
        # Relative to overall mean
        X[f'{beacon_col}_rel_mean'] = X[beacon_col] - X['rssi_mean']
        # Signal strength category
        X[f'{beacon_col}_is_strong'] = (X[beacon_col] > -70).astype(int)
        X[f'{beacon_col}_is_detected'] = (X[beacon_col] != 0).astype(int)

print(f"  Added features for top 5 beacons: relative mean, strength flags")

# ============================================================================
# 5.4: SPATIAL FEATURES (RSSI patterns)
# ============================================================================
print("\nExtracting spatial pattern features...")

# Closest beacon (strongest signal)
X['closest_beacon_rssi'] = X['rssi_max']
X['closest_beacon_id'] = np.argmax(rssi_data, axis=1) + 1  # 1-25

# Signal diversity (how spread out are the signals)
X['rssi_variance'] = np.var(rssi_data, axis=1)
X['rssi_skewness'] = pd.DataFrame(rssi_data).skew(axis=1).values
X['rssi_kurtosis'] = pd.DataFrame(rssi_data).kurtosis(axis=1).values

print(f"  Added spatial features: closest_beacon_rssi, closest_beacon_id, variance, skewness, kurtosis")

# ============================================================================
# 5.5: FINAL FEATURE SET
# ============================================================================
print(f"\nFinal feature shape: {X.shape}")
print(f"Total features: {X.shape[1]}")
print(f"  - Original RSSI features: {len(rssi_cols)}")
print(f"  - Engineered features: {X.shape[1] - len(rssi_cols)}")

# Remove timestamp if it was added as a column (we've extracted time features)
if 'timestamp' in X.columns:
    X = X.drop(columns=['timestamp'])

print(f"\nFinal feature count: {X.shape[1]} features")
print(f"Target shape: {y.shape}")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_SEED,
    stratify=y
)

print(f"\nTraining set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")

# ============================================================================
# STEP 5.6: OPTIONAL FEATURE SCALING
# ============================================================================
if SCALE_FEATURES:
    print("\n" + "="*60)
    print("STEP 5.6: Feature Scaling (Optional)")
    print("="*60)
    from sklearn.preprocessing import StandardScaler
    
    print("Applying StandardScaler to features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to DataFrame to preserve column names
    X_train = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
    X_test = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
    
    print("  ✓ Features scaled (mean=0, std=1)")
    print("  Note: Tree-based models don't require scaling, but it may help slightly")
else:
    print("\nFeature scaling: SKIPPED (tree-based models handle raw features well)")

# ============================================================================
# STEP 6: HYPERPARAMETER TUNING & TRAINING
# ============================================================================
print("\n" + "="*60)
print("STEP 6: Hyperparameter Tuning & Training")
print("="*60)

if MODEL_TYPE == 'xgboost' and XGBOOST_AVAILABLE:
    print("Using XGBoost with GPU acceleration...")
    import xgboost as xgb
    
    # Determine GPU/CPU mode
    if GPU_AVAILABLE:
        tree_method = 'hist'  # XGBoost 3.x uses 'hist' with device='cuda'
        device = 'cuda'
        gpu_name = torch.cuda.get_device_name(0) if 'torch' in globals() else 'CUDA'
        print(f"  → GPU: {gpu_name}")
    else:
        tree_method = 'hist'
        device = 'cpu'
        print("  → CPU mode (GPU not available)")
    
    # Encode labels as integers for XGBoost
    from sklearn.preprocessing import LabelEncoder
    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_test_encoded = label_encoder.transform(y_test)
    
    if TUNE_HYPERPARAMETERS:
        print("Tuning XGBoost hyperparameters...")
        print("  This may take a few minutes...")
        
        # Hyperparameter search space for XGBoost
        param_distributions = {
            'max_depth': [6, 8, 10, 12, 15],
            'learning_rate': [0.01, 0.05, 0.1, 0.15, 0.2],
            'n_estimators': [100, 200, 300, 400],
            'subsample': [0.7, 0.8, 0.9, 1.0],
            'colsample_bytree': [0.7, 0.8, 0.9, 1.0],
            'min_child_weight': [1, 3, 5],
            'gamma': [0, 0.1, 0.2, 0.3]
        }
        
        # Base classifier
        base_clf = xgb.XGBClassifier(
            objective='multi:softprob',
            tree_method=tree_method,
            device=device,
            random_state=RANDOM_SEED,
            verbosity=0,
            enable_categorical=False
        )
        
        # Randomized search (faster than grid search)
        print("  Running RandomizedSearchCV (50 iterations)...")
        start_time = time.time()
        random_search = RandomizedSearchCV(
            base_clf,
            param_distributions,
            n_iter=50,  # Number of parameter settings sampled
            cv=3,  # 3-fold cross-validation
            scoring='f1_weighted',  # Optimize for weighted F1-score
            n_jobs=1,  # XGBoost handles parallelism internally
            random_state=RANDOM_SEED,
            verbose=1
        )
        
        random_search.fit(X_train, y_train_encoded)
        tuning_time = time.time() - start_time
        
        print(f"  Hyperparameter tuning complete! Time: {tuning_time:.2f} seconds")
        print(f"\n  Best parameters found:")
        for param, value in random_search.best_params_.items():
            print(f"    {param}: {value}")
        print(f"  Best CV score: {random_search.best_score_:.4f}")
        
        # Use best model
        clf = random_search.best_estimator_
        
    else:
        # Use default parameters
        print("Using default XGBoost parameters (no tuning)...")
        clf = xgb.XGBClassifier(
            objective='multi:softprob',
            tree_method=tree_method,
            device=device,
            max_depth=10,
            learning_rate=0.1,
            n_estimators=200,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_SEED,
            verbosity=1,
            enable_categorical=False
        )
    
    # If model was already trained during tuning, skip retraining
    if not hasattr(clf, 'classes_') or len(clf.classes_) == 0:
        print("\nTraining XGBoost model with final parameters...")
        start_time = time.time()
        clf.fit(X_train, y_train_encoded)
        training_time = time.time() - start_time
    else:
        print("\nModel already trained during hyperparameter tuning.")
        training_time = 0  # Already trained during tuning
    
    # Create a wrapper class for proper pickling and label decoding
    class XGBoostWrapper:
        def __init__(self, model, label_encoder):
            self.model = model
            self.label_encoder = label_encoder
        
        def predict(self, X):
            predictions = self.model.predict(X)
            return self.label_encoder.inverse_transform(predictions)
        
        def predict_proba(self, X):
            return self.model.predict_proba(X)
        
        def __getattr__(self, name):
            # Delegate other attributes to the underlying model
            return getattr(self.model, name)
    
    clf = XGBoostWrapper(clf, label_encoder)
    
    if training_time > 0:
        print(f"Training complete! Time: {training_time:.2f} seconds")
    if GPU_AVAILABLE:
        print(f"  → GPU acceleration enabled (RTX 4090)")
    
elif MODEL_TYPE == 'random_forest' or not XGBOOST_AVAILABLE:
    print("Using Random Forest (CPU, multi-threaded)...")
    
    if TUNE_HYPERPARAMETERS:
        print("Tuning Random Forest hyperparameters...")
        print("  This may take a few minutes...")
        
        # Hyperparameter search space for Random Forest
        param_distributions = {
            'n_estimators': [100, 200, 300, 400, 500],
            'max_depth': [10, 15, 20, 25, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2', None]
        }
        
        # Base classifier
        base_clf = RandomForestClassifier(
            class_weight='balanced',
            random_state=RANDOM_SEED,
            n_jobs=-1
        )
        
        # Randomized search
        print("  Running RandomizedSearchCV (30 iterations)...")
        start_time = time.time()
        random_search = RandomizedSearchCV(
            base_clf,
            param_distributions,
            n_iter=30,  # Number of parameter settings sampled
            cv=3,  # 3-fold cross-validation
            scoring='f1_weighted',  # Optimize for weighted F1-score
            n_jobs=-1,  # Use all CPU cores
            random_state=RANDOM_SEED,
            verbose=1
        )
        
        random_search.fit(X_train, y_train)
        tuning_time = time.time() - start_time
        
        print(f"  Hyperparameter tuning complete! Time: {tuning_time:.2f} seconds")
        print(f"\n  Best parameters found:")
        for param, value in random_search.best_params_.items():
            print(f"    {param}: {value}")
        print(f"  Best CV score: {random_search.best_score_:.4f}")
        
        # Use best model
        clf = random_search.best_estimator_
        
    else:
        # Use default parameters
        print("Using default Random Forest parameters (no tuning)...")
        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_leaf=1,
            class_weight='balanced',
            random_state=RANDOM_SEED,
            n_jobs=-1  # Use all CPU cores
        )
    
    print("\nTraining Random Forest model with final parameters...")
    start_time = time.time()
    clf.fit(X_train, y_train)
    training_time = time.time() - start_time
    print(f"Training complete! Time: {training_time:.2f} seconds")
    print(f"  → Using all CPU cores (n_jobs=-1)")
else:
    raise ValueError(f"Unknown model type: {MODEL_TYPE}")

# ============================================================================
# STEP 7: EVALUATION
# ============================================================================
print("\n" + "="*60)
print("STEP 7: Model Evaluation")
print("="*60)

# Predict (XGBoost will decode labels automatically)
y_pred = clf.predict(X_test)

# Ensure predictions are in same format as y_test
if isinstance(y_pred, np.ndarray) and len(y_pred) > 0:
    if isinstance(y_pred[0], (int, np.integer)):
        # If predictions are encoded, decode them
        if hasattr(clf, 'label_encoder_'):
            y_pred = clf.label_encoder_.inverse_transform(y_pred)

acc = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average='macro')
weighted_f1 = f1_score(y_test, y_pred, average='weighted')

print("\n" + "="*60)
print("MODEL EVALUATION RESULTS")
print("="*60)
print(f"Accuracy        : {acc:.4f}")
print(f"Macro F1-Score  : {macro_f1:.4f}")
print(f"Weighted F1     : {weighted_f1:.4f}")
print("-" * 60)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ============================================================================
# STEP 8: CONFUSION MATRIX
# ============================================================================
print("\n" + "="*60)
print("STEP 8: Generating Confusion Matrix")
print("="*60)

unique_labels = sorted(y_test.unique())
cm = confusion_matrix(y_test, y_pred, labels=unique_labels, normalize='true')

# Create figure
plt.figure(figsize=(14, 12))
sns.heatmap(
    cm,
    annot=True,
    fmt='.1%',
    cmap='Greens',
    xticklabels=unique_labels,
    yticklabels=unique_labels,
    cbar_kws={'label': 'Accuracy'}
)

plt.title('Normalized Confusion Matrix (Accuracy per Room)', fontsize=16, pad=20)
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()

# Save confusion matrix
output_dir = os.path.dirname(os.path.abspath(__file__))
cm_path = os.path.join(output_dir, 'confusion_matrix.png')
plt.savefig(cm_path, dpi=300, bbox_inches='tight')
print(f"\nConfusion matrix saved to: {cm_path}")
plt.show()

# Also save raw confusion matrix (counts)
cm_counts = confusion_matrix(y_test, y_pred, labels=unique_labels)
cm_df = pd.DataFrame(cm_counts, index=unique_labels, columns=unique_labels)
cm_counts_path = os.path.join(output_dir, 'confusion_matrix_counts.csv')
cm_df.to_csv(cm_counts_path)
print(f"Confusion matrix (counts) saved to: {cm_counts_path}")

# ============================================================================
# STEP 9: FEATURE IMPORTANCE
# ============================================================================
print("\n" + "="*60)
print("STEP 9: Feature Importance Analysis")
print("="*60)

# Map RSSI column names back to beacon MAC addresses for readability
beacon_names = []
for col in rssi_cols:
    beacon_id = col.replace('RSSI_', '')
    beacon_idx = int(beacon_id) - 1
    beacon_names.append(MAC_LIST[beacon_idx])

# Get feature importance (different for XGBoost vs Random Forest)
if MODEL_TYPE == 'xgboost' and hasattr(clf, 'feature_importances_'):
    importances = clf.feature_importances_
elif hasattr(clf, 'feature_importances_'):
    importances = clf.feature_importances_
else:
    # Fallback: use permutation importance or equal weights
    importances = np.ones(len(rssi_cols)) / len(rssi_cols)
    print("Warning: Could not extract feature importance, using uniform weights")

feature_importance = pd.DataFrame({
    'beacon': beacon_names,
    'beacon_id': [col.replace('RSSI_', '') for col in rssi_cols],
    'importance': importances
}).sort_values('importance', ascending=False)

print("\nTop 10 Most Important Beacons:")
print(feature_importance.head(10).to_string(index=False))

# Save feature importance
fi_path = os.path.join(output_dir, 'feature_importance.csv')
feature_importance.to_csv(fi_path, index=False)
print(f"\nFeature importance saved to: {fi_path}")

# Plot feature importance
plt.figure(figsize=(10, 8))
top_n = min(15, len(feature_importance))
top_features = feature_importance.head(top_n)
plt.barh(range(len(top_features)), top_features['importance'])
plt.yticks(range(len(top_features)), top_features['beacon'])
plt.xlabel('Importance')
plt.title(f'Top {top_n} Most Important Beacons', fontsize=14)
plt.gca().invert_yaxis()
plt.tight_layout()

fi_plot_path = os.path.join(output_dir, 'feature_importance.png')
plt.savefig(fi_plot_path, dpi=300, bbox_inches='tight')
print(f"Feature importance plot saved to: {fi_plot_path}")
plt.show()

# ============================================================================
# STEP 10: SAVE MODEL
# ============================================================================
print("\n" + "="*60)
print("STEP 10: Saving Model")
print("="*60)

import joblib
model_path = os.path.join(output_dir, 'model_mk1.pkl')
joblib.dump(clf, model_path)
print(f"Model saved to: {model_path}")

print("\n" + "="*60)
print("TRAINING COMPLETE!")
print("="*60)
