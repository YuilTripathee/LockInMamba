"""
ABC2026 Model Training Script - MK1 (Using Processed Data)
Alternative script that trains on Final_Training_Data_Cleaned.csv

IMPORTANT: Run with mamba conda environment activated:
    conda activate mamba
    python train_from_processed.py
"""

import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score, accuracy_score, confusion_matrix
import joblib
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROCESSED_DATA_FILE = os.path.join(BASE_DIR, 'Final_Training_Data_Cleaned.csv')

RANDOM_SEED = 42
TEST_SIZE = 0.2
MIN_SAMPLES_PER_CLASS = 10

# MAC addresses of the 25 beacons (in order)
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
# STEP 1: LOAD PROCESSED DATA
# ============================================================================
print("="*60)
print("STEP 1: Loading Processed Data")
print("="*60)

df = pd.read_csv(PROCESSED_DATA_FILE)
print(f"Data loaded. Shape: {df.shape}")

# Convert timestamp to datetime
if 'timestamp' in df.columns:
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df.set_index('timestamp', inplace=True)

# Basic filtering
df = df[df['location_label'] != 'Unknown']
df.dropna(subset=['location_label'], inplace=True)
print(f"After removing Unknown labels: {df.shape}")

# ============================================================================
# STEP 2: LABEL ENGINEERING
# ============================================================================
print("\n" + "="*60)
print("STEP 2: Label Engineering")
print("="*60)

# Filter 5th floor only
def is_5th_floor(label):
    label_str = str(label)
    if not label_str.isdigit():
        return True
    if label_str.startswith('5'):
        return True
    return False

df = df[df['location_label'].apply(is_5th_floor)].copy()
print(f"After 5th floor filter: {df.shape}")

# Label mapping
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
if 'suggested_room' in df.columns:
    df['suggested_room'] = df['suggested_room'].replace(label_mapping)

# Correct mismatches using suggested_room
print(f"Data size before correction: {len(df)}")
df_corrected = df.copy()

# Fill Unknown labels with suggested_room
mask_fill = (df_corrected['location_label'] == 'Unknown') & (df_corrected['suggested_room'] != 'Unknown')
df_corrected.loc[mask_fill, 'location_label'] = df_corrected.loc[mask_fill, 'suggested_room']
print(f"Filled {mask_fill.sum()} Unknown samples.")

# Correct mismatches
mask_fix = (df_corrected['location_label'] != df_corrected['suggested_room']) & \
           (df_corrected['suggested_room'] != 'Unknown') & \
           (df_corrected['location_label'] != 'Unknown')
df_corrected.loc[mask_fix, 'location_label'] = df_corrected.loc[mask_fix, 'suggested_room']
print(f"Corrected {mask_fix.sum()} mismatched samples.")

# Remove remaining Unknown
df_final = df_corrected[df_corrected['location_label'] != 'Unknown']
print(f"Final data size: {df_final.shape[0]}")

# Filter classes with too few samples
class_counts = df_final['location_label'].value_counts()
valid_classes = class_counts[class_counts >= MIN_SAMPLES_PER_CLASS].index
df_final = df_final[df_final['location_label'].isin(valid_classes)].copy()

print(f"\nFinal dataset shape: {df_final.shape}")
print(f"Target classes: {sorted(df_final['location_label'].unique())}")
print(f"\nClass distribution:")
print(df_final['location_label'].value_counts().sort_index())

# ============================================================================
# STEP 3: PREPARE FEATURES AND TARGET
# ============================================================================
print("\n" + "="*60)
print("STEP 3: Preparing Features and Target")
print("="*60)

# Features: all beacon RSSI values
cols_to_drop = ['location_label', 'suggested_room']
if 'started_at' in df_final.columns:
    cols_to_drop.append('started_at')
if 'finished_at' in df_final.columns:
    cols_to_drop.append('finished_at')
if 'Unnamed: 0' in df_final.columns:
    cols_to_drop.append('Unnamed: 0')

X = df_final.drop(columns=[c for c in cols_to_drop if c in df_final.columns])
y = df_final['location_label']

print(f"Feature shape: {X.shape}")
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
# STEP 4: TRAIN MODEL
# ============================================================================
print("\n" + "="*60)
print("STEP 4: Training Random Forest Model")
print("="*60)

clf = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_leaf=1,
    class_weight='balanced',
    random_state=RANDOM_SEED,
    n_jobs=-1
)

print("Training...")
clf.fit(X_train, y_train)
print("Training complete!")

# ============================================================================
# STEP 5: EVALUATION
# ============================================================================
print("\n" + "="*60)
print("STEP 5: Model Evaluation")
print("="*60)

y_pred = clf.predict(X_test)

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
# STEP 6: CONFUSION MATRIX
# ============================================================================
print("\n" + "="*60)
print("STEP 6: Generating Confusion Matrix")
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
# STEP 7: FEATURE IMPORTANCE
# ============================================================================
print("\n" + "="*60)
print("STEP 7: Feature Importance Analysis")
print("="*60)

# Get feature names (should be MAC addresses)
feature_names = X.columns.tolist()

feature_importance = pd.DataFrame({
    'beacon': feature_names,
    'importance': clf.feature_importances_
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
# STEP 8: SAVE MODEL
# ============================================================================
print("\n" + "="*60)
print("STEP 8: Saving Model")
print("="*60)

model_path = os.path.join(output_dir, 'model_mk1.pkl')
joblib.dump(clf, model_path)
print(f"Model saved to: {model_path}")

print("\n" + "="*60)
print("TRAINING COMPLETE!")
print("="*60)
