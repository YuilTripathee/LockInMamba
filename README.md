# MK2: Deep Learning Spatio-Temporal Model for Indoor Localization

## Overview

MK2 is a deep learning model for indoor localization using BLE RSSI signals. It implements a spatio-temporal architecture with:

- **2D CNN**: Spatio-temporal feature extraction
- **Mamba2**: Efficient long-range temporal dependencies (graph-inspired)
- **Bi-Attention LSTM**: Bidirectional temporal modeling with attention
- **Multi-Head Attention**: Selective focus on important timesteps
- **Adaptive Pooling**: Residual combination of attention and mean pooling
- **Classification Head**: Location prediction

## Phase 1: Baseline (Current)

The baseline architecture implements all components except spatial graph construction and KAN integration.

### Architecture

```
Input (batch, 128, 65)
  ↓
2D CNN Feature Extractor
  ↓ (batch, 128, 256)
Mamba2 Block 1 (graph-inspired)
  ↓ (batch, 128, 256)
Mamba2 Block 2 (graph-inspired)
  ↓ (batch, 128, 256)
Bi-Attention LSTM (2 layers)
  ↓ (batch, 128, 512)
Multi-Head Attention + Adaptive Pooling
  ↓ (batch, 512)
Classification Head
  ↓ (batch, num_classes)
```

### Model Components

- `model/cnn_feature_extractor.py`: 2D CNN for spatio-temporal features
- `model/mamba2_blocks.py`: Mamba2 blocks with graph-inspired prioritization
- `model/lstm_attention.py`: Bi-directional LSTM with self-attention
- `model/attention_pooling.py`: Multi-head attention + adaptive pooling
- `model/mk2_baseline.py`: Complete baseline model

### Data Pipeline

- `data/sequence_loader.py`: Loads MK1 preprocessed data and creates sequences
- `data/dataset.py`: PyTorch Dataset with data augmentation

### Training

- `train_mk2_baseline.py`: Training script with:
  - Weighted loss for class imbalance
  - Focal loss option
  - Data augmentation
  - Early stopping
  - Mixed precision training (AMP)

## Usage

### Training

```bash
cd ABC2026/04_Models/MK2
conda activate mamba
python train_mk2_baseline.py
```

### Configuration

Edit the `Config` class in `train_mk2_baseline.py` to adjust:
- Sequence length (default: 128)
- Batch size (default: 32)
- Learning rate (default: 1e-4)
- Number of epochs (default: 100)
- Loss function (weighted/focal)
- Data augmentation parameters

## Outputs

Training creates:
- `outputs/checkpoints/best_model.pth`: Best model checkpoint
- `outputs/results.json`: Test results and metrics
- `outputs/confusion_matrix.png`: Confusion matrix visualization
- `outputs/logs/`: Training logs

## Phase 2: Enhanced (Future)

Phase 2 will add:
- Spatial graph construction (25 beacons → graph)
- KAN integration for spatio-temporal graph modeling
- Ablation study comparing baseline vs enhanced

## Requirements

- PyTorch (with CUDA support recommended)
- mamba-ssm (for Mamba2)
- scikit-learn
- pandas, numpy
- matplotlib, seaborn
- tqdm

## Model Size

- **Baseline (Phase 1)**: ~2.5M parameters
- **Enhanced (Phase 2)**: ~2.9M parameters

Appropriate for ~16K training samples.
