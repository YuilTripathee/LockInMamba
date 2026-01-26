#!/bin/bash
# Run ablation study with proper environment

cd /home/naveed/Documents/YUIL_CODING/Test2/ABC2026/04_Models/MK5

# Activate conda environment (adjust if needed)
source ~/miniconda3/etc/profile.d/conda.sh
conda activate mamba

echo "Starting MK5 Ablation Study..."
echo "Training 3 variants: Baseline, +Mamba2, +GRU+Att"
echo "Seed: 42"
echo ""

# Run training
python3 train_ablation.py 2>&1 | tee ablation_training.log

# Generate summary when complete
echo ""
echo "Generating summary..."
python3 generate_summary.py

echo ""
echo "Ablation study complete!"
echo "Check outputs/ablation_summary.json for results"
