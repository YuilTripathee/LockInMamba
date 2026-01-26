#!/bin/bash
# Check ablation training progress and generate summary when complete

cd /home/naveed/Documents/YUIL_CODING/Test2/ABC2026/04_Models/MK5

echo "Checking ablation training progress..."
echo ""

# Check if training is still running
if pgrep -f "train_ablation.py" > /dev/null; then
    echo "Training is still running..."
    echo "Check progress with: tail -f ablation_training.log"
    echo ""
    echo "Recent output:"
    tail -20 ablation_training.log 2>/dev/null || echo "Log file not found yet"
else
    echo "Training appears to be complete!"
    echo ""
    echo "Generating summary..."
    python3 generate_summary.py
fi
