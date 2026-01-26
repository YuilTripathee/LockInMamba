#!/bin/bash
# Wait for ablation training to complete and generate summary

cd /home/naveed/Documents/YUIL_CODING/Test2/ABC2026/04_Models/MK5

echo "Waiting for ablation training to complete..."
echo ""

# Check if training process is running
while pgrep -f "train_ablation.py" > /dev/null; do
    echo -n "."
    sleep 10
done

echo ""
echo "Training complete! Generating summary..."
echo ""

python3 generate_summary.py

echo ""
echo "Summary saved to: outputs/ablation_summary.json"
