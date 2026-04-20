# === FILE: scripts/run_standard.sh ===
#!/bin/bash
# Standard Training Script for YOLOv5 Dual-Head
# Usage: ./scripts/run_standard.sh [config_path]

set -e

# Default paths
CONFIG_PATH="${1:-./configs/standard_train.yaml}"
VENV_PATH="./venv"
LOG_DIR="./logs/standard"
CHECKPOINT_DIR="./checkpoints/standard"

echo "=============================================="
echo "Standard Training - YOLOv5 Dual-Head"
echo "=============================================="
echo "Config: $CONFIG_PATH"
echo "Log Dir: $LOG_DIR"
echo "Checkpoint Dir: $CHECKPOINT_DIR"
echo ""

# Create directories
mkdir -p "$LOG_DIR" "$CHECKPOINT_DIR"

# Activate virtual environment if exists
if [ -d "$VENV_PATH" ]; then
    echo "Activating virtual environment..."
    source "$VENV_PATH/bin/activate"
fi

# Set environment variables
export PYTHONPATH="$(pwd):$PYTHONPATH"
export CUDA_VISIBLE_DEVICES="0"

# Run training
echo "Starting standard training..."
python -m src.training.train_standard \
    --config "$CONFIG_PATH" \
    --log-dir "$LOG_DIR" \
    --output-dir "$CHECKPOINT_DIR" \
    --seed 42 \
    --device cuda \
    --verbose

echo ""
echo "Training completed!"
echo "Checkpoints saved to: $CHECKPOINT_DIR"
echo "Logs available at: $LOG_DIR"
