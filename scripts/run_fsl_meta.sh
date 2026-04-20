# === FILE: scripts/run_fsl_meta.sh ===
#!/bin/bash
# Few-Shot Meta-Training Script
# Usage: ./scripts/run_fsl_meta.sh [config_path]

set -e

CONFIG_PATH="${1:-./configs/fsl_meta_train.yaml}"
VENV_PATH="./venv"
LOG_DIR="./logs/fsl_meta"
CHECKPOINT_DIR="./checkpoints/fsl_meta"

echo "=============================================="
echo "FSL Meta-Training - Episodic Learning"
echo "=============================================="
echo "Config: $CONFIG_PATH"
echo "Log Dir: $LOG_DIR"
echo "Checkpoint Dir: $CHECKPOINT_DIR"
echo ""

mkdir -p "$LOG_DIR" "$CHECKPOINT_DIR"

if [ -d "$VENV_PATH" ]; then
    echo "Activating virtual environment..."
    source "$VENV_PATH/bin/activate"
fi

export PYTHONPATH="$(pwd):$PYTHONPATH"
export CUDA_VISIBLE_DEVICES="0"

echo "Starting FSL meta-training..."
python -m src.training.train_fsl_meta \
    --config "$CONFIG_PATH" \
    --log-dir "$LOG_DIR" \
    --output-dir "$CHECKPOINT_DIR" \
    --seed 42 \
    --device cuda \
    --verbose

echo ""
echo "Meta-training completed!"
echo "Encoder checkpoint saved to: $CHECKPOINT_DIR/encoder_meta_checkpoint.pt"
