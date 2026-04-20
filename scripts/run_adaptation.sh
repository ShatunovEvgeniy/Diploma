# === FILE: scripts/run_adaptation.sh ===
#!/bin/bash
# Few-Shot Adaptation Script for Novel Classes
# Usage: ./scripts/run_adaptation.sh [config_path]

set -e

CONFIG_PATH="${1:-./configs/fsl_adaptation.yaml}"
VENV_PATH="./venv"
LOG_DIR="./logs/adaptation"
RESULTS_DIR="./results"

echo "=============================================="
echo "FSL Adaptation - Novel Class Prototypes"
echo "=============================================="
echo "Config: $CONFIG_PATH"
echo "Results Dir: $RESULTS_DIR"
echo ""

mkdir -p "$LOG_DIR" "$RESULTS_DIR"

if [ -d "$VENV_PATH" ]; then
    source "$VENV_PATH/bin/activate"
fi

export PYTHONPATH="$(pwd):$PYTHONPATH"

echo "Starting novel class adaptation..."
python -m src.training.adapt_novel \
    --config "$CONFIG_PATH" \
    --log-dir "$LOG_DIR" \
    --output-dir "$RESULTS_DIR" \
    --seed 42 \
    --verbose

echo ""
echo "Adaptation completed!"
echo "Prototypes saved to: $RESULTS_DIR/novel_prototypes.pt"
