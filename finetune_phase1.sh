#!/bin/bash
#BSUB -q gpuv100
#BSUB -J "cyp_finetune[1-18]%2"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -gpu "num=1"
#BSUB -W 04:00
#BSUB -o outputs/cyp_%J_%I.out
#BSUB -e outputs/cyp_%J_%I.err

set -euo pipefail

MODEL="${MODEL:-atom_jepa}"
TASK="${TASK:-regression}"

cd "${LS_SUBCWD:?Submit from the starter directory}"

mkdir -p outputs/completed runs/hp

# ---------------------------------------------------------------------------
# Phase 1: one change at a time on top of the tuned config, 3 seeds each.
# Tuned base: encoder_lr=1e-5, readout_lr=3e-4, weight_decay=1e-3, batch_size=8
# (weight_decay is set per config below so it is never overridden twice)
# 6 configs x 3 seeds = 18 array tasks.
# Keep these lists fixed: array index N always maps to the same config + seed.
# ---------------------------------------------------------------------------
# name | extra overrides (linear has no hidden_dim/num_layers/dropout)
CONFIGS=(
    "base|train.weight_decay=1e-3 readout.hidden_dim=64"
    "linear|train.weight_decay=1e-3 readout=linear"
    "layers2|train.weight_decay=1e-3 readout.hidden_dim=64 readout.num_layers=2"
    "dropout0.3|train.weight_decay=1e-3 readout.hidden_dim=64 readout.dropout=0.3"
    "wd1e-2|train.weight_decay=1e-2 readout.hidden_dim=64"
    "frozen|train.weight_decay=1e-3 readout.hidden_dim=64 model.freeze_encoder=true"
)
SEEDS=(42 43 44)

TOTAL=$(( ${#CONFIGS[@]} * ${#SEEDS[@]} ))
INDEX=$((LSB_JOBINDEX - 1))

if (( INDEX < 0 || INDEX >= TOTAL )); then
    echo "Invalid array index: $LSB_JOBINDEX (Total: $TOTAL)" >&2
    exit 2
fi

IFS='|' read -r NAME EXTRA <<< "${CONFIGS[$((INDEX / ${#SEEDS[@]}))]}"
SEED=${SEEDS[$((INDEX % ${#SEEDS[@]}))]}

CONFIG_ID="${NAME}_s${SEED}"
MARKER="outputs/completed/enc3e-5_${CONFIG_ID}.done"
# Each run gets its own folder, so parallel jobs never share best.pt
RUN_DIR="runs/hp_enc3e-5/${NAME}/s${SEED}"

echo "=========================================="
echo "Job ID: $LSB_JOBID"
echo "Array index: $LSB_JOBINDEX / $TOTAL"
echo "Configuration: $CONFIG_ID"
echo "Overrides: $EXTRA"
echo "Run dir: $RUN_DIR"
echo "=========================================="

# Skip finished experiments before loading modules or touching the GPU
if [[ -f "$MARKER" ]]; then
    echo "Already completed. Skipping."
    exit 0
fi

# A started-but-unfinished run would append to its old history.jsonl
if [[ -e "$RUN_DIR" ]]; then
    echo "$RUN_DIR exists but is unfinished; delete it to rerun." >&2
    exit 2
fi

module load python3/3.11.13
source "${CYP_VENV:-$PWD/.venv}/bin/activate"

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"

# Validate model
[[ -f "conf/model/$MODEL.yaml" ]] || {
    echo "Unknown MODEL=$MODEL" >&2
    exit 2
}

# Validate task
case "$TASK" in
    regression|classification) ;;
    *)
        echo "Invalid TASK=$TASK" >&2
        exit 2
        ;;
esac

# Check GPU
nvidia-smi

python -c '
import torch
assert torch.cuda.is_available()
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))
'

# Check data
for f in train val test; do
    [[ -f "data/$TASK/$f.csv" ]] || {
        echo "Missing data/$TASK/$f.csv" >&2
        exit 2
    }
done

# Run one configuration ($EXTRA is intentionally unquoted: it holds several overrides)
python -u finetune.py \
    model="$MODEL" \
    task="$TASK" \
    seed="$SEED" \
    device=cuda \
    model.encoder_lr=3e-5 \
    model.readout_lr=3e-4 \
    train.batch_size=8 \
    train.epochs=20 \
    $EXTRA \
    hydra.run.dir="$RUN_DIR"

# Mark success
touch "$MARKER"

echo "SUCCESS: $CONFIG_ID"
