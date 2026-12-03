#!/bin/bash
#BSUB -q gpuv100
#BSUB -J "cyp_finetune"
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

mkdir -p outputs/completed

# ---------------------------------------------------------------------------
# Configs already finished in earlier runs (from outputs/*.out SUCCESS lines).
# Their markers are (re)created here, so they are skipped even if the
# outputs/completed/ folder on the cluster is missing them.
# ---------------------------------------------------------------------------
# Hyperparameter search space (3 x 2 x 2 x 4 x 1 = 48 configs)
# Keep this list fixed: array index N always maps to the same config.
ENCODER_LRS=(1e-5)
READOUT_LRS=(3e-4)
WEIGHT_DECAYS=(1e-3)
HIDDEN_DIMS=(64)
BATCH_SIZES=(8)

CONFIGS=()
for encoder_lr in "${ENCODER_LRS[@]}"; do
    for readout_lr in "${READOUT_LRS[@]}"; do
        for weight_decay in "${WEIGHT_DECAYS[@]}"; do
            for hidden_dim in "${HIDDEN_DIMS[@]}"; do
                for batch_size in "${BATCH_SIZES[@]}"; do
                    CONFIGS+=("$encoder_lr|$readout_lr|$weight_decay|$hidden_dim|$batch_size")
                done
            done
        done
    done
done

TOTAL=${#CONFIGS[@]}
INDEX=$((LSB_JOBINDEX - 1))

if (( INDEX < 0 || INDEX >= TOTAL )); then
    echo "Invalid array index: $LSB_JOBINDEX (Total: $TOTAL)" >&2
    exit 2
fi

IFS='|' read -r encoder_lr readout_lr weight_decay hidden_dim batch_size \
    <<< "${CONFIGS[$INDEX]}"

# Same naming as earlier runs, so existing outputs/completed/*.done markers match
CONFIG_ID="enc${encoder_lr}_read${readout_lr}_wd${weight_decay}_h${hidden_dim}_b${batch_size}"
MARKER="outputs/completed/${CONFIG_ID}.done"

echo "=========================================="
echo "Job ID: $LSB_JOBID"
echo "Array index: $LSB_JOBINDEX / $TOTAL"
echo "Configuration: $CONFIG_ID"
echo "=========================================="

# Skip finished experiments before loading modules or touching the GPU
if [[ -f "$MARKER" ]]; then
    echo "Already completed. Skipping."
    exit 0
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

# Run one configuration
python -u finetune.py \
    model="$MODEL" \
    task="$TASK" \
    seed=42 \
    device=cuda \
    model.encoder_lr="$encoder_lr" \
    model.readout_lr="$readout_lr" \
    train.weight_decay="$weight_decay" \
    train.epochs=20 \
    readout.hidden_dim="$hidden_dim" \
    train.batch_size="$batch_size"\
    readout.dropout =0.3 

# Mark success
touch "$MARKER"

echo "SUCCESS: $CONFIG_ID"
	
