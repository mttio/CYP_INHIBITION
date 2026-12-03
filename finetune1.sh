
#!/bin/bash
#BSUB -q gpuv100
#BSUB -J "cyp_finetune[1-47]%2"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 05:00
#BSUB -o outputs/cyp_%J_%I.out
#BSUB -e outputs/cyp_%J_%I.err

set -euo pipefail

MODEL="${MODEL:-atom_jepa}"
TASK="${TASK:-regression}"

# Submit from the starter directory
cd "${LS_SUBCWD:?Submit using bsub from the starter directory}"

# Load Python environment
module load python3/3.11.13
source "${CYP_VENV:-$PWD/.venv}/bin/activate"

# CPU and GPU settings
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"

# Create output directories
mkdir -p outputs/completed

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

# Check GPU availability
nvidia-smi

python -c '
import torch
assert torch.cuda.is_available(), "CUDA-enabled PyTorch/GPU required"
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))
'

# Check prepared data
for f in train val test; do
    [[ -f "data/$TASK/$f.csv" ]] || {
        echo "Missing data/$TASK/$f.csv" >&2
        exit 2
    }
done

# Hyperparameter search space
ENCODER_LRS=(1e-5 3e-5 1e-4)
READOUT_LRS=(3e-4 1e-3)
WEIGHT_DECAYS=(1e-4 1e-3)
HIDDEN_DIMS=(64 128 256 512)
BATCH_SIZES=(8)

# Generate all configurations
CONFIGS=()

for encoder_lr in "${ENCODER_LRS[@]}"; do
    for readout_lr in "${READOUT_LRS[@]}"; do
        for weight_decay in "${WEIGHT_DECAYS[@]}"; do
            for hidden_dim in "${HIDDEN_DIMS[@]}"; do
                for batch_size in "${BATCH_SIZES[@]}"; do

                    # Skip previously successful configuration
                    if [[ "$encoder_lr" == "1e-5" &&
                          "$readout_lr" == "3e-4" &&
                          "$weight_decay" == "1e-4" &&
                          "$hidden_dim" == "64" &&
                          "$batch_size" == "8" ]]; then
                        continue
                    fi

                    CONFIGS+=(
                        "$encoder_lr|$readout_lr|$weight_decay|$hidden_dim|$batch_size"
                    )

                done
            done
        done
    done
done

# Select configuration using LSF array index
TOTAL=${#CONFIGS[@]}
INDEX=$((LSB_JOBINDEX - 1))

if (( INDEX < 0 || INDEX >= TOTAL )); then
    echo "Invalid array index: $LSB_JOBINDEX (Total: $TOTAL)" >&2
    exit 2
fi

IFS='|' read -r encoder_lr readout_lr weight_decay hidden_dim batch_size \
    <<< "${CONFIGS[$INDEX]}"

# Unique configuration ID
CONFIG_ID="enc_${encoder_lr}_read_${readout_lr}_wd_${weight_decay}_hidden_${hidden_dim}_batch_${batch_size}"

MARKER="outputs/completed/${CONFIG_ID}.done"

echo "=========================================="
echo "Job ID: $LSB_JOBID"
echo "Array task: $LSB_JOBINDEX / $TOTAL"
echo "Configuration: $CONFIG_ID"
echo "=========================================="

# Skip previously completed experiments
if [[ -f "$MARKER" ]]; then
    echo "Already completed. Skipping."
    exit 0
fi

# Run exactly ONE configuration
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
    train.batch_size="$batch_size"

# Mark successful completion
touch "$MARKER"

echo "=========================================="
echo "SUCCESS: $CONFIG_ID"
echo "=========================================="

