#!/bin/bash
#BSUB -q gpul40s
#BSUB -J "cyp_sweep[1-48]%4"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 05:00
#BSUB -o outputs/sweep_%J_%I.out
#BSUB -e outputs/sweep_%J_%I.err

set -euo pipefail

MODEL="${MODEL:-atom_jepa}"
TASK="${TASK:-regression}"

cd "${LS_SUBCWD:?Submit using bsub from the starter directory}"

source /etc/profile.d/modules.sh 2>/dev/null || true
module load python3/3.12.11
source "${CYP_VENV:-$PWD/.venv}/bin/activate"

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"

mkdir -p outputs/completed

[[ -f "conf/model/$MODEL.yaml" ]] || { echo "Unknown MODEL=$MODEL" >&2; exit 2; }

case "$TASK" in
    regression|classification) ;;
    *) echo "Invalid TASK=$TASK" >&2; exit 2 ;;
esac

for f in train val test; do
    [[ -f "data/$TASK/$f.csv" ]] || { echo "Missing data/$TASK/$f.csv" >&2; exit 2; }
done

nvidia-smi

python -c '
import torch
assert torch.cuda.is_available(), "CUDA-enabled PyTorch/GPU required"
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))
'

# ---------------------------------------------------------------- search space
ENCODER_LRS=(1e-5 3e-5 1e-4)
READOUT_LRS=(3e-4 1e-3)
WEIGHT_DECAYS=(1e-4 1e-3)
HIDDEN_DIMS=(64 128 256 512)
BATCH_SIZES=(16)
EPOCHS=20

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
    echo "Invalid array index: $LSB_JOBINDEX (total: $TOTAL)" >&2
    exit 2
fi

IFS='|' read -r encoder_lr readout_lr weight_decay hidden_dim batch_size \
    <<< "${CONFIGS[$INDEX]}"

CONFIG_ID="enc_${encoder_lr}_read_${readout_lr}_wd_${weight_decay}_hidden_${hidden_dim}_batch_${batch_size}_${TASK}"
MARKER="outputs/completed/${CONFIG_ID}.done"

echo "=========================================="
echo "Job ID:        $LSB_JOBID"
echo "Array task:    $LSB_JOBINDEX / $TOTAL"
echo "Configuration: $CONFIG_ID"
echo "Epochs:        $EPOCHS"
echo "=========================================="

if [[ -f "$MARKER" ]]; then
    echo "Already completed. Skipping."
    exit 0
fi

# ------------------------------------------------------- run ONE configuration
python -u finetune.py \
    model="$MODEL" \
    task="$TASK" \
    seed=42 \
    device=cuda \
    model.encoder_lr="$encoder_lr" \
    model.readout_lr="$readout_lr" \
    train.weight_decay="$weight_decay" \
    train.epochs="$EPOCHS" \
    readout.hidden_dim="$hidden_dim" \
    train.batch_size="$batch_size"

touch "$MARKER"

echo "=========================================="
echo "SUCCESS: $CONFIG_ID"
echo "=========================================="
