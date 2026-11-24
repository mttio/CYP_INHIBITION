#!/bin/bash
#BSUB -q hpc
#BSUB -J cyp_integrate
#BSUB -n 8
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=2GB]"
#BSUB -W 04:00
#BSUB -o outputs/cyp_integrate_%J.out
#BSUB -e outputs/cyp_integrate_%J.err
set -euo pipefail

# Scegli la modalita' e la cartella al momento della sottomissione:
#   bsub -env "OUT=data_mix, MODE=mix" < integrate_surrogate.sh
#   bsub -env "OUT=data_recal, MODE=recalibrate" < integrate_surrogate.sh
OUT="${OUT:-data_mix}"
MODE="${MODE:-mix}"

cd "${LS_SUBCWD:?Sottometti con bsub dalla cartella del progetto}"
source /etc/profile.d/modules.sh 2>/dev/null || true
module load python3/3.12.11
source "${CYP_VENV:-$PWD/.venv}/bin/activate"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

python -u integrate_surrogate.py --out "$OUT" --mode "$MODE" ${SELECT:+--select $SELECT} ${N:+--n $N} --workers 8
