
set -euo pipefail


OUT="${OUT:-data_mix}"
MODE="${MODE:-mix}"

cd "${LS_SUBCWD:?Sottometti con bsub dalla cartella del progetto}"
source /etc/profile.d/modules.sh 2>/dev/null || true
module load python3/3.12.11
source "${CYP_VENV:-$PWD/.venv}/bin/activate"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

python -u integrate_surrogate.py --out "$OUT" --mode "$MODE" ${SELECT:+--select $SELECT} ${N:+--n $N} --workers 8
