#!/bin/bash
#BSUB -q hpc
#BSUB -J cyp_conformers
#BSUB -n 8
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=2GB]"
#BSUB -W 08:00
#BSUB -o outputs/cyp_conformers_%J.out
#BSUB -e outputs/cyp_conformers_%J.err
set -euo pipefail

# Writes K conformers per molecule to data/conformers_k<K>/
#   bsub < generate_conformers.sh                 (defaults to K=10)
#   bsub -env "K=5" < generate_conformers.sh      (to choose a K value)
#   When rerunning it resumes the molecules creation: already created molecules are skipped.
K="${K:-10}"

# Submit from the starter directory. Set up this venv BEFORE submitting.
cd "${LS_SUBCWD:?Submit using bsub from the starter directory}"
source "${CYP_VENV:-$PWD/.venv}/bin/activate"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

# If data/manifest.json (written by prepare_data.py) is missing the script prints an error to stderr and exits with code 2
[[ -f data/manifest.json ]] || { echo "Missing data/manifest.json; run prepare_data.sh first" >&2; exit 2; }
python -u generate_conformers.py --out data --k "$K" --workers 8 --seed 42
