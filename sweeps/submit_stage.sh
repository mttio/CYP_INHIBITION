#!/bin/bash
# Submit one stage of a sweep file to LSF: one finetune.sh job per line x task x seed.
# Each job writes to runs/sweep/<task>/<name>/s<seed>/ (read by sweeps/collect_results.py).
# Run from the project root on the cluster:
#   DRY_RUN=1 bash sweeps/submit_stage.sh A        print the bsub commands, submit nothing
#   TASKS=regression bash sweeps/submit_stage.sh T 1-epoch checks
#   bash sweeps/submit_stage.sh A
#   BASE="train.epochs=40 model.conformers_folder=conformers_k10 model.random_conformer=true" bash sweeps/submit_stage.sh B
# Optional: SEEDS="42 43 44", SWEEP=sweeps/other.tsv, WALL=06:00 (overrides finetune.sh's -W).
# Finished runs (test_metrics.json present) are skipped; a started but unfinished folder is
# reported and skipped, so delete it to resubmit (history.jsonl would otherwise be appended to).
set -euo pipefail

STAGE="${1:?Usage: bash sweeps/submit_stage.sh <stage letter, e.g. T, A, B>}"
SWEEP="${SWEEP:-sweeps/stage2_atom_jepa.tsv}"
BASE="${BASE:-}"
SEEDS="${SEEDS:-42}"
TASKS="${TASKS:-regression classification}"
WALL="${WALL:-}"

[[ -f finetune.sh && -f "$SWEEP" ]] || { echo "Run from the project root (missing finetune.sh or $SWEEP)" >&2; exit 2; }
[[ "$STAGE" != B || -n "$BASE" ]] || { echo "Stage B needs BASE set to the Stage A winner's overrides" >&2; exit 2; }
[[ "$BASE" != *,* ]] || { echo "BASE contains a comma, which breaks bsub -env" >&2; exit 2; }
mkdir -p outputs

submitted=0
while IFS=$'\t' read -r name model overrides; do
    [[ "$name" == "${STAGE}_"* ]] || continue
    all="$BASE $overrides"
    [[ "$all" != *,* ]] || { echo "$name: overrides contain a comma, which breaks bsub -env" >&2; exit 2; }
    if [[ "$all" == *conformers_k10* ]] && ! grep -q '"counts"' data/conformers_k10/manifest.json 2>/dev/null; then
        echo "$name needs data/conformers_k10, which is missing or unfinished (no counts in its manifest)" >&2; exit 2
    fi
    for task in $TASKS; do
        for seed in $SEEDS; do
            dir="runs/sweep/$task/$name/s$seed"
            if [[ -f "$dir/test_metrics.json" ]]; then echo "skip $dir (finished)"; continue; fi
            if [[ -e "$dir" ]]; then echo "skip $dir (started but unfinished: delete it to resubmit)"; continue; fi
            cmd=(bsub -J "$name-$task-s$seed")
            [[ -z "$WALL" ]] || cmd+=(-W "$WALL")
            cmd+=(-env "MODEL=$model, TASK=$task, OVERRIDES=$all seed=$seed hydra.run.dir=$dir")
            if [[ -n "${DRY_RUN:-}" ]]; then
                printf '%q ' "${cmd[@]}"; echo '< finetune.sh'
            else
                "${cmd[@]}" < finetune.sh
            fi
            submitted=$((submitted + 1))
        done
    done
done < <(grep -v '^#' "$SWEEP")

[[ $submitted -gt 0 ]] || { echo "No jobs for stage $STAGE in $SWEEP" >&2; exit 1; }
echo "${DRY_RUN:+[dry run] }$submitted job(s) for stage $STAGE"
