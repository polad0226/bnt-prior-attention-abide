#!/bin/bash
# Worker for tasks 4-6. Submitted by run.sh / run_test.sh (they set partition, GPU, time and logs).
#   sbatch ... job.sbatch list <joblist.txt>   array task N runs line N of the list (= runner.py arguments)
#   sbatch ... job.sbatch report               summaries (task 4, task 5) + task 6 tables / figures / RESULTS.md
#   sbatch ... job.sbatch test                 smoke test of everything (2 epochs) -> results_test/
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail

ABIDE=/data/users4/pyunisov1/abide
PY=$ABIDE/env/bin/python
cd "$ABIDE"
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1 WANDB_MODE=disabled MPLCONFIGDIR=$ABIDE/.mplconfig

report() {   # $1 = results root, $2 = output folder for tables / figures / RESULTS.md
    export ABIDE_RESULTS=$1
    if [ -d "$1/lso" ]; then $PY code/task4_summarize_lso.py --results "$1/lso"; fi
    if [ -d "$1/lc" ];  then $PY code/task5_summarize_lc.py  --results "$1/lc";  fi
    $PY code/task6_analysis.py --out "$2"
}

case "${1:?usage: job.sbatch list <file> | report | test}" in
    list)
        LINE=$(sed -n "${SLURM_ARRAY_TASK_ID:?list needs an array task id}p" "${2:?list needs a job-list file}")
        [ -n "$LINE" ] || { echo "no line ${SLURM_ARRAY_TASK_ID} in $2" >&2; exit 1; }
        echo "host $(hostname)  args: $LINE"
        nvidia-smi -L 2>/dev/null || echo "(no GPU on this node)"
        # shellcheck disable=SC2086
        $PY code/runner.py $LINE ;;
    report)
        report "$ABIDE/results" "$ABIDE" ;;
    test)
        nvidia-smi -L
        $PY -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('torch', torch.__version__, 'GPU', torch.cuda.get_device_name(0))"
        T=(--epochs 2 --out results_test)
        $PY code/runner.py --task lso    --variant bnt    --fold-ids 0-1       "${T[@]}"
        $PY code/runner.py --task lso    --variant both   --fold-ids 0-1       "${T[@]}"
        $PY code/runner.py --task lso    --variant logreg --fold-ids 0-1       "${T[@]}"
        $PY code/runner.py --task lc     --variant bnt    --fold-ids 0,1,20,21 "${T[@]}"
        $PY code/runner.py --task lc     --variant both   --fold-ids 0,1,20,21 "${T[@]}"
        $PY code/runner.py --task lc     --variant logreg --fold-ids 0,1,20,21 "${T[@]}"
        $PY code/runner.py --task nested --variant both   --fold-ids 0-1       "${T[@]}"
        report "$ABIDE/results_test" "$ABIDE/results_test"
        echo "TEST DONE" ;;
    *) echo "unknown step '$1'" >&2; exit 1 ;;
esac
