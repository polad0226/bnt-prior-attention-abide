#!/bin/bash
# Tasks 4-6 full run (ABIDE, BNT vs prior-biased BNT). Run setup_env.sh and run_test.sh first.
#
#   bash run.sh            everything: task 4 + task 5 + task 6 runs, then the report
#   bash run.sh lso        task 4 only  (leave-site-out: BNT, BNT+λ+μ x 3 seeds; logistic regression)
#   bash run.sh lc         task 5 only  (learning curve: 5 deep models x 3 seeds; logistic regression)
#   bash run.sh nested     task 6 only  (BNT+λ+μ retrained on the 50 nested-CV folds, scored with λ / μ switched off)
#   bash run.sh report     only the report (summaries + tables + figures + RESULTS.md) from what is finished
#
# Each job writes one file per fold and skips folds that already exist, so re-running a command
# after a crash / time-out only does the missing folds. The report waits for every job (afterany)
# and lists anything still missing at the end of RESULTS.md.
#
# Expected GPU time (A40, ~80 s per fold at 685 training people): lso ~25 min per job (6 jobs),
# lc ~25 min per job (15 jobs), nested ~35 min per job (2 jobs). All jobs run in parallel (max 10).
set -euo pipefail

ABIDE=/data/users4/pyunisov1/abide
LOG=$ABIDE/logs
JOBS=$ABIDE/jobs
SEEDS="0 1 2"                       # training-seed repeats for the deep models
GPU_PART=qTRDGPU                    # same GPU partition as Huseyin's jobs
GPU_GRES=gpu:A40:1
CPU_PART=qTRDBD                     # logistic regression only needs CPUs
ACCOUNT=""                          # if sbatch says "invalid account", set ACCOUNT=trends396s109 (Huseyin's GPU account)
MAXPAR=10

cd "$ABIDE"
mkdir -p "$LOG" "$JOBS"
[ -x "$ABIDE/env/bin/python" ] || { echo "no environment: run 'bash setup_env.sh' first. Not submitting." >&2; exit 1; }
[ -r /home/users/hdemirhan1/Projects/data/abide.npy ] || { echo "cannot read Huseyin's abide.npy. Not submitting." >&2; exit 1; }
if squeue -h -u "$USER" -o %j 2>/dev/null | grep -q '^abide_'; then
    echo "abide jobs already queued/running (squeue -u $USER). Cancel them first; not submitting." >&2
    exit 1
fi
ACC=(); [ -n "$ACCOUNT" ] && ACC=(-A "$ACCOUNT")

write_lists() {   # $1 = which part (all | lso | lc | nested)
    : > "$JOBS/gpu.txt"; : > "$JOBS/cpu.txt"
    if [[ $1 == all || $1 == lso ]]; then
        for v in bnt both; do for s in $SEEDS; do echo "--task lso --variant $v --seed-rep $s" >> "$JOBS/gpu.txt"; done; done
        echo "--task lso --variant logreg" >> "$JOBS/cpu.txt"
    fi
    if [[ $1 == all || $1 == lc ]]; then
        for v in bnt lam mu both brainnetcnn; do for s in $SEEDS; do echo "--task lc --variant $v --seed-rep $s" >> "$JOBS/gpu.txt"; done; done
        echo "--task lc --variant logreg" >> "$JOBS/cpu.txt"
    fi
    if [[ $1 == all || $1 == nested ]]; then   # seed-rep 0 = the same seeds as Huseyin's task-3 runs
        echo "--task nested --variant both --seed-rep 0 --fold-ids 0-24" >> "$JOBS/gpu.txt"
        echo "--task nested --variant both --seed-rep 0 --fold-ids 25-49" >> "$JOBS/gpu.txt"
    fi
}

submit_gpu() {
    local n; n=$(wc -l < "$JOBS/gpu.txt"); [ "$n" -gt 0 ] || return 0
    sbatch --parsable "${ACC[@]}" --job-name=abide_gpu --partition=$GPU_PART --gres=$GPU_GRES \
           --cpus-per-task=4 --mem=32G --time=04:00:00 --array="1-${n}%${MAXPAR}" \
           --output="$LOG/gpu_%A_%a.out" --error="$LOG/gpu_%A_%a.err" job.sbatch list "$JOBS/gpu.txt"
}
submit_cpu() {
    local n; n=$(wc -l < "$JOBS/cpu.txt"); [ "$n" -gt 0 ] || return 0
    sbatch --parsable "${ACC[@]}" --job-name=abide_cpu --partition=$CPU_PART \
           --cpus-per-task=8 --mem=32G --time=06:00:00 --array="1-${n}" \
           --output="$LOG/cpu_%A_%a.out" --error="$LOG/cpu_%A_%a.err" job.sbatch list "$JOBS/cpu.txt"
}
submit_report() {  # $1 = dependency list (may be empty)
    local dep=(); [ -n "$1" ] && dep=(--dependency=afterany:$1)
    sbatch --parsable "${ACC[@]}" --job-name=abide_report --partition=$CPU_PART ${dep[@]+"${dep[@]}"} \
           --cpus-per-task=2 --mem=16G --time=02:00:00 \
           --output="$LOG/report_%j.out" --error="$LOG/report_%j.err" job.sbatch report
}

PART=${1:-all}
case "$PART" in
    all|lso|lc|nested)
        write_lists "$PART"
        cp "$JOBS/gpu.txt" "$JOBS/gpu_$(date +%Y%m%d_%H%M%S).txt"   # the array reads gpu.txt; keep a dated copy
        GID=$(submit_gpu); CID=$(submit_cpu)
        DEPS=$(echo "$GID $CID" | xargs | tr ' ' ':')
        RID=$(submit_report "$DEPS")
        echo "GPU array  : ${GID:-none}   ($(wc -l < "$JOBS/gpu.txt") jobs, list $JOBS/gpu.txt)"
        echo "CPU array  : ${CID:-none}   ($(wc -l < "$JOBS/cpu.txt") jobs, logistic regression)"
        echo "Report     : $RID   (waits for both; writes tables/, figures/, RESULTS.md)" ;;
    report)
        RID=$(submit_report "")
        echo "Report     : $RID   log: $LOG/report_${RID}.out" ;;
    *)
        echo "usage: bash run.sh [lso | lc | nested | report]" >&2; exit 1 ;;
esac
echo "Monitor    : squeue -u $USER"
echo "Logs       : $LOG"
