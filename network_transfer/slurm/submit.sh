#!/bin/bash
# Submit one stage: bash slurm/submit.sh STAGE [--dry-run]
# Stages, in order: tune, presynaptic, tune_post, network, larger, connected. For the basket cells: tune_baskets, presynaptic_baskets. Run a stage again to redo only what is missing.
set -euo pipefail
stage=${1:?give a stage}; dry=${2:-}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); code=$(dirname "$here")
source "$here/settings.sh"; setup_env
results=${TRANSFER_RESULTS:-$(dirname "$code")/results/network_transfer}
mkdir -p "$results/slurm"
tasks="$results/slurm/${stage}_$(date +%Y%m%d_%H%M%S).txt"
(cd "$code" && python make_tasks.py "$stage") > "$tasks"
n=$(wc -l < "$tasks")
if [ "$n" -eq 0 ]; then echo "$stage: nothing left to do"; exit 0; fi

per_job=1; cpus=1; ntasks=1
case $stage in
    tune|tune_baskets|tune_post) cpus=$TUNE_CORES ;;
    network|larger) per_job=$NETWORK_TASKS_PER_JOB ;;
    connected) ntasks=$(cd "$code" && python -c "import settings as S; print(sum(n for _, n in S.NETWORK))") ;;
esac
jobs=$(( (n + per_job - 1) / per_job ))
opts=(--job-name="tis_$stage" --time="$TIME_LIMIT" --mem-per-cpu="$MEM_PER_CPU" --ntasks="$ntasks" --cpus-per-task="$cpus"
      --output="$results/slurm/%x_%A_%a.log")
[ -n "$PARTITION" ] && opts+=(--partition="$PARTITION")
[ -n "$ACCOUNT" ] && opts+=(--account="$ACCOUNT")
running=$(( ntasks > 1 ? (MAX_JOBS + ntasks - 1) / ntasks : MAX_JOBS ))
echo "$stage: $n tasks in $jobs jobs, at most $running at once ($tasks)"
previous=
for (( first = 0; first < jobs; first += MAX_ARRAY )); do      # a longer list becomes several arrays, one after another
    size=$(( jobs - first < MAX_ARRAY ? jobs - first : MAX_ARRAY ))
    cmd=(sbatch --parsable "${opts[@]}" --array="0-$((size - 1))%$running")
    [ -n "$previous" ] && cmd+=(--dependency="afterany:$previous")
    cmd+=("$here/worker.sh" "$tasks" "$first" "$per_job" "$code" "$here/settings.sh")
    if [ "$dry" = --dry-run ]; then echo "${cmd[@]}"; previous=JOBID; else previous=$("${cmd[@]}"); previous=${previous%%;*}; echo "job $previous"; fi
done
