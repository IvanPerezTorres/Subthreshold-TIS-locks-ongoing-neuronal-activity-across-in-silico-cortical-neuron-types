#!/bin/bash
# One job of an array: runs its lines of the task list. Called by submit.sh.
set -uo pipefail
tasks=$1; first=$2; per_job=$3; code=$4
source "$5"; setup_env
export OMP_NUM_THREADS=1
export NEURON_MODULE_OPTIONS=-nogui      # with a display, NEURON's window thread can corrupt a cell while it is built
cd "$code" || exit 1
start=$(( (first + SLURM_ARRAY_TASK_ID) * per_job + 1 )); failed=0
while IFS= read -r line; do
    line=${line//'${SLURM_CPUS_PER_TASK:-1}'/${SLURM_CPUS_PER_TASK:-1}}
    read -ra args <<< "$line"
    echo "[$(date +%T)] $line"
    if [[ $line == *--connected* ]]; then srun python "${args[@]}" < /dev/null || failed=1
    else python "${args[@]}" < /dev/null || failed=1; fi
done < <(sed -n "${start},$((start + per_job - 1))p" "$tasks")
exit $failed
