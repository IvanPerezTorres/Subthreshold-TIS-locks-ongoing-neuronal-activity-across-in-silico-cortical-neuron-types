# Settings of the cluster. Edit these; nothing else in this folder needs to change.
MAX_JOBS=50              # jobs running at the same time (UNKNOWN for this cluster, a guess)
TIME_LIMIT=24:00:00      # limit of one job (UNKNOWN for this cluster, a guess)
MAX_ARRAY=1000           # largest job array the cluster accepts (scontrol show config | grep MaxArraySize)
PARTITION=               # empty = the cluster's default
ACCOUNT=                 # empty = none
MEM_PER_CPU=6G
TUNE_CORES=4             # cores of one tuning job
NETWORK_TASKS_PER_JOB=10 # short single-neuron runs done one after another in one job

# Commands that make python (with NEURON) available, and MPI for the connected network
setup_env() {
    :                    # for example: module load python openmpi; source ~/venvs/tis/bin/activate
}
