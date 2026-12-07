#!/bin/bash
# Fill in the array size from jobs.csv and submit.  Usage: bash submit.sh [NUM_JOBS] [PARALLEL] [LIMIT]
#   LIMIT=20 bash submit.sh 1 1   -> smoke: one array job, first 20 samples of each task
set -euo pipefail
cd "$(dirname "$0")"
TOTAL=$(( $(wc -l < jobs.csv) - 1 )); NJ=${1:-64}; PAR=${2:-32}; LIM=${3:-${LIMIT:-}}
sed -e "s/__NJOBS1__/$((NJ-1))/; s/__PAR__/$PAR/; s/__NJOBS__/$NJ/; s/__TOTAL__/$TOTAL/" \
    -e "s/^LIMIT=\"\"/LIMIT=\"$LIM\"/" submit_evals.sbatch > .submit_evals.filled.sbatch
mkdir -p slurm_logs results
echo "jobs.csv: $TOTAL evals, $NJ array jobs (max $PAR concurrent), limit='${LIM}'"
sbatch .submit_evals.filled.sbatch
