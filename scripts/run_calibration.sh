#!/bin/bash
# Runs scripts/calibration_jobs.txt, 8 at a time, one thread each. Logs in results/calibration/logs.
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH=. PYTHONWARNINGS=ignore
n=0
while read -r line; do
  n=$((n+1)); echo "$n $line"
done < scripts/calibration_jobs.txt | xargs -P 8 -L 1 bash -c 'id=$0; shift 0; ./.venv/bin/python "${@}" > results/calibration/logs/job$id.log 2>&1' 
