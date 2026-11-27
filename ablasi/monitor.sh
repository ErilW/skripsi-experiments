#!/bin/bash
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="/home/hatch/.local/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
# usage: monitor.sh <kernel1> <kernel2> [max_min] [logfile]
K1=$1; K2=$2; MAX=${3:-120}; LOG=${4:-/tmp/ablasi_monitor.log}
for i in $(seq 1 $MAX); do
  S1=$(kaggle kernels status erilsanjayatif2023/$K1 2>&1 | grep -o 'KernelWorkerStatus\.[A-Z]*' | head -1)
  S2=$(kaggle kernels status erilsanjayatif2023/$K2 2>&1 | grep -o 'KernelWorkerStatus\.[A-Z]*' | head -1)
  echo "$(date +%H:%M:%S) $K1=$S1 $K2=$S2" | tee -a "$LOG"
  if [[ "$S1" == *COMPLETE* || "$S1" == *ERROR* || "$S1" == *FAILED* ]] && [[ "$S2" == *COMPLETE* || "$S2" == *ERROR* || "$S2" == *FAILED* ]]; then
    echo "BOTH_TERMINAL $S1 $S2" | tee -a "$LOG"; exit 0
  fi
  sleep 60
done
echo "TIMEOUT_AFTER_${MAX}m $S1 $S2" | tee -a "$LOG"
