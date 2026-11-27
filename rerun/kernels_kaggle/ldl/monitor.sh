#!/bin/bash
# Worker-4 LDL monitor: poll status every 12 min, max ~9h (45 polls)
LOG=~/workspace/hr_test_20261125_rerun/kernels_kaggle/ldl/monitor.log
echo "=== monitor start $(date '+%F %T %Z') ===" >> "$LOG"
for i in $(seq 1 45); do
  OUT=$(KAGGLE_CONFIG_DIR=~/.kaggle-uverstiffilm env -u KAGGLE_API_TOKEN kaggle kernels status uverstiffilm/hr-rerun-ldl-x4 2>&1)
  echo "[$(date '+%F %T')] poll $i: $OUT" >> "$LOG"
  case "$OUT" in
    *complete*) echo "FINAL: COMPLETE" >> "$LOG"; exit 0;;
    *error*) echo "FINAL: ERROR" >> "$LOG"; exit 2;;
    *cancelled*|*canceled*) echo "FINAL: CANCELLED" >> "$LOG"; exit 3;;
  esac
  sleep 720
done
echo "FINAL: TIMEOUT-9H" >> "$LOG"
exit 4
