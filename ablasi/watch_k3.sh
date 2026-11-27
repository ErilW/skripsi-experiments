#!/bin/bash
K="uverstiffilm/hr-ablasi-realesrgan-x4plus-x4-on-x4"
START=$(date +%s)
for i in $(seq 1 240); do
  S=$(KAGGLE_CONFIG_DIR=/home/hatch/.kaggle-uverstiffilm kaggle kernels status "$K" 2>&1)
  ELAPSED=$(( $(date +%s) - START ))
  echo "[$(date -u +%H:%M:%S) UTC +${ELAPSED}s] $S"
  case "$S" in
    *COMPLETE*|*ERROR*|*FAILED*|*CANCELLED*)
      echo "FINAL: $S"
      exit 0
      ;;
  esac
  sleep 60
done
echo "WATCHER TIMEOUT after 240 iterations"
