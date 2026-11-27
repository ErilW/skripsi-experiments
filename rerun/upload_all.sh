#!/bin/bash
# Worker-1 dataset uploads: 8 datasets, max 3 attempts each, 30s gap.
BASE=~/workspace/hr_test_20261125_rerun/ds_stage
LOG=~/workspace/hr_test_20261125_rerun/upload_log.txt
: > "$LOG"
log() { echo "[$(date '+%F %T %Z')] $*" | tee -a "$LOG"; }

upload() { # $1=dir $2=account-env-prefix... uses env vars KCFG (config dir or empty) and KUSER label
  local dir="$1" ref="$2" kcfg="$3"
  local attempt=1
  while [ $attempt -le 3 ]; do
    log "ATTEMPT $attempt/3: $ref (dir $dir)"
    if [ -n "$kcfg" ]; then
      KAGGLE_CONFIG_DIR="$kcfg" env -u KAGGLE_API_TOKEN kaggle datasets create -p "$BASE/$dir" >> "$LOG" 2>&1
    else
      env -u KAGGLE_API_TOKEN kaggle datasets create -p "$BASE/$dir" >> "$LOG" 2>&1
    fi
    local rc=$?
    if [ $rc -eq 0 ]; then log "OK: $ref"; return 0; fi
    log "FAIL rc=$rc: $ref attempt $attempt"
    attempt=$((attempt+1))
    [ $attempt -le 3 ] && sleep 30
  done
  log "GAGAL-3X: $ref"
  return 1
}

A1=""            # account 1 uses default ~/.kaggle
A2="/home/hatch/.kaggle-uverstiffilm"

upload crops-a1       erilsanjayatif2023/hr-rerun-crops-286 "$A1"
upload w-edsr         erilsanjayatif2023/hr-rerun-w-edsr    "$A1"
upload w-swinir       erilsanjayatif2023/hr-rerun-w-swinir  "$A1"
upload w-hat          erilsanjayatif2023/hr-rerun-w-hat     "$A1"
upload w-rcan         erilsanjayatif2023/hr-rerun-w-rcan    "$A1"
upload crops-a2       uverstiffilm/hr-rerun-crops-286       "$A2"
upload w-realesrgan   uverstiffilm/hr-rerun-w-realesrgan    "$A2"
upload w-ldl          uverstiffilm/hr-rerun-w-ldl           "$A2"
log "ALL DONE"
