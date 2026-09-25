#!/bin/bash
set -o pipefail
cd "d:/Masterthesis/almahalli_thesis"
export PYTHONIOENCODING=utf-8
LOGDIR="Yang_Algorithmus/experiments/sam_unet_apmt_yang_repro/logs"

run_one() {
  name="$1"; shift
  echo "=== START $name $(date) ===" | tee -a "$LOGDIR/_chain.log"
  python -m Yang_Algorithmus.run "$@" > "$LOGDIR/${name}.log" 2>&1
  status=$?
  echo "=== END $name exit=$status $(date) ===" | tee -a "$LOGDIR/_chain.log"
  return $status
}

# Fortsetzung von T10 nach Abbruch: Lauf1 (A->B seed1) bereits fertig (600/600,
# IoU 0.7921). Lauf 2 wurde abgebrochen (verbesserte sich noch, aber User wollte
# Konsistenz) und startet hier neu mit patience=30 (Early Stopping, User-Anfrage
# 28.07.2026). Laeufe 3+4 folgen ebenfalls mit patience=30. --resume NICHT
# gesetzt (from-scratch, DD#7/#47).
run_one A_nach_B_seed2 --mode apmt --source A --target B --n_source_frames 60 --n_target_val_frames 30 --epochs 600 --batch_size 2 --init_seed 2 --run_index 2 --experiment_tag yang_repro --patience 30 --skip-crop-confirm && \
run_one B_nach_A_seed1 --mode apmt --source B --target A --n_source_frames 60 --n_target_val_frames 30 --epochs 600 --batch_size 2 --init_seed 1 --run_index 1 --experiment_tag yang_repro --patience 30 --skip-crop-confirm && \
run_one B_nach_A_seed2 --mode apmt --source B --target A --n_source_frames 60 --n_target_val_frames 30 --epochs 600 --batch_size 2 --init_seed 2 --run_index 2 --experiment_tag yang_repro --patience 30 --skip-crop-confirm

echo "=== CHAIN COMPLETE exit=$? $(date) ===" | tee -a "$LOGDIR/_chain.log"
