#!/bin/bash
# Copy the EGFR work from this (old) server to a new one. Run ON THE OLD SERVER.
#   bash scripts/migrate_to_new_server.sh user@newhost            # dry run: shows what would be copied
#   bash scripts/migrate_to_new_server.sh user@newhost go         # copy (safe to re-run; resumes)
#   bash scripts/migrate_to_new_server.sh user@newhost verify     # compare every file by checksum (slow); no output lines = identical
# Files go to the SAME relative paths under the new user's home. Keep the same user name (/home/hailey) if possible.
# Credentials and tokens are deliberately NOT copied (log in again on the new server).
set -u
DEST=${1:?usage: $0 user@newhost [go|verify]}; MODE=${2:-dry}
cd "$HOME" || exit 1
ITEMS=(
  DeepPATHO-Generalizability                                                  # code, configs, reports, runs, data (patch stores, caches, embeddings)
  uncertainty-aware-histopathology-survival-analysis/data/processed/uni_v2/TCGA_LUAD  # read by scripts/egfr_camil.py
  gbmlgg_features_uni_v2                                                      # ONLY copy of the GBMLGG UNI v2 features
  EGFR-feasibility replication/DeepPATH replication/gpu_check.py replication/gpu_test.py   # fresh restart folder (replication/envs is NOT copied)
  deeppatho_audit DeepPATHO-upstream-pr DeepPATHO-GIT deeppatho_luad solo-survival-paper reference-repos uncertainty-aware
  .claude/projects .claude/uploads .claude/file-history .claude/history.jsonl .claude/skills .claude/settings.json
  .cache/huggingface/hub/models--MahmoodLab--UNI2-h .cache/huggingface/hub/models--MahmoodLab--UNI .cache/huggingface/hub/models--MahmoodLab--uni
)
EXIST=(); for i in "${ITEMS[@]}"; do [ -e "$i" ] && EXIST+=("$i") || echo "skip (not found): $i"; done
case $MODE in
  dry)    du -shc "${EXIST[@]}"; rsync -aHRn --stats "${EXIST[@]}" "$DEST:" | tail -20 ;;
  go)     rsync -aHR --partial --info=progress2 "${EXIST[@]}" "$DEST:" && echo "COPY FINISHED" ;;
  verify) rsync -aHRnc --itemize-changes "${EXIST[@]}" "$DEST:" ; echo "VERIFY DONE (exit $?)" ;;
  *) echo "unknown mode $MODE"; exit 1 ;;
esac
