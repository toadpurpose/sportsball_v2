#!/usr/bin/env bash
set -euo pipefail

history_file="${HISTORY_FILE:-artifacts/local-validate-history.log}"
summary_line="${1:-${SUMMARY_LINE:-}}"
mkdir -p "$(dirname "$history_file")"
printf '%s\t%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$summary_line" >> "$history_file"
# make local-validate
val_rc=$?

if [ "$val_rc" -eq 0 ]; then
  val_status="PASS"
else
  val_status="FAIL (exit $val_rc)"
fi

dirty_paths=$(git status --porcelain --untracked-files=all | cut -c4- | sed 's/.* -> //')
timestamp=$(date -u '+%Y-%m-%dT%H:%M:%SZ')
branch=$(git rev-parse --abbrev-ref HEAD)

{
  printf '=== %s | branch=%s | local-validate=%s ===\n' "$timestamp" "$branch" "$val_status"
  if [ -n "$dirty_paths" ]; then
    printf 'git-status: DIRTY\n'
    printf '%s\n' "$dirty_paths"
  else
    printf 'git-status: CLEAN\n'
  fi
} | tee -a "$history_file"

exit "$val_rc"