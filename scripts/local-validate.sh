#!/usr/bin/env bash
set -euo pipefail

expected_state="${1:-skipped}"
nba_expected="${NBA_EXPECTED_SMOKE_STATE:-${2:-$expected_state}}"
nfl_expected="${NFL_EXPECTED_SMOKE_STATE:-${3:-$expected_state}}"
log_file="${LOCAL_LOG:-ci-validate.log}"

for state in "$nba_expected" "$nfl_expected"; do
  case "$state" in
    skipped|executed) ;;
    *)
      echo "ERROR: invalid expected smoke state: $state" >&2
      exit 2
      ;;
  esac
done

# Resolve the repository root so the script works regardless of current directory.
repo_root="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$repo_root"

# Default smoke flags to match the requested mode unless explicitly set by the caller.
if [ "$nba_expected" = "executed" ]; then
  export RUN_NBA_CACHE_SMOKE="${RUN_NBA_CACHE_SMOKE:-1}"
else
  export RUN_NBA_CACHE_SMOKE="${RUN_NBA_CACHE_SMOKE:-0}"
fi

if [ "$nfl_expected" = "executed" ]; then
  export RUN_NFL_CACHE_SMOKE="${RUN_NFL_CACHE_SMOKE:-1}"
else
  export RUN_NFL_CACHE_SMOKE="${RUN_NFL_CACHE_SMOKE:-0}"
fi

# 1. Run local pytest suites
if command -v pytest >/dev/null 2>&1; then
  pytest tests/test_validate_nba_workflow.py tests/test_ci_validate_summary.py
elif command -v python3 >/dev/null 2>&1 && python3 -m pytest --version >/dev/null 2>&1; then
  python3 -m pytest tests/test_validate_nba_workflow.py tests/test_ci_validate_summary.py
else
  echo "ERROR: pytest is not available" >&2
  exit 1
fi

# 2. Run make ci-validate and capture output to the local log
set -o pipefail
make ci-validate 2>&1 | tee "$log_file"

# 3. Verify the final SUMMARY: ci-validate line matches expected_state
summary_line="$(grep -E '^SUMMARY: ci-validate ' "$log_file" | tail -n 1 || true)"
if [ -z "$summary_line" ]; then
  echo "ERROR: missing SUMMARY: ci-validate line in $log_file" >&2
  exit 1
fi

pattern="^SUMMARY: ci-validate nba-smoke=${nba_expected} \\([^)]*\\), nfl-smoke=${nfl_expected} \\([^)]*\\)$"
if ! printf '%s\n' "$summary_line" | grep -Eq "$pattern"; then
  echo "ERROR: summary mismatch (expected ${expected_state}): $summary_line" >&2
  exit 1
fi

echo "OK: $summary_line"