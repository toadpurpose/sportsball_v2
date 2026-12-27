SHELL := /usr/bin/env bash
.SHELLFLAGS := -eu -o pipefail -c

LOCAL_LOG ?= ci-validate.log
EXPECTED_SMOKE_STATE ?= skipped
PRE_PUSH_SRC := scripts/hooks/pre-push
PRE_PUSH_DST := .git/hooks/pre-push
LINK_PRE_PUSH_HOOK ?= 0

.PHONY: help ci-validate local-validate local-clean setup-pre-push test-hooks local-validate-history

help:
	echo "Local targets:"
	echo "  make local-validate        Run pytest suites, make ci-validate, and assert SUMMARY line"
	echo "  make ci-validate           Run core validation check (override in your repo if needed)"
	echo "  make local-clean           Remove local logs, artifacts, and Python/pytest caches"
	echo "  make setup-pre-push        Install/link scripts/hooks/pre-push into .git/hooks/pre-push"
	echo "  make test-hooks            Run local pytest checks on hooks/summary tests"

# Placeholder if your project does not already define ci-validate; keep your existing
# project-specific ci-validate recipe if you already have one.
# ci-validate:
# 	echo "Running local ci-validate (nba-smoke=$${RUN_NBA_CACHE_SMOKE:-skipped}, nfl-smoke=$${RUN_NFL_CACHE_SMOKE:-skipped})"
# 	nba_state="skipped"; [ "$${RUN_NBA_CACHE_SMOKE:-0}" = "1" ] && nba_state="executed"
# 	nfl_state="skipped"; [ "$${RUN_NFL_CACHE_SMOKE:-0}" = "1" ] && nfl_state="executed"
# 	echo "SUMMARY: ci-validate nba-smoke=$${nba_state}, nfl-smoke=$${nfl_state}"
ci-validate:
	@set -eu; \
	count_sidecars() { \
		dir="$$1"; \
		count=0; \
		if [ -d "$$dir" ]; then \
			count=$$(find "$$dir" -maxdepth 1 -name '*.meta.json' -type f 2>/dev/null | wc -l | tr -d ' '); \
		else \
			printf '0'; \
		fi; \
		printf '%s' "$${count:-0}"; \
	}; \
	format_state() { \
		run_flag="$$1"; \
		count="$$2"; \
		if [ "$$run_flag" = "1" ]; then \
			if [ "$$count" -eq 0 ]; then \
				printf 'executed (no sidecars)'; \
			else \
				printf 'executed (%s sidecars)' "$$count"; \
			fi; \
		elif [ "$$count" -gt 0 ]; then \
			printf 'skipped (opt-out, %s sidecars)' "$$count"; \
		else \
			printf 'skipped (no sidecars)'; \
		fi; \
	}; \
	nba_count=$$(count_sidecars "data/raw/nba"); \
	nfl_count=$$(count_sidecars "data/raw/nfl"); \
	nba_run=0; \
	if [ "$${RUN_NBA_CACHE_SMOKE:-0}" = "1" ] || [ "$${CI_NBA_CACHE_SMOKE:-0}" = "1" ]; then \
		nba_run=1; \
		$$(MAKE) smoke-check-nba-cache; \
	fi; \
	nfl_run=0; \
	if [ "$${RUN_NFL_CACHE_SMOKE:-0}" = "1" ] || [ "$${CI_NFL_CACHE_SMOKE:-0}" = "1" ]; then \
		nfl_run=1; \
		$$(MAKE) smoke-check-nfl-cache; \
	fi; \
	nba_state=$$(format_state "$$nba_run" "$$nba_count"); \
	nfl_state=$$(format_state "$$nfl_run" "$$nfl_count"); \
	echo "SUMMARY: ci-validate nba-smoke=$${nba_state}, nfl-smoke=$${nfl_state}"

local-validate:
	@if command -v pytest >/dev/null 2>&1; then \
		pytest tests/test_validate_nba_workflow.py tests/test_ci_validate_summary.py; \
	else \
		python3 -m pytest tests/test_validate_nba_workflow.py tests/test_ci_validate_summary.py; \
	fi
	@set -euo pipefail; \
	$(MAKE) ci-validate 2>&1 | tee "$(LOCAL_LOG)"; \
	summary_line="$$(grep -E '^SUMMARY: ci-validate ' "$(LOCAL_LOG)" | tail -n 1 || true)"; \
	if [ -z "$$summary_line" ]; then \
		echo "ERROR: missing SUMMARY: ci-validate line in $(LOCAL_LOG)" >&2; \
		exit 1; \
	fi; \
	pattern="^SUMMARY: ci-validate nba-smoke=$(EXPECTED_SMOKE_STATE) \\([^)]*\\), nfl-smoke=$(EXPECTED_SMOKE_STATE) \\([^)]*\\)$$"; \
	if ! printf '%s\n' "$$summary_line" | grep -Eq "$$pattern"; then \
		echo "ERROR: summary mismatch (expected $(EXPECTED_SMOKE_STATE)): $$summary_line" >&2; \
		exit 1; \
	fi; \
	echo "OK: $$summary_line"

test-hooks:
	@if command -v pytest >/dev/null 2>&1; then \
		pytest tests/test_validate_nba_workflow.py tests/test_ci_validate_summary.py; \
	else \
		python3 -m pytest tests/test_validate_nba_workflow.py tests/test_ci_validate_summary.py; \
	fi

setup-pre-push:
	@test -f "$(PRE_PUSH_SRC)" || { echo "ERROR: missing $(PRE_PUSH_SRC)" >&2; exit 1; }
	@chmod +x "$(PRE_PUSH_SRC)"
	@mkdir -p .git/hooks
	@if [ -d "$(PRE_PUSH_DST)" ] && [ ! -L "$(PRE_PUSH_DST)" ]; then \
		echo "ERROR: $(PRE_PUSH_DST) is a directory; remove it first" >&2; \
		exit 1; \
	fi
	@rm -f "$(PRE_PUSH_DST)"
	@if [ "$(LINK_PRE_PUSH_HOOK)" = "1" ]; then \
		ln -s ../../scripts/hooks/pre-push "$(PRE_PUSH_DST)"; \
		echo "Linked $(PRE_PUSH_DST) -> ../../scripts/hooks/pre-push"; \
	else \
		cp "$(PRE_PUSH_SRC)" "$(PRE_PUSH_DST)"; \
		chmod +x "$(PRE_PUSH_DST)"; \
		echo "Copied $(PRE_PUSH_SRC) -> $(PRE_PUSH_DST)"; \
	fi

local-clean:
	@rm -rf "$(LOCAL_LOG)" artifacts/ .pytest_cache/
	@find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	@find . -type f -name "*.pyc" -delete
	echo "Cleaned local logs, artifacts, and caches."

local-validate-history:
	@./scripts/local-validate-history.sh; \
	rc=$$?; \
	if [ -f artifacts/local-validate-history.log ]; then \
		echo "--- Latest history entry ---"; \
		tac artifacts/local-validate-history.log | awk '/^=== / { print; exit } { print }' | tac; \
	fi; \
	exit $$rc