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
	format_smoke() { \
		sport="$$1"; \
		run_flag="$$2"; \
		opt_out_flag="$$3"; \
		sidecar_dir="$$4"; \
		count=0; \
		if [ -d "$$sidecar_dir" ]; then \
			count=$$(find "$$sidecar_dir" -maxdepth 1 -type f 2>/dev/null | wc -l | tr -d ' '); \
		fi; \
		if [ "$$count" -eq 0 ]; then \
			detail="no sidecars"; \
		else \
			detail="$${count} sidecars"; \
		fi; \
		if [ "$$run_flag" = "1" ] && [ "$$opt_out_flag" != "1" ]; then \
			printf 'executed (%s)' "$$detail"; \
		elif [ "$$opt_out_flag" = "1" ]; then \
			printf 'skipped (opt-out, %s)' "$$detail"; \
		else \
			printf 'skipped (%s)' "$$detail"; \
		fi; \
	}; \
	nba_run="$${RUN_NBA_CACHE_SMOKE:-0}"; \
	nfl_run="$${RUN_NFL_CACHE_SMOKE:-0}"; \
	nba_opt_out="$${SKIP_NBA_CACHE_SMOKE:-$${NBA_SMOKE_OPT_OUT:-0}}"; \
	nfl_opt_out="$${SKIP_NFL_CACHE_SMOKE:-$${NFL_SMOKE_OPT_OUT:-0}}"; \
	nba_dir="$${NBA_SIDECAR_DIR:-artifacts/nba-sidecars}"; \
	nfl_dir="$${NFL_SIDECAR_DIR:-artifacts/nfl-sidecars}"; \
	echo "Running local ci-validate (nba-smoke=$${nba_run}, nfl-smoke=$${nfl_run})"; \
	nba_state=$$(format_smoke nba "$$nba_run" "$$nba_opt_out" "$$nba_dir"); \
	nfl_state=$$(format_smoke nfl "$$nfl_run" "$$nfl_opt_out" "$$nfl_dir"); \
	echo "SUMMARY: ci-validate nba-smoke=$${nba_state}, nfl-smoke=$${nfl_state}"

local-validate:
	@if command -v pytest >/dev/null 2>&1; then \
		pytest tests/test_validate_nba_workflow.py tests/test_ci_validate_summary.py; \
	else \
		python3 -m pytest tests/test_validate_nba_workflow.py tests/test_ci_validate_summary.py; \
	fi
	@$(MAKE) ci-validate 2>&1 | tee "$(LOCAL_LOG)"
	@summary_line="$$(grep -E '^SUMMARY: ci-validate ' "$(LOCAL_LOG)" | tail -n 1 || true)"
	@if [ -z "$$summary_line" ]; then \
		echo "ERROR: missing SUMMARY: ci-validate line in $(LOCAL_LOG)" >&2; \
		exit 1; \
	fi
	@pattern="^SUMMARY: ci-validate nba-smoke=$(EXPECTED_SMOKE_STATE) \\([^)]*\\), nfl-smoke=$(EXPECTED_SMOKE_STATE) \\([^)]*\\)$$"
	@if ! printf '%s\n' "$$summary_line" | grep -Eq "$$pattern"; then \
		echo "ERROR: summary mismatch (expected $(EXPECTED_SMOKE_STATE)): $$summary_line" >&2; \
		exit 1; \
	fi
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