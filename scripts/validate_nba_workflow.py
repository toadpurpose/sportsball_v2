#!/usr/bin/env python3
"""Validate structural contracts for .github/workflows/nba-ingest-and-smoke.yml."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import yaml


EXPECTED_NEEDS: dict[str, list[str]] = {
    "nba-ingest": [],
    "nfl-ingest": [],
    "nba-cache-smoke": ["nba-ingest"],
    "nfl-cache-smoke": ["nfl-ingest"],
    "cache-smoke-summary": ["nba-cache-smoke", "nfl-cache-smoke"],
}

REQUIRED_SUMMARY_TOKENS: tuple[str, ...] = (
    "needs.nba-cache-smoke.outputs.snapshot_count",
    "needs.nfl-cache-smoke.outputs.snapshot_count",
    "GITHUB_STEP_SUMMARY",
)


def validate_workflow(workflow_path: Path) -> list[str]:
    with workflow_path.open("r", encoding="utf-8") as fh:
        wf = yaml.safe_load(fh) or {}

    jobs = wf.get("jobs") or {}
    errors: list[str] = []

    for job_name, req_needs in EXPECTED_NEEDS.items():
        if job_name not in jobs:
            errors.append(f"missing job: {job_name}")
            continue
        raw_needs = (jobs[job_name] or {}).get("needs") or []
        actual_needs = [raw_needs] if isinstance(raw_needs, str) else list(raw_needs)
        if sorted(actual_needs) != sorted(req_needs):
            errors.append(f"{job_name}: needs={actual_needs} (expected {req_needs})")

    for smoke_job in ("nba-cache-smoke", "nfl-cache-smoke"):
        outputs = ((jobs.get(smoke_job) or {}).get("outputs")) or {}
        if "snapshot_count" not in outputs:
            errors.append(f"{smoke_job}: missing outputs.snapshot_count")

    summary = jobs.get("cache-smoke-summary") or {}
    if summary.get("if") != "always()":
        errors.append(
            f"cache-smoke-summary: if={summary.get('if')!r} (expected 'always()')"
        )

    steps_text = "\n".join(
        str((step or {}).get("run", "")) for step in (summary.get("steps") or [])
    )
    for token in REQUIRED_SUMMARY_TOKENS:
        if token not in steps_text:
            errors.append(f"cache-smoke-summary: missing reference to {token}")

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workflow_file", type=Path, help="Path to workflow YAML")
    args = parser.parse_args(argv)

    if not args.workflow_file.is_file():
        print(f"FAIL:\n- workflow file not found: {args.workflow_file}", file=sys.stderr)
        return 1

    errors = validate_workflow(args.workflow_file)
    if errors:
        print("FAIL:\n- " + "\n- ".join(errors), file=sys.stderr)
        return 1

    print("OK: workflow structure, needs, outputs, and summary wiring verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())