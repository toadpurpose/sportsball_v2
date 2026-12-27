from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
import pytest
import yaml


def _load_validator_module():
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "validate_nba_workflow.py"
    spec = importlib.util.spec_from_file_location("validate_nba_workflow", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


validate_mod = _load_validator_module()
validate_workflow = validate_mod.validate_workflow


def _valid_workflow_dict() -> dict:
    return {
        "name": "NBA Ingest and Cache Smoke Check",
        "jobs": {
            "nba-ingest": {"runs-on": "ubuntu-latest"},
            "nfl-ingest": {"runs-on": "ubuntu-latest"},
            "nba-cache-smoke": {
                "needs": "nba-ingest",
                "runs-on": "ubuntu-latest",
                "outputs": {
                    "snapshot_count": "${{ steps.nba_snapshots.outputs.count }}"
                },
            },
            "nfl-cache-smoke": {
                "needs": ["nfl-ingest"],
                "runs-on": "ubuntu-latest",
                "outputs": {
                    "snapshot_count": "${{ steps.nfl_snapshots.outputs.count }}"
                },
            },
            "cache-smoke-summary": {
                "needs": ["nba-cache-smoke", "nfl-cache-smoke"],
                "if": "always()",
                "runs-on": "ubuntu-latest",
                "steps": [
                    {
                        "name": "Write cache smoke summary",
                        "run": (
                            'echo "${{ needs.nba-cache-smoke.outputs.snapshot_count }} '
                            '${{ needs.nfl-cache-smoke.outputs.snapshot_count }}" '
                            '>> "$GITHUB_STEP_SUMMARY"'
                        ),
                    }
                ],
            },
        },
    }


def _write_workflow(tmp_path: Path, data: dict) -> Path:
    wf_path = tmp_path / "nba-ingest-and-smoke.yml"
    wf_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return wf_path


def test_valid_workflow_has_no_errors(tmp_path: Path) -> None:
    wf_path = _write_workflow(tmp_path, _valid_workflow_dict())
    assert validate_workflow(wf_path) == []


@pytest.mark.parametrize(
    ("mutate", "expected_fragment"),
    [
        (
            lambda d: d["jobs"]["nba-cache-smoke"].pop("needs", None),
            "nba-cache-smoke: needs=[] (expected ['nba-ingest'])",
        ),
        (
            lambda d: d["jobs"]["cache-smoke-summary"].__setitem__(
                "needs", ["nba-cache-smoke"]
            ),
            "cache-smoke-summary: needs=['nba-cache-smoke']",
        ),
        (
            lambda d: d["jobs"]["nba-cache-smoke"]["outputs"].pop(
                "snapshot_count", None
            ),
            "nba-cache-smoke: missing outputs.snapshot_count",
        ),
        (
            lambda d: d["jobs"]["nfl-cache-smoke"].pop("outputs", None),
            "nfl-cache-smoke: missing outputs.snapshot_count",
        ),
        (
            lambda d: d["jobs"]["cache-smoke-summary"].pop("if", None),
            "cache-smoke-summary: if=None (expected 'always()')",
        ),
        (
            lambda d: d["jobs"]["cache-smoke-summary"]["steps"][0].__setitem__(
                "run", "echo nothing >> $GITHUB_STEP_SUMMARY"
            ),
            "missing reference to needs.nba-cache-smoke.outputs.snapshot_count",
        ),
    ],
)
def test_invalid_workflow_mutations_are_reported(
    tmp_path: Path, mutate, expected_fragment: str
) -> None:
    data = copy.deepcopy(_valid_workflow_dict())
    mutate(data)
    wf_path = _write_workflow(tmp_path, data)

    errors = validate_workflow(wf_path)

    assert errors, "expected validation errors, got none"
    assert any(expected_fragment in err for err in errors), (
        f"expected {expected_fragment!r} in {errors!r}"
    )