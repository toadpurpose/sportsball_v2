from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import pytest



def _extract_ci_validate_recipe(makefile_text: str) -> str:
    match = re.search(
        r"^ci-validate:[^\n]*\n((?:\t[^\n]*\n)+)",
        makefile_text,
        flags=re.MULTILINE,
    )
    if not match:
        raise AssertionError("Could not locate ci-validate recipe in Makefile")

    lines = []
    for raw_line in match.group(1).splitlines():
        line = raw_line[1:] if raw_line.startswith("\t") else raw_line
        # Replace recursive $(MAKE) smoke-check-* calls with a stub helper in the test harness.
        line = re.sub(
            r"\$\(MAKE\)\s+(smoke-check-(?:nba|nfl)-cache)",
            r'stub_make "\1"',
            line,
        )
        lines.append(line)
    return "\n".join(lines)


def _build_sandbox_makefile(tmp_path: Path, recipe: str) -> Path:
    repo_makefile = Path(__file__).resolve().parents[1] / "Makefile"
    recipe_path = tmp_path / "ci_validate.sh"
    recipe_path.write_text(
        "#!/usr/bin/env bash\n"
        "stub_make() {\n"
        '  local target="$1"\n'
        '  case "$target" in\n'
        "    smoke-check-nba-cache)\n"
        '      if [ "${RUN_NBA_CACHE_SMOKE:-0}" = "1" ] || [ "${CI_NBA_CACHE_SMOKE:-0}" = "1" ]; then\n'
        '        echo "RUN: smoke-check-nba-cache"\n'
        "      else\n"
        '        echo "SKIP: smoke-check-nba-cache"\n'
        "      fi\n"
        "      ;;\n"
        "    smoke-check-nfl-cache)\n"
        '      if [ "${RUN_NFL_CACHE_SMOKE:-0}" = "1" ] || [ "${CI_NFL_CACHE_SMOKE:-0}" = "1" ]; then\n'
        '        echo "RUN: smoke-check-nfl-cache"\n'
        "      else\n"
        '        echo "SKIP: smoke-check-nfl-cache"\n'
        "      fi\n"
        "      ;;\n"
        "    *)\n"
        '      echo "unexpected target: $target" >&2\n'
        "      exit 1\n"
        "      ;;\n"
        "  esac\n"
        "}\n"
        f"{recipe}\n",
        encoding="utf-8",
    )
    recipe_path.chmod(0o755)

    # Confirm the real Makefile actually defines ci-validate before running the sandboxed script.
    assert repo_makefile.is_file()
    return recipe_path


@pytest.mark.parametrize(
    ("nba_sidecars", "nfl_sidecars", "env_overrides", "expected_summary"),
    [
        (
            0,
            0,
            {},
            "SUMMARY: ci-validate nba-smoke=skipped (no sidecars), nfl-smoke=skipped (no sidecars)",
        ),
        (
            2,
            1,
            {},
            "SUMMARY: ci-validate nba-smoke=skipped (opt-out, 2 sidecars), nfl-smoke=skipped (opt-out, 1 sidecars)",
        ),
        (
            3,
            0,
            {"RUN_NBA_CACHE_SMOKE": "1"},
            "SUMMARY: ci-validate nba-smoke=executed (3 sidecars), nfl-smoke=skipped (no sidecars)",
        ),
        (
            2,
            4,
            {"CI_NBA_CACHE_SMOKE": "1", "RUN_NFL_CACHE_SMOKE": "1"},
            "SUMMARY: ci-validate nba-smoke=executed (2 sidecars), nfl-smoke=executed (4 sidecars)",
        ),
    ],
)
def test_ci_validate_summary_states(
    tmp_path: Path,
    nba_sidecars: int,
    nfl_sidecars: int,
    env_overrides: dict[str, str],
    expected_summary: str,
) -> None:
    repo_makefile = Path(__file__).resolve().parents[1] / "Makefile"
    recipe = _extract_ci_validate_recipe(repo_makefile.read_text(encoding="utf-8"))
    script = _build_sandbox_makefile(tmp_path, recipe)

    for i in range(nba_sidecars):
        p = tmp_path / "data" / "raw" / "nba" / f"snap_{i}.meta.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}", encoding="utf-8")

    for i in range(nfl_sidecars):
        p = tmp_path / "data" / "raw" / "nfl" / f"snap_{i}.meta.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}", encoding="utf-8")

    env = os.environ.copy()
    for key in (
        "RUN_NBA_CACHE_SMOKE",
        "RUN_NFL_CACHE_SMOKE",
        "CI_NBA_CACHE_SMOKE",
        "CI_NFL_CACHE_SMOKE",
    ):
        env.pop(key, None)
    env.update(env_overrides)

    proc = subprocess.run(
        ["bash", str(script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )

    assert proc.returncode == 0, f"stderr:\n{proc.stderr}"
    summary_lines = [
        line for line in proc.stdout.splitlines() if line.startswith("SUMMARY: ci-validate ")
    ]
    assert summary_lines == [expected_summary]



SUMMARY_LINE_RE = re.compile(r"^SUMMARY: ci-validate .+$")
SUMMARY_STATE_RE = re.compile(
    r"^SUMMARY: ci-validate nba-smoke=(?P<nba>skipped|executed) \([^)]+\), "
    r"nfl-smoke=(?P<nfl>skipped|executed) \([^)]+\)$"
)


def assert_ci_validate_summary(log_text: str, expected_state: str) -> str:
    """Assert the final SUMMARY: ci-validate line matches expected_state for NBA and NFL."""
    if expected_state not in {"skipped", "executed"}:
        raise ValueError(f"expected_state must be 'skipped' or 'executed', got {expected_state!r}")

    summary_lines = [
        line.strip()
        for line in log_text.splitlines()
        if SUMMARY_LINE_RE.match(line.strip())
    ]
    assert summary_lines, "Missing SUMMARY: ci-validate line in log output"

    summary_line = summary_lines[-1]
    match = SUMMARY_STATE_RE.match(summary_line)
    assert match, f"Malformed SUMMARY line: {summary_line!r}"

    nba_state = match.group("nba")
    nfl_state = match.group("nfl")
    assert nba_state == expected_state and nfl_state == expected_state, (
        f"Expected both leagues to be {expected_state!r}, got {summary_line!r}"
    )
    return summary_line


@pytest.mark.parametrize(
    ("matrix_name", "expected_state", "sample_log"),
    [
        (
            "skipped-smoke",
            "skipped",
            "running checks...\nSUMMARY: ci-validate nba-smoke=skipped (env unset), nfl-smoke=skipped (env unset)\n",
        ),
        (
            "opt-in-smoke",
            "executed",
            "running checks...\nSUMMARY: ci-validate nba-smoke=executed (snapshots ok), nfl-smoke=executed (snapshots ok)\n",
        ),
    ],
)
def test_ci_validate_summary_matrix_legs(tmp_path: Path, matrix_name: str, expected_state: str, sample_log: str) -> None:
    log_file = tmp_path / f"{matrix_name}-ci-validate.log"
    log_file.write_text(sample_log, encoding="utf-8")

    summary = assert_ci_validate_summary(log_file.read_text(encoding="utf-8"), expected_state)
    assert f"nba-smoke={expected_state}" in summary
    assert f"nfl-smoke={expected_state}" in summary


@pytest.mark.parametrize(
    ("expected_state", "bad_log"),
    [
        ("skipped", "no summary here\n"),
        ("skipped", "SUMMARY: ci-validate nba-smoke=executed (ok), nfl-smoke=skipped (ok)\n"),
        ("executed", "SUMMARY: ci-validate nba-smoke=skipped (ok), nfl-smoke=skipped (ok)\n"),
    ],
)
def test_ci_validate_summary_rejects_mismatch_or_missing(expected_state: str, bad_log: str) -> None:
    with pytest.raises(AssertionError):
        assert_ci_validate_summary(bad_log, expected_state)



def _extract_ci_validate_recipe(makefile_text: str) -> str:
    match = re.search(
        r"^ci-validate:[^\n]*\n((?:\t[^\n]*\n)+)",
        makefile_text,
        flags=re.MULTILINE,
    )
    if not match:
        raise AssertionError("Could not locate ci-validate recipe in Makefile")

    lines = []
    for raw_line in match.group(1).splitlines():
        line = raw_line[1:] if raw_line.startswith("\t") else raw_line
        # Replace recursive $(MAKE) smoke-check-* calls with a stub helper in the test harness.
        line = re.sub(
            r"\$\(MAKE\)\s+(smoke-check-(?:nba|nfl)-cache)",
            r'stub_make "\1"',
            line,
        )
        lines.append(line)
    return "\n".join(lines)


def _build_sandbox_makefile(tmp_path: Path, recipe: str) -> Path:
    repo_makefile = Path(__file__).resolve().parents[1] / "Makefile"
    recipe_path = tmp_path / "ci_validate.sh"
    recipe_path.write_text(
        "#!/usr/bin/env bash\n"
        "stub_make() {\n"
        '  local target="$1"\n'
        '  case "$target" in\n'
        "    smoke-check-nba-cache)\n"
        '      if [ "${RUN_NBA_CACHE_SMOKE:-0}" = "1" ] || [ "${CI_NBA_CACHE_SMOKE:-0}" = "1" ]; then\n'
        '        echo "RUN: smoke-check-nba-cache"\n'
        "      else\n"
        '        echo "SKIP: smoke-check-nba-cache"\n'
        "      fi\n"
        "      ;;\n"
        "    smoke-check-nfl-cache)\n"
        '      if [ "${RUN_NFL_CACHE_SMOKE:-0}" = "1" ] || [ "${CI_NFL_CACHE_SMOKE:-0}" = "1" ]; then\n'
        '        echo "RUN: smoke-check-nfl-cache"\n'
        "      else\n"
        '        echo "SKIP: smoke-check-nfl-cache"\n'
        "      fi\n"
        "      ;;\n"
        "    *)\n"
        '      echo "unexpected target: $target" >&2\n'
        "      exit 1\n"
        "      ;;\n"
        "  esac\n"
        "}\n"
        f"{recipe}\n",
        encoding="utf-8",
    )
    recipe_path.chmod(0o755)

    # Confirm the real Makefile actually defines ci-validate before running the sandboxed script.
    assert repo_makefile.is_file()
    return recipe_path


@pytest.mark.parametrize(
    ("nba_sidecars", "nfl_sidecars", "env_overrides", "expected_summary"),
    [
        (
            0,
            0,
            {},
            "SUMMARY: ci-validate nba-smoke=skipped (no sidecars), nfl-smoke=skipped (no sidecars)",
        ),
        (
            2,
            1,
            {},
            "SUMMARY: ci-validate nba-smoke=skipped (opt-out, 2 sidecars), nfl-smoke=skipped (opt-out, 1 sidecars)",
        ),
        (
            3,
            0,
            {"RUN_NBA_CACHE_SMOKE": "1"},
            "SUMMARY: ci-validate nba-smoke=executed (3 sidecars), nfl-smoke=skipped (no sidecars)",
        ),
        (
            2,
            4,
            {"CI_NBA_CACHE_SMOKE": "1", "RUN_NFL_CACHE_SMOKE": "1"},
            "SUMMARY: ci-validate nba-smoke=executed (2 sidecars), nfl-smoke=executed (4 sidecars)",
        ),
    ],
)
def test_ci_validate_summary_states(
    tmp_path: Path,
    nba_sidecars: int,
    nfl_sidecars: int,
    env_overrides: dict[str, str],
    expected_summary: str,
) -> None:
    repo_makefile = Path(__file__).resolve().parents[1] / "Makefile"
    recipe = _extract_ci_validate_recipe(repo_makefile.read_text(encoding="utf-8"))
    script = _build_sandbox_makefile(tmp_path, recipe)

    for i in range(nba_sidecars):
        p = tmp_path / "data" / "raw" / "nba" / f"snap_{i}.meta.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}", encoding="utf-8")

    for i in range(nfl_sidecars):
        p = tmp_path / "data" / "raw" / "nfl" / f"snap_{i}.meta.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}", encoding="utf-8")

    env = os.environ.copy()
    for key in (
        "RUN_NBA_CACHE_SMOKE",
        "RUN_NFL_CACHE_SMOKE",
        "CI_NBA_CACHE_SMOKE",
        "CI_NFL_CACHE_SMOKE",
    ):
        env.pop(key, None)
    env.update(env_overrides)

    proc = subprocess.run(
        ["bash", str(script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )

    assert proc.returncode == 0, f"stderr:\n{proc.stderr}"
    summary_lines = [
        line for line in proc.stdout.splitlines() if line.startswith("SUMMARY: ci-validate ")
    ]
    assert summary_lines == [expected_summary]