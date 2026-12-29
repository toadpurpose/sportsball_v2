from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import polars as pl
import pytest

import pipelines.build_datasets as build_datasets


def _write_snapshot(
    directory: Path,
    stem: str,
    df: pl.DataFrame,
    meta: dict[str, object] | None = None,
    mtime: float | None = None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    parquet_path = directory / f"{stem}.parquet"
    df.write_parquet(parquet_path)

    if meta is not None:
        meta_path = directory / f"{stem}.meta.json"
        meta_path.write_text(json.dumps(meta), encoding="utf-8")

    if mtime is not None:
        os.utime(parquet_path, (mtime, mtime))

    return parquet_path


def test_latest_parquet_prefers_metadata_timestamp_over_filename_and_mtime(tmp_path: Path) -> None:
    snap_dir = tmp_path / "raw" / "nfl" / "schedules"
    df = pl.DataFrame({"game_id": ["g1"], "season": [2025]})

    # Lexicographically later and newer mtime, but older cutoff_utc in sidecar metadata.
    _write_snapshot(
        snap_dir,
        "snap_z_newer_name",
        df,
        meta={"cutoff_utc": "2025-09-01T00:00:00+00:00"},
        mtime=2_000_000_000.0,
    )
    expected = _write_snapshot(
        snap_dir,
        "snap_a_older_name",
        df,
        meta={"cutoff_utc": "2025-10-15T18:30:00+00:00"},
        mtime=1_700_000_000.0,
    )

    selected = build_datasets._latest_parquet(snap_dir)
    assert selected == expected


def test_validate_required_keys_raises_on_missing_and_null_keys() -> None:
    missing_col_df = pl.DataFrame({"game_id": ["g1"]})
    with pytest.raises(ValueError, match="Missing required columns"):
        build_datasets._validate_required_keys("nfl", "schedules", missing_col_df, "mem://sched")

    null_key_df = pl.DataFrame({"game_id": ["g1", None], "season": [2025, 2025]})
    with pytest.raises(ValueError, match="Null values in required keys"):
        build_datasets._validate_required_keys("nfl", "schedules", null_key_df, "mem://sched")


def test_main_nfl_cache_only_includes_pbp_provenance_and_gates_empty_player_features(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"

    sched_path = _write_snapshot(
        raw_dir / "nfl" / "schedules",
        "sched_2025",
        pl.DataFrame({"game_id": ["g1"], "season": [2025]}),
        meta={"cutoff_utc": "2025-09-08T00:00:00+00:00"},
    )
    box_path = _write_snapshot(
        raw_dir / "nfl" / "player_boxscore",
        "box_2025",
        pl.DataFrame({"game_id": ["g1"], "season": [2025], "player_id": ["p1"]}),
        meta={"cutoff_utc": "2025-09-08T00:00:00+00:00"},
    )
    pbp_path = _write_snapshot(
        raw_dir / "nfl" / "pbp",
        "pbp_2025",
        pl.DataFrame({"game_id": ["g1"], "season": [2025], "play_id": [1]}),
        meta={"cutoff_utc": "2025-09-08T00:00:00+00:00"},
    )

    monkeypatch.setattr(
        build_datasets,
        "build_nfl_matchup_features",
        lambda sched_df, pbp_df: pl.DataFrame({"game_id": ["g1"], "home_epa": [0.12]}),
    )
    monkeypatch.setattr(
        build_datasets,
        "build_nfl_player_features",
        lambda player_df, snap_counts=None, matchup_features=None: pl.DataFrame(
            schema={"game_id": pl.Utf8, "player_id": pl.Utf8}
        ),
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_datasets.py",
            "--league",
            "nfl",
            "--seasons",
            "2025",
            "--raw-dir",
            str(raw_dir),
            "--processed-dir",
            str(processed_dir),
            "--from-cache-only",
        ],
    )

    build_datasets.main()

    matchup_out = processed_dir / "nfl_matchup_features.parquet"
    player_out = processed_dir / "nfl_player_features.parquet"
    manifest_path = processed_dir / "nfl_dataset_manifest.json"

    assert matchup_out.is_file()
    assert not player_out.exists()
    assert manifest_path.is_file()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["from_cache_only"] is True
    assert manifest["sources"]["schedules"] == str(sched_path)
    assert manifest["sources"]["player_boxscore"] == str(box_path)
    assert manifest["sources"]["pbp"] == str(pbp_path)
    assert manifest["sources"]["snap_counts"] is None
    assert manifest["outputs"]["matchup_features"] == str(matchup_out)
    assert manifest["outputs"]["player_features"] is None
    assert manifest["row_counts"] == {"matchup_features": 1, "player_features": 0}
    assert any("player_features was empty" in w for w in manifest["warnings"])