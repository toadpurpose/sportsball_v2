from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import polars as pl
import pytest

from ingest.cache_helper import CachePolicy, load_with_snapshot_cache


@dataclass
class _FakeLoader:
    calls: int = 0
    rows_per_call: int = 2

    def __call__(self, *, seasons: list[int]) -> pl.DataFrame:
        self.calls += 1
        return pl.DataFrame(
            {
                "game_id": [f"nba_{seasons[0]}_{self.calls}_{i}" for i in range(self.rows_per_call)],
                "season": [seasons[0]] * self.rows_per_call,
                "home_pts": [100 + self.calls + i for i in range(self.rows_per_call)],
            }
        )


def _rewrite_pulled_at(meta_path: Path, pulled_at: datetime) -> None:
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    payload["pulled_at_utc"] = pulled_at.isoformat()
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_nba_snapshot_cache_hit_within_ttl(tmp_path: Path) -> None:
    loader = _FakeLoader()
    policy = CachePolicy(
        league="nba",
        cache_mode="filesystem",
        ttl_seconds=3600,
        raw_root=tmp_path / "raw",
        force_refresh=False,
    )
    cutoff = datetime(2026, 12, 21, 18, 0, tzinfo=timezone.utc)

    first_df, snap_path, first_hit = load_with_snapshot_cache(
        league="nba",
        dataset="schedules",
        loader_fn=loader,
        seasons=[2026],
        event_cutoff_utc=cutoff,
        policy=policy,
    )
    second_df, second_path, second_hit = load_with_snapshot_cache(
        league="nba",
        dataset="schedules",
        loader_fn=loader,
        seasons=[2026],
        event_cutoff_utc=cutoff,
        policy=policy,
    )

    assert first_hit is False
    assert second_hit is True
    assert loader.calls == 1
    assert snap_path == second_path
    assert snap_path.exists()
    assert snap_path.with_suffix(".meta.json").exists()
    assert {"pulled_at_utc", "event_cutoff_utc"} <= set(first_df.columns)
    assert first_df["game_id"].to_list() == second_df["game_id"].to_list()


def test_nba_snapshot_cache_expires_after_ttl(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loader = _FakeLoader()
    raw_root = tmp_path / "raw"
    policy = CachePolicy(
        league="nba",
        cache_mode="filesystem",
        ttl_seconds=60,
        raw_root=raw_root,
    )

    t0 = datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc)

    class _FixedNow:
        current = t0

        @classmethod
        def now(cls, tz=None):
            return cls.current if tz is None else cls.current.astimezone(tz)

    monkeypatch.setattr("ingest.cache_helper.datetime", _FixedNow)

    df_v1, snap_path, hit_v1 = load_with_snapshot_cache(
        league="nba",
        dataset="schedules",
        loader_fn=loader,
        seasons=[2026],
        policy=policy,
    )
    assert hit_v1 is False
    assert loader.calls == 1

    # Advance past TTL (60s) and backdate the sidecar metadata timestamp
    meta_path = snap_path.parent / f"{snap_path.stem}.meta.json"
    _FixedNow.current = t0 + timedelta(seconds=120)
    _rewrite_pulled_at(meta_path, t0)

    df_v2, snap_path_v2, hit_v2 = load_with_snapshot_cache(
        league="nba",
        dataset="schedules",
        loader_fn=loader,
        seasons=[2026],
        policy=policy,
    )

    assert hit_v2 is False
    assert loader.calls == 2
    assert snap_path_v2 == snap_path
    assert df_v1["game_id"].to_list() != df_v2["game_id"].to_list()


def test_nba_snapshot_force_refresh_bypasses_valid_cache(tmp_path: Path) -> None:
    loader = _FakeLoader()
    raw_root = tmp_path / "raw"

    cached_policy = CachePolicy(
        league="nba",
        cache_mode="filesystem",
        ttl_seconds=86_400,
        raw_root=raw_root,
        force_refresh=False,
    )
    refresh_policy = CachePolicy(
        league="nba",
        cache_mode="filesystem",
        ttl_seconds=86_400,
        raw_root=raw_root,
        force_refresh=True,
    )

    df_initial, _, hit_initial = load_with_snapshot_cache(
        league="nba",
        dataset="player_boxscore",
        loader_fn=loader,
        seasons=[2026],
        policy=cached_policy,
    )
    df_refreshed, _, hit_refreshed = load_with_snapshot_cache(
        league="nba",
        dataset="player_boxscore",
        loader_fn=loader,
        seasons=[2026],
        policy=refresh_policy,
    )

    assert hit_initial is False
    assert hit_refreshed is False
    assert loader.calls == 2
    assert df_initial["game_id"].to_list() != df_refreshed["game_id"].to_list()