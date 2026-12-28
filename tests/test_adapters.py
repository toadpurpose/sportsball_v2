from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from ingest.adapters import (
    load_nba_player_boxscore,
    load_nba_schedules,
    load_nfl_player_boxscore,
    load_nfl_schedules,
)
from ingest.cache_helper import CachePolicy


@dataclass
class _StubLoader:
    frames: list[pl.DataFrame]
    calls: int = 0
    seen_kwargs: list[dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        if self.seen_kwargs is None:
            self.seen_kwargs = []

    def __call__(self, **kwargs: Any) -> pl.DataFrame:
        idx = min(self.calls, len(self.frames) - 1)
        self.calls += 1
        assert self.seen_kwargs is not None
        self.seen_kwargs.append(kwargs)
        return self.frames[idx]


def _make_policy(tmp_path: Path, league: str, *, force_refresh: bool = False) -> CachePolicy:
    return CachePolicy(
        league=league,
        cache_mode="filesystem",
        ttl_seconds=3600,
        raw_root=tmp_path / "raw",
        force_refresh=force_refresh,
    )


def test_nfl_schedules_alias_normalization_utc_casting_and_cache_hit(tmp_path: Path) -> None:
    raw_frame = pl.DataFrame(
        {
            "event_id": ["2024_01_KC_BAL", "2024_01_KC_BAL"],
            "game_id": ["nfl_2024_01_kc_bal", "nfl_2024_01_kc_bal"],
            "gameday": ["2024-09-06T00:20:00Z", "2024-09-06T00:20:00Z"],
            "home_abbr": ["KC", "KC"],
            "away_abbr": ["BAL", "BAL"],
        }
    )
    loader = _StubLoader(frames=[raw_frame])
    policy = _make_policy(tmp_path, "nfl")
    cutoff = datetime(2024, 9, 5, 22, 0, tzinfo=timezone.utc)

    first_df, first_path, first_hit = load_nfl_schedules(
        [2024],
        policy=policy,
        event_cutoff_utc=cutoff,
        loader_override=loader,
    )
    second_df, second_path, second_hit = load_nfl_schedules(
        [2024],
        policy=policy,
        event_cutoff_utc=cutoff,
        loader_override=loader,
    )

    assert first_hit is False
    assert second_hit is True
    assert loader.calls == 1
    assert first_path == second_path
    assert first_path.exists()

    # Alias precedence + deduplication on game_id
    assert first_df.height == 1
    assert first_df["game_id"].to_list() == ["nfl_2024_01_kc_bal"]
    assert first_df["home_team"].to_list() == ["KC"]
    assert first_df["away_team"].to_list() == ["BAL"]

    # Explicit UTC datetime coercion
    ts_dtype = first_df["game_date_utc"].dtype
    assert isinstance(ts_dtype, pl.Datetime)
    assert ts_dtype.time_zone == "UTC"
    assert first_df["game_date_utc"].to_list() == [datetime(2024, 9, 6, 0, 20, tzinfo=timezone.utc)]
    assert second_df["game_id"].to_list() == ["nfl_2024_01_kc_bal"]


def test_nba_schedules_alias_normalization_and_cache_hit(tmp_path: Path) -> None:
    raw_frame = pl.DataFrame(
        {
            "event_id": ["401584701"],
            "date": ["2024-11-02T00:00:00+00:00"],
            "home_team_abbrev": ["BOS"],
            "away_team_abbrev": ["NYK"],
        }
    )
    loader = _StubLoader(frames=[raw_frame])
    policy = _make_policy(tmp_path, "nba")

    df_1, path_1, hit_1 = load_nba_schedules([2024], policy=policy, loader_override=loader)
    df_2, path_2, hit_2 = load_nba_schedules([2024], policy=policy, loader_override=loader)

    assert hit_1 is False
    assert hit_2 is True
    assert loader.calls == 1
    assert path_1 == path_2
    assert df_1["game_id"].to_list() == ["401584701"]
    assert df_1["home_team"].to_list() == ["BOS"]
    assert df_1["away_team"].to_list() == ["NYK"]
    assert isinstance(df_1["game_date_utc"].dtype, pl.Datetime)
    assert df_1["game_date_utc"].dtype.time_zone == "UTC"
    assert df_2.height == 1


def test_nfl_player_boxscore_deduplicates_keeping_newest_pull(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t0 = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(minutes=15)

    class _FixedNow:
        current = t0

        @classmethod
        def now(cls, tz=None):
            return cls.current if tz is None else cls.current.astimezone(tz)

    monkeypatch.setattr("ingest.cache_helper.datetime", _FixedNow)

    frame_v1 = pl.DataFrame(
        {
            "event_id": ["g1"],
            "gsis_id": ["00-0033873"],
            "recent_team": ["BUF"],
            "tgt": [7],
        }
    )
    frame_v2 = pl.DataFrame(
        {
            "event_id": ["g1"],
            "gsis_id": ["00-0033873"],
            "recent_team": ["BUF"],
            "tgt": [11],
        }
    )
    loader = _StubLoader(frames=[frame_v1, frame_v2])

    df_v1, _, hit_v1 = load_nfl_player_boxscore(
        [2026],
        policy=_make_policy(tmp_path, "nfl", force_refresh=False),
        loader_override=loader,
    )
    assert hit_v1 is False
    assert df_v1["targets"].to_list() == [7]

    _FixedNow.current = t1
    df_v2, _, hit_v2 = load_nfl_player_boxscore(
        [2026],
        policy=_make_policy(tmp_path, "nfl", force_refresh=True),
        loader_override=loader,
    )
    assert hit_v2 is False
    assert loader.calls == 2
    assert df_v2.height == 1
    assert df_v2["player_id"].to_list() == ["00-0033873"]
    assert df_v2["team_abbr"].to_list() == ["BUF"]
    assert df_v2["targets"].to_list() == [11]


def test_nba_player_boxscore_alias_normalization_and_dedup(tmp_path: Path) -> None:
    raw_frame = pl.DataFrame(
        {
            "id": ["nba_g1", "nba_g1"],
            "athlete_id": ["p_tatum", "p_tatum"],
            "team_abbreviation": ["BOS", "BOS"],
            "mp": ["36", "36"],
            "pts": [31, 31],
        }
    )
    loader = _StubLoader(frames=[raw_frame])

    df, path, hit = load_nba_player_boxscore(
        [2025],
        policy=_make_policy(tmp_path, "nba"),
        loader_override=loader,
    )

    assert hit is False
    assert path.exists()
    assert df.height == 1
    assert df["game_id"].to_list() == ["nba_g1"]
    assert df["player_id"].to_list() == ["p_tatum"]
    assert df["team_abbr"].to_list() == ["BOS"]
    assert df["minutes"].to_list() == ["36"]
    assert df["points"].to_list() == [31]