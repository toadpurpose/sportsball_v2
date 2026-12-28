from __future__ import annotations

import json
import os
from pathlib import Path

import polars as pl
import pytest

from config.schema_maps import normalize_with_aliases, NFL_SCHEDULE_ALIASES, NFL_PLAYER_STATS_ALIASES




def test_nfl_schedule_alias_precedence() -> None:
    raw = pl.DataFrame(
        {
            "event_id": ["2024_01_KC_BAL"],
            "game_id": ["nfl_canonical_01"],
            "gameday": ["2024-09-05"],
            "home_abbr": ["KC"],
            "away_abbr": ["BAL"],
        }
    )

    out = normalize_with_aliases(
        raw,
        aliases=NFL_SCHEDULE_ALIASES,
        required=("game_id", "game_date_utc", "home_team", "away_team"),
    )

    assert out["game_id"].to_list() == ["nfl_canonical_01"]
    assert out["game_date_utc"].to_list() == ["2024-09-05"]
    assert out["home_team"].to_list() == ["KC"]
    assert out["away_team"].to_list() == ["BAL"]


def test_nfl_player_stats_missing_required_raises() -> None:
    raw = pl.DataFrame(
        {
            "game_id": ["g1"],
            "gsis_id": ["00-0033873"],
            "recent_team": ["BUF"],
            # intentionally missing targets/tgt alias
        }
    )

    with pytest.raises(KeyError, match="targets"):
        normalize_with_aliases(
            raw,
            aliases=NFL_PLAYER_STATS_ALIASES,
            required=("game_id", "player_id", "team_abbr", "targets"),
        )


@pytest.mark.integration
def test_saved_nfl_schema_dump_matches_aliases() -> None:
    if os.getenv("RUN_SDV_SCHEMA_CHECK") != "1":
        pytest.skip("Set RUN_SDV_SCHEMA_CHECK=1 after saving data/interim/nfl_schema_2024.json")

    dump_path = Path("data/interim/nfl_schema_2024.json")
    assert dump_path.exists(), "Save an NFL schema dump first"

    payload = json.loads(dump_path.read_text(encoding="utf-8"))
    sched_cols = {c["col"] for c in payload["schedules"]["columns"]}
    player_cols = {c["col"] for c in payload["player_boxscore"]["columns"]}

    sched_probe = pl.DataFrame({c: pl.Series([], dtype=pl.Utf8) for c in sched_cols})
    player_probe = pl.DataFrame({c: pl.Series([], dtype=pl.Utf8) for c in player_cols})

    normalize_with_aliases(
        sched_probe,
        aliases=NFL_SCHEDULE_ALIASES,
        required=("game_id", "game_date_utc", "home_team", "away_team"),
    )
    normalize_with_aliases(
        player_probe,
        aliases=NFL_PLAYER_STATS_ALIASES,
        required=("game_id", "player_id", "team_abbr"),
    )