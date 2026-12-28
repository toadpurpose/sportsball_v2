from __future__ import annotations

import os
from pathlib import Path

import polars as pl
import pytest

from config.schema_maps import (
    NBA_PLAYER_BOX_ALIASES,
    NBA_SCHEDULE_ALIASES,
    normalize_with_aliases,
)


def test_nba_schedule_alias_precedence_and_normalization() -> None:
    raw = pl.DataFrame(
        {
            "event_id": ["401584701"],
            "game_id": ["nba_canonical_01"],  # should win over event_id
            "date": ["2024-11-01T00:00Z"],
            "home_team_abbrev": ["BOS"],
            "away_team_abbrev": ["NYK"],
        }
    )

    out = normalize_with_aliases(
        raw,
        aliases=NBA_SCHEDULE_ALIASES,
        required=("game_id", "game_date_utc", "home_team", "away_team"),
    )

    assert out["game_id"].to_list() == ["nba_canonical_01"]
    assert out["game_date_utc"].to_list() == ["2024-11-01T00:00Z"]
    assert out["home_team"].to_list() == ["BOS"]
    assert out["away_team"].to_list() == ["NYK"]


def test_nba_player_box_missing_required_raises_key_error() -> None:
    raw = pl.DataFrame(
        {
            "game_id": ["g1"],
            "athlete_id": ["p1"],
            "team_abbreviation": ["DAL"],
            "pts": [28.0],
            # intentionally missing minutes/mp alias
        }
    )

    with pytest.raises(KeyError, match="minutes"):
        normalize_with_aliases(
            raw,
            aliases=NBA_PLAYER_BOX_ALIASES,
            required=("game_id", "player_id", "team_abbr", "minutes", "points"),
        )


@pytest.mark.integration
def test_saved_nba_schema_dump_matches_aliases() -> None:
    if os.getenv("RUN_SDV_SCHEMA_CHECK") != "1":
        pytest.skip("Set RUN_SDV_SCHEMA_CHECK=1 after running inspect_nba_schema.py")

    dump_path = Path("data/interim/nba_schema_2024.json")
    assert dump_path.exists(), "Run scripts/inspect_nba_schema.py first"

    import json

    payload = json.loads(dump_path.read_text(encoding="utf-8"))
    sched_cols = {c["col"] for c in payload["schedule"]["columns"]}
    player_cols = {c["col"] for c in payload["player_boxscore"]["columns"]}

    # Build a 0-row schema frame to verify alias resolution without touching live rows
    sched_probe = pl.DataFrame({c: pl.Series([], dtype=pl.Utf8) for c in sched_cols})
    player_probe = pl.DataFrame({c: pl.Series([], dtype=pl.Utf8) for c in player_cols})

    normalize_with_aliases(
        sched_probe,
        aliases=NBA_SCHEDULE_ALIASES,
        required=("game_id", "game_date_utc", "home_team", "away_team"),
    )
    normalize_with_aliases(
        player_probe,
        aliases=NBA_PLAYER_BOX_ALIASES,
        required=("game_id", "player_id", "team_abbr", "minutes", "points"),
    )