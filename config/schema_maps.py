from __future__ import annotations

from typing import Iterable

import polars as pl

GAME_KEYS = ("league", "season", "game_id", "game_date_utc")
TEAM_KEYS = (*GAME_KEYS, "team_id", "team_abbr", "is_home")
PLAYER_KEYS = (*GAME_KEYS, "team_id", "player_id", "player_name")

REQUIRED_SNAPSHOT_COLS = ("pulled_at_utc", "event_cutoff_utc", "source_loader")

NFL_TARGETS = {
    "matchup": ("home_points", "away_points", "margin", "total_points", "home_win"),
    "player": ("passing_yards", "rushing_yards", "receiving_yards", "receptions", "targets"),
}

NFL_SCHEDULE_ALIASES: dict[str, list[str]] = {
    "game_id": ["game_id", "id", "event_id"],
    "game_date_utc": ["game_date_utc", "gameday", "start_time_utc", "date"],
    "home_team": ["home_team", "home_abbr", "home_team_abbrev"],
    "away_team": ["away_team", "away_abbr", "away_team_abbrev"],
}

NFL_PLAYER_STATS_ALIASES: dict[str, list[str]] = {
    "game_id": ["game_id", "event_id", "id"],
    "player_id": ["player_id", "gsis_id", "athlete_id"],
    "team_abbr": ["team_abbr", "recent_team", "team"],
    "targets": ["targets", "tgt"],
    "receptions": ["receptions", "rec"],
    "passing_yards": ["passing_yards", "pass_yds"],
    "rushing_yards": ["rushing_yards", "rush_yds"],
}





NBA_TARGETS = {
    "matchup": ("team_score", "opp_score", "margin", "total_points", "team_win"),
    "player": ("minutes", "points", "rebounds", "assists", "pra"),
}

NBA_SEASON_TYPE_MAP = {
    "1": "preseason",
    "2": "regular",
    "3": "postseason",
    "4": "offseason",
}


NBA_SCHEDULE_ALIASES: dict[str, list[str]] = {
    "game_id": ["game_id", "id", "event_id"],
    "game_date_utc": ["game_date_utc", "date", "start_date", "game_date"],
    "home_team": ["home_team", "home_abbr", "home_team_abbrev", "home_short_display_name"],
    "away_team": ["away_team", "away_abbr", "away_team_abbrev", "away_short_display_name"],
}

NBA_PLAYER_BOX_ALIASES: dict[str, list[str]] = {
    "game_id": ["game_id", "id", "event_id"],
    "player_id": ["player_id", "athlete_id", "id"],
    "team_abbr": ["team_abbr", "team_abbreviation", "team_short_display_name", "team"],
    "minutes": ["minutes", "min", "mins", "mp"],
    "points": ["points", "pts"],
    "rebounds": ["rebounds", "reb", "tot_reb"],
    "assists": ["assists", "ast"],
}


def normalize_with_aliases(
    df: pl.DataFrame,
    aliases: dict[str, list[str]],
    required: Iterable[str],
) -> pl.DataFrame:
    present = set(df.columns)
    exprs: list[pl.Expr] = []
    resolved: dict[str, str] = {}

    for canonical, candidates in aliases.items():
        match = next((c for c in candidates if c in present), None)
        if match is not None:
            resolved[canonical] = match
            if match != canonical:
                exprs.append(pl.col(match).alias(canonical))

    missing = [col for col in required if col not in resolved and col not in present]
    if missing:
        raise KeyError(
            f"Missing required canonical columns: {missing}. Available={sorted(present)}"
        )

    return df.with_columns(exprs) if exprs else df