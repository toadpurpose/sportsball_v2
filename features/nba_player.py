from __future__ import annotations

from typing import Sequence

import polars as pl

from features.common import add_shifted_rolling_means


def _coalesce_col(df: pl.DataFrame, candidates: Sequence[str], alias: str) -> pl.Expr:
    present = [pl.col(c) for c in candidates if c in df.columns]
    if not present:
        raise KeyError(f"None of expected columns {list(candidates)} found for '{alias}'")
    return pl.coalesce(present).alias(alias)


def _parse_minutes_expr(col_name: str) -> pl.Expr:
    """Handle numeric minutes or 'MM:SS' strings from box-score feeds."""
    raw = pl.col(col_name).cast(pl.Utf8).str.strip_chars()
    as_float = raw.cast(pl.Float64, strict=False)
    parts = raw.str.split(":")
    mins = parts.list.get(0).cast(pl.Float64, strict=False)
    secs = parts.list.get(1).cast(pl.Float64, strict=False).truediv(60.0)
    from_clock = pl.when(mins.is_not_null()).then(mins + secs.fill_null(0.0)).otherwise(None)
    return as_float.fill_null(from_clock).fill_null(0.0)


def normalize_nba_player_games(player_boxscore: pl.DataFrame) -> pl.DataFrame:
    """Normalize player box-score rows to (game_id, team_key, player_id) with rate stats."""
    game_id_expr = _coalesce_col(player_boxscore, ("game_id", "id"), "game_id").cast(pl.Utf8)
    team_expr = _coalesce_col(
        player_boxscore, ("team_abbreviation", "team_abbrev", "team_id"), "team_key"
    ).cast(pl.Utf8)
    player_id_expr = _coalesce_col(
        player_boxscore, ("athlete_id", "player_id", "id"), "player_id"
    ).cast(pl.Utf8)
    player_name_expr = (
        _coalesce_col(player_boxscore, ("athlete_display_name", "player_name", "name"), "player_name").cast(pl.Utf8)
        if any(c in player_boxscore.columns for c in ("athlete_display_name", "player_name", "name"))
        else pl.col("player_id")
    )

    date_candidates = [c for c in ("game_date", "date", "start_date") if c in player_boxscore.columns]
    date_expr = (
        pl.coalesce([pl.col(c).cast(pl.Utf8) for c in date_candidates])
        .str.to_datetime(strict=False)
        .alias("game_date_utc")
        if date_candidates
        else pl.lit(None, dtype=pl.Datetime).alias("game_date_utc")
    )

    min_candidates = [c for c in ("minutes", "min", "mp") if c in player_boxscore.columns]
    minutes_expr = (
        _parse_minutes_expr(min_candidates[0]).alias("minutes")
        if min_candidates
        else pl.lit(0.0).alias("minutes")
    )

    def _num(candidates: Sequence[str], alias: str, default: float = 0.0) -> pl.Expr:
        present = [c for c in candidates if c in player_boxscore.columns]
        if not present:
            return pl.lit(default).alias(alias)
        return pl.col(present[0]).cast(pl.Float64, strict=False).fill_null(default).alias(alias)

    df = (
        player_boxscore.with_columns(
            game_id_expr,
            team_expr,
            player_id_expr,
            player_name_expr,
            date_expr,
            minutes_expr,
            _num(("points", "pts"), "points"),
            _num(("rebounds", "total_rebounds", "reb"), "rebounds"),
            _num(("assists", "ast"), "assists"),
            _num(("field_goals_attempted", "fga"), "fga"),
            _num(("three_point_field_goals_attempted", "fg3a", "tpa"), "fg3a"),
            _num(("free_throws_attempted", "fta"), "fta"),
            _num(("turnovers", "tov"), "turnovers"),
        )
        .with_columns(
            (pl.col("minutes") > 0).cast(pl.Int8).alias("played_flag"),
            (pl.col("points") + pl.col("rebounds") + pl.col("assists")).alias("pra"),
            (pl.col("fga") + 0.44 * pl.col("fta") + pl.col("turnovers")).alias("usage_events"),
        )
        .with_columns(
            (pl.col("points") / pl.col("minutes").clip(lower_bound=1.0)).alias("pts_per_min"),
            (pl.col("rebounds") / pl.col("minutes").clip(lower_bound=1.0)).alias("reb_per_min"),
            (pl.col("assists") / pl.col("minutes").clip(lower_bound=1.0)).alias("ast_per_min"),
            (pl.col("usage_events") / pl.col("minutes").clip(lower_bound=1.0)).alias("usage_proxy_per_min"),
        )
        .unique(subset=["game_id", "team_key", "player_id"], keep="last")
    )

    return df.select(
        pl.lit("nba").alias("league"),
        "game_id",
        "game_date_utc",
        "team_key",
        "player_id",
        "player_name",
        "played_flag",
        "minutes",
        "points",
        "rebounds",
        "assists",
        "pra",
        "fga",
        "fg3a",
        "fta",
        "pts_per_min",
        "reb_per_min",
        "ast_per_min",
        "usage_proxy_per_min",
    )


def build_nba_player_features(
    player_boxscore: pl.DataFrame,
    matchup_features: pl.DataFrame | None = None,
    windows: Sequence[int] = (5, 10),
) -> pl.DataFrame:
    """Build leak-free pre-game player priors and join opponent defensive context."""
    games = normalize_nba_player_games(player_boxscore)

    # Fill missing game_date_utc from matchup spine if box scores omit timestamps
    if matchup_features is not None and matchup_features.height > 0:
        spine = (
            matchup_features.select("game_id", "team_key", "opp_key", "game_date_utc")
            .unique(subset=["game_id", "team_key"], keep="first")
            .rename({"game_date_utc": "spine_game_date_utc"})
        )
        games = games.join(spine, on=["game_id", "team_key"], how="left").with_columns(
            pl.coalesce(["game_date_utc", "spine_game_date_utc"]).alias("game_date_utc")
        ).drop("spine_game_date_utc")

    rate_cols = [
        "minutes",
        "played_flag",
        "pts_per_min",
        "reb_per_min",
        "ast_per_min",
        "usage_proxy_per_min",
        "fga",
        "fg3a",
    ]

    rolled = add_shifted_rolling_means(
        games,
        group_cols=["player_id"],
        order_col="game_date_utc",
        value_cols=rate_cols,
        windows=windows,
    )

    # Compute conditional per-minute rates over active games only (minutes > 0 prior)
    active_prior = rolled.filter(pl.col("minutes") > 0).sort(["player_id", "game_date_utc"])
    active_prior = active_prior.with_columns(
        pl.col("pts_per_min").shift(1).over("player_id").rolling_mean(window_size=10, min_samples=1)
        .over("player_id").alias("active_pts_per_min_roll10"),
        pl.col("usage_proxy_per_min").shift(1).over("player_id").rolling_mean(window_size=10, min_samples=1)
        .over("player_id").alias("active_usage_proxy_roll10"),
    ).select("game_id", "player_id", "active_pts_per_min_roll10", "active_usage_proxy_roll10")

    out = rolled.join(active_prior, on=["game_id", "player_id"], how="left")

    if matchup_features is not None and matchup_features.height > 0:
        opp_def_cols = [
            c for c in (
                "opp_key",
                "is_home",
                "rest_days",
                "opp_rest_days",
                "expected_pace_roll5",
                "opp_drtg_est_roll5_mean",
                "opp_drtg_est_prior_season_mean",
                "opp_points_against_roll5_mean",
            )
            if c in matchup_features.columns
        ]
        opp_ctx = matchup_features.select("game_id", "team_key", *opp_def_cols).unique(
            subset=["game_id", "team_key"], keep="first"
        )
        out = out.join(opp_ctx, on=["game_id", "team_key"], how="left")

    return out