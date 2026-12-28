from __future__ import annotations

import polars as pl

from features.common import add_shifted_rolling_means, compute_rest_days
from typing import Sequence


def build_team_game_pbp_summary(pbp: pl.DataFrame) -> pl.DataFrame:
    """Aggregate play-by-play to (game_id, team_abbr) offensive efficiency."""
    required = {"game_id", "posteam", "epa"}
    missing = required - set(pbp.columns)
    if missing:
        raise ValueError(f"PBP DataFrame missing required columns: {sorted(missing)}")

    play_type_expr = (
        pl.col("play_type").is_in(["pass", "run"])
        if "play_type" in pbp.columns
        else pl.lit(False)
    )
    rush_expr = pl.col("rush").eq(1) if "rush" in pbp.columns else pl.lit(False)
    pass_expr = pl.col("pass").eq(1) if "pass" in pbp.columns else pl.lit(False)

    int_expr = (
        pl.col("interception").fill_null(0).sum().alias("ints_thrown")
        if "interception" in pbp.columns
        else pl.lit(0).alias("ints_thrown")
    )
    fumble_expr = (
        pl.col("fumble_lost").fill_null(0).sum().alias("fumbles_lost")
        if "fumble_lost" in pbp.columns
        else pl.lit(0).alias("fumbles_lost")
    )

    plays = pbp.filter(
        pl.col("posteam").is_not_null()
        & pl.col("epa").is_not_null()
        & (play_type_expr | rush_expr | pass_expr)
    )

    return (
        plays.group_by(["game_id", "posteam"])
        .agg(
            pl.len().alias("plays"),
            pl.col("epa").mean().alias("epa_per_play"),
            (pl.col("epa") > 0).mean().alias("success_rate"),
            int_expr,
            fumble_expr,
        )
        .rename({"posteam": "team_abbr"})
    )


def schedules_to_team_games(schedules: pl.DataFrame) -> pl.DataFrame:
    """Expand each NFL game into two team-game rows (home and away) with opponent IDs."""
    base = schedules.with_columns(
        pl.col("gameday").cast(pl.Utf8).str.to_datetime(strict=False).alias("game_date_utc"),
        (pl.col("home_score") - pl.col("away_score")).alias("home_margin"),
        (pl.col("home_score") + pl.col("away_score")).alias("total_points"),
    )

    home = base.select(
        pl.lit("nfl").alias("league"),
        pl.col("season"),
        pl.col("week"),
        pl.col("game_id"),
        pl.col("game_date_utc"),
        pl.col("home_team").alias("team_abbr"),
        pl.col("away_team").alias("opp_abbr"),
        pl.lit(True).alias("is_home"),
        pl.col("home_score").alias("points_for"),
        pl.col("away_score").alias("points_against"),
        pl.col("home_margin").alias("margin"),
        pl.col("total_points"),
        (pl.col("home_margin") > 0).cast(pl.Int8).alias("team_win"),
        pl.col("spread_line"),
        pl.col("total_line"),
        pl.col("roof"),
        pl.col("surface"),
    )

    away = base.select(
        pl.lit("nfl").alias("league"),
        pl.col("season"),
        pl.col("week"),
        pl.col("game_id"),
        pl.col("game_date_utc"),
        pl.col("away_team").alias("team_abbr"),
        pl.col("home_team").alias("opp_abbr"),
        pl.lit(False).alias("is_home"),
        pl.col("away_score").alias("points_for"),
        pl.col("home_score").alias("points_against"),
        (-pl.col("home_margin")).alias("margin"),
        pl.col("total_points"),
        (pl.col("home_margin") < 0).cast(pl.Int8).alias("team_win"),
        (-pl.col("spread_line")).alias("spread_line"),
        pl.col("total_line"),
        pl.col("roof"),
        pl.col("surface"),
    )

    return pl.concat([home, away], how="vertical_relaxed")


def build_nfl_matchup_features(
    schedules: pl.DataFrame,
    pbp: pl.DataFrame,
    windows: Sequence[int] = (3, 6),
) -> pl.DataFrame:
    """Return leak-free pre-game team matchup features joined with opponent priors."""
    team_games = schedules_to_team_games(schedules)
    pbp_summary = build_team_game_pbp_summary(pbp)

    joined = (
        team_games.join(pbp_summary, on=["game_id", "team_abbr"], how="left")
        .with_columns(
            (pl.col("ints_thrown").fill_null(0) + pl.col("fumbles_lost").fill_null(0)).alias("turnovers_lost")
        )
    )
    joined = compute_rest_days(joined, team_col="team_abbr", game_time_col="game_date_utc")

    rolling = add_shifted_rolling_means(
        joined,
        group_cols=["team_abbr"],
        order_col="game_date_utc",
        value_cols=["points_for", "points_against", "epa_per_play", "success_rate", "turnovers_lost"],
        windows=windows,
    )

    feature_cols = [
        c for c in rolling.columns
        if c.endswith("_mean") and ("_prior_" in c or "_roll" in c)
    ]

    opp_features = rolling.select(
        "game_id",
        pl.col("team_abbr").alias("opp_abbr"),
        *[pl.col(c).alias(f"opp_{c}") for c in feature_cols],
    )

    return rolling.join(opp_features, on=["game_id", "opp_abbr"], how="left").with_columns(
        (pl.col("epa_per_play_roll3_mean") - pl.col("opp_epa_per_play_roll3_mean")).alias(
            "diff_epa_roll3"
        ),
        (pl.col("success_rate_roll3_mean") - pl.col("opp_success_rate_roll3_mean")).alias(
            "diff_sr_roll3"
        ),
    )