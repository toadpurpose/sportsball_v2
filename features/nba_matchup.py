from __future__ import annotations

from typing import Sequence

import polars as pl

from features.common import add_shifted_rolling_means, compute_rest_days


def _coalesce_col(df: pl.DataFrame, candidates: Sequence[str], alias: str) -> pl.Expr:
    present = [pl.col(c) for c in candidates if c in df.columns]
    if not present:
        raise KeyError(f"None of expected columns {list(candidates)} found for '{alias}'")
    return pl.coalesce(present).alias(alias)


def normalize_nba_team_games(
    schedule: pl.DataFrame,
    team_boxscore: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Expand NBA games into two team-game rows (home/away) with optional box-score stats."""
    game_id_expr = _coalesce_col(schedule, ("game_id", "id"), "game_id")
    date_expr = _coalesce_col(schedule, ("date", "game_date", "start_date"), "game_date_raw")
    home_team_expr = _coalesce_col(
        schedule, ("home_abbreviation", "home_team_abbrev", "home_team_id", "home_id"), "home_team"
    )
    away_team_expr = _coalesce_col(
        schedule, ("away_abbreviation", "away_team_abbrev", "away_team_id", "away_id"), "away_team"
    )
    home_score_expr = _coalesce_col(
        schedule, ("home_score", "home_points"), "home_score"
    ).cast(pl.Float64)
    away_score_expr = _coalesce_col(
        schedule, ("away_score", "away_points"), "away_score"
    ).cast(pl.Float64)

    base = schedule.with_columns(
        game_id_expr.cast(pl.Utf8),
        date_expr.cast(pl.Utf8).str.to_datetime(strict=False).alias("game_date_utc"),
        home_team_expr.cast(pl.Utf8),
        away_team_expr.cast(pl.Utf8),
        home_score_expr,
        away_score_expr,
    )

    season_expr = (
        pl.col("season").cast(pl.Int64)
        if "season" in base.columns
        else pl.col("game_date_utc").dt.year().alias("season")
    )

    home_rows = base.select(
        pl.lit("nba").alias("league"),
        season_expr.alias("season"),
        pl.col("game_id"),
        pl.col("game_date_utc"),
        pl.col("home_team").alias("team_key"),
        pl.col("away_team").alias("opp_key"),
        pl.lit(True).alias("is_home"),
        pl.col("home_score").alias("points_for"),
        pl.col("away_score").alias("points_against"),
        (pl.col("home_score") - pl.col("away_score")).alias("margin"),
        (pl.col("home_score") + pl.col("away_score")).alias("total_points"),
        (pl.col("home_score") > pl.col("away_score")).cast(pl.Int8).alias("team_win"),
    )

    away_rows = base.select(
        pl.lit("nba").alias("league"),
        season_expr.alias("season"),
        pl.col("game_id"),
        pl.col("game_date_utc"),
        pl.col("away_team").alias("team_key"),
        pl.col("home_team").alias("opp_key"),
        pl.lit(False).alias("is_home"),
        pl.col("away_score").alias("points_for"),
        pl.col("home_score").alias("points_against"),
        (pl.col("away_score") - pl.col("home_score")).alias("margin"),
        (pl.col("home_score") + pl.col("away_score")).alias("total_points"),
        (pl.col("away_score") > pl.col("home_score")).cast(pl.Int8).alias("team_win"),
    )

    team_games = pl.concat([home_rows, away_rows], how="vertical_relaxed")

    if team_boxscore is not None and team_boxscore.height > 0:
        box = team_boxscore.with_columns(
            _coalesce_col(team_boxscore, ("game_id", "id"), "game_id").cast(pl.Utf8),
            _coalesce_col(
                team_boxscore, ("team_abbreviation", "team_abbrev", "team_id"), "team_key"
            ).cast(pl.Utf8),
        )
        optional_metrics = [
            ("field_goal_pct", ("field_goal_pct", "fg_pct")),
            ("three_pt_pct", ("three_point_field_goal_pct", "fg3_pct")),
            ("turnovers", ("turnovers", "total_turnovers", "tov")),
            ("rebounds", ("total_rebounds", "rebounds", "reb")),
            ("possessions_est", ("possessions",)),
        ]
        select_exprs = [pl.col("game_id"), pl.col("team_key")]
        for out_name, src_cols in optional_metrics:
            present = [c for c in src_cols if c in box.columns]
            if present:
                select_exprs.append(pl.col(present[0]).cast(pl.Float64).alias(out_name))

        if len(select_exprs) > 2:
            box_slim = box.select(select_exprs).unique(subset=["game_id", "team_key"], keep="last")
            team_games = team_games.join(box_slim, on=["game_id", "team_key"], how="left")

    # Approximate pace from combined points if possessions aren't directly provided
    if "possessions_est" not in team_games.columns:
        team_games = team_games.with_columns(
            (pl.col("total_points") * 0.48).alias("possessions_est")
        )

    return team_games.with_columns(
        (pl.col("points_for") / pl.col("possessions_est").clip(lower_bound=1.0) * 100.0).alias("ortg_est"),
        (pl.col("points_against") / pl.col("possessions_est").clip(lower_bound=1.0) * 100.0).alias("drtg_est"),
    ).with_columns(
        (pl.col("ortg_est") - pl.col("drtg_est")).alias("net_rtg_est")
    )


def build_nba_matchup_features(
    schedule: pl.DataFrame,
    team_boxscore: pl.DataFrame | None = None,
    windows: Sequence[int] = (5, 10),
) -> pl.DataFrame:
    """Return leak-free pre-game NBA matchup features with opponent priors."""
    games = normalize_nba_team_games(schedule, team_boxscore=team_boxscore)
    games = compute_rest_days(games, team_col="team_key", game_time_col="game_date_utc")

    games = games.with_columns(
        (pl.col("rest_days") <= 1.1).cast(pl.Int8).alias("is_b2b"),
        (pl.col("rest_days").shift(1).over("team_key") <= 1.1)
        .fill_null(False)
        .cast(pl.Int8)
        .alias("prev_game_was_b2b"),
    )

    metric_cols = [
        c
        for c in (
            "points_for",
            "points_against",
            "margin",
            "ortg_est",
            "drtg_est",
            "net_rtg_est",
            "possessions_est",
            "turnovers",
        )
        if c in games.columns
    ]

    rolling = add_shifted_rolling_means(
        games,
        group_cols=["team_key"],
        order_col="game_date_utc",
        value_cols=metric_cols,
        windows=windows,
    )

    prior_cols = [
        c for c in rolling.columns if c.endswith("_mean") and ("_prior_" in c or "_roll" in c)
    ]

    opp_priors = rolling.select(
        "game_id",
        pl.col("team_key").alias("opp_key"),
        pl.col("rest_days").alias("opp_rest_days"),
        pl.col("is_b2b").alias("opp_is_b2b"),
        *[pl.col(c).alias(f"opp_{c}") for c in prior_cols],
    )

    out = rolling.join(opp_priors, on=["game_id", "opp_key"], how="left")

    diff_exprs: list[pl.Expr] = [
        (pl.col("rest_days") - pl.col("opp_rest_days")).alias("diff_rest_days"),
    ]
    if "net_rtg_est_roll5_mean" in out.columns and "opp_net_rtg_est_roll5_mean" in out.columns:
        diff_exprs.append(
            (pl.col("net_rtg_est_roll5_mean") - pl.col("opp_net_rtg_est_roll5_mean")).alias(
                "diff_net_rtg_roll5"
            )
        )
    if "possessions_est_roll5_mean" in out.columns and "opp_possessions_est_roll5_mean" in out.columns:
        diff_exprs.append(
            (0.5 * (pl.col("possessions_est_roll5_mean") + pl.col("opp_possessions_est_roll5_mean"))).alias(
                "expected_pace_roll5"
            )
        )

    return out.with_columns(diff_exprs)