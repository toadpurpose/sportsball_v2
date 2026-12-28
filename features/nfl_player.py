from __future__ import annotations

from typing import Sequence

import polars as pl

from features.common import add_shifted_rolling_means


def _coalesce_col(df: pl.DataFrame, candidates: Sequence[str], alias: str) -> pl.Expr:
    present = [pl.col(c) for c in candidates if c in df.columns]
    if not present:
        raise KeyError(f"None of expected columns {list(candidates)} found for '{alias}'")
    return pl.coalesce(present).alias(alias)


def _num_col(df: pl.DataFrame, candidates: Sequence[str], alias: str, default: float = 0.0) -> pl.Expr:
    present = [c for c in candidates if c in df.columns]
    if not present:
        return pl.lit(default).alias(alias)
    return pl.col(present[0]).cast(pl.Float64, strict=False).fill_null(default).alias(alias)


def normalize_nfl_player_games(
    player_stats: pl.DataFrame,
    snap_counts: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Normalize NFL player game rows with team-relative target, carry, and snap shares."""
    game_id_expr = _coalesce_col(player_stats, ("game_id", "old_game_id"), "game_id").cast(pl.Utf8)
    team_expr = _coalesce_col(
        player_stats, ("recent_team", "team", "team_abbr", "posteam"), "team_abbr"
    ).cast(pl.Utf8)
    player_id_expr = _coalesce_col(
        player_stats, ("player_id", "gsis_id", "nfl_id"), "player_id"
    ).cast(pl.Utf8)
    player_name_expr = (
        _coalesce_col(
            player_stats, ("player_display_name", "player_name", "short_name"), "player_name"
        ).cast(pl.Utf8)
        if any(c in player_stats.columns for c in ("player_display_name", "player_name", "short_name"))
        else pl.col("player_id")
    )
    pos_expr = (
        _coalesce_col(player_stats, ("position", "position_group"), "position").cast(pl.Utf8)
        if any(c in player_stats.columns for c in ("position", "position_group"))
        else pl.lit("UNK").alias("position")
    )

    season_expr = (
        pl.col("season").cast(pl.Int64)
        if "season" in player_stats.columns
        else pl.lit(None, dtype=pl.Int64).alias("season")
    )
    week_expr = (
        pl.col("week").cast(pl.Int64)
        if "week" in player_stats.columns
        else pl.lit(None, dtype=pl.Int64).alias("week")
    )

    base = (
        player_stats.with_columns(
            game_id_expr,
            team_expr,
            player_id_expr,
            player_name_expr,
            pos_expr,
            season_expr,
            week_expr,
            _num_col(player_stats, ("attempts", "passing_attempts"), "pass_attempts"),
            _num_col(player_stats, ("passing_yards",), "passing_yards"),
            _num_col(player_stats, ("carries", "rushing_attempts"), "carries"),
            _num_col(player_stats, ("rushing_yards",), "rushing_yards"),
            _num_col(player_stats, ("targets",), "targets"),
            _num_col(player_stats, ("receptions",), "receptions"),
            _num_col(player_stats, ("receiving_yards",), "receiving_yards"),
            _num_col(player_stats, ("target_share",), "raw_target_share", default=-1.0),
        )
        .unique(subset=["game_id", "team_abbr", "player_id"], keep="last")
    )

    if snap_counts is not None and snap_counts.height > 0:
        snaps = snap_counts.with_columns(
            _coalesce_col(snap_counts, ("game_id",), "game_id").cast(pl.Utf8),
            _coalesce_col(snap_counts, ("team", "recent_team", "team_abbr"), "team_abbr").cast(pl.Utf8),
            _coalesce_col(snap_counts, ("pfr_player_id", "player_id", "gsis_id"), "snap_player_key").cast(pl.Utf8),
            _num_col(snap_counts, ("offense_snaps",), "offense_snaps"),
            _num_col(snap_counts, ("offense_pct",), "offense_snap_pct"),
        )
        # Prefer joining on player_id if present in snap_counts, otherwise fall back to player_name
        if "player_id" in snap_counts.columns or "gsis_id" in snap_counts.columns:
            snap_slim = snaps.select(
                "game_id", "team_abbr", "snap_player_key", "offense_snaps", "offense_snap_pct"
            ).unique(subset=["game_id", "team_abbr", "snap_player_key"], keep="last")
            base = base.join(
                snap_slim,
                left_on=["game_id", "team_abbr", "player_id"],
                right_on=["game_id", "team_abbr", "snap_player_key"],
                how="left",
            )
        elif "player" in snap_counts.columns:
            snap_slim = (
                snaps.with_columns(pl.col("player").cast(pl.Utf8).alias("snap_name"))
                .select("game_id", "team_abbr", "snap_name", "offense_snaps", "offense_snap_pct")
                .unique(subset=["game_id", "team_abbr", "snap_name"], keep="last")
            )
            base = base.join(
                snap_slim,
                left_on=["game_id", "team_abbr", "player_name"],
                right_on=["game_id", "team_abbr", "snap_name"],
                how="left",
            )

    if "offense_snaps" not in base.columns:
        base = base.with_columns(
            pl.lit(0.0).alias("offense_snaps"),
            pl.lit(0.0).alias("offense_snap_pct"),
        )
    else:
        base = base.with_columns(
            pl.col("offense_snaps").fill_null(0.0),
            pl.col("offense_snap_pct").fill_null(0.0),
        )

    # Compute team totals in the same game for share denominators
    team_totals = base.group_by(["game_id", "team_abbr"]).agg(
        pl.col("targets").sum().alias("team_targets"),
        pl.col("carries").sum().alias("team_carries"),
        pl.col("pass_attempts").sum().alias("team_pass_attempts"),
    )

    return (
        base.join(team_totals, on=["game_id", "team_abbr"], how="left")
        .with_columns(
            (pl.col("offense_snaps") > 0).cast(pl.Int8).alias("played_snap_flag"),
            pl.when(pl.col("raw_target_share") >= 0.0)
            .then(pl.col("raw_target_share"))
            .otherwise(pl.col("targets") / pl.col("team_targets").clip(lower_bound=1.0))
            .alias("target_share"),
            (pl.col("carries") / pl.col("team_carries").clip(lower_bound=1.0)).alias("rush_share"),
            (pl.col("targets") / pl.col("offense_snaps").clip(lower_bound=1.0)).alias("tprr_proxy"),
            (pl.col("receiving_yards") / pl.col("targets").clip(lower_bound=1.0)).alias("ypt"),
            (pl.col("rushing_yards") / pl.col("carries").clip(lower_bound=1.0)).alias("ypc"),
        )
        .select(
            pl.lit("nfl").alias("league"),
            "season",
            "week",
            "game_id",
            "team_abbr",
            "player_id",
            "player_name",
            "position",
            "played_snap_flag",
            "offense_snaps",
            "offense_snap_pct",
            "target_share",
            "rush_share",
            "tprr_proxy",
            "targets",
            "receptions",
            "receiving_yards",
            "carries",
            "rushing_yards",
            "passing_yards",
            "ypt",
            "ypc",
        )
    )


def build_nfl_player_features(
    player_stats: pl.DataFrame,
    snap_counts: pl.DataFrame | None = None,
    matchup_features: pl.DataFrame | None = None,
    windows: Sequence[int] = (3, 6),
) -> pl.DataFrame:
    """Build leak-free pre-game NFL player usage/efficiency priors and opponent context."""
    games = normalize_nfl_player_games(player_stats, snap_counts=snap_counts)

    if matchup_features is not None and matchup_features.height > 0:
        spine = (
            matchup_features.select("game_id", "team_abbr", "opp_abbr", "game_date_utc")
            .unique(subset=["game_id", "team_abbr"], keep="first")
        )
        games = games.join(spine, on=["game_id", "team_abbr"], how="left")
    else:
        games = games.with_columns(
            pl.lit(None, dtype=pl.Utf8).alias("opp_abbr"),
            (pl.col("season").cast(pl.Utf8) + "-" + pl.col("week").cast(pl.Utf8).str.zfill(2)).alias(
                "game_date_utc"
            ),
        )

    rate_cols = [
        "played_snap_flag",
        "offense_snaps",
        "offense_snap_pct",
        "target_share",
        "rush_share",
        "tprr_proxy",
        "targets",
        "carries",
        "ypt",
        "ypc",
    ]

    rolled = add_shifted_rolling_means(
        games,
        group_cols=["player_id"],
        order_col="game_date_utc",
        value_cols=rate_cols,
        windows=windows,
    )

    if matchup_features is not None and matchup_features.height > 0:
        opp_ctx_cols = [
            c
            for c in (
                "is_home",
                "rest_days",
                "spread_line",
                "total_line",
                "opp_epa_per_play_roll3_mean",
                "opp_epa_per_play_prior_season_mean",
                "opp_success_rate_roll3_mean",
                "opp_points_against_roll3_mean",
            )
            if c in matchup_features.columns
        ]
        opp_ctx = matchup_features.select("game_id", "team_abbr", *opp_ctx_cols).unique(
            subset=["game_id", "team_abbr"], keep="first"
        )
        rolled = rolled.join(opp_ctx, on=["game_id", "team_abbr"], how="left")

    return rolled