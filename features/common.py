from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence

import polars as pl


def latest_snapshot_before(
    snapshot_dir: Path,
    cutoff_utc: datetime,
) -> Path:
    """Pick the most recent parquet snapshot whose embedded event_cutoff_utc <= cutoff_utc."""
    candidates = sorted(snapshot_dir.glob("*.parquet"))
    if not candidates:
        raise FileNotFoundError(f"No parquet snapshots found in {snapshot_dir}")

    eligible: list[tuple[datetime, Path]] = []
    for path in candidates:
        meta = pl.scan_parquet(path).select("event_cutoff_utc").limit(1).collect()
        if meta.height == 0:
            continue
        raw_ts = meta["event_cutoff_utc"][0]
        ts = datetime.fromisoformat(str(raw_ts))
        if ts <= cutoff_utc:
            eligible.append((ts, path))

    if not eligible:
        raise ValueError(
            f"No snapshot in {snapshot_dir} has event_cutoff_utc <= {cutoff_utc.isoformat()}"
        )
    eligible.sort(key=lambda item: item[0])
    return eligible[-1][1]


def add_shifted_rolling_means(
    df: pl.DataFrame,
    group_cols: Sequence[str],
    order_col: str,
    value_cols: Iterable[str],
    windows: Sequence[int] = (3, 5, 10),
) -> pl.DataFrame:
    """Compute strictly prior (shift(1)) rolling means per entity without peeking at current game."""
    ordered = df.sort([*group_cols, order_col])
    exprs: list[pl.Expr] = []

    for col in value_cols:
        prior = pl.col(col).shift(1).over(group_cols)
        exprs.append(prior.cum_mean().over(group_cols).alias(f"{col}_prior_season_mean"))
        for w in windows:
            exprs.append(
                prior.rolling_mean(window_size=w, min_samples=1)
                .over(group_cols)
                .alias(f"{col}_roll{w}_mean")
            )

    return ordered.with_columns(exprs)


def compute_rest_days(
    df: pl.DataFrame,
    team_col: str = "team_id",
    game_time_col: str = "game_date_utc",
    out_col: str = "rest_days",
) -> pl.DataFrame:
    """Days elapsed since the team's previous game (clamped at 0 for sanity checks)."""
    ordered = df.sort([team_col, game_time_col])
    delta = (
        (pl.col(game_time_col) - pl.col(game_time_col).shift(1).over(team_col))
        .dt.total_seconds()
        .truediv(86400.0)
    )
    return ordered.with_columns(delta.clip(lower_bound=0.0).alias(out_col))