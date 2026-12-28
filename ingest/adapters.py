from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Sequence

import polars as pl
import pandas as pd

from sportsdataverse import nfl as sdv_nfl

from config.schema_maps import normalize_with_aliases
from ingest.cache_helper import CachePolicy, load_with_snapshot_cache, build_cache_key, write_sidecar_metadata

League = Literal["nfl", "nba"]
Dataset = Literal["schedules", "player_boxscore"]

NFL_SCHEDULE_ALIASES: dict[str, list[str]] = {
    "game_id": ["game_id", "id", "event_id"],
    "game_date_utc": ["game_date_utc", "gameday", "start_time_utc", "date"],
    "home_team": ["home_team", "home_abbr", "home_team_abbrev"],
    "away_team": ["away_team", "away_abbr", "away_team_abbrev"],
}

NFL_PLAYER_BOX_ALIASES: dict[str, list[str]] = {
    "game_id": ["game_id", "event_id", "id"],
    "player_id": ["player_id", "gsis_id", "athlete_id"],
    "team_abbr": ["team_abbr", "recent_team", "team"],
    "targets": ["targets", "tgt"],
    "receptions": ["receptions", "rec"],
    "passing_yards": ["passing_yards", "pass_yds"],
    "rushing_yards": ["rushing_yards", "rush_yds"],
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


@dataclass(frozen=True)
class AdapterSpec:
    league: League
    dataset: Dataset
    loader_candidates: tuple[str, ...]
    aliases: dict[str, list[str]]
    required_columns: tuple[str, ...]
    dedup_subset: tuple[str, ...] | None = None


ADAPTER_SPECS: dict[tuple[League, Dataset], AdapterSpec] = {
    ("nfl", "schedules"): AdapterSpec(
        league="nfl",
        dataset="schedules",
        loader_candidates=("load_nfl_schedule",),
        aliases=NFL_SCHEDULE_ALIASES,
        required_columns=("game_id", "game_date_utc", "home_team", "away_team"),
        dedup_subset=("game_id",),
    ),
    ("nfl", "player_boxscore"): AdapterSpec(
        league="nfl",
        dataset="player_boxscore",
        loader_candidates=("load_nfl_player_stats", "load_nfl_player_boxscore"),
        aliases=NFL_PLAYER_BOX_ALIASES,
        required_columns=("game_id", "player_id", "team_abbr"),
        dedup_subset=("game_id", "player_id"),
    ),
    ("nba", "schedules"): AdapterSpec(
        league="nba",
        dataset="schedules",
        loader_candidates=("load_nba_schedule", "espn_nba_scoreboard"),
        aliases=NBA_SCHEDULE_ALIASES,
        required_columns=("game_id", "game_date_utc", "home_team", "away_team"),
        dedup_subset=("game_id",),
    ),
    ("nba", "player_boxscore"): AdapterSpec(
        league="nba",
        dataset="player_boxscore",
        loader_candidates=("load_nba_player_boxscore", "load_nba_team_boxscore"),
        aliases=NBA_PLAYER_BOX_ALIASES,
        required_columns=("game_id", "player_id", "team_abbr"),
        dedup_subset=("game_id", "player_id"),
    ),
}



def _to_polars(frame: Any) -> pl.DataFrame:
    """Normalize pandas, polars, or mapping/list outputs into a Polars DataFrame."""
    if isinstance(frame, pl.DataFrame):
        return frame
    if isinstance(frame, pd.DataFrame):
        return pl.from_pandas(frame)
    return pl.DataFrame(frame)

def _resolve_sdv_loader(league: League, candidates: tuple[str, ...]) -> Callable[..., Any]:
    try:
        if league == "nfl":
            from sportsdataverse import nfl as module  # type: ignore[import-not-found]
        else:
            from sportsdataverse import nba as module  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(f"sportsdataverse.{league} is not installed") from exc

    for name in candidates:
        fn = getattr(module, name, None)
        if callable(fn):
            return fn
    raise AttributeError(
        f"No callable loader found in sportsdataverse.{league} among {candidates}"
    )


def _wrap_loader_with_fallback(
    loader_fn: Callable[..., Any],
) -> Callable[..., Any]:
    """Prefer Polars output when supported, falling back to default kwargs."""

    def _call(**kwargs: Any) -> Any:
        if "return_as_pandas" not in kwargs:
            try:
                return loader_fn(return_as_pandas=False, **kwargs)
            except TypeError:
                pass
        return loader_fn(**kwargs)

    _call.__name__ = getattr(loader_fn, "__name__", "sdv_loader")
    return _call


def _normalize_timestamps_utc(df: pl.DataFrame, col: str = "game_date_utc") -> pl.DataFrame:
    if col not in df.columns:
        return df
    dtype = df[col].dtype
    if dtype == pl.Utf8:
        return df.with_columns(
            pl.col(col).str.to_datetime(strict=False, time_zone="UTC").alias(col)
        )
    if isinstance(dtype, pl.Datetime):
        if dtype.time_zone is None:
            return df.with_columns(pl.col(col).dt.replace_time_zone("UTC").alias(col))
        return df.with_columns(pl.col(col).dt.convert_time_zone("UTC").alias(col))
    return df


def load_league_dataset(
    *,
    league: League,
    dataset: Dataset,
    seasons: list[int] | tuple[int, ...],
    loader_override: Callable[..., Any] | None = None,
    loader_kwargs: dict[str, Any] | None = None,
    required_columns: Iterable[str] | None = None,
    event_cutoff_utc: datetime | None = None,
    policy: CachePolicy | None = None,
    deduplicate: bool = True,
) -> tuple[pl.DataFrame, Path, bool]:
    """
    Load an NFL or NBA dataset through snapshot caching and alias normalization.

    Returns:
        (normalized_df, snapshot_path, cache_hit)
    """
    spec = ADAPTER_SPECS[(league, dataset)]
    raw_loader = loader_override or _resolve_sdv_loader(league, spec.loader_candidates)
    wrapped_loader = _wrap_loader_with_fallback(raw_loader)

    # Include alias/schema version tag in extra kwargs so snapshot keys rotate on mapping changes
    extra_kwargs = dict(loader_kwargs or {})
    extra_kwargs.setdefault("_schema_map_version", f"{league}_{dataset}_v1")

    effective_policy = policy or CachePolicy(league=league)
    df, snapshot_path, cache_hit = load_with_snapshot_cache(
        league=league,
        dataset=dataset,
        loader_fn=wrapped_loader,
        loader_kwargs=extra_kwargs,
        seasons=list(seasons),
        event_cutoff_utc=event_cutoff_utc,
        policy=effective_policy,
    )

    required = tuple(required_columns) if required_columns is not None else spec.required_columns
    normalized = normalize_with_aliases(df, aliases=spec.aliases, required=required)
    normalized = _normalize_timestamps_utc(normalized, col="game_date_utc")

    if deduplicate and spec.dedup_subset and all(c in normalized.columns for c in spec.dedup_subset):
        order_cols = [c for c in ("pulled_at_utc",) if c in normalized.columns]
        if order_cols:
            normalized = normalized.sort(order_cols, descending=True)
        normalized = normalized.unique(subset=list(spec.dedup_subset), keep="first")

    return normalized, snapshot_path, cache_hit


def load_nfl_schedules(
    seasons: list[int] | tuple[int, ...],
    *,
    policy: CachePolicy | None = None,
    event_cutoff_utc: datetime | None = None,
    loader_override: Callable[..., Any] | None = None,
) -> tuple[pl.DataFrame, Path, bool]:
    return load_league_dataset(
        league="nfl",
        dataset="schedules",
        seasons=seasons,
        policy=policy,
        event_cutoff_utc=event_cutoff_utc,
        loader_override=loader_override,
    )


def load_nfl_player_boxscore(
    seasons: list[int] | tuple[int, ...],
    *,
    policy: CachePolicy | None = None,
    event_cutoff_utc: datetime | None = None,
    loader_override: Callable[..., Any] | None = None,
) -> tuple[pl.DataFrame, Path, bool]:
    return load_league_dataset(
        league="nfl",
        dataset="player_boxscore",
        seasons=seasons,
        policy=policy,
        event_cutoff_utc=event_cutoff_utc,
        loader_override=loader_override,
    )


def load_nba_schedules(
    seasons: list[int] | tuple[int, ...],
    *,
    policy: CachePolicy | None = None,
    event_cutoff_utc: datetime | None = None,
    loader_override: Callable[..., Any] | None = None,
) -> tuple[pl.DataFrame, Path, bool]:
    return load_league_dataset(
        league="nba",
        dataset="schedules",
        seasons=seasons,
        policy=policy,
        event_cutoff_utc=event_cutoff_utc,
        loader_override=loader_override,
    )


def load_nba_player_boxscore(
    seasons: list[int] | tuple[int, ...],
    *,
    policy: CachePolicy | None = None,
    event_cutoff_utc: datetime | None = None,
    loader_override: Callable[..., Any] | None = None,
) -> tuple[pl.DataFrame, Path, bool]:
    return load_league_dataset(
        league="nba",
        dataset="player_boxscore",
        seasons=seasons,
        policy=policy,
        event_cutoff_utc=event_cutoff_utc,
        loader_override=loader_override,
    )


def load_nfl_pbp(
    seasons: Sequence[int],
    *,
    policy: CachePolicy,
    event_cutoff_utc: datetime | None = None,
) -> tuple[pl.DataFrame, Path, dict[str, Any]]:
    """Load NFL play-by-play (nflverse) with filesystem caching and point-in-time filtering."""
    season_list = sorted({int(s) for s in seasons})
    cache_key = build_cache_key(
        league="nfl",
        dataset="pbp",
        seasons=season_list,
        event_cutoff_utc=event_cutoff_utc,
    )
    out_dir = policy.raw_root / "nfl" / "pbp"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{cache_key}.parquet"

    if policy.cache_mode == "filesystem" and not policy.force_refresh and out_path.exists():
        age_seconds = (datetime.now(timezone.utc) - datetime.fromtimestamp(out_path.stat().st_mtime, tz=timezone.utc)).total_seconds()
        if age_seconds <= policy.ttl_seconds:
            df = pl.read_parquet(out_path)
            return df, out_path, {"cache_hit": True, "seasons": season_list}

    raw = sdv_nfl.load_nfl_pbp(seasons=season_list)
    df = _to_polars(raw)

    if "season" in df.columns and season_list:
        df = df.filter(pl.col("season").cast(pl.Int64, strict=False).is_in(season_list))

    if event_cutoff_utc is not None:
        cutoff_date = event_cutoff_utc.astimezone(timezone.utc).date()
        if "game_date" in df.columns:
            df = df.filter(
                pl.col("game_date").cast(pl.Utf8, strict=False).str.slice(0, 10) <= cutoff_date.isoformat()
            )

    df.write_parquet(out_path)
    meta = {
        "cache_hit": False,
        "league": "nfl",
        "dataset": "pbp",
        "seasons": season_list,
        "rows": df.height,
        "event_cutoff_utc": event_cutoff_utc.isoformat() if event_cutoff_utc else None,
    }
    write_sidecar_metadata(out_path, meta)
    return df, out_path, meta