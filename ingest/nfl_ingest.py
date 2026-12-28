from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import polars as pl

from config.settings import SETTINGS
from ingest.common import resolve_callable, to_polars, utc_now_iso, write_snapshot


def _call_nfl_loader(candidates: tuple[str, ...], seasons: Sequence[int]) -> pl.DataFrame:
    fn = resolve_callable("sportsdataverse.nfl", candidates)
    try:
        res = fn(seasons=list(seasons), return_as_pandas=False)
    except TypeError:
        res = fn(seasons=list(seasons))
    return to_polars(res)


def ingest_nfl(
    seasons: Sequence[int] = SETTINGS.nfl_seasons,
    raw_dir: Path = SETTINGS.raw_dir / "nfl",
    include_pbp: bool = True,
) -> dict[str, Path]:
    pulled_at = utc_now_iso()
    cutoff = datetime.now(timezone.utc).isoformat()  # Replace with slate kickoff cutoff in backfills
    written: dict[str, Path] = {}

    specs = {
        "schedules": ("load_nfl_schedule", "load_schedules"),
        "player_stats": ("load_nfl_player_stats", "load_player_stats"),
        "snap_counts": ("load_nfl_snap_counts", "load_snap_counts"),
        "injuries": ("load_nfl_injuries", "load_injuries"),
    }
    if include_pbp:
        specs["pbp"] = ("load_nfl_pbp", "load_pbp")

    for name, candidates in specs.items():
        df = _call_nfl_loader(candidates, seasons)
        written[name] = write_snapshot(
            df=df,
            out_dir=raw_dir / name,
            dataset_name=f"nfl_{name}",
            pulled_at_utc=pulled_at,
            event_cutoff_utc=cutoff,
            source_loader=candidates[0],
        )
    return written
