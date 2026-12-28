from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import polars as pl

from config.settings import SETTINGS
from ingest.common import resolve_callable, to_polars, utc_now_iso, write_snapshot


def _call_nba_loader(candidates: tuple[str, ...], seasons: Sequence[int]) -> pl.DataFrame:
    fn = resolve_callable("sportsdataverse.nba", candidates)
    try:
        res = fn(seasons=list(seasons), return_as_pandas=False)
    except TypeError:
        res = fn(seasons=list(seasons))
    return to_polars(res)


def ingest_nba(
    seasons: Sequence[int] = SETTINGS.nba_seasons,
    raw_dir: Path = SETTINGS.raw_dir / "nba",
) -> dict[str, Path]:
    pulled_at = utc_now_iso()
    cutoff = datetime.now(timezone.utc).isoformat()
    written: dict[str, Path] = {}

    specs = {
        "schedule": ("load_nba_schedule",),
        "player_boxscore": ("load_nba_player_boxscore",),
        "team_boxscore": ("load_nba_team_boxscore",),
        "player_crosswalk": ("load_nba_player_crosswalk",),
    }

    for name, candidates in specs.items():
        df = _call_nba_loader(candidates, seasons)
        written[name] = write_snapshot(
            df=df,
            out_dir=raw_dir / name,
            dataset_name=f"nba_{name}",
            pulled_at_utc=pulled_at,
            event_cutoff_utc=cutoff,
            source_loader=candidates[0],
        )
    return written
