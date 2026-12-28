from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from config.settings import SETTINGS
from ingest.common import resolve_callable, to_polars, utc_now_iso, write_snapshot


def ingest_markets(
    raw_dir: Path = SETTINGS.raw_dir / "markets",
) -> dict[str, Path]:
    pulled_at = utc_now_iso()
    cutoff = datetime.now(timezone.utc).isoformat()
    written: dict[str, Path] = {}

    # Kalshi open NFL & NBA game events (read-only)
    kalshi_events_fn = resolve_callable("sportsdataverse.odds", ("kalshi_events",))
    for label, series in (
        ("kalshi_nfl", SETTINGS.kalshi_nfl_series),
        ("kalshi_nba", SETTINGS.kalshi_nba_series),
    ):
        events = to_polars(kalshi_events_fn(limit="200", series_ticker=series, status="open"))
        written[label] = write_snapshot(
            df=events,
            out_dir=raw_dir / label,
            dataset_name=label,
            pulled_at_utc=pulled_at,
            event_cutoff_utc=cutoff,
            source_loader="kalshi_events",
        )

    # Polymarket sports events snapshot (read-only)
    pm_events_fn = resolve_callable("sportsdataverse.odds", ("polymarket_gamma_events",))
    pm_df = to_polars(pm_events_fn(limit="200", closed="false", tag_slug="sports"))
    written["polymarket_sports"] = write_snapshot(
        df=pm_df,
        out_dir=raw_dir / "polymarket",
        dataset_name="polymarket_sports",
        pulled_at_utc=pulled_at,
        event_cutoff_utc=cutoff,
        source_loader="polymarket_gamma_events",
    )

    return written
