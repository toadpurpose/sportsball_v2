from __future__ import annotations

from datetime import datetime, timezone
import polars as pl

from config.schema_maps import REQUIRED_SNAPSHOT_COLS


def test_snapshot_has_required_provenance_columns() -> None:
    now = datetime.now(timezone.utc).isoformat()
    frame = pl.DataFrame(
        {
            "game_id": ["g1"],
            "pulled_at_utc": [now],
            "event_cutoff_utc": [now],
            "source_loader": ["load_nfl_schedule"],
        }
    )
    missing = set(REQUIRED_SNAPSHOT_COLS) - set(frame.columns)
    assert not missing, f"Missing snapshot columns: {missing}"


def test_feature_cutoff_strictly_precedes_or_equals_entry_time() -> None:
    df = pl.DataFrame(
        {
            "game_id": ["g1", "g2"],
            "feature_available_utc": [
                "2026-12-19T17:00:00+00:00",
                "2026-12-19T18:00:00+00:00",
            ],
            "market_entry_utc": [
                "2026-12-19T18:00:00+00:00",
                "2026-12-19T18:00:00+00:00",
            ],
        }
    ).with_columns(
        pl.col("feature_available_utc").str.to_datetime(time_zone="UTC"),
        pl.col("market_entry_utc").str.to_datetime(time_zone="UTC"),
    )

    leaks = df.filter(pl.col("feature_available_utc") > pl.col("market_entry_utc"))
    assert leaks.height == 0, f"Detected {leaks.height} future-leaking feature rows"
