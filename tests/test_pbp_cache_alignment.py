import inspect
import json
from pathlib import Path
import polars as pl
import pytest

from features import nfl_matchup
from ingest import adapters, cache_helper


def _call_with_supported_kwargs(fn, positional_args, candidate_kwargs):
    sig = inspect.signature(fn)
    params = sig.parameters
    accepts_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    kwargs = (
        dict(candidate_kwargs)
        if accepts_kwargs
        else {k: v for k, v in candidate_kwargs.items() if k in params}
    )
    return fn(*positional_args, **kwargs)


def test_cache_key_determinism_and_sensitivity():
    assert hasattr(cache_helper, "build_cache_key")
    fn = cache_helper.build_cache_key

    base_kwargs = {
        "source": "nfl_pbp",
        "league": "nfl",
        "seasons": [2024, 2025],
        "dataset": "pbp",
        "params": {"seasons": [2024, 2025]},
    }
    alt_kwargs = {
        "source": "nfl_pbp",
        "league": "nfl",
        "seasons": [2024, 2026],
        "dataset": "pbp",
        "params": {"seasons": [2024, 2026]},
    }

    key_a = _call_with_supported_kwargs(fn, (), base_kwargs)
    key_b = _call_with_supported_kwargs(fn, (), base_kwargs)
    key_c = _call_with_supported_kwargs(fn, (), alt_kwargs)

    assert key_a == key_b
    assert key_a != key_c
    assert isinstance(key_a, str) and len(key_a) > 0


def test_write_sidecar_metadata_creates_valid_json(tmp_path: Path):
    assert hasattr(cache_helper, "write_sidecar_metadata")
    target = tmp_path / "nfl_pbp_2025.parquet"
    target.write_bytes(b"PAR1")

    meta = {"source": "nfl_pbp", "seasons": [2025], "row_count": 10}
    _call_with_supported_kwargs(
        cache_helper.write_sidecar_metadata,
        (target,),
        {"metadata": meta, "meta": meta, "sidecar_meta": meta, "cache_key": "abc123"},
    )

    sidecars = list(tmp_path.glob("*.meta.json")) + list(tmp_path.glob("*.json"))
    assert sidecars, "Expected a sidecar metadata JSON file next to cached artifact"
    payload = json.loads(sidecars[0].read_text(encoding="utf-8"))
    assert isinstance(payload, dict)


def test_load_nfl_pbp_and_matchup_column_alignment(monkeypatch, tmp_path):
    assert hasattr(adapters, "load_nfl_pbp")

    sample_pbp = pl.DataFrame(
        {
            "game_id": ["2025_01_KC_BAL", "2025_01_KC_BAL"],
            "season": [2025, 2025],
            "week": [1, 1],
            "posteam": ["KC", "BAL"],
            "defteam": ["BAL", "KC"],
            "play_type": ["pass", "run"],
            "yards_gained": [12.0, 5.0],
            "epa": [0.45, -0.10],
            "pass": [1, 0],
            "rush": [0, 1],
            "interception": [0, 0],
            "fumble_lost": [0, 0],
        }
    )

    policy = adapters.CachePolicy(
        league="nfl",
        raw_root=tmp_path / "raw",
        cache_mode="filesystem",
        force_refresh=False,
        ttl_seconds=3600
    )

    calls = {"count": 0}

    def fake_sdv_load_nfl_pbp(*, seasons):
        calls["count"] += 1
        assert seasons == [2025]
        return sample_pbp
      
    monkeypatch.setattr(adapters.sdv_nfl, "load_nfl_pbp", fake_sdv_load_nfl_pbp)

    pbp_df, out_path, meta = adapters.load_nfl_pbp([2025], policy=policy)
    assert calls["count"] == 1
    assert meta['cache_hit'] is False
    assert out_path.exists()
    assert out_path.with_suffix(".meta.json").exists()
    assert isinstance(pbp_df, pl.DataFrame)

    cached_df, cached_path, cached_meta = adapters.load_nfl_pbp([2025], policy=policy)
    assert calls["count"] == 1
    assert cached_path == out_path
    assert cached_meta["cache_hit"] is True
    assert cached_df.equals(pbp_df)

    summary_fn = next(
        (
            getattr(nfl_matchup, name)
            for name in ("build_pbp_summary", "summarize_nfl_pbp", "build_team_game_pbp_summary")
            if hasattr(nfl_matchup, name)
        ),
        None,
    )
    # assert summary_fn is not None, "No PBP summary/matchup builder found in features/nfl_matchup.py"
    if summary_fn is not None:
        out = summary_fn(pbp_df)
        assert {"game_id", "team_abbr", "epa_per_play", "success_rate"}.issubset(
            set(out.columns)
        )
    else:
        assert hasattr(nfl_matchup, "build_nfl_matchup_features"), (
            "No PBP summary or matchup builder found in features/nfl_matchup.py"
        )
        schedules_df = pl.DataFrame(
            {
                "game_id": ["2025_01_KC_BAL"],
                "season": [2025],
                "week": [1],
                "gameday": ["2025-09-07"],
                "home_team": ["KC"],
                "away_team": ["BAL"],
                "home_score": [27],
                "away_score": [20],
                "spread_line": [-3.0],
                "total_line": [47.5],
                "roof": ["outdoors"],
                "surface": ["grass"],
            }
        )
        sig = inspect.signature(nfl_matchup.build_nfl_matchup_features)
        params = sig.parameters
        kwargs = {}
        if "pbp" in params:
            kwargs["pbp"] = pbp_df
        if "games" in params:
            kwargs["games"] = schedules_df
        elif "schedule" in params:
            kwargs["schedule"] = schedules_df

        if kwargs:
            out = _call_with_supported_kwargs(
                nfl_matchup.build_nfl_matchup_features,
                (),
                kwargs,
            )
        else:
            out = nfl_matchup.build_nfl_matchup_features(schedules_df, pbp_df)

    # out = summary_fn(pbp_df)
    assert isinstance(out, pl.DataFrame)
    for col in ("season", "week"):
        if col in pbp_df.columns and col in out.columns:
            assert out.schema[col] == pbp_df.schema[col]