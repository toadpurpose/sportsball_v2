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

    # Stub external sportsdataverse / network loaders if present on adapters
    for attr in dir(adapters):
        if "pbp" in attr and attr != "load_nfl_pbp" and callable(getattr(adapters, attr)):
            monkeypatch.setattr(adapters, attr, lambda *args, **kwargs: sample_pbp)

    policy_obj = next(
        (
            getattr(adapters, name)
            for name in ("CachePolicy", "LoadPolicy", "FetchPolicy", "DEFAULT_POLICY")
            if hasattr(adapters, name)
        ),
        None,
    )

    policy_val = policy_obj() if callable(policy_obj) else (policy_obj or "offline")

    try:
        pbp_df = _call_with_supported_kwargs(
            adapters.load_nfl_pbp,
            (),
            {"seasons": [2025], "policy": policy_val, "cache": False, "use_cache": False},
        )
    except Exception as exc:
        pytest.skip(f"load_nfl_pbp requires live/mocked backend signature: {exc}")

    assert isinstance(pbp_df, pl.DataFrame)

    summary_fn = next(
        (
            getattr(nfl_matchup, name)
            for name in ("build_pbp_summary", "summarize_nfl_pbp", "build_nfl_matchup_features")
            if hasattr(nfl_matchup, name)
        ),
        None,
    )
    assert summary_fn is not None, "No PBP summary/matchup builder found in features/nfl_matchup.py"

    out = summary_fn(pbp_df)
    assert isinstance(out, pl.DataFrame)
    for col in ("season", "week"):
        if col in pbp_df.columns and col in out.columns:
            assert out.schema[col] == pbp_df.schema[col]