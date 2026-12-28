from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
from typing import Any

import polars as pl
from sportsdataverse import nba


def _try_configure_cache() -> dict[str, Any]:
    info: dict[str, Any] = {"cache_configured": False}
    update_cfg = getattr(nba, "update_config", None)
    if callable(update_cfg):
        try:
            update_cfg(cache_mode="filesystem")
            info["cache_configured"] = True
        except TypeError:
            info["cache_note"] = "update_config signature differs in this sdv-py build"
    get_cfg = getattr(nba, "get_config", None)
    if callable(get_cfg):
        try:
            cfg = get_cfg()
            info["cache_mode"] = getattr(cfg, "cache_mode", None)
            info["cache_dir"] = str(getattr(cfg, "cache_dir", ""))
        except Exception as exc:  # pragma: no cover
            info["cache_error"] = str(exc)
    return info


def _load_first_available(candidates: list[str], season: int) -> tuple[str, pl.DataFrame]:
    for fn_name in candidates:
        fn = getattr(nba, fn_name, None)
        if not callable(fn):
            continue
        for kwargs in (
            {"seasons": [season], "return_as_pandas": False},
            {"seasons": [season]},
        ):
            try:
                raw = fn(**kwargs)
            except TypeError:
                continue
            if raw is None:
                continue
            if isinstance(raw, pl.DataFrame):
                return fn_name, raw
            # pandas DataFrame or dict-like container
            if hasattr(raw, "columns"):
                return fn_name, pl.from_pandas(raw)
    raise RuntimeError(f"None of the NBA loaders succeeded for season={season}: {candidates}")


def _describe_frame(df: pl.DataFrame, loader_name: str) -> dict[str, Any]:
    return {
        "loader": loader_name,
        "shape": [df.height, df.width],
        "columns": [
            {
                "col": col,
                "dtype": str(df[col].dtype),
                "null_pct": round(df[col].null_count() / max(df.height, 1) * 100, 2),
                "sample": next((v for v in df[col].to_list() if v is not None), None),
            }
            for col in df.columns
        ],
    }


def main(season: int = 2024) -> None:
    cache_info = _try_configure_cache()
    schedule_loader, schedule_df = _load_first_available(
        ["load_nba_schedule", "espn_nba_scoreboard", "load_nba_pbp"],
        season=season,
    )
    player_loader, player_df = _load_first_available(
        ["load_nba_player_boxscore", "load_nba_team_boxscore"],
        season=season,
    )

    try:
        sdv_version = importlib.metadata.version("sportsdataverse")
    except importlib.metadata.PackageNotFoundError:
        sdv_version = "unknown"

    report = {
        "sportsdataverse_version": sdv_version,
        "season": season,
        "cache": cache_info,
        "schedule": _describe_frame(schedule_df, schedule_loader),
        "player_boxscore": _describe_frame(player_df, player_loader),
    }

    out = Path(f"data/interim/nba_schema_{season}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {out} ({schedule_loader}: {schedule_df.shape}, {player_loader}: {player_df.shape})")


if __name__ == "__main__":
    main()