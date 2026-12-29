from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import polars as pl

from config.settings import SETTINGS
from features.nba_matchup import build_nba_matchup_features
from features.nba_player import build_nba_player_features
from features.nfl_matchup import build_nfl_matchup_features
from features.nfl_player import build_nfl_player_features
from ingest.adapters import (
    load_nba_player_boxscore,
    load_nba_schedules,
    load_nfl_pbp,
    load_nfl_player_boxscore,
    load_nfl_schedules,
)
from ingest.cache_helper import CachePolicy

REQUIRED_KEYS: dict[tuple[str, str], tuple[str, ...]] = {
    ("nfl", "schedules"): ("game_id", "season"),
    ("nfl", "player_boxscore"): ("game_id", "season"),
    ("nfl", "pbp"): ("game_id", "season"),
    ("nba", "schedules"): ("game_id", "season"),
    ("nba", "player_boxscore"): ("game_id", "season"),
}

def _parse_iso_timestamp(value: object) -> float:
    if not isinstance(value, str) or not value:
        return float("-inf")
    try:
        normalized = value.replace("Z", "+00:00")
        return datetime.fromisoformat(normalized).timestamp()
    except ValueError:
        return float("-inf")


def _snapshot_sort_key(path: Path) -> tuple[float, float, str]:
    meta_candidates = [
        path.with_suffix(".meta.json"),
        Path(f"{path}.meta.json"),
    ]
    meta_ts = float("-inf")
    for meta_path in meta_candidates:
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                for key in ("cutoff_utc", "event_cutoff_utc", "created_at", "fetched_at_utc"):
                    parsed = _parse_iso_timestamp(meta.get(key))
                    if parsed > meta_ts:
                        meta_ts = parsed
            except (OSError, json.JSONDecodeError):
                pass
    mtime = path.stat().st_mtime if path.exists() else float("-inf")
    return (meta_ts, mtime, path.name)


def _latest_parquet(directory: Path) -> Path | None:
    files = [p for p in directory.glob("*.parquet") if p.is_file()]
    if not files:
        return None
    return max(files, key=_snapshot_sort_key)


def _validate_required_keys(league: str, dataset: str, df: pl.DataFrame, source: str) -> None:
    required = REQUIRED_KEYS.get((league, dataset), ())
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns {missing} in {league}/{dataset} ({source})")
    if df.height > 0:
        null_counts = {col: df[col].null_count() for col in required if df[col].null_count() > 0}
        if null_counts:
            raise ValueError(
                f"Null values in required keys {null_counts} for {league}/{dataset} ({source})"
            )


def _load_or_ingest(
    league: str,
    dataset: str,
    seasons: list[int],
    raw_dir: Path,
    ttl_seconds: int,
    force_refresh: bool,
    from_cache_only: bool,
    cutoff: datetime,
) -> tuple[pl.DataFrame, str]:
    snap_dir = raw_dir / league / dataset
    if from_cache_only:
        latest = _latest_parquet(snap_dir)
        if latest is None:
            raise FileNotFoundError(f"No cached parquet found in {snap_dir}")
        df = pl.read_parquet(latest)
        src = str(latest)
        _validate_required_keys(league, dataset, df, src)
        return df, src

    policy = CachePolicy(
        league=league,
        cache_mode="filesystem",
        ttl_seconds=ttl_seconds,
        raw_root=raw_dir,
        force_refresh=force_refresh,
    )
    loaders = {
        ("nfl", "schedules"): load_nfl_schedules,
        ("nfl", "pbp"): load_nfl_pbp,
        ("nfl", "player_boxscore"): load_nfl_player_boxscore,
        ("nba", "schedules"): load_nba_schedules,
        ("nba", "player_boxscore"): load_nba_player_boxscore,
    }
    df, path, _ = loaders[(league, dataset)](seasons, policy=policy, event_cutoff_utc=cutoff)
    src = str(path)
    _validate_required_keys(league, dataset, df, src)
    return df, src


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build processed matchup and player feature tables for NFL or NBA."
    )
    parser.add_argument("--league", choices=("nfl", "nba"), required=True)
    parser.add_argument(
        "--seasons",
        type=int,
        nargs="+",
        default=None,
        help="Seasons to build (defaults to SETTINGS.nfl_seasons or SETTINGS.nba_seasons).",
    )
    parser.add_argument("--raw-dir", type=Path, default=SETTINGS.raw_dir)
    parser.add_argument("--processed-dir", type=Path, default=SETTINGS.processed_dir)
    parser.add_argument("--ttl-seconds", type=int, default=86_400)
    parser.add_argument("--force-refresh", action="store_true")
    parser.add_argument(
        "--from-cache-only",
        action="store_true",
        help="Read latest Parquet snapshots from data/raw without calling sportsdataverse loaders.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    SETTINGS.ensure_dirs()
    args.processed_dir.mkdir(parents=True, exist_ok=True)

    seasons = (
        list(args.seasons)
        if args.seasons is not None
        else list(SETTINGS.nfl_seasons if args.league == "nfl" else SETTINGS.nba_seasons)
    )

    cutoff = datetime.now(timezone.utc)
    sched_df, sched_src = _load_or_ingest(
        args.league, "schedules", seasons, args.raw_dir, args.ttl_seconds, args.force_refresh, args.from_cache_only, cutoff,
    )
    player_df, player_src = _load_or_ingest(
        args.league,
        "player_boxscore",
        seasons,
        args.raw_dir,
        args.ttl_seconds,
        args.force_refresh,
        args.from_cache_only,
        cutoff,
    )

    sources: dict[str, str | None] = {
        "schedules": sched_src,
        "player_boxscore": player_src,
    }

    if args.league == "nfl":
        pbp_df, pbp_src = _load_or_ingest(
            args.league,
            "pbp",
            seasons,
            args.raw_dir,
            args.ttl_seconds,
            args.force_refresh,
            args.from_cache_only,
            cutoff,
        )
        sources["pbp"] = pbp_src
        matchup_feat = build_nfl_matchup_features(sched_df, pbp_df) if pbp_df.height > 0 else pl.DataFrame()
        snap_path = _latest_parquet(args.raw_dir / "nfl" / "snap_counts")
        sources["snap_counts"] = str(snap_path) if snap_path else None
        snap_df = pl.read_parquet(snap_path) if snap_path else None
        player_feat = build_nfl_player_features(
            player_df,
            snap_counts=snap_df,
            matchup_features=matchup_feat if matchup_feat.height > 0 else None,
        )
    else:
        team_box_path = _latest_parquet(args.raw_dir / "nba" / "team_boxscore")
        sources["snap_counts"] = str(snap_path) if snap_path else None
        team_box_df = pl.read_parquet(team_box_path) if team_box_path else None
        matchup_feat = build_nba_matchup_features(sched_df, team_boxscore=team_box_df)
        player_feat = build_nba_player_features(
            player_df,
            matchup_features=matchup_feat if matchup_feat.height > 0 else None,
        )

    matchup_out = args.processed_dir / f"{args.league}_matchup_features.parquet"
    player_out = args.processed_dir / f"{args.league}_player_features.parquet"
    
    
    wrote_matchup = matchup_feat.height > 0
    wrote_player = player_feat.height > 0

    if wrote_matchup:
        matchup_feat.write_parquet(matchup_out)
    if wrote_player:
        player_feat.write_parquet(player_out)

    warnings: list[str] = []
    if not wrote_matchup:
        warnings.append("matchup_features was empty; skipped parquet write")
    if not wrote_player:
        warnings.append("player_features was empty; skipped parquet write")

    manifest = {
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "event_cutoff_utc": cutoff.isoformat(),
        "from_cache_only": args.from_cache_only,
        "league": args.league,
        "seasons": seasons,
        "sources": sources,
        "outputs": {
            "matchup_features": str(matchup_out) if matchup_feat.height > 0 else None,
            "player_features": str(player_out) if wrote_player else None,
        },
        "row_counts": {
            "matchup_features": matchup_feat.height,
            "player_features": player_feat.height,
        },
        "warnings": warnings,
    }
    manifest_path = args.processed_dir / f"{args.league}_dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {args.league} datasets -> {manifest_path}")


if __name__ == "__main__":
    main()