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


def _latest_parquet(directory: Path) -> Path | None:
    files = sorted(directory.glob("*.parquet"))
    return files[-1] if files else None


def _load_or_ingest(
    league: str,
    dataset: str,
    seasons: list[int],
    raw_dir: Path,
    ttl_seconds: int,
    force_refresh: bool,
    from_cache_only: bool,
) -> tuple[pl.DataFrame, str]:
    snap_dir = raw_dir / league / dataset
    if from_cache_only:
        latest = _latest_parquet(snap_dir)
        if latest is None:
            raise FileNotFoundError(f"No cached parquet found in {snap_dir}")
        return pl.read_parquet(latest), str(latest)

    policy = CachePolicy(
        league=league,
        cache_mode="filesystem",
        ttl_seconds=ttl_seconds,
        raw_root=raw_dir,
        force_refresh=force_refresh,
    )
    cutoff = datetime.now(timezone.utc)
    loaders = {
        ("nfl", "schedules"): load_nfl_schedules,
        ("nfl", "pbp"): load_nfl_pbp,
        ("nfl", "player_boxscore"): load_nfl_player_boxscore,
        ("nba", "schedules"): load_nba_schedules,
        ("nba", "player_boxscore"): load_nba_player_boxscore,
    }
    df, path, _ = loaders[(league, dataset)](seasons, policy=policy, event_cutoff_utc=cutoff)
    return df, str(path)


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

    sched_df, sched_src = _load_or_ingest(
        args.league, "schedules", seasons, args.raw_dir, args.ttl_seconds, args.force_refresh, args.from_cache_only
    )
    player_df, player_src = _load_or_ingest(
        args.league,
        "player_boxscore",
        seasons,
        args.raw_dir,
        args.ttl_seconds,
        args.force_refresh,
        args.from_cache_only,
    )

    if args.league == "nfl":
        pbp_df, pbp_src = _load_or_ingest(
            args.league,
            "pbp",
            seasons,
            args.raw_dir,
            args.ttl_seconds,
            args.force_refresh,
            args.from_cache_only,
        )
        matchup_feat = build_nfl_matchup_features(sched_df, pbp_df) if pbp_df.height > 0 else pl.DataFrame()
        snap_path = _latest_parquet(args.raw_dir / "nfl" / "snap_counts")
        snap_df = pl.read_parquet(snap_path) if snap_path else None
        player_feat = build_nfl_player_features(
            player_df,
            snap_counts=snap_df,
            matchup_features=matchup_feat if matchup_feat.height > 0 else None,
        )
    else:
        team_box_path = _latest_parquet(args.raw_dir / "nba" / "team_boxscore")
        team_box_df = pl.read_parquet(team_box_path) if team_box_path else None
        matchup_feat = build_nba_matchup_features(sched_df, team_boxscore=team_box_df)
        player_feat = build_nba_player_features(
            player_df,
            matchup_features=matchup_feat if matchup_feat.height > 0 else None,
        )

    matchup_out = args.processed_dir / f"{args.league}_matchup_features.parquet"
    player_out = args.processed_dir / f"{args.league}_player_features.parquet"
    if matchup_feat.height > 0:
        matchup_feat.write_parquet(matchup_out)
    player_feat.write_parquet(player_out)

    manifest = {
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "league": args.league,
        "seasons": seasons,
        "sources": {"schedules": sched_src, "player_boxscore": player_src},
        "outputs": {
            "matchup_features": str(matchup_out) if matchup_feat.height > 0 else None,
            "player_features": str(player_out),
        },
        "row_counts": {
            "matchup_features": matchup_feat.height,
            "player_features": player_feat.height,
        },
    }
    manifest_path = args.processed_dir / f"{args.league}_dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {args.league} datasets -> {manifest_path}")


if __name__ == "__main__":
    main()