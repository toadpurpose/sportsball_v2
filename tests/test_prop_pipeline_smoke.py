from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from pipelines import generate_prop_preds


def _build_synthetic_nba_player_features(
    n_games: int = 80,
    players_per_game: int = 8,
    upcoming_games: int = 2,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = datetime(2026, 10, 20, 19, 0, tzinfo=timezone.utc)
    rows: list[dict] = []

    for g in range(n_games):
        game_id = f"nba_g_{g:04d}"
        dt = start + timedelta(days=g // 2, hours=(g % 2) * 2)
        is_upcoming = g >= n_games - upcoming_games

        for p in range(players_per_game):
            player_id = f"p_{p:02d}"
            base_mins = 20.0 + p * 2.0
            base_rate = 0.55 + (p % 4) * 0.12

            minutes_roll5 = float(np.clip(base_mins + rng.normal(0.0, 2.0), 8.0, 38.0))
            rate_roll10 = float(np.clip(base_rate + rng.normal(0.0, 0.08), 0.25, 1.35))
            opp_def_roll5 = float(rng.normal(112.0, 4.0))
            pace_roll5 = float(rng.normal(100.0, 3.0))

            if is_upcoming:
                minutes = np.nan
                pts_per_min = np.nan
                points = np.nan
            else:
                minutes = float(np.clip(minutes_roll5 + rng.normal(0.0, 3.5), 0.0, 44.0))
                pts_per_min = float(np.clip(rate_roll10 + rng.normal(0.0, 0.12), 0.0, 2.0))
                points = float(max(0.0, minutes * pts_per_min + rng.normal(0.0, 2.5)))

            rows.append(
                {
                    "league": "nba",
                    "season": 2026,
                    "game_id": game_id,
                    "game_date_utc": dt.isoformat(),
                    "team_key": f"T{p % 4}",
                    "player_id": player_id,
                    "player_name": f"Player {p}",
                    "position": "G" if p % 2 == 0 else "F",
                    "minutes_roll5_mean": minutes_roll5,
                    "active_pts_per_min_roll10": rate_roll10,
                    "opp_drtg_est_roll5_mean": opp_def_roll5,
                    "expected_pace_roll5": pace_roll5,
                    "minutes": minutes,
                    "pts_per_min": pts_per_min,
                    "points": points,
                }
            )

    return pd.DataFrame(rows)


def _build_synthetic_prop_lines(player_df: pd.DataFrame) -> pd.DataFrame:
    upcoming = player_df[player_df["points"].isna()].copy()
    rng = np.random.default_rng(99)
    lines = upcoming["minutes_roll5_mean"] * upcoming["active_pts_per_min_roll10"] + rng.normal(
        -1.5, 2.5, size=len(upcoming)
    )
    market_prob = np.clip(0.50 + rng.normal(0.0, 0.08, size=len(upcoming)), 0.25, 0.75)

    return pd.DataFrame(
        {
            "game_id": upcoming["game_id"].values,
            "player_id": upcoming["player_id"].values,
            "prop_type": "points",
            "prop_line": np.round(lines * 2.0) / 2.0,
            "market_implied_prob": market_prob,
            "market_over_price": np.clip(market_prob + 0.02, 0.20, 0.85),
            "market_under_price": np.clip((1.0 - market_prob) + 0.02, 0.20, 0.85),
            "pulled_at_utc": datetime(2026, 12, 20, 17, 0, tzinfo=timezone.utc).isoformat(),
        }
    )


def test_generate_prop_preds_pipeline_smoke(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    player_df = _build_synthetic_nba_player_features(
        n_games=80,
        players_per_game=8,
        upcoming_games=2,
    )
    props_df = _build_synthetic_prop_lines(player_df)

    features_path = tmp_path / "nba_player_features.parquet"
    props_path = tmp_path / "nba_prop_lines.parquet"
    out_root = tmp_path / "prop_preds"

    pl.from_pandas(player_df).write_parquet(features_path)
    pl.from_pandas(props_df).write_parquet(props_path)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_prop_preds.py",
            "--league",
            "nba",
            "--prop-target",
            "points",
            "--features",
            str(features_path),
            "--props-lines",
            str(props_path),
            "--output-dir",
            str(out_root),
            "--cal-fraction",
            "0.2",
            "--edge-threshold",
            "0.02",
            "--kelly-fraction",
            "0.25",
            "--fee-rate",
            "0.02",
        ],
    )

    generate_prop_preds.main()

    run_dirs = sorted(out_root.glob("nba_points_*"))
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]

    edge_table = pl.read_parquet(run_dir / "prop_edge_table.parquet")
    bins_csv = pd.read_csv(run_dir / "calibration_resid_bins.csv")
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))

    assert edge_table.height == 16  # 2 upcoming games x 8 players
    expected_cols = {
        "pred_minutes",
        "pred_pts_per_min",
        "pred_points",
        "resid_sigma_used",
        "prob_over_model",
        "prob_under_model",
        "side",
        "model_edge",
        "actionable_flag",
        "suggested_bankroll_fraction",
    }
    assert expected_cols <= set(edge_table.columns)
    assert set(edge_table["side"].unique().to_list()) <= {"OVER", "UNDER", "PASS"}
    assert edge_table["suggested_bankroll_fraction"].min() >= 0.0
    assert edge_table["suggested_bankroll_fraction"].max() <= 0.10
    assert (edge_table["resid_sigma_used"] >= 0.5).all()
    assert len(bins_csv) >= 1
    assert manifest["scored_rows"] == 16