from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from config.settings import SETTINGS
from pipelines import generate_preds, train_and_eval


def _build_synthetic_matchups(
    n_games: int = 120,
    include_upcoming: bool = True,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = datetime(2026, 10, 1, 18, 0, tzinfo=timezone.utc)
    rows: list[dict] = []

    for i in range(n_games):
        game_id = f"nba_g_{i:04d}"
        dt = start + timedelta(days=i // 2, hours=(i % 2) * 3)
        home_abbr = f"H{i % 6}"
        away_abbr = f"A{(i + 2) % 6}"

        prior_diff = float(rng.normal(0.0, 4.0))
        pace = float(rng.normal(100.0, 3.0))
        spread_line = -prior_diff + float(rng.normal(0.0, 1.5))
        total_line = 224.0 + float(rng.normal(0.0, 6.0))

        is_upcoming = include_upcoming and i >= n_games - 6
        if is_upcoming:
            home_score = np.nan
            away_score = np.nan
            margin = np.nan
            total_points = np.nan
            team_win = np.nan
        else:
            margin = prior_diff + float(rng.normal(2.0, 8.0))
            total_points = total_line + float(rng.normal(0.0, 10.0))
            home_score = 0.5 * (total_points + margin)
            away_score = 0.5 * (total_points - margin)
            team_win = int(margin > 0)

        base_feat = {
            "league": "nba",
            "season": 2026,
            "game_id": game_id,
            "game_date_utc": dt.isoformat(),
            "rest_days": float(rng.choice([1.0, 2.0, 3.0])),
            "opp_rest_days": float(rng.choice([1.0, 2.0, 3.0])),
            "expected_pace_roll5": pace,
            "diff_net_rtg_roll5": prior_diff * 0.8,
            "epa_per_play_roll3_mean": prior_diff * 0.03,
            "opp_epa_per_play_roll3_mean": -prior_diff * 0.02,
            "total_line": total_line,
            "market_implied_prob": float(np.clip(0.5 + prior_diff * 0.03, 0.15, 0.85)),
            "market_yes_price": float(np.clip(0.51 + prior_diff * 0.03, 0.16, 0.86)),
            "points_for": home_score,
            "points_against": away_score,
            "margin": margin,
            "total_points": total_points,
            "team_win": team_win,
        }

        rows.append(
            {
                **base_feat,
                "team_abbr": home_abbr,
                "opp_abbr": away_abbr,
                "is_home": True,
                "spread_line": spread_line,
            }
        )
        rows.append(
            {
                **base_feat,
                "team_abbr": away_abbr,
                "opp_abbr": home_abbr,
                "is_home": False,
                "spread_line": -spread_line,
                "margin": np.nan if is_upcoming else -margin,
                "team_win": np.nan if is_upcoming else 1 - team_win,
                "market_implied_prob": 1.0 - base_feat["market_implied_prob"],
                "market_yes_price": 1.0 - base_feat["market_yes_price"],
            }
        )

    return pd.DataFrame(rows)


def _build_synthetic_markets(matchups: pd.DataFrame) -> pd.DataFrame:
    upcoming = matchups[matchups["team_win"].isna()].copy()
    return pd.DataFrame(
        {
            "game_id": upcoming["game_id"],
            "team_abbr": upcoming["team_abbr"],
            "market_implied_prob": upcoming["market_implied_prob"],
            "market_yes_price": upcoming["market_yes_price"],
            "pulled_at_utc": datetime(2026, 12, 20, 16, 0, tzinfo=timezone.utc).isoformat(),
        }
    )


def _run_module_main(monkeypatch: pytest.MonkeyPatch, module_main, argv: list[str]) -> None:
    monkeypatch.setattr(sys, "argv", argv)
    module_main()


def test_train_and_eval_pipeline_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    matchups = _build_synthetic_matchups(n_games=120, include_upcoming=False)
    features_path = tmp_path / "nba_matchup_features.parquet"
    out_root = tmp_path / "runs"
    pl.from_pandas(matchups).write_parquet(features_path)

    monkeypatch.setattr(SETTINGS, "data_dir", tmp_path / "data")

    _run_module_main(
        monkeypatch,
        train_and_eval.main,
        [
            "train_and_eval.py",
            "--league",
            "nba",
            "--input",
            str(features_path),
            "--output-dir",
            str(out_root),
            "--n-splits",
            "3",
            "--min-train-rows",
            "40",
            "--edge-threshold",
            "0.02",
        ],
    )

    run_dirs = sorted(out_root.glob("nba_*"))
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]

    fold_metrics = pl.read_parquet(run_dir / "fold_metrics.parquet")
    oof_preds = pl.read_parquet(run_dir / "oof_predictions.parquet")
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))

    assert fold_metrics.height >= 1
    assert {"fold", "mae_margin", "mae_total", "brier_model", "logloss_model"} <= set(fold_metrics.columns)
    assert oof_preds.height > 0
    assert oof_preds["game_id"].n_unique() == oof_preds.height, "Expected 1 row per game after dedupe"
    assert manifest["league"] == "nba"
    assert manifest["folds"] == fold_metrics.height


def test_generate_preds_pipeline_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    matchups = _build_synthetic_matchups(n_games=126, include_upcoming=True)
    markets = _build_synthetic_markets(matchups)

    features_path = tmp_path / "nba_matchup_features.parquet"
    markets_path = tmp_path / "nba_markets.parquet"
    out_root = tmp_path / "preds"

    pl.from_pandas(matchups).write_parquet(features_path)
    pl.from_pandas(markets).write_parquet(markets_path)

    _run_module_main(
        monkeypatch,
        generate_preds.main,
        [
            "generate_preds.py",
            "--league",
            "nba",
            "--features",
            str(features_path),
            "--markets",
            str(markets_path),
            "--output-dir",
            str(out_root),
            "--edge-threshold",
            "0.01",
            "--kelly-fraction",
            "0.25",
            "--fee-rate",
            "0.02",
        ],
    )

    pred_dirs = sorted(out_root.glob("nba_*"))
    assert len(pred_dirs) == 1
    pred_dir = pred_dirs[0]

    edge_df = pl.read_parquet(pred_dir / "slate_edge_table.parquet")
    manifest = json.loads((pred_dir / "manifest.json").read_text(encoding="utf-8"))

    assert edge_df.height == 12  # 6 upcoming games x 2 team rows
    assert {"win_prob_calibrated", "model_edge", "actionable_flag", "suggested_bankroll_fraction"} <= set(
        edge_df.columns
    )
    assert edge_df["suggested_bankroll_fraction"].min() >= 0.0
    assert edge_df["suggested_bankroll_fraction"].max() <= 0.25
    assert manifest["scored_rows"] == 12