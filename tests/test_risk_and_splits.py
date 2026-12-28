from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from backtest.walk_forward import WalkForwardConfig, generate_expanding_splits, simulate_binary_market_edge
from pipelines.apply_risk_caps import RiskLimits, apply_risk_filters


def _make_matchup_history(n_days: int = 12, games_per_day: int = 4) -> pd.DataFrame:
    start = datetime(2026, 11, 1, 18, 0, tzinfo=timezone.utc)
    rows: list[dict] = []
    for d in range(n_days):
        dt = start + timedelta(days=d)
        for g in range(games_per_day):
            game_id = f"g_{d:02d}_{g:02d}"
            home_win = int((d + g) % 2 == 0)
            margin = 6.0 if home_win else -5.0
            rows.append(
                {
                    "game_id": game_id,
                    "team_abbr": f"T{g}",
                    "is_home": True,
                    "game_date_utc": dt,
                    "margin": margin,
                    "total_points": 220.0 + g,
                    "team_win": home_win,
                    "market_implied_prob": 0.55 if home_win else 0.45,
                    "market_yes_price": 0.56 if home_win else 0.46,
                }
            )
            # Duplicate away perspective to verify single-row-per-game deduplication in eval
            rows.append(
                {
                    "game_id": game_id,
                    "team_abbr": f"O{g}",
                    "is_home": False,
                    "game_date_utc": dt,
                    "margin": -margin,
                    "total_points": 220.0 + g,
                    "team_win": 1 - home_win,
                    "market_implied_prob": 0.45 if home_win else 0.55,
                    "market_yes_price": 0.46 if home_win else 0.56,
                }
            )
    return pd.DataFrame(rows)


def test_expanding_splits_have_no_timestamp_leakage() -> None:
    df = _make_matchup_history(n_days=14, games_per_day=3)
    splits = generate_expanding_splits(
        df=df,
        date_col="game_date_utc",
        n_splits=4,
        min_train_rows=20,
        cal_fraction=0.2,
    )
    assert len(splits) > 0

    for train_df, cal_df, test_df in splits:
        train_max = pd.to_datetime(train_df["game_date_utc"], utc=True).max()
        cal_min = pd.to_datetime(cal_df["game_date_utc"], utc=True).min()
        cal_max = pd.to_datetime(cal_df["game_date_utc"], utc=True).max()
        test_min = pd.to_datetime(test_df["game_date_utc"], utc=True).min()

        assert train_max < cal_min, "Calibration set overlaps or precedes training cutoff"
        assert cal_max < test_min, "Test set overlaps or precedes calibration cutoff"

        overlap_games = set(train_df["game_id"]) & set(test_df["game_id"])
        assert not overlap_games, f"Games leaked across train/test: {overlap_games}"


def test_same_game_correlation_haircut_and_per_game_cap() -> None:
    slate = pd.DataFrame(
        [
            {
                "game_id": "g1",
                "team_abbr": "BOS",
                "model_edge": 0.12,
                "suggested_bankroll_fraction": 0.06,
                "actionable_flag": True,
            }
        ]
    )
    props = pd.DataFrame(
        [
            {
                "game_id": "g1",
                "player_id": "p1",
                "prop_type": "points",
                "side": "OVER",
                "model_edge": 0.10,
                "suggested_bankroll_fraction": 0.04,
                "actionable_flag": True,
            },
            {
                "game_id": "g1",
                "player_id": "p2",
                "prop_type": "rebounds",
                "side": "OVER",
                "model_edge": 0.07,
                "suggested_bankroll_fraction": 0.04,
                "actionable_flag": True,
            },
        ]
    )

    limits = RiskLimits(
        max_single_matchup=0.05,
        max_single_prop=0.03,
        max_exposure_per_game=0.08,
        same_game_correlation_haircut=0.70,
        max_total_slate_exposure=0.25,
    )
    out = apply_risk_filters(slate_df=slate, prop_df=props, limits=limits)
    executed = out[out["execute_flag"]]

    # Primary bet is capped at single matchup limit (0.05); secondary bets get haircutted & game-capped
    primary = executed[executed["bet_kind"] == "matchup"].iloc[0]
    assert primary["risk_adjusted_stake"] == pytest.approx(0.05)

    g1_total = executed[executed["game_id"] == "g1"]["risk_adjusted_stake"].sum()
    assert g1_total <= limits.max_exposure_per_game + 1e-9

    secondary_props = executed[(executed["game_id"] == "g1") & (executed["bet_kind"] == "prop")]
    assert (secondary_props["risk_reason"].str.contains("haircut")).all()


def test_per_player_cap_rejects_duplicate_props() -> None:
    props = pd.DataFrame(
        [
            {
                "game_id": "g1",
                "player_id": "p1",
                "prop_type": "points",
                "side": "OVER",
                "model_edge": 0.09,
                "suggested_bankroll_fraction": 0.02,
                "actionable_flag": True,
            },
            {
                "game_id": "g1",
                "player_id": "p1",
                "prop_type": "assists",
                "side": "OVER",
                "model_edge": 0.06,
                "suggested_bankroll_fraction": 0.02,
                "actionable_flag": True,
            },
        ]
    )

    limits = RiskLimits(max_props_per_player=1, max_exposure_per_player=0.03)
    out = apply_risk_filters(prop_df=props, limits=limits)

    executed = out[out["execute_flag"]]
    rejected = out[~out["execute_flag"]]
    assert len(executed) == 1
    assert len(rejected) == 1
    assert rejected.iloc[0]["risk_reason"] == "rejected_max_props_per_player"


def test_total_slate_exposure_scales_proportionally() -> None:
    slate = pd.DataFrame(
        [
            {"game_id": f"g{i}", "team_abbr": f"T{i}", "model_edge": 0.08, "suggested_bankroll_fraction": 0.05, "actionable_flag": True}
            for i in range(10)
        ]
    )

    limits = RiskLimits(
        max_single_matchup=0.05,
        max_exposure_per_game=0.08,
        max_total_slate_exposure=0.20,
    )
    out = apply_risk_filters(slate_df=slate, limits=limits)
    total_stake = out.loc[out["execute_flag"], "risk_adjusted_stake"].sum()

    assert total_stake == pytest.approx(limits.max_total_slate_exposure, abs=1e-6)
    assert out.loc[out["execute_flag"], "risk_reason"].str.contains("slate_scaled").all()


def test_simulate_binary_market_edge_handles_no_qualifying_bets() -> None:
    eval_df = pd.DataFrame({"market_implied_prob": [0.60, 0.65], "market_yes_price": [0.61, 0.66]})
    preds = np.array([0.55, 0.58])
    outcomes = np.array([1, 0])
    cfg = WalkForwardConfig(edge_threshold=0.05)

    metrics = simulate_binary_market_edge(eval_df=eval_df, pred_prob=preds, outcome=outcomes, cfg=cfg)
    assert metrics["n_bets"] == 0.0
    assert metrics["pnl"] == 0.0
    assert metrics["roi"] == 0.0