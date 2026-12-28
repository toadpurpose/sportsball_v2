from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import polars as pl

from backtest.walk_forward import WalkForwardConfig, run_walk_forward_backtest
from config.settings import SETTINGS
from models.matchup_model import MatchupModel


def _load_frame(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Feature table not found: {path}")
    if path.suffix == ".parquet":
        return pl.read_parquet(path).to_pandas()
    if path.suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported file format: {path.suffix}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run walk-forward backtest for NFL/NBA matchups.")
    parser.add_argument("--league", choices=("nfl", "nba"), required=True)
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to processed matchup features parquet/csv. Defaults to data/processed/<league>_matchup_features.parquet",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--min-train-rows", type=int, default=200)
    parser.add_argument("--cal-fraction", type=float, default=0.15)
    parser.add_argument("--edge-threshold", type=float, default=0.03)
    parser.add_argument("--stake-per-bet", type=float, default=1.0)
    parser.add_argument("--fee-rate", type=float, default=0.0)
    parser.add_argument("--calibration-method", choices=("sigmoid", "isotonic"), default="sigmoid")
    parser.add_argument("--market-prob-col", type=str, default="market_implied_prob")
    parser.add_argument("--market-price-col", type=str, default="market_yes_price")
    parser.add_argument("--seed", type=int, default=SETTINGS.random_seed)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    SETTINGS.ensure_dirs()

    input_path = args.input or (SETTINGS.processed_dir / f"{args.league}_matchup_features.parquet")
    df = _load_frame(input_path)

    market_prob_col = args.market_prob_col if args.market_prob_col in df.columns else None
    market_price_col = args.market_price_col if args.market_price_col in df.columns else None

    cfg = WalkForwardConfig(
        n_splits=args.n_splits,
        min_train_rows=args.min_train_rows,
        cal_fraction=args.cal_fraction,
        edge_threshold=args.edge_threshold,
        stake_per_bet=args.stake_per_bet,
        fee_rate=args.fee_rate,
        market_prob_col=market_prob_col,
        market_price_col=market_price_col,
    )

    summary_df, preds_df = run_walk_forward_backtest(
        df=df,
        cfg=cfg,
        model_factory=lambda: MatchupModel(
            calibration_method=args.calibration_method,
            random_state=args.seed,
        ),
    )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = (args.output_dir or (SETTINGS.processed_dir / "runs")) / f"{args.league}_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    metrics_parquet = run_dir / "fold_metrics.parquet"
    metrics_csv = run_dir / "fold_metrics.csv"
    preds_parquet = run_dir / "oof_predictions.parquet"
    manifest_path = run_dir / "manifest.json"

    pl.from_pandas(summary_df).write_parquet(metrics_parquet)
    summary_df.to_csv(metrics_csv, index=False)
    pl.from_pandas(preds_df).write_parquet(preds_parquet)

    aggregate_metrics = {
        "folds": int(len(summary_df)),
        "total_games": float(summary_df["n_games"].sum()) if "n_games" in summary_df else 0.0,
        "mean_mae_margin": float(summary_df["mae_margin"].mean()) if "mae_margin" in summary_df else None,
        "mean_mae_total": float(summary_df["mae_total"].mean()) if "mae_total" in summary_df else None,
        "mean_brier_model": float(summary_df["brier_model"].mean()) if "brier_model" in summary_df else None,
        "mean_logloss_model": float(summary_df["logloss_model"].mean()) if "logloss_model" in summary_df else None,
        "total_bets": float(summary_df["n_bets"].sum()) if "n_bets" in summary_df else 0.0,
        "total_pnl": float(summary_df["pnl"].sum()) if "pnl" in summary_df else None,
    }

    manifest = {
        "run_id": run_id,
        "league": args.league,
        "input_path": str(input_path),
        "seed": args.seed,
        "calibration_method": args.calibration_method,
        "config": {
            "n_splits": cfg.n_splits,
            "min_train_rows": cfg.min_train_rows,
            "cal_fraction": cfg.cal_fraction,
            "edge_threshold": cfg.edge_threshold,
            "stake_per_bet": cfg.stake_per_bet,
            "fee_rate": cfg.fee_rate,
            "market_prob_col": cfg.market_prob_col,
            "market_price_col": cfg.market_price_col,
        },
        "aggregate": aggregate_metrics,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Saved backtest artifacts to {run_dir}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()