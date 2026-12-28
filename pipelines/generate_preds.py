from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import polars as pl

from config.settings import SETTINGS
from models.matchup_model import MatchupModel


def _load_frame(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.suffix == ".parquet":
        return pl.read_parquet(path).to_pandas()
    if path.suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported file format: {path.suffix}")


def _team_key_col(df: pd.DataFrame) -> str | None:
    for col in ("team_abbr", "team_key"):
        if col in df.columns:
            return col
    return None


def _split_historical_and_upcoming(
    df: pd.DataFrame,
    date_col: str = "game_date_utc",
    target_col: str = "team_win",
    cal_fraction: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ordered = df.copy()
    ordered[date_col] = pd.to_datetime(ordered[date_col], utc=True, errors="coerce")
    ordered = ordered.sort_values(date_col).reset_index(drop=True)

    completed_mask = ordered[target_col].notna() if target_col in ordered.columns else pd.Series(False, index=ordered.index)
    completed = ordered.loc[completed_mask].copy()
    upcoming = ordered.loc[~completed_mask].copy()

    if len(completed) < 50:
        raise ValueError(f"Not enough completed historical rows ({len(completed)}) to fit MatchupModel.")

    unique_times = np.sort(completed[date_col].dropna().unique())
    cal_idx = min(len(unique_times) - 1, max(1, int(len(unique_times) * (1.0 - cal_fraction))))
    cal_start = unique_times[cal_idx]

    train_df = completed[completed[date_col] < cal_start].copy()
    cal_df = completed[completed[date_col] >= cal_start].copy()
    if len(train_df) == 0 or len(cal_df) == 0:
        split_at = max(1, int(len(completed) * (1.0 - cal_fraction)))
        train_df = completed.iloc[:split_at].copy()
        cal_df = completed.iloc[split_at:].copy()

    return train_df, cal_df, upcoming


def _compute_market_edge_table(
    preds: pd.DataFrame,
    markets_df: pd.DataFrame | None,
    edge_threshold: float,
    kelly_fraction: float,
    fee_rate: float,
) -> pd.DataFrame:
    out = preds.copy()
    team_col = _team_key_col(out)

    if markets_df is not None and len(markets_df) > 0:
        mkt = markets_df.copy()
        join_keys = ["game_id"]
        mkt_team_col = _team_key_col(mkt)
        if team_col and mkt_team_col:
            if team_col != mkt_team_col:
                mkt = mkt.rename(columns={mkt_team_col: team_col})
            join_keys.append(team_col)

        # Keep latest snapshot per contract if multiple pulls exist
        if "pulled_at_utc" in mkt.columns:
            mkt = mkt.sort_values("pulled_at_utc").drop_duplicates(subset=join_keys, keep="last")
        else:
            mkt = mkt.drop_duplicates(subset=join_keys, keep="last")

        out = out.merge(mkt, on=join_keys, how="left", suffixes=("", "_mkt"))

    if "market_implied_prob" not in out.columns and "market_yes_price" in out.columns:
        out["market_implied_prob"] = out["market_yes_price"]

    if "market_implied_prob" in out.columns:
        fair_p = pd.to_numeric(out["market_implied_prob"], errors="coerce").clip(1e-4, 1.0 - 1e-4)
        fill_price = (
            pd.to_numeric(out["market_yes_price"], errors="coerce").clip(1e-4, 1.0 - 1e-4)
            if "market_yes_price" in out.columns
            else fair_p
        )
        model_p = out["win_prob_calibrated"].clip(1e-6, 1.0 - 1e-6)

        out["model_edge"] = model_p - fair_p
        out["actionable_flag"] = out["model_edge"] >= edge_threshold

        # Binary contract Kelly sizing adjusted for winnings fee: f* = (p * b - q) / b where b = ((1 - price) * (1 - fee)) / price
        net_payout_if_win = (1.0 - fill_price) * (1.0 - fee_rate)
        odds_b = np.where(fill_price > 0, net_payout_if_win / fill_price, 0.0)
        raw_kelly = np.where(odds_b > 0, (model_p * odds_b - (1.0 - model_p)) / odds_b, 0.0)
        out["suggested_bankroll_fraction"] = np.where(
            out["actionable_flag"],
            np.clip(raw_kelly * kelly_fraction, 0.0, 0.25),
            0.0,
        )
        out = out.sort_values("model_edge", ascending=False, na_position="last")

    return out


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit MatchupModel and score upcoming NFL/NBA slates.")
    parser.add_argument("--league", choices=("nfl", "nba"), required=True)
    parser.add_argument("--features", type=Path, default=None, help="Path to matchup features parquet/csv.")
    parser.add_argument("--markets", type=Path, default=None, help="Optional normalized markets table parquet/csv.")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--cal-fraction", type=float, default=0.15)
    parser.add_argument("--edge-threshold", type=float, default=0.03)
    parser.add_argument("--kelly-fraction", type=float, default=0.25)
    parser.add_argument("--fee-rate", type=float, default=0.02)
    parser.add_argument("--calibration-method", choices=("sigmoid", "isotonic"), default="sigmoid")
    parser.add_argument("--seed", type=int, default=SETTINGS.random_seed)
    parser.add_argument(
        "--score-all-recent",
        action="store_true",
        help="If there are no null-target upcoming rows, score the most recent slate for smoke testing.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    SETTINGS.ensure_dirs()

    features_path = args.features or (SETTINGS.processed_dir / f"{args.league}_matchup_features.parquet")
    df = _load_frame(features_path)

    train_df, cal_df, upcoming_df = _split_historical_and_upcoming(
        df=df,
        cal_fraction=args.cal_fraction,
    )

    if len(upcoming_df) == 0:
        if not args.score_all_recent:
            raise ValueError("No upcoming slate rows found (team_win is all non-null). Pass --score-all-recent to test.")
        latest_ts = pd.to_datetime(df["game_date_utc"], utc=True, errors="coerce").max()
        upcoming_df = df[pd.to_datetime(df["game_date_utc"], utc=True, errors="coerce") == latest_ts].copy()

    model = MatchupModel(
        calibration_method=args.calibration_method,
        random_state=args.seed,
    ).fit(train_df=train_df, cal_df=cal_df)

    raw_preds = model.predict(upcoming_df)
    # Preserve context columns from upcoming_df alongside predictions
    context_cols = [
        c for c in ("league", "season", "week", "game_id", "game_date_utc", "team_abbr", "opp_abbr", "team_key", "opp_key", "is_home", "spread_line", "total_line")
        if c in upcoming_df.columns and c not in raw_preds.columns
    ]
    scored = pd.concat([upcoming_df[context_cols].reset_index(drop=True), raw_preds.reset_index(drop=True)], axis=1)

    markets_df = _load_frame(args.markets) if args.markets is not None else None
    edge_table = _compute_market_edge_table(
        preds=scored,
        markets_df=markets_df,
        edge_threshold=args.edge_threshold,
        kelly_fraction=args.kelly_fraction,
        fee_rate=args.fee_rate,
    )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = (args.output_dir or (SETTINGS.processed_dir / "preds")) / f"{args.league}_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    edge_parquet = out_dir / "slate_edge_table.parquet"
    edge_csv = out_dir / "slate_edge_table.csv"
    manifest_path = out_dir / "manifest.json"

    pl.from_pandas(edge_table).write_parquet(edge_parquet)
    edge_table.to_csv(edge_csv, index=False)

    manifest = {
        "run_id": run_id,
        "league": args.league,
        "features_path": str(features_path),
        "markets_path": str(args.markets) if args.markets else None,
        "train_rows": int(len(train_df)),
        "cal_rows": int(len(cal_df)),
        "scored_rows": int(len(edge_table)),
        "actionable_rows": int(edge_table["actionable_flag"].sum()) if "actionable_flag" in edge_table else 0,
        "edge_threshold": args.edge_threshold,
        "kelly_fraction": args.kelly_fraction,
        "fee_rate": args.fee_rate,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Wrote slate predictions and edge table to {out_dir}")
    print(edge_table.head(15).to_string(index=False))


if __name__ == "__main__":
    main()