from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import norm

from config.settings import SETTINGS
from models.player_model import TwoStagePlayerModel

LEAGUE_DEFAULTS: dict[str, dict[str, tuple[str, str, str, float]]] = {
    "nba": {
        "points": ("minutes", "pts_per_min", "points", 5.0),
        "rebounds": ("minutes", "reb_per_min", "rebounds", 5.0),
        "assists": ("minutes", "ast_per_min", "assists", 5.0),
        "pra": ("minutes", "pts_per_min", "pra", 5.0),
    },
    "nfl": {
        "receiving_yards": ("targets", "ypt", "receiving_yards", 1.0),
        "rushing_yards": ("carries", "ypc", "rushing_yards", 1.0),
        "receptions": ("offense_snaps", "tprr_proxy", "receptions", 1.0),
    },
}


def _load_frame(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.suffix == ".parquet":
        return pl.read_parquet(path).to_pandas()
    if path.suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported file format: {path.suffix}")


def _split_historical_and_upcoming(
    df: pd.DataFrame,
    target_col: str,
    date_col: str = "game_date_utc",
    cal_fraction: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ordered = df.copy()
    if date_col in ordered.columns:
        ordered[date_col] = pd.to_datetime(ordered[date_col], utc=True, errors="coerce")
        ordered = ordered.sort_values(date_col).reset_index(drop=True)

    completed_mask = (
        ordered[target_col].notna()
        if target_col in ordered.columns
        else pd.Series(False, index=ordered.index)
    )
    completed = ordered.loc[completed_mask].copy()
    upcoming = ordered.loc[~completed_mask].copy()

    if len(completed) < 100:
        raise ValueError(
            f"Not enough completed player rows ({len(completed)}) for target '{target_col}'."
        )

    if date_col in completed.columns and completed[date_col].notna().any():
        unique_times = np.sort(completed[date_col].dropna().unique())
        cal_idx = min(
            len(unique_times) - 1,
            max(1, int(len(unique_times) * (1.0 - cal_fraction))),
        )
        cal_start = unique_times[cal_idx]
        train_df = completed[completed[date_col] < cal_start].copy()
        cal_df = completed[completed[date_col] >= cal_start].copy()
    else:
        split_at = max(1, int(len(completed) * (1.0 - cal_fraction)))
        train_df = completed.iloc[:split_at].copy()
        cal_df = completed.iloc[split_at:].copy()

    if len(train_df) == 0 or len(cal_df) == 0:
        split_at = max(1, int(len(completed) * (1.0 - cal_fraction)))
        train_df = completed.iloc[:split_at].copy()
        cal_df = completed.iloc[split_at:].copy()

    return train_df, cal_df, upcoming


def _estimate_bucketed_resid_std(
    model: TwoStagePlayerModel,
    cal_df: pd.DataFrame,
    n_bins: int = 5,
) -> tuple[pd.DataFrame, float]:
    """Compute residual std per predicted-total quantile bucket to handle heteroskedasticity."""
    cal_preds = model.predict(cal_df)
    y_true = cal_df[model.target_col].to_numpy(dtype=float)
    y_pred = cal_preds[f"pred_{model.target_col}"].to_numpy(dtype=float)
    resid = y_true - y_pred

    fallback_std = max(float(np.std(resid, ddof=1)) if len(resid) > 1 else model.total_resid_std, 0.5)
    bins_df = pd.DataFrame({"pred": y_pred, "resid": resid})
    bins_df["bin"] = pd.qcut(bins_df["pred"], q=min(n_bins, max(1, len(bins_df) // 25)), labels=False, duplicates="drop")

    table = (
        bins_df.groupby("bin", dropna=True)["resid"]
        .agg(
            n="count",
            std=lambda s: float(np.std(s, ddof=1)) if len(s) > 1 else fallback_std,
            min_pred="min",
            max_pred="max",
        )
        .reset_index()
    )
    table["std"] = table["std"].clip(lower=0.5)
    return table, fallback_std


def _score_prop_edges(
    scored: pd.DataFrame,
    props_df: pd.DataFrame | None,
    target_col: str,
    resid_bins: pd.DataFrame,
    fallback_std: float,
    edge_threshold: float,
    kelly_fraction: float,
    fee_rate: float,
) -> pd.DataFrame:
    out = scored.copy()

    if props_df is not None and len(props_df) > 0:
        mkt = props_df.copy()
        join_keys = [k for k in ("game_id", "player_id") if k in out.columns and k in mkt.columns]
        if "prop_type" in out.columns and "prop_type" in mkt.columns:
            join_keys.append("prop_type")

        if "pulled_at_utc" in mkt.columns:
            mkt = mkt.sort_values("pulled_at_utc").drop_duplicates(subset=join_keys, keep="last")
        else:
            mkt = mkt.drop_duplicates(subset=join_keys, keep="last")

        out = out.merge(mkt, on=join_keys, how="inner", suffixes=("", "_mkt"))

    if "prop_line" not in out.columns:
        out["prop_line"] = np.nan

    pred_col = f"pred_{target_col}"
    pred_mean = out[pred_col].to_numpy(dtype=float)

    # Map each prediction to its calibration residual-std bucket
    sigma = np.full(len(out), fallback_std, dtype=float)
    if len(resid_bins) > 0:
        edges = np.sort(
            np.unique(
                np.concatenate(
                    [
                        resid_bins["min_pred"].to_numpy(dtype=float),
                        resid_bins["max_pred"].to_numpy(dtype=float),
                    ]
                )
            )
        )
        if len(edges) >= 2:
            bin_idx = np.clip(np.digitize(pred_mean, edges[1:-1], right=True), 0, len(resid_bins) - 1)
            sigma = resid_bins["std"].to_numpy(dtype=float)[bin_idx]

    out["resid_sigma_used"] = sigma

    lines = pd.to_numeric(out["prop_line"], errors="coerce").to_numpy(dtype=float)
    valid_line = np.isfinite(lines)
    prob_over = np.full(len(out), np.nan, dtype=float)
    prob_over[valid_line] = np.clip(
        1.0 - norm.cdf(lines[valid_line], loc=pred_mean[valid_line], scale=sigma[valid_line]),
        1e-6,
        1.0 - 1e-6,
    )
    out["prob_over_model"] = prob_over
    out["prob_under_model"] = 1.0 - out["prob_over_model"]

    if "market_implied_prob" not in out.columns and "market_over_price" in out.columns:
        out["market_implied_prob"] = out["market_over_price"]

    if "market_implied_prob" in out.columns:
        fair_over = pd.to_numeric(out["market_implied_prob"], errors="coerce").clip(1e-4, 1.0 - 1e-4)
        fill_over = (
            pd.to_numeric(out["market_over_price"], errors="coerce").clip(1e-4, 1.0 - 1e-4)
            if "market_over_price" in out.columns
            else fair_over
        )
        fair_under = 1.0 - fair_over
        fill_under = (
            pd.to_numeric(out["market_under_price"], errors="coerce").clip(1e-4, 1.0 - 1e-4)
            if "market_under_price" in out.columns
            else fair_under
        )

        edge_over = out["prob_over_model"] - fair_over
        edge_under = out["prob_under_model"] - fair_under

        take_over = edge_over >= edge_threshold
        take_under = (~take_over) & (edge_under >= edge_threshold)

        out["side"] = np.where(take_over, "OVER", np.where(take_under, "UNDER", "PASS"))
        out["model_edge"] = np.where(take_over, edge_over, np.where(take_under, edge_under, np.maximum(edge_over, edge_under)))
        out["actionable_flag"] = out["side"] != "PASS"

        chosen_p = np.where(take_over, out["prob_over_model"], out["prob_under_model"])
        chosen_price = np.where(take_over, fill_over, fill_under)
        net_payout = (1.0 - chosen_price) * (1.0 - fee_rate)
        odds_b = np.where(chosen_price > 0, net_payout / chosen_price, 0.0)
        raw_kelly = np.where(odds_b > 0, (chosen_p * odds_b - (1.0 - chosen_p)) / odds_b, 0.0)

        out["suggested_bankroll_fraction"] = np.where(
            out["actionable_flag"],
            np.clip(raw_kelly * kelly_fraction, 0.0, 0.10),
            0.0,
        )
        out = out.sort_values("model_edge", ascending=False, na_position="last")

    return out


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score player props over/under edges with TwoStagePlayerModel.")
    parser.add_argument("--league", choices=("nfl", "nba"), required=True)
    parser.add_argument("--prop-target", type=str, required=True, help="e.g. points, pra, receiving_yards, rushing_yards")
    parser.add_argument("--features", type=Path, default=None, help="Path to player feature table parquet/csv.")
    parser.add_argument("--props-lines", type=Path, default=None, help="Path to prop lines/markets parquet/csv.")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--opportunity-col", type=str, default=None)
    parser.add_argument("--rate-col", type=str, default=None)
    parser.add_argument("--min-active-opp", type=float, default=None)
    parser.add_argument("--cal-fraction", type=float, default=0.15)
    parser.add_argument("--edge-threshold", type=float, default=0.04)
    parser.add_argument("--kelly-fraction", type=float, default=0.25)
    parser.add_argument("--fee-rate", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=SETTINGS.random_seed)
    parser.add_argument("--score-all-recent", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    SETTINGS.ensure_dirs()

    defaults = LEAGUE_DEFAULTS.get(args.league, {}).get(args.prop_target)
    opp_col = args.opportunity_col or (defaults[0] if defaults else "minutes")
    rate_col = args.rate_col or (defaults[1] if defaults else "pts_per_min")
    min_active = args.min_active_opp if args.min_active_opp is not None else (defaults[3] if defaults else 1.0)

    features_path = args.features or (SETTINGS.processed_dir / f"{args.league}_player_features.parquet")
    df = _load_frame(features_path)

    train_df, cal_df, upcoming_df = _split_historical_and_upcoming(
        df=df,
        target_col=args.prop_target,
        cal_fraction=args.cal_fraction,
    )

    if len(upcoming_df) == 0:
        if not args.score_all_recent:
            raise ValueError("No upcoming player rows found. Pass --score-all-recent to smoke test.")
        latest_ts = pd.to_datetime(df["game_date_utc"], utc=True, errors="coerce").max()
        upcoming_df = df[pd.to_datetime(df["game_date_utc"], utc=True, errors="coerce") == latest_ts].copy()

    model = TwoStagePlayerModel(
        opportunity_col=opp_col,
        rate_col=rate_col,
        target_col=args.prop_target,
        min_active_opp=min_active,
        random_state=args.seed,
    ).fit(train_df)

    resid_bins, fallback_std = _estimate_bucketed_resid_std(model, cal_df)

    raw_preds = model.predict(upcoming_df)
    context_cols = [
        c
        for c in (
            "league",
            "season",
            "week",
            "game_id",
            "game_date_utc",
            "team_key",
            "team_abbr",
            "player_id",
            "player_name",
            "position",
        )
        if c in upcoming_df.columns and c not in raw_preds.columns
    ]
    scored = pd.concat(
        [upcoming_df[context_cols].reset_index(drop=True), raw_preds.reset_index(drop=True)],
        axis=1,
    )
    scored["prop_type"] = args.prop_target

    props_df = _load_frame(args.props_lines) if args.props_lines is not None else None
    edge_table = _score_prop_edges(
        scored=scored,
        props_df=props_df,
        target_col=args.prop_target,
        resid_bins=resid_bins,
        fallback_std=fallback_std,
        edge_threshold=args.edge_threshold,
        kelly_fraction=args.kelly_fraction,
        fee_rate=args.fee_rate,
    )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = (args.output_dir or (SETTINGS.processed_dir / "prop_preds")) / f"{args.league}_{args.prop_target}_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    edge_table_pl = pl.from_pandas(edge_table)
    edge_table_pl.write_parquet(out_dir / "prop_edge_table.parquet")
    edge_table.to_csv(out_dir / "prop_edge_table.csv", index=False)
    resid_bins.to_csv(out_dir / "calibration_resid_bins.csv", index=False)

    manifest = {
        "run_id": run_id,
        "league": args.league,
        "prop_target": args.prop_target,
        "opportunity_col": opp_col,
        "rate_col": rate_col,
        "min_active_opp": min_active,
        "train_rows": int(len(train_df)),
        "cal_rows": int(len(cal_df)),
        "scored_rows": int(len(edge_table)),
        "actionable_rows": int(edge_table["actionable_flag"].sum()) if "actionable_flag" in edge_table else 0,
        "fallback_resid_std": fallback_std,
        "edge_threshold": args.edge_threshold,
        "kelly_fraction": args.kelly_fraction,
        "fee_rate": args.fee_rate,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Wrote prop edge table to {out_dir}")
    print(edge_table.head(15).to_string(index=False))


if __name__ == "__main__":
    main()