from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import polars as pl


@dataclass(frozen=True)
class RiskLimits:
    # Individual position caps (fraction of bankroll)
    max_single_matchup: float = 0.05
    max_single_prop: float = 0.025

    # Correlation / concentration caps
    max_props_per_player: int = 1
    max_exposure_per_player: float = 0.03
    max_exposure_per_game: float = 0.08
    same_game_correlation_haircut: float = 0.70  # scale down additional bets in the same game_id

    # Portfolio-level cap
    max_total_slate_exposure: float = 0.25
    min_actionable_stake: float = 0.0025  # drop dust orders below 0.25% of bankroll


def _load_frame(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.suffix == ".parquet":
        return pl.read_parquet(path).to_pandas()
    if path.suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported file format: {path.suffix}")


def _normalize_bets(df: pd.DataFrame, bet_kind: str) -> pd.DataFrame:
    if df is None or len(df) == 0:
        return pd.DataFrame()

    out = df.copy()
    if "actionable_flag" in out.columns:
        out = out[out["actionable_flag"].fillna(False).astype(bool)].copy()
    if len(out) == 0:
        return pd.DataFrame()

    out["bet_kind"] = bet_kind
    out["raw_stake"] = pd.to_numeric(out.get("suggested_bankroll_fraction", 0.0), errors="coerce").fillna(0.0)
    out["model_edge"] = pd.to_numeric(out.get("model_edge", 0.0), errors="coerce").fillna(0.0)

    if "game_id" not in out.columns:
        out["game_id"] = "UNKNOWN_GAME"
    if "player_id" not in out.columns:
        out["player_id"] = None
    if "prop_type" not in out.columns:
        out["prop_type"] = "matchup" if bet_kind == "matchup" else "unknown_prop"
    if "side" not in out.columns:
        out["side"] = "WIN" if bet_kind == "matchup" else "OVER"

    return out[out["raw_stake"] > 0.0].copy()


def apply_risk_filters(
    slate_df: pd.DataFrame | None = None,
    prop_df: pd.DataFrame | None = None,
    limits: RiskLimits = RiskLimits(),
) -> pd.DataFrame:
    """
    Greedy edge-priority risk allocator:
      1. Sort all actionable matchup and prop bets by descending model_edge.
      2. Cap each single bet, per-player count/exposure, and per-game exposure.
      3. Apply a haircut to secondary correlated bets within the same game_id.
      4. Scale total slate exposure proportionally if aggregate stakes exceed max_total_slate_exposure.
    """
    parts = [
        _normalize_bets(slate_df if slate_df is not None else pd.DataFrame(), "matchup"),
        _normalize_bets(prop_df if prop_df is not None else pd.DataFrame(), "prop"),
    ]
    parts = [p for p in parts if len(p) > 0]
    if not parts:
        return pd.DataFrame()

    bets = pd.concat(parts, ignore_index=True)
    bets = bets.sort_values(["model_edge", "raw_stake"], ascending=[False, False]).reset_index(drop=True)

    game_exposure: dict[str, float] = {}
    game_bet_count: dict[str, int] = {}
    player_exposure: dict[str, float] = {}
    player_prop_count: dict[str, int] = {}

    approved_stakes: list[float] = []
    reasons: list[str] = []

    for row in bets.itertuples(index=False):
        game_id = str(row.game_id)
        player_id = str(row.player_id) if pd.notna(row.player_id) else None
        bet_kind = str(row.bet_kind)
        stake = float(row.raw_stake)
        notes: list[str] = []

        # 1. Single-bet cap
        single_cap = limits.max_single_matchup if bet_kind == "matchup" else limits.max_single_prop
        if stake > single_cap:
            stake = single_cap
            notes.append(f"capped_single({single_cap:.4f})")

        # 2. Same-game correlation haircut for 2nd+ bet in the same game
        n_game_prev = game_bet_count.get(game_id, 0)
        if n_game_prev > 0:
            haircut_factor = limits.same_game_correlation_haircut ** n_game_prev
            stake *= haircut_factor
            notes.append(f"same_game_haircut(x{haircut_factor:.2f})")

        # 3. Per-player count and exposure caps (props only)
        if bet_kind == "prop" and player_id is not None:
            if player_prop_count.get(player_id, 0) >= limits.max_props_per_player:
                approved_stakes.append(0.0)
                reasons.append("rejected_max_props_per_player")
                continue

            player_room = max(0.0, limits.max_exposure_per_player - player_exposure.get(player_id, 0.0))
            if stake > player_room:
                stake = player_room
                notes.append("capped_player_exposure")

        # 4. Per-game exposure cap
        game_room = max(0.0, limits.max_exposure_per_game - game_exposure.get(game_id, 0.0))
        if stake > game_room:
            stake = game_room
            notes.append("capped_game_exposure")

        if stake < limits.min_actionable_stake:
            approved_stakes.append(0.0)
            reasons.append("rejected_below_min_stake" if not notes else f"rejected_{'|'.join(notes)}")
            continue

        game_exposure[game_id] = game_exposure.get(game_id, 0.0) + stake
        game_bet_count[game_id] = n_game_prev + 1
        if bet_kind == "prop" and player_id is not None:
            player_exposure[player_id] = player_exposure.get(player_id, 0.0) + stake
            player_prop_count[player_id] = player_prop_count.get(player_id, 0) + 1

        approved_stakes.append(stake)
        reasons.append("approved" if not notes else f"trimmed_{'|'.join(notes)}")

    bets["risk_adjusted_stake"] = approved_stakes
    bets["risk_reason"] = reasons

    # 5. Portfolio-level bankroll cap (proportional scale-down)
    total_exposure = float(np.sum(bets["risk_adjusted_stake"]))
    if total_exposure > limits.max_total_slate_exposure and total_exposure > 0.0:
        scale = limits.max_total_slate_exposure / total_exposure
        bets["risk_adjusted_stake"] = np.where(
            bets["risk_adjusted_stake"] > 0.0,
            bets["risk_adjusted_stake"] * scale,
            0.0,
        )
        bets["risk_reason"] = np.where(
            bets["risk_adjusted_stake"] > 0.0,
            bets["risk_reason"] + f"|slate_scaled(x{scale:.3f})",
            bets["risk_reason"],
        )

    bets["execute_flag"] = bets["risk_adjusted_stake"] >= limits.min_actionable_stake
    return bets.sort_values(["execute_flag", "risk_adjusted_stake", "model_edge"], ascending=[False, False, False]).reset_index(drop=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply correlation and bankroll exposure caps to matchup and prop edge tables.")
    parser.add_argument("--slate-edges", type=Path, default=None, help="Path to slate_edge_table.parquet/csv")
    parser.add_argument("--prop-edges", type=Path, default=None, help="Path to prop_edge_table.parquet/csv")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/risk_filtered"))
    parser.add_argument("--bankroll", type=float, default=None, help="Optional bankroll in dollars to compute stake_dollars.")
    parser.add_argument("--max-game-exposure", type=float, default=0.08)
    parser.add_argument("--max-slate-exposure", type=float, default=0.25)
    parser.add_argument("--haircut", type=float, default=0.70)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.slate_edges is None and args.prop_edges is None:
        raise ValueError("Provide at least one of --slate-edges or --prop-edges.")

    slate_df = _load_frame(args.slate_edges) if args.slate_edges else None
    prop_df = _load_frame(args.prop_edges) if args.prop_edges else None

    limits = RiskLimits(
        max_exposure_per_game=args.max_game_exposure,
        max_total_slate_exposure=args.max_slate_exposure,
        same_game_correlation_haircut=args.haircut,
    )
    filtered = apply_risk_filters(slate_df=slate_df, prop_df=prop_df, limits=limits)

    if args.bankroll is not None and len(filtered) > 0:
        filtered["stake_dollars"] = np.round(filtered["risk_adjusted_stake"] * args.bankroll, 2)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.output_dir / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    pl.from_pandas(filtered).write_parquet(out_dir / "execution_blotter.parquet")
    filtered.to_csv(out_dir / "execution_blotter.csv", index=False)

    summary = {
        "run_id": run_id,
        "candidate_bets": int(len(filtered)),
        "executed_bets": int(filtered["execute_flag"].sum()) if len(filtered) > 0 else 0,
        "total_bankroll_fraction": float(filtered.loc[filtered["execute_flag"], "risk_adjusted_stake"].sum()) if len(filtered) > 0 else 0.0,
        "limits": {
            "max_single_matchup": limits.max_single_matchup,
            "max_single_prop": limits.max_single_prop,
            "max_props_per_player": limits.max_props_per_player,
            "max_exposure_per_player": limits.max_exposure_per_player,
            "max_exposure_per_game": limits.max_exposure_per_game,
            "same_game_correlation_haircut": limits.same_game_correlation_haircut,
            "max_total_slate_exposure": limits.max_total_slate_exposure,
        },
    }
    (out_dir / "risk_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote risk-filtered execution blotter to {out_dir}")
    print(filtered.head(20).to_string(index=False))


if __name__ == "__main__":
    main()