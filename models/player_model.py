from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline

from models.matchup_model import _make_regressor, to_pandas_frame

PLAYER_META_COLS = {
    "league",
    "season",
    "week",
    "game_id",
    "game_date_utc",
    "team_key",
    "opp_key",
    "team_abbr",
    "opp_abbr",
    "player_id",
    "player_name",
    "position",
    "pulled_at_utc",
    "event_cutoff_utc",
    "source_loader",
    # Post-game / realized outcomes (never pass as predictors)
    "played_flag",
    "minutes",
    "points",
    "rebounds",
    "assists",
    "pra",
    "fga",
    "fg3a",
    "fta",
    "pts_per_min",
    "reb_per_min",
    "ast_per_min",
    "usage_proxy_per_min",
    "played_snap_flag",
    "offense_snaps",
    "offense_snap_pct",
    "target_share",
    "rush_share",
    "tprr_proxy",
    "targets",
    "receptions",
    "receiving_yards",
    "carries",
    "rushing_yards",
    "passing_yards",
    "ypt",
    "ypc",
}


def select_player_features(
    df: pd.DataFrame,
    explicit_cols: Sequence[str] | None = None,
    exclude_cols: Sequence[str] = (),
) -> list[str]:
    if explicit_cols is not None:
        return [c for c in explicit_cols if c in df.columns]
    excluded = PLAYER_META_COLS | set(exclude_cols)
    numeric_cols = df.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    return [c for c in numeric_cols if c not in excluded]


@dataclass
class TwoStagePlayerModel:
    """
    Stage 1: Predicts opportunity (e.g., NBA 'minutes', NFL 'offense_snaps' or 'targets').
    Stage 2: Predicts efficiency rate conditioned on active games (e.g., 'pts_per_min', 'ypt').
    Combines them into expected total plus a simple residual-based over-threshold probability.
    """

    opportunity_col: str = "minutes"
    rate_col: str = "pts_per_min"
    target_col: str = "points"
    min_active_opp: float = 1.0
    random_state: int = 42

    feature_cols: list[str] = field(default_factory=list)
    total_resid_std: float = 6.0

    opp_model: Pipeline = field(init=False)
    rate_model: Pipeline = field(init=False)

    def __post_init__(self) -> None:
        self.opp_model = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("reg", _make_regressor(self.random_state)),
            ]
        )
        self.rate_model = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("reg", _make_regressor(self.random_state + 10)),
            ]
        )

    def fit(
        self,
        train_df: Any,
        feature_cols: Sequence[str] | None = None,
    ) -> "TwoStagePlayerModel":
        frame = to_pandas_frame(train_df)
        self.feature_cols = select_player_features(frame, explicit_cols=feature_cols)
        if not self.feature_cols:
            raise ValueError("No numeric feature columns available for TwoStagePlayerModel.")

        # Stage 1: fit opportunity on all rows (or pre-filtered active-eligible roster rows)
        X_all = frame[self.feature_cols]
        y_opp = frame[self.opportunity_col].to_numpy(dtype=float)
        self.opp_model.fit(X_all, y_opp)

        # Stage 2: fit efficiency rate strictly on active rows where opportunity >= min_active_opp
        active_mask = frame[self.opportunity_col].to_numpy(dtype=float) >= self.min_active_opp
        active_df = frame.loc[active_mask]
        if len(active_df) < 20:
            raise ValueError(
                f"Too few active rows ({len(active_df)}) with {self.opportunity_col} >= {self.min_active_opp}."
            )

        X_active = active_df[self.feature_cols]
        y_rate = active_df[self.rate_col].to_numpy(dtype=float)
        self.rate_model.fit(X_active, y_rate)

        # Estimate residual dispersion on active games for baseline threshold probability
        pred_opp_active = np.clip(self.opp_model.predict(X_active), 0.0, None)
        pred_rate_active = np.clip(self.rate_model.predict(X_active), 0.0, None)
        pred_total_active = pred_opp_active * pred_rate_active
        y_total_active = active_df[self.target_col].to_numpy(dtype=float)

        resid = y_total_active - pred_total_active
        self.total_resid_std = max(float(np.std(resid, ddof=1)), 0.5)
        return self

    def predict(
        self,
        df: Any,
        prop_line: float | None = None,
    ) -> pd.DataFrame:
        frame = to_pandas_frame(df)
        X = frame[self.feature_cols]

        pred_opp = np.clip(self.opp_model.predict(X), 0.0, None)
        pred_rate = np.clip(self.rate_model.predict(X), 0.0, None)
        pred_total = pred_opp * pred_rate

        out = pd.DataFrame(index=frame.index)
        for key in ("game_id", "game_date_utc", "team_key", "team_abbr", "player_id", "player_name"):
            if key in frame.columns:
                out[key] = frame[key].values

        out[f"pred_{self.opportunity_col}"] = pred_opp
        out[f"pred_{self.rate_col}"] = pred_rate
        out[f"pred_{self.target_col}"] = pred_total

        if prop_line is not None:
            # Normal approximation; swap for Negative Binomial / quantile model for skewed props
            out["prop_line"] = float(prop_line)
            out["prob_over"] = np.clip(
                1.0 - norm.cdf(prop_line, loc=pred_total, scale=self.total_resid_std),
                1e-6,
                1.0 - 1e-6,
            )

        return out

    def evaluate(self, df: Any) -> dict[str, float]:
        frame = to_pandas_frame(df)
        preds = self.predict(frame)

        y_opp = frame[self.opportunity_col].to_numpy(dtype=float)
        y_tot = frame[self.target_col].to_numpy(dtype=float)
        active_mask = y_opp >= self.min_active_opp

        return {
            f"mae_{self.opportunity_col}": float(mean_absolute_error(y_opp, preds[f"pred_{self.opportunity_col}"])),
            f"mae_{self.target_col}_all": float(mean_absolute_error(y_tot, preds[f"pred_{self.target_col}"])),
            f"mae_{self.target_col}_active": float(
                mean_absolute_error(y_tot[active_mask], preds[f"pred_{self.target_col}"].to_numpy()[active_mask])
            )
            if active_mask.any()
            else float("nan"),
        }