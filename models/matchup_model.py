from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error
from sklearn.pipeline import Pipeline

try:
    import lightgbm as lgb  # type: ignore

    _HAS_LGB = True
except ImportError:  # pragma: no cover
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    _HAS_LGB = False


DEFAULT_META_COLS = {
    "league",
    "season",
    "week",
    "game_id",
    "game_date_utc",
    "team_abbr",
    "opp_abbr",
    "team_key",
    "opp_key",
    "roof",
    "surface",
    "pulled_at_utc",
    "event_cutoff_utc",
    "source_loader",
    # Post-game targets / realized box-score columns (never feed as predictors)
    "points_for",
    "points_against",
    "margin",
    "total_points",
    "team_win",
    "home_score",
    "away_score",
    "home_margin",
    "plays",
    "epa_per_play",
    "success_rate",
    "ints_thrown",
    "fumbles_lost",
    "turnovers_lost",
    "ortg_est",
    "drtg_est",
    "net_rtg_est",
    "possessions_est",
    "field_goal_pct",
    "three_pt_pct",
    "turnovers",
    "rebounds",
}


def _make_regressor(random_state: int = 42) -> Any:
    if _HAS_LGB:
        return lgb.LGBMRegressor(
            n_estimators=250,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=25,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            verbose=-1,
        )
    return HistGradientBoostingRegressor(
        max_iter=250,
        learning_rate=0.03,
        max_leaf_nodes=15,
        min_samples_leaf=25,
        random_state=random_state,
    )


def _make_base_classifier(random_state: int = 42) -> Any:
    if _HAS_LGB:
        return lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=25,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            verbose=-1,
        )
    return HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.03,
        max_leaf_nodes=15,
        min_samples_leaf=25,
        random_state=random_state,
    )


def to_pandas_frame(df: Any) -> pd.DataFrame:
    """Accept Polars or pandas DataFrames at the modeling boundary."""
    if isinstance(df, pd.DataFrame):
        return df.copy()
    if hasattr(df, "to_pandas"):
        return df.to_pandas()
    raise TypeError(f"Expected Polars or pandas DataFrame, got {type(df).__name__}")


def select_feature_columns(
    df: pd.DataFrame,
    explicit_cols: Sequence[str] | None = None,
    exclude_cols: Sequence[str] = (),
) -> list[str]:
    if explicit_cols is not None:
        return [c for c in explicit_cols if c in df.columns]
    excluded = DEFAULT_META_COLS | set(exclude_cols)
    numeric_cols = df.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    return [c for c in numeric_cols if c not in excluded]


@dataclass
class MatchupModel:
    feature_cols: list[str] = field(default_factory=list)
    margin_sigma: float = 13.5
    calibration_method: str = "sigmoid"  # "sigmoid" (Platt) or "isotonic"
    random_state: int = 42

    margin_model: Pipeline = field(init=False)
    total_model: Pipeline = field(init=False)
    win_calibrator: Any = field(init=False)
    margin_to_win_lr: LogisticRegression = field(init=False)

    def __post_init__(self) -> None:
        self.margin_model = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("reg", _make_regressor(self.random_state)),
            ]
        )
        self.total_model = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("reg", _make_regressor(self.random_state + 1)),
            ]
        )
        base_clf = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", _make_base_classifier(self.random_state + 2)),
            ]
        )
        # Note: pass a dedicated calibration split via fit(..., cal_df=...) to avoid leakage
        self.win_calibrator = CalibratedClassifierCV(
            estimator=base_clf,
            method=self.calibration_method,
            cv="prefit",
        )
        self.margin_to_win_lr = LogisticRegression()

    def fit(
        self,
        train_df: Any,
        cal_df: Any | None = None,
        feature_cols: Sequence[str] | None = None,
        margin_col: str = "margin",
        total_col: str = "total_points",
        win_col: str = "team_win",
    ) -> "MatchupModel":
        train_pd = to_pandas_frame(train_df).sort_values("game_date_utc") if "game_date_utc" in to_pandas_frame(train_df).columns else to_pandas_frame(train_df)
        self.feature_cols = select_feature_columns(train_pd, explicit_cols=feature_cols)
        if not self.feature_cols:
            raise ValueError("No numeric feature columns available for MatchupModel.")

        X_train = train_pd[self.feature_cols]
        y_margin = train_pd[margin_col].to_numpy(dtype=float)
        y_total = train_pd[total_col].to_numpy(dtype=float)
        y_win = train_pd[win_col].to_numpy(dtype=int)

        self.margin_model.fit(X_train, y_margin)
        self.total_model.fit(X_train, y_total)

        margin_resid = y_margin - self.margin_model.predict(X_train)
        resid_std = float(np.std(margin_resid, ddof=1)) if len(margin_resid) > 1 else self.margin_sigma
        self.margin_sigma = max(resid_std, 1.0)

        # Fit base classifier on train, then calibrate strictly on a separate chronological cal_df
        base_estimator = self.win_calibrator.estimator
        base_estimator.fit(X_train, y_win)

        if cal_df is not None:
            cal_pd = to_pandas_frame(cal_df)
            X_cal = cal_pd[self.feature_cols]
            y_cal_win = cal_pd[win_col].to_numpy(dtype=int)
            cal_margin_pred = self.margin_model.predict(X_cal).reshape(-1, 1)
            self.margin_to_win_lr.fit(cal_margin_pred, y_cal_win)
            self.win_calibrator.fit(X_cal, y_cal_win)
        else:
            train_margin_pred = self.margin_model.predict(X_train).reshape(-1, 1)
            self.margin_to_win_lr.fit(train_margin_pred, y_win)
            self.win_calibrator.fit(X_train, y_win)

        return self

    def predict(self, df: Any, blend_weight: float = 0.5) -> pd.DataFrame:
        frame = to_pandas_frame(df)
        X = frame[self.feature_cols]

        pred_margin = self.margin_model.predict(X)
        pred_total = self.total_model.predict(X)

        # Normal-approximation win probability from predicted margin
        z_win_prob = expit(pred_margin / (self.margin_sigma * 0.6198))
        lr_win_prob = self.margin_to_win_lr.predict_proba(pred_margin.reshape(-1, 1))[:, 1]
        clf_win_prob = self.win_calibrator.predict_proba(X)[:, 1]

        w = float(np.clip(blend_weight, 0.0, 1.0))
        cal_win_prob = np.clip(w * clf_win_prob + (1.0 - w) * (0.5 * (z_win_prob + lr_win_prob)), 1e-6, 1.0 - 1e-6)

        out = pd.DataFrame(index=frame.index)
        for key in ("game_id", "game_date_utc", "team_abbr", "opp_abbr", "team_key", "opp_key"):
            if key in frame.columns:
                out[key] = frame[key].values

        out["pred_margin"] = pred_margin
        out["pred_total"] = pred_total
        out["pred_team_points"] = 0.5 * (pred_total + pred_margin)
        out["pred_opp_points"] = 0.5 * (pred_total - pred_margin)
        out["win_prob_raw_clf"] = clf_win_prob
        out["win_prob_margin_lr"] = lr_win_prob
        out["win_prob_calibrated"] = cal_win_prob
        return out

    def evaluate(
        self,
        df: Any,
        margin_col: str = "margin",
        total_col: str = "total_points",
        win_col: str = "team_win",
    ) -> dict[str, float]:
        frame = to_pandas_frame(df)
        preds = self.predict(frame)
        y_m = frame[margin_col].to_numpy(dtype=float)
        y_t = frame[total_col].to_numpy(dtype=float)
        y_w = frame[win_col].to_numpy(dtype=int)
        p_w = preds["win_prob_calibrated"].to_numpy(dtype=float)

        return {
            "mae_margin": float(mean_absolute_error(y_m, preds["pred_margin"])),
            "rmse_margin": float(np.sqrt(np.mean((y_m - preds["pred_margin"]) ** 2))),
            "mae_total": float(mean_absolute_error(y_t, preds["pred_total"])),
            "rmse_total": float(np.sqrt(np.mean((y_t - preds["pred_total"]) ** 2))),
            "brier_win": float(brier_score_loss(y_w, p_w)),
            "logloss_win": float(log_loss(y_w, p_w)),
        }