from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import config.config as cfg


@dataclass(frozen=True)
class Settings:
    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[1])
    data_dir = Path(cfg.nfl_data_path)

    random_seed: int = 42

    # Seasons to pull (adjust to your walk-forward window)
    nfl_seasons: tuple[int, ...] = (2022, 2023, 2024, 2025, 2026)
    nba_seasons: tuple[int, ...] = (2023, 2024, 2025, 2026, 2027)

    # Prediction market / odds flags
    enable_odds_api: bool = field(
        default_factory=lambda: bool(os.getenv("ODDS_API_KEY") or os.getenv("SDV_PY_ODDS_API_KEY"))
    )
    odds_api_key: str | None = field(
        default_factory=lambda: os.getenv("SDV_PY_ODDS_API_KEY") or os.getenv("ODDS_API_KEY")
    )
    kalshi_nfl_series: str = "KXNFLGAME"
    kalshi_nba_series: str = "KXNBAGAME"

    # Storage layout
    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def interim_dir(self) -> Path:
        return self.data_dir / "interim"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    def ensure_dirs(self) -> None:
        for path in (self.raw_dir, self.interim_dir, self.processed_dir):
            path.mkdir(parents=True, exist_ok=True)


SETTINGS = Settings()
