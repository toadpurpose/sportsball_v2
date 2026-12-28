from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

import polars as pl

from config.settings import SETTINGS

SDV_CACHE_ENV_KEYS: tuple[str, ...] = (
    "SDV_PY_CACHE_DIR",
    "SDV_PY_NFL_CACHE",
    "SDV_PY_NFL_CACHE_DIR",
    "SDV_PY_NBA_CACHE_DIR",
    "SDV_PY_NBA_RAW_JSON_DIR",
    "SDV_PY_NBA_RAW_JSON_READONLY",
)


@dataclass(frozen=True)
class CachePolicy:
    league: str
    cache_mode: str = "filesystem"  # "filesystem" | "memory" | "off"
    ttl_seconds: int = 3600
    raw_root: Path = Path("data/raw")
    force_refresh: bool = False

def build_cache_key(
    *,
    league: str,
    dataset: str,
    seasons: Sequence[int],
    event_cutoff_utc: datetime | None = None,
    extra: dict[str, Any] | None = None,
) -> str:
    """Build a deterministic cache stem for raw Parquet snapshots."""
    normalized_seasons = sorted({int(s) for s in seasons})
    cutoff_str = (
        event_cutoff_utc.astimezone(timezone.utc).isoformat()
        if event_cutoff_utc is not None
        else "latest"
    )
    payload = {
        "league": league.lower(),
        "dataset": dataset.lower(),
        "seasons": normalized_seasons,
        "event_cutoff_utc": cutoff_str,
        "extra": extra or {},
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:12]
    season_span = (
        f"{normalized_seasons[0]}-{normalized_seasons[-1]}"
        if normalized_seasons
        else "none"
    )
    return f"{league.lower()}_{dataset.lower()}_{season_span}_{digest}"

def sidecar_path_for(parquet_path: Path) -> Path:
    """Return the sidecar metadata path matching *.meta.json conventions."""
    return parquet_path.with_suffix(".meta.json")


def write_sidecar_metadata(parquet_path: Path, metadata: dict[str, Any]) -> Path:
    """Write atomic JSON sidecar metadata next to a cached Parquet file."""
    meta_path = sidecar_path_for(parquet_path)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "artifact_path": str(parquet_path),
        "written_at_utc": datetime.now(timezone.utc).isoformat(),
        **metadata,
    }
    tmp_path = meta_path.with_suffix(".meta.json.tmp")
    tmp_path.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    tmp_path.replace(meta_path)
    return meta_path


def describe_sdv_cache_env(league: str) -> dict[str, Any]:
    """Return active sportsdataverse cache environment variables for a league."""
    return {
        "league": league.lower(),
        "env": {k: os.getenv(k) for k in SDV_CACHE_ENV_KEYS if os.getenv(k) is not None},
    }


def configure_sdv_cache(policy: CachePolicy) -> dict[str, Any]:
    """
    Configure upstream sportsdataverse cache hooks where supported.

    NFL exposes `update_config` / `get_config`; NBA does not, so NBA relies on
    environment variables plus Parquet snapshot caching under `data/raw/`.
    """
    env_info = describe_sdv_cache_env(policy.league)
    league = env_info["league"]
    info: dict[str, Any] = {
        "league": league,
        "requested_mode": policy.cache_mode,
        "sdk_config_applied": False,
        "cache_env": env_info["env"],
    }

    if league == "nfl":
        try:
            from sportsdataverse import nfl  # type: ignore[import-not-found]
        except ImportError:
            info["sdk_error"] = "sportsdataverse.nfl not installed"
            return info

        update_cfg = getattr(nfl, "update_config", None)
        if callable(update_cfg):
            try:
                update_cfg(cache_mode=policy.cache_mode, cache_duration=policy.ttl_seconds)
                info["sdk_config_applied"] = True
            except TypeError:
                update_cfg(cache_mode=policy.cache_mode)
                info["sdk_config_applied"] = True
                info["note"] = "cache_duration unsupported by installed nfl.update_config"

        get_cfg = getattr(nfl, "get_config", None)
        if callable(get_cfg):
            cfg = get_cfg()
            info["active_cache_mode"] = getattr(cfg, "cache_mode", None)
            info["active_cache_dir"] = str(getattr(cfg, "cache_dir", ""))

    return info


def _to_polars(raw: Any) -> pl.DataFrame:
    if isinstance(raw, pl.DataFrame):
        return raw
    if hasattr(raw, "columns"):
        return pl.from_pandas(raw)
    raise TypeError(f"Expected Polars or pandas DataFrame from loader, got {type(raw).__name__}")


def _snapshot_key(
    league: str,
    dataset: str,
    seasons: list[int] | tuple[int, ...] | None,
    extra_params: dict[str, Any] | None,
) -> str:
    payload = {
        "league": league.lower(),
        "dataset": dataset,
        "seasons": sorted(seasons) if seasons is not None else None,
        "extra": extra_params or {},
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:12]
    season_tag = f"s{'-'.join(str(s) for s in sorted(seasons))}" if seasons else "all"
    return f"{dataset}_{season_tag}_{digest}"


def load_with_snapshot_cache(
    *,
    league: str,
    dataset: str,
    loader_fn: Callable[..., Any],
    loader_kwargs: dict[str, Any] | None = None,
    seasons: list[int] | tuple[int, ...] | None = None,
    event_cutoff_utc: datetime | None = None,
    policy: CachePolicy | None = None,
) -> tuple[pl.DataFrame, Path, bool]:
    """
    Load a dataset using league-aware caching.

    - For NFL: applies `nfl.update_config` when available and still records a Parquet
      snapshot under `data/raw/nfl/...` for provenance.
    - For NBA (and any fallback): serves fresh Parquet snapshots from
      `data/raw/<league>/<dataset>/...` within `ttl_seconds` unless `force_refresh=True`
      or `cache_mode="off"`.

    Returns:
        (frame, snapshot_path, cache_hit)
    """
    kwargs = dict(loader_kwargs or {})
    if seasons is not None and "seasons" not in kwargs:
        kwargs["seasons"] = list(seasons)

    effective_policy = policy or CachePolicy(
        league=league,
        raw_root=getattr(SETTINGS, "raw_dir", Path("data/raw")),
    )
    cache_info = configure_sdv_cache(effective_policy)

    league_norm = effective_policy.league.lower()
    snapshot_dir = effective_policy.raw_root / league_norm / dataset
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    key = _snapshot_key(
        league=league_norm,
        dataset=dataset,
        seasons=seasons if seasons is not None else kwargs.get("seasons"),
        extra_params={k: v for k, v in kwargs.items() if k != "seasons"},
    )
    parquet_path = snapshot_dir / f"{key}.parquet"
    meta_path = snapshot_dir / f"{key}.meta.json"

    now_utc = datetime.now(timezone.utc)
    use_cache = (
        league_norm == "nba" or effective_policy.cache_mode != "off"
    ) and not effective_policy.force_refresh

    if use_cache and parquet_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        pulled_at = datetime.fromisoformat(meta["pulled_at_utc"])
        age = now_utc - pulled_at
        if age <= timedelta(seconds=effective_policy.ttl_seconds):
            return pl.read_parquet(parquet_path), parquet_path, True

    raw = loader_fn(**kwargs)
    df = _to_polars(raw)

    cutoff_str = (
        event_cutoff_utc.astimezone(timezone.utc).isoformat()
        if event_cutoff_utc is not None
        else now_utc.isoformat()
    )
    stamped = df.with_columns(
        pl.lit(now_utc.isoformat()).alias("pulled_at_utc"),
        pl.lit(cutoff_str).alias("event_cutoff_utc"),
    )

    stamped.write_parquet(parquet_path)
    meta_payload = {
        "league": league_norm,
        "dataset": dataset,
        "loader": getattr(loader_fn, "__name__", str(loader_fn)),
        "kwargs": kwargs,
        "pulled_at_utc": now_utc.isoformat(),
        "event_cutoff_utc": cutoff_str,
        "rows": stamped.height,
        "cols": stamped.width,
        "cache_policy": {
            "cache_mode": effective_policy.cache_mode,
            "ttl_seconds": effective_policy.ttl_seconds,
            "force_refresh": effective_policy.force_refresh,
        },
        "cache_config": cache_info,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2, default=str), encoding="utf-8")
    return stamped, parquet_path, False