from __future__ import annotations

import importlib
from datetime import datetime, timezone
import inspect
from pathlib import Path
from typing import Any, Callable, Sequence
import logging

import polars as pl

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def _check_signature(fn: Callable[..., Any], required_params: Sequence[str], qualified_name: str) -> None:
    sig = inspect.signature(fn)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params.values())

    missing = [
        name for name in required_params
        if name not in params and not (has_var_kw or has_var_pos)
    ]
    if missing:
        raise TypeError(
            f"Signature mismatch for {qualified_name}: missing expected parameter(s) {missing} "
            f"(signature: {sig})"
        )


def resolve_callable(
    module_name: str,
    candidates: Sequence[str],
    *,
    required_params: Sequence[str] = (),
) -> Callable[..., Any]:
    mod = importlib.import_module(module_name)

    for idx, name in enumerate(candidates):
        fn = getattr(mod, name, None)
        if fn is None:
            continue
        if not callable(fn):
            raise TypeError(f"{module_name}.{name} exists but is not callable ({type(fn).__name__})")

        qualified_name = f"{module_name}.{name}"
        _check_signature(fn, required_params, qualified_name)

        if idx == 0:
            logger.info("Resolved loader %s", qualified_name)
        else:
            logger.warning(
                "Resolved fallback loader %s (primary %s.%s not found)",
                qualified_name,
                module_name,
                candidates[0],
            )
        return fn

    raise AttributeError(
        f"None of {list(candidates)} found in {module_name} "
        f"(installed package: {getattr(mod, '__package__', module_name)})"
    )



# def resolve_callable(module_name: str, candidates: tuple[str, ...]) -> Any:
#     mod = importlib.import_module(module_name)
#     for name in candidates:
#         fn = getattr(mod, name, None)
#         if callable(fn):
#             return fn
#     raise AttributeError(f"None of {candidates} found in {module_name}")


def to_polars(obj: Any) -> pl.DataFrame:
    if isinstance(obj, pl.DataFrame):
        return obj
    if hasattr(obj, "to_pandas"):
        return pl.from_pandas(obj.to_pandas())
    return pl.from_pandas(obj)


def write_snapshot(
    df: pl.DataFrame,
    out_dir: Path,
    dataset_name: str,
    pulled_at_utc: str,
    event_cutoff_utc: str,
    source_loader: str,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = pulled_at_utc.replace(":", "").replace("-", "").split(".")[0]
    path = out_dir / f"{dataset_name}__{stamp}.parquet"

    stamped = df.with_columns(
        pl.lit(pulled_at_utc).alias("pulled_at_utc"),
        pl.lit(event_cutoff_utc).alias("event_cutoff_utc"),
        pl.lit(source_loader).alias("source_loader"),
    )
    stamped.write_parquet(path)
    return path
