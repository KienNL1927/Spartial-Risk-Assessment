from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

EARTH_RADIUS_KM = 6371.0088
UKRAINE_BOUNDS = {
    "min_lat": 44.0,
    "max_lat": 53.0,
    "min_lon": 22.0,
    "max_lon": 41.5,
}


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def pick_column(columns: list[str], candidates: list[str]) -> str | None:
    normalized = {_normalize_name(column): column for column in columns}
    for candidate in candidates:
        match = normalized.get(_normalize_name(candidate))
        if match:
            return match
    for column in columns:
        simple = _normalize_name(column)
        if any(_normalize_name(candidate) in simple for candidate in candidates):
            return column
    return None


def _normalize_name(value: str) -> str:
    return "".join(ch for ch in value.lower() if ch.isalnum())


def haversine_km(
    lat1: float | Any,
    lon1: float | Any,
    lat2: float | Any,
    lon2: float | Any,
) -> float:
    lat1_r = math.radians(float(lat1))
    lon1_r = math.radians(float(lon1))
    lat2_r = math.radians(float(lat2))
    lon2_r = math.radians(float(lon2))
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def add_grid_columns(df, grid_size_km: float):
    lat_step = grid_size_km / 111.0
    # Ukraine sits around 48 degrees north; this approximation is enough for a project grid.
    lon_step = grid_size_km / (111.0 * math.cos(math.radians(48.0)))
    out = df.copy()
    out["grid_lat"] = (out["latitude"] / lat_step).round().astype("int64")
    out["grid_lon"] = (out["longitude"] / lon_step).round().astype("int64")
    out["grid_id"] = out["grid_lat"].astype(str) + ":" + out["grid_lon"].astype(str)
    out["grid_center_lat"] = out["grid_lat"] * lat_step
    out["grid_center_lon"] = out["grid_lon"] * lon_step
    return out


def clamp_score(value: float, minimum: float = 0.0, maximum: float = 100.0) -> float:
    return max(minimum, min(maximum, float(value)))

