from __future__ import annotations

import json
import math
from dataclasses import dataclass
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_events, load_osm_features
from .utils import EARTH_RADIUS_KM, add_grid_columns, clamp_score, ensure_dir, haversine_km, write_json


@dataclass(frozen=True)
class AnalysisConfig:
    grid_size_km: float = 25.0
    top_hotspots: int = 25
    exposure_radius_km: float = 20.0
    max_map_events: int = 5000


_INFRASTRUCTURE_CATEGORIES = ["healthcare", "education", "shelter", "transport_station", "residential", "road"]


def run_analysis(
    events_path: str | Path,
    osm_path: str | Path | None,
    output_dir: str | Path,
    config: AnalysisConfig,
) -> dict[str, Path]:
    output = ensure_dir(output_dir)
    events = add_grid_columns(load_events(events_path), config.grid_size_km)
    osm = load_osm_features(osm_path, bbox=_event_bbox(events))

    grid_summary = build_grid_summary(events, osm, config)
    monthly_summary = build_monthly_summary(events)
    density_summary = build_density_summary(grid_summary, config.grid_size_km)
    sensitivity_analysis = build_sensitivity_analysis(events, grid_summary, config)
    hotspots = grid_summary.sort_values(["priority_score", "severity_sum"], ascending=False).head(config.top_hotspots)
    amenity_exposure = build_amenity_exposure(hotspots, osm, config.exposure_radius_km)
    map_paths = generate_leaflet_maps(events, grid_summary, hotspots, amenity_exposure, density_summary, output / "maps", config)

    paths = {
        "clean_events": output / "clean_events.csv",
        "grid_summary": output / "grid_summary.csv",
        "monthly_summary": output / "monthly_summary.csv",
        "density_summary": output / "density_summary.csv",
        "sensitivity_analysis": output / "sensitivity_analysis.csv",
        "hotspots": output / "hotspots.csv",
        "amenity_exposure": output / "amenity_exposure.csv",
        "summary": output / "summary.json",
        "sensitivity_summary": output / "sensitivity_summary.json",
    }
    paths.update(map_paths)
    events.to_csv(paths["clean_events"], index=False)
    grid_summary.to_csv(paths["grid_summary"], index=False)
    monthly_summary.to_csv(paths["monthly_summary"], index=False)
    density_summary.to_csv(paths["density_summary"], index=False)
    sensitivity_analysis.to_csv(paths["sensitivity_analysis"], index=False)
    hotspots.to_csv(paths["hotspots"], index=False)
    amenity_exposure.to_csv(paths["amenity_exposure"], index=False)
    write_json(paths["summary"], _summary_payload(events, osm, grid_summary, hotspots, config))
    write_json(paths["sensitivity_summary"], _sensitivity_payload(sensitivity_analysis))
    return paths


def build_grid_summary(events: pd.DataFrame, osm: pd.DataFrame, config: AnalysisConfig) -> pd.DataFrame:
    grouped = (
        events.groupby(["grid_id", "grid_lat", "grid_lon", "grid_center_lat", "grid_center_lon"], as_index=False)
        .agg(
            event_count=("event_date", "size"),
            severity_sum=("severity", "sum"),
            severity_mean=("severity", "mean"),
            first_event=("event_date", "min"),
            last_event=("event_date", "max"),
            active_days=("event_date", lambda s: s.dt.date.nunique()),
            dominant_event_type=("event_type", _mode_text),
            dominant_admin1=("admin1", _mode_text),
        )
        .sort_values(["severity_sum", "event_count"], ascending=False)
        .reset_index(drop=True)
    )
    grouped["risk_score"] = _risk_score(grouped)
    context = _osm_context_for_cells(grouped, osm, config.exposure_radius_km)
    enriched = grouped.merge(context, on="grid_id", how="left")
    enriched = enriched.fillna(
        {
            "nearby_healthcare": 0,
            "nearby_education": 0,
            "nearby_shelter": 0,
            "nearby_transport_station": 0,
            "nearby_residential": 0,
            "nearby_road": 0,
            "nearest_healthcare_km": np.nan,
            "nearest_education_km": np.nan,
            "nearest_shelter_km": np.nan,
            "nearest_transport_station_km": np.nan,
            "nearest_residential_km": np.nan,
            "nearest_road_km": np.nan,
        }
    )
    enriched["exposure_score"] = _exposure_score(enriched)
    enriched["accessibility_score"] = _accessibility_score(enriched)
    enriched["priority_score"] = (
        0.60 * enriched["risk_score"] + 0.25 * enriched["exposure_score"] + 0.15 * enriched["accessibility_score"]
    ).map(clamp_score)
    return enriched.sort_values("priority_score", ascending=False).reset_index(drop=True)


def build_monthly_summary(events: pd.DataFrame) -> pd.DataFrame:
    return (
        events.groupby("year_month", as_index=False)
        .agg(
            event_count=("event_date", "size"),
            severity_sum=("severity", "sum"),
            severity_mean=("severity", "mean"),
            active_grid_cells=("grid_id", "nunique"),
            dominant_event_type=("event_type", _mode_text),
        )
        .sort_values("year_month")
        .reset_index(drop=True)
    )


def build_amenity_exposure(hotspots: pd.DataFrame, osm: pd.DataFrame, radius_km: float) -> pd.DataFrame:
    if hotspots.empty:
        return pd.DataFrame()
    context = _osm_context_for_cells(hotspots, osm, radius_km)
    out = hotspots[["grid_id", "grid_center_lat", "grid_center_lon", "priority_score"]].merge(
        context, on="grid_id", how="left"
    )
    for category in _INFRASTRUCTURE_CATEGORIES:
        out = out.rename(columns={f"nearby_{category}": f"{category}_within_{int(radius_km)}km"})
    return out


def build_density_summary(grid_summary: pd.DataFrame, grid_size_km: float) -> pd.DataFrame:
    if grid_summary.empty:
        return pd.DataFrame()
    out = grid_summary[
        [
            "grid_id",
            "grid_center_lat",
            "grid_center_lon",
            "event_count",
            "severity_sum",
            "risk_score",
            "priority_score",
        ]
    ].copy()
    cell_area = grid_size_km**2
    out["event_density_per_100km2"] = out["event_count"].div(cell_area).mul(100)
    out["severity_density_per_100km2"] = out["severity_sum"].div(cell_area).mul(100)
    std = out["event_density_per_100km2"].std(ddof=0)
    out["density_z_score"] = (
        (out["event_density_per_100km2"] - out["event_density_per_100km2"].mean()) / std if std else 0.0
    )
    out["density_rank"] = out["event_density_per_100km2"].rank(method="dense", ascending=False).astype("int64")
    out["density_level"] = pd.cut(
        out["event_density_per_100km2"].rank(pct=True),
        bins=[0, 0.5, 0.8, 0.95, 1.0],
        labels=["low", "moderate", "high", "critical"],
        include_lowest=True,
    ).astype(str)
    return out.sort_values("density_rank").reset_index(drop=True)


def build_sensitivity_analysis(events: pd.DataFrame, grid_summary: pd.DataFrame, config: AnalysisConfig) -> pd.DataFrame:
    rows = []
    for grid_size in sorted({10.0, float(config.grid_size_km), 50.0}):
        scenario_events = add_grid_columns(events, grid_size)
        scenario = (
            scenario_events.groupby(["grid_id", "grid_center_lat", "grid_center_lon"], as_index=False)
            .agg(
                event_count=("event_date", "size"),
                severity_sum=("severity", "sum"),
                active_days=("event_date", lambda s: s.dt.date.nunique()),
            )
            .reset_index(drop=True)
        )
        scenario["risk_score"] = _risk_score(scenario)
        top = scenario.sort_values(["risk_score", "severity_sum"], ascending=False).iloc[0]
        rows.append(
            {
                "scenario_type": "grid_size",
                "scenario": f"{grid_size:g}km_grid",
                "grid_size_km": grid_size,
                "risk_weight": np.nan,
                "exposure_weight": np.nan,
                "accessibility_weight": np.nan,
                "grid_cells": int(scenario["grid_id"].nunique()),
                "top_grid_id": top["grid_id"],
                "top_grid_center_lat": top["grid_center_lat"],
                "top_grid_center_lon": top["grid_center_lon"],
                "top_event_count": int(top["event_count"]),
                "top_severity_sum": float(top["severity_sum"]),
                "top_priority_score": np.nan,
                "mean_events_per_cell": float(scenario["event_count"].mean()),
            }
        )

    weight_scenarios = {
        "baseline_priority_weights": (0.60, 0.25, 0.15),
        "risk_heavy_priority": (0.75, 0.15, 0.10),
        "exposure_heavy_priority": (0.45, 0.40, 0.15),
        "accessibility_heavy_priority": (0.45, 0.20, 0.35),
    }
    for name, (risk_weight, exposure_weight, accessibility_weight) in weight_scenarios.items():
        scores = (
            risk_weight * grid_summary["risk_score"]
            + exposure_weight * grid_summary["exposure_score"]
            + accessibility_weight * grid_summary["accessibility_score"]
        ).map(clamp_score)
        top = grid_summary.assign(sensitivity_priority_score=scores).sort_values(
            ["sensitivity_priority_score", "severity_sum"], ascending=False
        ).iloc[0]
        rows.append(
            {
                "scenario_type": "priority_weights",
                "scenario": name,
                "grid_size_km": config.grid_size_km,
                "risk_weight": risk_weight,
                "exposure_weight": exposure_weight,
                "accessibility_weight": accessibility_weight,
                "grid_cells": int(grid_summary["grid_id"].nunique()),
                "top_grid_id": top["grid_id"],
                "top_grid_center_lat": top["grid_center_lat"],
                "top_grid_center_lon": top["grid_center_lon"],
                "top_event_count": int(top["event_count"]),
                "top_severity_sum": float(top["severity_sum"]),
                "top_priority_score": float(top["sensitivity_priority_score"]),
                "mean_events_per_cell": float(grid_summary["event_count"].mean()),
            }
        )
    return pd.DataFrame(rows)


def _mode_text(values: pd.Series) -> str:
    clean = values.fillna("").astype(str)
    clean = clean[clean.ne("")]
    if clean.empty:
        return ""
    return str(clean.mode().iloc[0])


def _risk_score(grouped: pd.DataFrame) -> pd.Series:
    count_norm = _normalize(grouped["event_count"])
    severity_norm = _normalize(grouped["severity_sum"])
    active_norm = _normalize(grouped["active_days"])
    return (0.45 * count_norm + 0.45 * severity_norm + 0.10 * active_norm).map(clamp_score)


def _exposure_score(frame: pd.DataFrame) -> pd.Series:
    residential = _normalize(frame["nearby_residential"])
    transport = _normalize(frame["nearby_transport_station"])
    healthcare = _normalize(frame["nearby_healthcare"])
    education = _normalize(frame.get("nearby_education", pd.Series(0, index=frame.index)))
    return (0.35 * residential + 0.20 * transport + 0.25 * healthcare + 0.20 * education).map(clamp_score)


def _accessibility_score(frame: pd.DataFrame) -> pd.Series:
    road_access = _normalize_nearness(frame["nearest_road_km"])
    shelter_gap = _normalize_gap(frame["nearest_shelter_km"])
    healthcare_gap = _normalize_gap(frame["nearest_healthcare_km"])
    return (0.35 * road_access + 0.35 * shelter_gap + 0.30 * healthcare_gap).map(clamp_score)


def _normalize(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce").fillna(0).astype(float)
    min_value = numeric.min()
    max_value = numeric.max()
    if max_value == min_value:
        return pd.Series(np.full(len(numeric), 100.0 if max_value > 0 else 0.0), index=series.index)
    return ((numeric - min_value) / (max_value - min_value) * 100).clip(0, 100)


def _normalize_gap(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    if not numeric.notna().any():
        return pd.Series(np.zeros(len(series)), index=series.index)
    return _normalize(numeric.fillna(numeric.max()))


def _normalize_nearness(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    if not numeric.notna().any():
        return pd.Series(np.zeros(len(series)), index=series.index)
    return 100 - _normalize(numeric.fillna(numeric.max()))


def _osm_context_for_cells(cells: pd.DataFrame, osm: pd.DataFrame, radius_km: float) -> pd.DataFrame:
    rows = pd.DataFrame({"grid_id": cells["grid_id"].values})
    if cells.empty:
        return rows
    cell_radians = np.radians(cells[["grid_center_lat", "grid_center_lon"]].to_numpy(dtype=float))
    radius = radius_km / EARTH_RADIUS_KM
    for category in _INFRASTRUCTURE_CATEGORIES:
        rows[f"nearby_{category}"] = 0
        rows[f"nearest_{category}_km"] = np.nan
        subset = osm[osm["feature_type"].eq(category)] if not osm.empty else pd.DataFrame()
        if subset.empty:
            continue
        feature_radians = np.radians(subset[["latitude", "longitude"]].dropna().to_numpy(dtype=float))
        if len(feature_radians) == 0:
            continue
        try:
            from sklearn.neighbors import BallTree

            tree = BallTree(feature_radians, metric="haversine")
            rows[f"nearby_{category}"] = tree.query_radius(cell_radians, r=radius, count_only=True).astype(int)
            nearest, _ = tree.query(cell_radians, k=1)
            rows[f"nearest_{category}_km"] = np.round(nearest.ravel() * EARTH_RADIUS_KM, 3)
        except Exception:
            for index, cell in cells.reset_index(drop=True).iterrows():
                distances = _distances_to_features(cell["grid_center_lat"], cell["grid_center_lon"], subset)
                rows.loc[index, f"nearby_{category}"] = int((distances <= radius_km).sum()) if len(distances) else 0
                rows.loc[index, f"nearest_{category}_km"] = round(float(distances.min()), 3) if len(distances) else np.nan
    return rows


def generate_leaflet_maps(
    events: pd.DataFrame,
    grid_summary: pd.DataFrame,
    hotspots: pd.DataFrame,
    amenity_exposure: pd.DataFrame,
    density_summary: pd.DataFrame,
    output_dir: str | Path,
    config: AnalysisConfig,
) -> dict[str, Path]:
    output = ensure_dir(output_dir)
    paths = {
        "raw_event_map": output / "raw_events_clustered.html",
        "hotspot_map": output / "hotspots.html",
        "severity_map": output / "severity.html",
        "infrastructure_exposure_map": output / "infrastructure_exposure.html",
        "priority_ranking_map": output / "priority_ranking.html",
        "density_heatmap": output / "density_heatmap.html",
        "map_index": output / "index.html",
    }
    center = _map_center(events, grid_summary)
    _write_raw_event_map(paths["raw_event_map"], events, center, config.max_map_events)
    _write_circle_map(
        paths["hotspot_map"],
        "Conflict Hotspots",
        hotspots,
        "priority_score",
        "Hotspot priority",
        center,
        ["event_count", "severity_sum", "risk_score", "priority_score"],
    )
    _write_circle_map(
        paths["severity_map"],
        "Severity by Grid Cell",
        grid_summary,
        "severity_sum",
        "Severity sum",
        center,
        ["event_count", "severity_sum", "severity_mean", "dominant_event_type"],
    )
    _write_circle_map(
        paths["infrastructure_exposure_map"],
        "Civilian Infrastructure Exposure",
        grid_summary,
        "exposure_score",
        "Exposure score",
        center,
        [
            "nearby_healthcare",
            "nearby_education",
            "nearby_shelter",
            "nearby_transport_station",
            "nearby_residential",
            "nearby_road",
            "nearest_healthcare_km",
            "nearest_road_km",
        ],
    )
    _write_circle_map(
        paths["priority_ranking_map"],
        "Priority Ranking",
        grid_summary,
        "priority_score",
        "Priority score",
        center,
        ["event_count", "risk_score", "exposure_score", "accessibility_score", "priority_score"],
        show_rank=True,
    )
    _write_density_heatmap(paths["density_heatmap"], density_summary, center)
    _write_map_index(paths["map_index"], paths)
    return paths


def _distances_to_features(lat: float, lon: float, features: pd.DataFrame) -> np.ndarray:
    if features.empty:
        return np.array([])
    return np.array([haversine_km(lat, lon, row.latitude, row.longitude) for row in features.itertuples()])


def _map_center(events: pd.DataFrame, grid_summary: pd.DataFrame) -> tuple[float, float]:
    if not grid_summary.empty:
        return float(grid_summary["grid_center_lat"].median()), float(grid_summary["grid_center_lon"].median())
    return float(events["latitude"].median()), float(events["longitude"].median())


def _write_raw_event_map(path: Path, events: pd.DataFrame, center: tuple[float, float], max_events: int) -> None:
    sample = events.sort_values("event_date", ascending=False)
    if len(sample) > max_events:
        sample = sample.groupby("grid_id", group_keys=False).head(max(1, max_events // max(events["grid_id"].nunique(), 1)))
        if len(sample) > max_events:
            sample = sample.sample(max_events, random_state=42)
    records = [
        {
            "lat": row.latitude,
            "lon": row.longitude,
            "date": str(row.event_date.date() if hasattr(row.event_date, "date") else row.event_date),
            "type": row.event_type,
            "location": row.location,
            "severity": round(float(row.severity), 2),
        }
        for row in sample.itertuples()
    ]
    body = f"""
const events = {_json(records)};
const cluster = L.markerClusterGroup();
events.forEach((event) => {{
  const marker = L.circleMarker([event.lat, event.lon], {{
    radius: Math.max(4, Math.min(10, event.severity + 2)),
    color: '#b91c1c',
    weight: 1,
    fillColor: '#ef4444',
    fillOpacity: 0.65
  }}).bindPopup(`<strong>${{escapeHtml(event.type)}}</strong><br>${{escapeHtml(event.date)}}<br>${{escapeHtml(event.location || '')}}<br>Severity: ${{event.severity}}`);
  cluster.addLayer(marker);
}});
map.addLayer(cluster);
addLegend('Sampled raw events with marker clustering', ['Latest event records are sampled for browser performance.', `Displayed events: ${{events.length.toLocaleString()}}`]);
"""
    _write_leaflet_page(path, "Raw Event Map", center, body, plugins=["cluster"])


def _write_circle_map(
    path: Path,
    title: str,
    frame: pd.DataFrame,
    value_column: str,
    legend_title: str,
    center: tuple[float, float],
    popup_columns: list[str],
    show_rank: bool = False,
) -> None:
    records = []
    ranked = frame.sort_values(value_column, ascending=False).reset_index(drop=True)
    max_value = float(pd.to_numeric(ranked[value_column], errors="coerce").max() or 0)
    for index, row in ranked.iterrows():
        value = float(pd.to_numeric(row.get(value_column), errors="coerce") or 0)
        records.append(
            {
                "lat": row["grid_center_lat"],
                "lon": row["grid_center_lon"],
                "grid_id": row["grid_id"],
                "value": round(value, 3),
                "rank": index + 1,
                "radius": 5 + 22 * math.sqrt(value / max_value) if max_value else 7,
                "color": _score_color(value, max_value),
                "popup": _popup_payload(row, popup_columns),
            }
        )
    rank_label = "true" if show_rank else "false"
    body = f"""
const records = {_json(records)};
records.forEach((record) => {{
  const marker = L.circleMarker([record.lat, record.lon], {{
    radius: record.radius,
    color: record.color,
    weight: 1.4,
    fillColor: record.color,
    fillOpacity: 0.62
  }}).addTo(map);
  const rank = {rank_label} ? `<strong>Rank ${{record.rank}}</strong><br>` : '';
  marker.bindPopup(`${{rank}}<strong>Grid ${{escapeHtml(record.grid_id)}}</strong><br>{escape(legend_title)}: ${{record.value}}<br>${{record.popup}}`);
}});
addLegend('{escape(legend_title)}', ['Darker/larger circles represent higher values.', `Mapped grid cells: ${{records.length.toLocaleString()}}`]);
"""
    _write_leaflet_page(path, title, center, body)


def _write_density_heatmap(path: Path, density_summary: pd.DataFrame, center: tuple[float, float]) -> None:
    max_density = float(density_summary["event_density_per_100km2"].max() or 1)
    heat_points = [
        [
            float(row.grid_center_lat),
            float(row.grid_center_lon),
            float(row.event_density_per_100km2) / max_density,
        ]
        for row in density_summary.itertuples()
    ]
    body = f"""
const heatPoints = {_json(heat_points)};
L.heatLayer(heatPoints, {{
  radius: 28,
  blur: 22,
  maxZoom: 8,
  gradient: {{0.2: '#fde68a', 0.45: '#fb923c', 0.7: '#ef4444', 1: '#7f1d1d'}}
}}).addTo(map);
addLegend('Kernel-style density heatmap', ['Weighted by event density per 100 km2.', `Heat cells: ${{heatPoints.length.toLocaleString()}}`]);
"""
    _write_leaflet_page(path, "Density Heatmap", center, body, plugins=["heat"])


def _write_leaflet_page(path: Path, title: str, center: tuple[float, float], body: str, plugins: list[str] | None = None) -> None:
    plugins = plugins or []
    plugin_css = ""
    plugin_js = ""
    if "cluster" in plugins:
        plugin_css += """
<link rel="stylesheet" href="https://unpkg.com/leaflet.markercluster@1.5.3/dist/MarkerCluster.css">
<link rel="stylesheet" href="https://unpkg.com/leaflet.markercluster@1.5.3/dist/MarkerCluster.Default.css">
"""
        plugin_js += '<script src="https://unpkg.com/leaflet.markercluster@1.5.3/dist/leaflet.markercluster.js"></script>'
    if "heat" in plugins:
        plugin_js += '<script src="https://unpkg.com/leaflet.heat@0.2.0/dist/leaflet-heat.js"></script>'
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{escape(title)}</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
  {plugin_css}
  <style>
    html, body, #map {{ height: 100%; margin: 0; }}
    body {{ font-family: Arial, sans-serif; }}
    .panel {{
      background: rgba(255, 255, 255, 0.94);
      border: 1px solid #d1d5db;
      border-radius: 6px;
      box-shadow: 0 4px 18px rgba(15, 23, 42, 0.15);
      color: #111827;
      line-height: 1.35;
      padding: 10px 12px;
    }}
    .title {{ font-size: 17px; font-weight: 700; margin-bottom: 4px; }}
    .legend {{ font-size: 12px; max-width: 260px; }}
    .leaflet-popup-content {{ min-width: 190px; }}
  </style>
</head>
<body>
  <div id="map"></div>
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  {plugin_js}
  <script>
const map = L.map('map', {{ preferCanvas: true }}).setView([{center[0]:.5f}, {center[1]:.5f}], 6);
L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
  maxZoom: 18,
  attribution: '&copy; OpenStreetMap contributors'
}}).addTo(map);
const titleControl = L.control({{ position: 'topright' }});
titleControl.onAdd = () => {{
  const div = L.DomUtil.create('div', 'panel');
  div.innerHTML = '<div class="title">{escape(title)}</div><div>Ukraine conflict risk analysis, 2022-2025</div>';
  return div;
}};
titleControl.addTo(map);
function escapeHtml(value) {{
  return String(value ?? '').replace(/[&<>"']/g, (ch) => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[ch]));
}}
function addLegend(title, lines) {{
  const legend = L.control({{ position: 'bottomleft' }});
  legend.onAdd = () => {{
    const div = L.DomUtil.create('div', 'panel legend');
    div.innerHTML = `<strong>${{escapeHtml(title)}}</strong><br>${{lines.map(escapeHtml).join('<br>')}}`;
    return div;
  }};
  legend.addTo(map);
}}
{body}
  </script>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")


def _write_map_index(path: Path, paths: dict[str, Path]) -> None:
    labels = {
        "raw_event_map": "Raw Events With Marker Clustering",
        "hotspot_map": "Hotspots",
        "severity_map": "Severity",
        "infrastructure_exposure_map": "Infrastructure Exposure",
        "priority_ranking_map": "Priority Ranking",
        "density_heatmap": "Density Heatmap",
    }
    links = "\n".join(
        f'<li><a href="{escape(paths[key].name)}">{escape(label)}</a></li>' for key, label in labels.items()
    )
    path.write_text(
        f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Spatial Risk Assessment Maps</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 32px; color: #111827; }}
    li {{ margin: 8px 0; }}
  </style>
</head>
<body>
  <h1>Spatial Risk Assessment Maps</h1>
  <ul>{links}</ul>
</body>
</html>
""",
        encoding="utf-8",
    )


def _popup_payload(row: pd.Series, columns: list[str]) -> str:
    parts = []
    for column in columns:
        if column not in row:
            continue
        value = row[column]
        if pd.isna(value):
            continue
        if isinstance(value, float):
            value = round(value, 3)
        parts.append(f"{escape(column)}: {escape(str(value))}")
    return "<br>".join(parts)


def _score_color(value: float, max_value: float) -> str:
    if max_value <= 0:
        return "#6b7280"
    ratio = value / max_value
    if ratio >= 0.75:
        return "#7f1d1d"
    if ratio >= 0.5:
        return "#dc2626"
    if ratio >= 0.25:
        return "#f97316"
    return "#facc15"


def _json(payload) -> str:
    return json.dumps(payload, ensure_ascii=False, default=str)


def _summary_payload(
    events: pd.DataFrame,
    osm: pd.DataFrame,
    grid_summary: pd.DataFrame,
    hotspots: pd.DataFrame,
    config: AnalysisConfig,
) -> dict:
    return {
        "events": {
            "rows": int(len(events)),
            "start_date": str(events["event_date"].min().date()) if not events.empty else None,
            "end_date": str(events["event_date"].max().date()) if not events.empty else None,
            "grid_cells": int(events["grid_id"].nunique()),
        },
        "osm_features": {
            "rows": int(len(osm)),
            "feature_types": osm["feature_type"].value_counts().to_dict() if not osm.empty else {},
        },
        "analysis": {
            "grid_size_km": config.grid_size_km,
            "top_hotspots": config.top_hotspots,
            "highest_priority_score": float(hotspots["priority_score"].max()) if not hotspots.empty else 0.0,
            "highest_risk_grid": str(hotspots.iloc[0]["grid_id"]) if not hotspots.empty else None,
            "leaflet_maps": [
                "maps/raw_events_clustered.html",
                "maps/hotspots.html",
                "maps/severity.html",
                "maps/infrastructure_exposure.html",
                "maps/priority_ranking.html",
                "maps/density_heatmap.html",
            ],
            "advanced_method": "Leaflet density heatmap from grid-level event density",
        },
        "top_hotspots": hotspots[
            ["grid_id", "grid_center_lat", "grid_center_lon", "event_count", "severity_sum", "priority_score"]
        ].head(10).to_dict(orient="records"),
    }


def _sensitivity_payload(sensitivity: pd.DataFrame) -> dict:
    if sensitivity.empty:
        return {"rows": 0, "scenarios": []}
    return {
        "rows": int(len(sensitivity)),
        "scenarios": sensitivity["scenario"].tolist(),
        "grid_size_scenarios": sensitivity[sensitivity["scenario_type"].eq("grid_size")][
            ["scenario", "grid_cells", "top_grid_id", "top_event_count"]
        ].to_dict(orient="records"),
        "priority_weight_scenarios": sensitivity[sensitivity["scenario_type"].eq("priority_weights")][
            ["scenario", "risk_weight", "exposure_weight", "accessibility_weight", "top_grid_id", "top_priority_score"]
        ].to_dict(orient="records"),
    }


def _event_bbox(events: pd.DataFrame, buffer_degrees: float = 0.5) -> tuple[float, float, float, float] | None:
    if events.empty:
        return None
    return (
        float(events["longitude"].min() - buffer_degrees),
        float(events["latitude"].min() - buffer_degrees),
        float(events["longitude"].max() + buffer_degrees),
        float(events["latitude"].max() + buffer_degrees),
    )
