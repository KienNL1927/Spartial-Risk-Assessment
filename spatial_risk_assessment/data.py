from __future__ import annotations

import json
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .utils import UKRAINE_BOUNDS, pick_column

DATE_COLUMNS = ["event_date", "date", "timestamp", "time", "occurred_at", "event time"]
LAT_COLUMNS = ["latitude", "lat", "y", "geo_lat"]
LON_COLUMNS = ["longitude", "lon", "lng", "long", "x", "geo_lon"]
LOCATION_COLUMNS = ["location", "place", "settlement", "city", "town", "village", "admin3"]
ADMIN1_COLUMNS = ["admin1", "region", "oblast", "province", "state"]
ADMIN2_COLUMNS = ["admin2", "district", "raion", "county"]
EVENT_TYPE_COLUMNS = ["event_type", "event", "type", "sub_event_type", "category", "incident_type"]
SEVERITY_COLUMNS = ["severity", "fatalities", "deaths", "killed", "casualties", "injuries"]


def load_events(path: str | Path) -> pd.DataFrame:
    raw = _read_table(Path(path))
    raw = raw.dropna(how="all").reset_index(drop=True)
    if raw.empty:
        raise ValueError("Event file is empty.")

    columns = list(raw.columns)
    date_col = pick_column(columns, DATE_COLUMNS)
    lat_col = pick_column(columns, LAT_COLUMNS)
    lon_col = pick_column(columns, LON_COLUMNS)
    if not date_col or not lat_col or not lon_col:
        raise ValueError(
            "Event data must include recognizable date, latitude, and longitude columns. "
            f"Found columns: {columns}"
        )

    normalized = pd.DataFrame(
        {
            "event_date": pd.to_datetime(raw[date_col], errors="coerce", utc=False, format="mixed"),
            "latitude": pd.to_numeric(raw[lat_col], errors="coerce"),
            "longitude": pd.to_numeric(raw[lon_col], errors="coerce"),
        }
    )
    normalized["location"] = _optional_text(raw, columns, LOCATION_COLUMNS)
    normalized["admin1"] = _optional_text(raw, columns, ADMIN1_COLUMNS)
    normalized["admin2"] = _optional_text(raw, columns, ADMIN2_COLUMNS)
    event_type = _optional_text(raw, columns, EVENT_TYPE_COLUMNS, default="unknown")
    sub_event_type = _optional_text(raw, columns, ["sub_event_type", "sub event type", "subevent"], default="")
    normalized["event_type"] = event_type
    normalized["sub_event_type"] = sub_event_type
    normalized["severity"] = _derive_severity(raw, columns, event_type, sub_event_type)

    for source_column in ["source", "notes", "actor1", "actor2"]:
        match = pick_column(columns, [source_column])
        if match:
            normalized[source_column] = raw[match].fillna("").astype(str)

    normalized = normalized.dropna(subset=["event_date", "latitude", "longitude"])
    normalized = normalized[
        normalized["latitude"].between(UKRAINE_BOUNDS["min_lat"] - 2, UKRAINE_BOUNDS["max_lat"] + 2)
        & normalized["longitude"].between(UKRAINE_BOUNDS["min_lon"] - 2, UKRAINE_BOUNDS["max_lon"] + 2)
    ].copy()
    normalized["event_date"] = normalized["event_date"].dt.tz_localize(None)
    normalized["year_month"] = normalized["event_date"].dt.to_period("M").astype(str)
    return normalized.sort_values("event_date").reset_index(drop=True)


def load_osm_features(path: str | Path | None, bbox: tuple[float, float, float, float] | None = None) -> pd.DataFrame:
    if not path:
        return _empty_osm()
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"OSM file not found: {source}")

    suffix = source.suffix.lower()
    if suffix == ".csv":
        raw = pd.read_csv(source)
        return _filter_bbox(_normalize_osm_table(raw), bbox)
    if suffix in {".json", ".geojson"}:
        return _filter_bbox(_read_geojson(source), bbox)
    if suffix == ".zip":
        return _read_zipped_osm(source, bbox)
    if suffix == ".gpkg":
        return _read_gpkg(source, bbox)
    if suffix in {".shp", ".pbf"} or source.name.endswith(".osm.pbf"):
        return _read_with_optional_geo_stack(source, bbox)
    raise ValueError(f"Unsupported OSM file type: {source.suffix}")


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, low_memory=False)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".json":
        return pd.read_json(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported event file type: {path.suffix}")


def _optional_text(raw: pd.DataFrame, columns: list[str], candidates: list[str], default: str = "") -> pd.Series:
    match = pick_column(columns, candidates)
    if match:
        return raw[match].fillna(default).astype(str)
    return pd.Series([default] * len(raw), index=raw.index)


def _derive_severity(
    raw: pd.DataFrame,
    columns: list[str],
    event_type: pd.Series,
    sub_event_type: pd.Series | None = None,
) -> pd.Series:
    explicit_severity = pick_column(columns, ["severity", "risk_severity", "impact_score"])
    if explicit_severity:
        numeric = pd.to_numeric(raw[explicit_severity], errors="coerce")
        if numeric.notna().any():
            return numeric.fillna(numeric.median()).clip(lower=0) + 1

    notes = _optional_text(raw, columns, ["notes", "description"], default="")
    text = event_type.fillna("").astype(str)
    if sub_event_type is not None:
        text = text + " " + sub_event_type.fillna("").astype(str)
    text = (text + " " + notes).str.lower()

    severity = pd.Series(np.ones(len(raw)), index=raw.index, dtype="float64")
    severity[text.str.contains("protest|demonstration|strategic development", regex=True)] = 1.5
    severity[text.str.contains("battle|armed clash|attack", regex=True)] = 3.0
    severity[text.str.contains("explosion|remote violence|shell|artillery|missile|drone|air strike|mortar|bomb", regex=True)] = 4.0
    severity[text.str.contains("civilian|hospital|school|infrastructure|residential", regex=True)] = 5.0

    casualty_col = pick_column(columns, ["fatalities", "deaths", "killed", "casualties", "injuries"])
    if casualty_col:
        casualties = pd.to_numeric(raw[casualty_col], errors="coerce").fillna(0).clip(lower=0)
        severity = severity + np.log1p(casualties) * 2
    return severity.clip(lower=1, upper=10)


def _normalize_osm_table(raw: pd.DataFrame) -> pd.DataFrame:
    columns = list(raw.columns)
    lat_col = pick_column(columns, LAT_COLUMNS)
    lon_col = pick_column(columns, LON_COLUMNS)
    if not lat_col or not lon_col:
        raise ValueError("OSM CSV must include latitude/longitude columns.")
    out = pd.DataFrame(
        {
            "latitude": pd.to_numeric(raw[lat_col], errors="coerce"),
            "longitude": pd.to_numeric(raw[lon_col], errors="coerce"),
            "feature_type": _classify_osm_feature(raw),
            "name": _optional_text(raw, columns, ["name"], default=""),
        }
    )
    return out.dropna(subset=["latitude", "longitude"]).reset_index(drop=True)


def _read_geojson(path: Path) -> pd.DataFrame:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for feature in data.get("features", []):
        geometry = feature.get("geometry") or {}
        centroid = _geometry_centroid(geometry)
        if centroid is None:
            continue
        props = feature.get("properties") or {}
        rows.append(
            {
                "latitude": centroid[0],
                "longitude": centroid[1],
                "feature_type": _classify_props(props),
                "name": str(props.get("name", "")),
            }
        )
    return pd.DataFrame(rows, columns=["latitude", "longitude", "feature_type", "name"])


def _read_zipped_osm(path: Path, bbox: tuple[float, float, float, float] | None) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        gpkg_members = [name for name in archive.namelist() if name.lower().endswith(".gpkg")]
        if gpkg_members:
            with tempfile.TemporaryDirectory(prefix="spatial-risk-osm-") as tmpdir:
                member = gpkg_members[0]
                archive.extract(member, tmpdir)
                return _read_gpkg(Path(tmpdir) / member, bbox)
    raise ValueError("Zip OSM input must contain a .gpkg file. Unzip Geofabrik's gpkg.zip and pass the .gpkg file.")


def _read_gpkg(path: Path, bbox: tuple[float, float, float, float] | None) -> pd.DataFrame:
    try:
        import geopandas as gpd
    except ImportError as exc:
        raise RuntimeError('Install GeoPackage support first: python -m pip install -e ".[gpkg]"') from exc

    poi_where = (
        "fclass IN ('hospital','clinic','doctors','pharmacy','school','kindergarten',"
        "'college','university','shelter','social_facility')"
    )
    transport_where = (
        "fclass IN ('railway_station','station','bus_station','bus_stop','tram_stop','ferry_terminal','airport')"
    )
    road_where = "fclass IN ('motorway','trunk','primary','secondary','tertiary')"
    target_layers = [
        ("gis_osm_pois_free", poi_where),
        ("gis_osm_pois_free_1", poi_where),
        ("gis_osm_pois_a_free", poi_where),
        ("gis_osm_pois_a_free_1", poi_where),
        ("gis_osm_transport_free", transport_where),
        ("gis_osm_transport_free_1", transport_where),
        ("gis_osm_transport_a_free", transport_where),
        ("gis_osm_transport_a_free_1", transport_where),
        ("gis_osm_roads_free", road_where),
        ("gis_osm_roads_free_1", road_where),
        ("gis_osm_landuse_a_free", "fclass = 'residential'"),
        ("gis_osm_landuse_a_free_1", "fclass = 'residential'"),
    ]
    frames = []
    for layer, where in target_layers:
        try:
            frame = _read_filtered_gpkg_layer(path, layer, bbox, where)
        except Exception:
            continue
        if frame is None or frame.empty:
            continue
        frame = frame.copy()
        frame["source_layer"] = layer
        frames.append(frame)

    if not frames:
        frame = gpd.read_file(path, bbox=bbox)
        frame = frame.copy()
        frame["source_layer"] = "default"
        frames.append(frame)
    table = _geodataframe_to_osm_table(pd.concat(frames, ignore_index=True))
    return _keep_infrastructure_features(table)


def _read_filtered_gpkg_layer(path: Path, layer: str, bbox: tuple[float, float, float, float] | None, where: str):
    try:
        import pyogrio

        return pyogrio.read_dataframe(
            path,
            layer=layer,
            bbox=bbox,
            where=where,
            columns=["osm_id", "fclass", "name", "type"],
        )
    except Exception:
        import geopandas as gpd

        return gpd.read_file(path, layer=layer, bbox=bbox, where=where)


def _read_with_optional_geo_stack(path: Path, bbox: tuple[float, float, float, float] | None) -> pd.DataFrame:
    if path.suffix.lower() == ".pbf" or path.name.endswith(".osm.pbf"):
        try:
            from pyrosm import OSM
        except ImportError as exc:
            raise RuntimeError('Install PBF support first: python -m pip install -e ".[pbf]"') from exc

        osm = OSM(str(path))
        frames = []
        for getter in [osm.get_pois, osm.get_network, osm.get_buildings]:
            try:
                frame = getter()
            except Exception:
                continue
            if frame is not None and not frame.empty:
                frames.append(frame)
        if not frames:
            return _empty_osm()
        gdf = pd.concat(frames, ignore_index=True)
    else:
        try:
            import geopandas as gpd
        except ImportError as exc:
            raise RuntimeError("Install optional dependency geopandas to read this OSM format.") from exc
        gdf = gpd.read_file(path, bbox=bbox)

    return _keep_infrastructure_features(_geodataframe_to_osm_table(gdf))


def _geodataframe_to_osm_table(gdf) -> pd.DataFrame:
    if gdf.empty:
        return _empty_osm()
    try:
        import geopandas as gpd
    except ImportError as exc:
        raise RuntimeError('Install geospatial support first: python -m pip install -e ".[gpkg]"') from exc

    projected = gdf.to_crs("EPSG:3857") if getattr(gdf, "crs", None) else gdf
    centroids = gpd.GeoSeries(projected.geometry.centroid, crs=getattr(projected, "crs", None))
    if getattr(centroids, "crs", None):
        centroids = centroids.to_crs("EPSG:4326")
    raw = gdf.drop(columns=["geometry"]).copy()
    raw["latitude"] = centroids.y.values
    raw["longitude"] = centroids.x.values
    return _normalize_osm_table(raw)


def _classify_osm_feature(raw: pd.DataFrame) -> pd.Series:
    return raw.apply(lambda row: _classify_props(row.to_dict()), axis=1)


def _classify_props(props: dict[str, Any]) -> str:
    values = {str(key).lower(): str(value).lower() for key, value in props.items() if value not in [None, ""]}
    source_layer = values.get("source_layer", "")
    fclass = values.get("fclass", "")
    amenity = values.get("amenity", "")
    highway = values.get("highway", "")
    railway = values.get("railway", "")
    building = values.get("building", "")
    landuse = values.get("landuse", "")
    building_type = values.get("type", "")
    if amenity in {"hospital", "clinic", "doctors", "pharmacy"} or fclass in {"hospital", "clinic", "doctors", "pharmacy"}:
        return "healthcare"
    if amenity in {"school", "kindergarten", "college", "university"} or fclass in {
        "school",
        "kindergarten",
        "college",
        "university",
    }:
        return "education"
    if amenity in {"shelter", "social_facility"} or fclass in {"shelter", "social_facility"}:
        return "shelter"
    if (
        railway in {"station", "halt"}
        or amenity == "bus_station"
        or fclass in {"railway_station", "station", "bus_station", "bus_stop", "tram_stop", "ferry_terminal", "airport"}
    ):
        return "transport_station"
    if highway or "roads" in source_layer or fclass in {"motorway", "trunk", "primary", "secondary", "tertiary"}:
        return "road"
    if (
        building in {"residential", "apartments", "house"}
        or building_type in {"residential", "apartments", "house"}
        or landuse == "residential"
        or fclass == "residential"
    ):
        return "residential"
    if amenity:
        return f"amenity:{amenity}"
    return "other"


def _keep_infrastructure_features(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    categories = {"healthcare", "education", "shelter", "transport_station", "residential", "road"}
    return df[df["feature_type"].isin(categories)].reset_index(drop=True)


def _geometry_centroid(geometry: dict[str, Any]) -> tuple[float, float] | None:
    coordinates = list(_iter_coordinate_pairs(geometry.get("coordinates")))
    if not coordinates:
        return None
    lon = sum(pair[0] for pair in coordinates) / len(coordinates)
    lat = sum(pair[1] for pair in coordinates) / len(coordinates)
    return lat, lon


def _iter_coordinate_pairs(value: Any):
    if not isinstance(value, list):
        return
    if len(value) >= 2 and all(isinstance(item, (int, float)) for item in value[:2]):
        yield float(value[0]), float(value[1])
        return
    for item in value:
        yield from _iter_coordinate_pairs(item)


def _empty_osm() -> pd.DataFrame:
    return pd.DataFrame(columns=["latitude", "longitude", "feature_type", "name"])


def _filter_bbox(df: pd.DataFrame, bbox: tuple[float, float, float, float] | None) -> pd.DataFrame:
    if bbox is None or df.empty:
        return df
    min_lon, min_lat, max_lon, max_lat = bbox
    return df[df["longitude"].between(min_lon, max_lon) & df["latitude"].between(min_lat, max_lat)].reset_index(drop=True)
