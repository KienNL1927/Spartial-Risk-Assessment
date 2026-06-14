from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from .storage import load_table
from .utils import clamp_score, ensure_dir, write_json


@dataclass(frozen=True)
class PredictionConfig:
    horizon_days: int = 14
    top_predictions: int = 30
    random_state: int = 42


def run_prediction(
    analysis_dir: str | Path | None,
    database_path: str | Path | None,
    output_dir: str | Path,
    config: PredictionConfig,
) -> dict[str, Path]:
    output = ensure_dir(output_dir)
    events = _load_clean_events(analysis_dir, database_path)
    grid_summary = _load_grid_summary(analysis_dir, database_path)
    prediction_frame, model_info = predict_grid_risk(events, grid_summary, config)

    predictions_path = output / "risk_predictions.csv"
    summary_path = output / "prediction_summary.json"
    model_path = output / "model.joblib"
    prediction_frame.to_csv(predictions_path, index=False)
    joblib.dump(model_info, model_path)
    write_json(
        summary_path,
        {
            "horizon_days": config.horizon_days,
            "method": model_info["method"],
            "metrics": model_info.get("metrics", {}),
            "rows": int(len(prediction_frame)),
            "top_grid_id": str(prediction_frame.iloc[0]["grid_id"]) if not prediction_frame.empty else None,
        },
    )
    return {"predictions": predictions_path, "summary": summary_path, "model": model_path}


def predict_grid_risk(
    events: pd.DataFrame,
    grid_summary: pd.DataFrame,
    config: PredictionConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    events = events.copy()
    events["event_date"] = pd.to_datetime(events["event_date"], errors="coerce")
    events = events.dropna(subset=["event_date", "grid_id"])
    if events.empty:
        raise ValueError("No clean events available for prediction.")

    features = _latest_features(events, grid_summary, config.horizon_days)
    training = _build_training_examples(events, grid_summary, config.horizon_days)
    feature_columns = [
        "events_7d",
        "events_30d",
        "severity_7d",
        "severity_30d",
        "days_since_last_event",
        "risk_score",
        "exposure_score",
        "accessibility_score",
        "priority_score",
    ]

    if len(training) >= 20 and training["target_events"].nunique() > 1:
        model = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=config.random_state)
        train, test = train_test_split(training, test_size=0.25, random_state=config.random_state)
        model.fit(train[feature_columns], train["target_events"])
        predicted_events = model.predict(features[feature_columns])
        metrics = {"mae": float(mean_absolute_error(test["target_events"], model.predict(test[feature_columns])))}
        method = "random_forest_regressor"
    else:
        model = None
        predicted_events = _heuristic_prediction(features)
        metrics = {"reason": "Not enough historical grid windows for model training."}
        method = "heuristic_recent_history"

    predictions = features.copy()
    predictions["predicted_events"] = np.maximum(predicted_events, 0)
    predictions["predicted_severity"] = predictions["predicted_events"] * predictions["severity_30d"].div(
        predictions["events_30d"].replace(0, np.nan)
    ).fillna(1)
    predictions["predicted_risk_score"] = _prediction_score(predictions)
    predictions["risk_level"] = pd.cut(
        predictions["predicted_risk_score"],
        bins=[-0.1, 25, 50, 75, 100.1],
        labels=["low", "moderate", "high", "critical"],
    ).astype(str)
    predictions = predictions.sort_values("predicted_risk_score", ascending=False).head(config.top_predictions)

    model_info = {
        "method": method,
        "feature_columns": feature_columns,
        "metrics": metrics,
        "model": model,
        "horizon_days": config.horizon_days,
    }
    return predictions.reset_index(drop=True), model_info


def _load_clean_events(analysis_dir: str | Path | None, database_path: str | Path | None) -> pd.DataFrame:
    if analysis_dir:
        path = Path(analysis_dir) / "clean_events.csv"
        if path.exists():
            return pd.read_csv(path)
    if database_path:
        return load_table(database_path, "clean_events")
    raise FileNotFoundError("Provide --analysis with clean_events.csv or --database with clean_events table.")


def _load_grid_summary(analysis_dir: str | Path | None, database_path: str | Path | None) -> pd.DataFrame:
    if analysis_dir:
        path = Path(analysis_dir) / "grid_summary.csv"
        if path.exists():
            return pd.read_csv(path)
    if database_path:
        return load_table(database_path, "grid_summary")
    return pd.DataFrame()


def _latest_features(events: pd.DataFrame, grid_summary: pd.DataFrame, horizon_days: int) -> pd.DataFrame:
    reference_date = events["event_date"].max()
    rows = []
    for grid_id, group in events.groupby("grid_id"):
        group = group.sort_values("event_date")
        rows.append(
            {
                "grid_id": grid_id,
                "grid_center_lat": group["grid_center_lat"].iloc[-1],
                "grid_center_lon": group["grid_center_lon"].iloc[-1],
                "reference_date": reference_date.date().isoformat(),
                **_window_features(group, reference_date, horizon_days),
            }
        )
    frame = pd.DataFrame(rows)
    return _join_static_scores(frame, grid_summary)


def _build_training_examples(events: pd.DataFrame, grid_summary: pd.DataFrame, horizon_days: int) -> pd.DataFrame:
    min_date = events["event_date"].min() + pd.Timedelta(days=30)
    max_date = events["event_date"].max() - pd.Timedelta(days=horizon_days)
    if min_date >= max_date:
        return pd.DataFrame()

    anchors = pd.date_range(min_date, max_date, freq=f"{horizon_days}D")
    rows = []
    for anchor in anchors:
        for grid_id, group in events.groupby("grid_id"):
            past = group[group["event_date"] <= anchor]
            if past.empty:
                continue
            future = group[(group["event_date"] > anchor) & (group["event_date"] <= anchor + pd.Timedelta(days=horizon_days))]
            rows.append({"grid_id": grid_id, **_window_features(past, anchor, horizon_days), "target_events": len(future)})
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return _join_static_scores(frame, grid_summary)


def _window_features(group: pd.DataFrame, anchor_date: pd.Timestamp, horizon_days: int) -> dict[str, float]:
    recent_7 = group[group["event_date"] > anchor_date - pd.Timedelta(days=7)]
    recent_30 = group[group["event_date"] > anchor_date - pd.Timedelta(days=30)]
    last_event = group["event_date"].max()
    return {
        "events_7d": float(len(recent_7)),
        "events_30d": float(len(recent_30)),
        "severity_7d": float(recent_7["severity"].sum()),
        "severity_30d": float(recent_30["severity"].sum()),
        "days_since_last_event": float((anchor_date - last_event).days),
        "horizon_days": float(horizon_days),
    }


def _join_static_scores(frame: pd.DataFrame, grid_summary: pd.DataFrame) -> pd.DataFrame:
    score_columns = ["grid_id", "risk_score", "exposure_score", "accessibility_score", "priority_score"]
    if grid_summary.empty:
        for column in score_columns[1:]:
            frame[column] = 0.0
        return frame
    enriched = frame.merge(grid_summary[score_columns], on="grid_id", how="left")
    for column in score_columns[1:]:
        enriched[column] = pd.to_numeric(enriched[column], errors="coerce").fillna(0.0)
    return enriched


def _heuristic_prediction(features: pd.DataFrame) -> pd.Series:
    recency_multiplier = 1 / (1 + features["days_since_last_event"].clip(lower=0) / 14)
    return (0.65 * features["events_30d"] + 0.35 * features["events_7d"] * 2) * recency_multiplier


def _prediction_score(predictions: pd.DataFrame) -> pd.Series:
    event_component = _normalize(predictions["predicted_events"])
    severity_component = _normalize(predictions["predicted_severity"])
    priority_component = predictions["priority_score"].clip(0, 100)
    return (0.45 * event_component + 0.30 * severity_component + 0.25 * priority_component).map(clamp_score)


def _normalize(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce").fillna(0).astype(float)
    if numeric.max() == numeric.min():
        return pd.Series(np.full(len(numeric), 100.0 if numeric.max() > 0 else 0.0), index=series.index)
    return ((numeric - numeric.min()) / (numeric.max() - numeric.min()) * 100).clip(0, 100)

