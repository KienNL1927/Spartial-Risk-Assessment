from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="risk-assess",
        description="Analyze, save, and predict spatial risk from local conflict-event and OSM data.",
    )
    parser.add_argument("--config", type=Path, help="Optional TOML config file.")
    subparsers = parser.add_subparsers(required=True)

    analyze = subparsers.add_parser("analyze", help="Analyze local event and OSM files.")
    analyze.add_argument("--events", type=Path, help="Path to Kaggle conflict event file.")
    analyze.add_argument("--osm", type=Path, help="Optional OpenStreetMap export file.")
    analyze.add_argument("--output", type=Path, help="Analysis output directory.")
    analyze.add_argument("--grid-size-km", type=float, help="Approximate analysis grid size in kilometers.")
    analyze.add_argument("--top-hotspots", type=int, help="Number of hotspot rows to keep.")
    analyze.set_defaults(handler=_handle_analyze)

    save = subparsers.add_parser("save", help="Save analysis CSV outputs into SQLite.")
    save.add_argument("--analysis", type=Path, help="Analysis output directory.")
    save.add_argument("--database", type=Path, help="SQLite database path.")
    save.set_defaults(handler=_handle_save)

    predict = subparsers.add_parser("predict", help="Predict near-term grid-cell risk.")
    predict.add_argument("--analysis", type=Path, help="Analysis output directory.")
    predict.add_argument("--database", type=Path, help="SQLite database path.")
    predict.add_argument("--output", type=Path, help="Prediction output directory.")
    predict.add_argument("--horizon-days", type=int, help="Prediction horizon in days.")
    predict.add_argument("--top-predictions", type=int, help="Number of ranked prediction rows to keep.")
    predict.set_defaults(handler=_handle_predict)
    return parser


def _handle_analyze(args: argparse.Namespace) -> None:
    from .analysis import AnalysisConfig, run_analysis

    config = _load_config(args.config)
    paths = config.get("paths", {})
    analysis = config.get("analysis", {})
    events = args.events or _path(paths.get("events"))
    if not events:
        raise ValueError("Provide --events or paths.events in config.")
    osm = args.osm or _path(paths.get("osm"))
    output = args.output or _path(paths.get("analysis_output")) or Path("outputs/analysis")
    result = run_analysis(
        events_path=events,
        osm_path=osm,
        output_dir=output,
        config=AnalysisConfig(
            grid_size_km=args.grid_size_km or float(analysis.get("grid_size_km", 25)),
            top_hotspots=args.top_hotspots or int(analysis.get("top_hotspots", 25)),
        ),
    )
    _print_paths("Analysis complete", result)


def _handle_save(args: argparse.Namespace) -> None:
    from .storage import save_analysis_to_sqlite

    config = _load_config(args.config)
    paths = config.get("paths", {})
    analysis_dir = args.analysis or _path(paths.get("analysis_output")) or Path("outputs/analysis")
    database = args.database or _path(paths.get("database")) or Path("outputs/risk_assessment.sqlite")
    rows = save_analysis_to_sqlite(analysis_dir, database)
    print(f"Saved analysis to {database}")
    for table, count in rows.items():
        print(f"  {table}: {count} rows")


def _handle_predict(args: argparse.Namespace) -> None:
    from .prediction import PredictionConfig, run_prediction

    config = _load_config(args.config)
    paths = config.get("paths", {})
    prediction = config.get("prediction", {})
    analysis_dir = args.analysis or _path(paths.get("analysis_output"))
    database = args.database or _path(paths.get("database"))
    output = args.output or _path(paths.get("prediction_output")) or Path("outputs/predictions")
    result = run_prediction(
        analysis_dir=analysis_dir,
        database_path=database,
        output_dir=output,
        config=PredictionConfig(
            horizon_days=args.horizon_days or int(prediction.get("horizon_days", 14)),
            top_predictions=args.top_predictions or int(prediction.get("top_predictions", 30)),
        ),
    )
    _print_paths("Prediction complete", result)


def _load_config(path: Path | None) -> dict:
    if not path:
        return {}
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("rb") as handle:
        return tomllib.load(handle)


def _path(value: str | None) -> Path | None:
    return Path(value) if value else None


def _print_paths(title: str, paths: dict[str, Path]) -> None:
    print(title)
    for name, path in paths.items():
        print(f"  {name}: {path}")
