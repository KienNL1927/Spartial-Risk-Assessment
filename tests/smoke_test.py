from pathlib import Path

from spatial_risk_assessment.analysis import AnalysisConfig, run_analysis
from spatial_risk_assessment.prediction import PredictionConfig, run_prediction
from spatial_risk_assessment.storage import save_analysis_to_sqlite


ROOT = Path(__file__).resolve().parent


def test_pipeline_smoke(tmp_path):
    analysis_dir = tmp_path / "analysis"
    database = tmp_path / "risk.sqlite"
    prediction_dir = tmp_path / "predictions"

    run_analysis(
        events_path=ROOT / "fixtures" / "events_sample.csv",
        osm_path=ROOT / "fixtures" / "osm_sample.geojson",
        output_dir=analysis_dir,
        config=AnalysisConfig(grid_size_km=25, top_hotspots=5),
    )
    rows = save_analysis_to_sqlite(analysis_dir, database)
    prediction_paths = run_prediction(
        analysis_dir=analysis_dir,
        database_path=database,
        output_dir=prediction_dir,
        config=PredictionConfig(horizon_days=14, top_predictions=5),
    )

    assert rows["clean_events"] == 12
    assert rows["density_summary"] == 4
    assert rows["sensitivity_analysis"] == 7
    assert (analysis_dir / "hotspots.csv").exists()
    assert (analysis_dir / "density_summary.csv").exists()
    assert (analysis_dir / "sensitivity_analysis.csv").exists()
    assert (analysis_dir / "maps" / "raw_events_clustered.html").exists()
    assert (analysis_dir / "maps" / "infrastructure_exposure.html").exists()
    assert prediction_paths["predictions"].exists()
