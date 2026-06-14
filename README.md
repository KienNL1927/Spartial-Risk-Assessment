# Spatial Risk Assessment

A local Python pipeline for analyzing Ukraine conflict-event data, enriching it with optional OpenStreetMap context, saving results to SQLite, and generating near-term spatial risk predictions.

The project is designed to run entirely from local files. Raw data and generated outputs are intentionally excluded from Git so the repository can be published without large or sensitive files.

## Features

- Cleans and normalizes conflict-event CSV data.
- Aggregates events into approximate spatial grid cells.
- Generates hotspot, density, monthly, and sensitivity-analysis outputs.
- Optionally enriches risk results with OpenStreetMap infrastructure exposure.
- Saves analysis tables into SQLite.
- Produces near-term risk predictions for grid cells.
- Generates interactive Leaflet HTML maps.

## Requirements

- Python 3.10 or newer
- pip
- Local conflict-event CSV data
- Optional: OpenStreetMap GeoPackage data for infrastructure exposure analysis

## Data Sources

Download the source data manually:

- Conflict events: [Ukraine Conflict Event Dataset 2022-2025](https://www.kaggle.com/datasets/sangampaudel530/ukraine-conflict-event-dataset-20222025)
- OpenStreetMap extract: [Geofabrik Ukraine](https://download.geofabrik.de/europe/ukraine.html)

Recommended OpenStreetMap file:

```text
ukraine-latest-free.gpkg.zip
```

After downloading, place local files under `data/raw/`:

```text
data/raw/ukraine_conflict_events.csv
data/raw/osm/ukraine-latest-free.gpkg
```

If you download the zipped GeoPackage from Geofabrik, extract it first:

```powershell
New-Item -ItemType Directory -Force data\raw\osm
Expand-Archive -LiteralPath data\raw\ukraine-latest-free.gpkg.zip -DestinationPath data\raw\osm -Force
```

On macOS or Linux:

```bash
mkdir -p data/raw/osm
unzip data/raw/ukraine-latest-free.gpkg.zip -d data/raw/osm
```

OpenStreetMap data is optional. If you do not provide `--osm`, the pipeline still runs the event-only analysis.

## Installation

Clone the repository and create a virtual environment:

```powershell
git clone <repository-url>
cd spatial-risk-assessment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
git clone <repository-url>
cd spatial-risk-assessment
python -m venv .venv
source .venv/bin/activate
```

Install the project:

```powershell
python -m pip install --upgrade pip
python -m pip install -e ".[gpkg,dev]"
```

The `gpkg` extra installs GeoPackage support for OpenStreetMap data. The `dev` extra installs test dependencies.

For the base CSV-only pipeline, install without extras:

```powershell
python -m pip install -e .
```

## Run the Pipeline

### 1. Analyze Events

With OpenStreetMap context:

```powershell
risk-assess analyze `
  --events data/raw/ukraine_conflict_events.csv `
  --osm data/raw/osm/ukraine-latest-free.gpkg `
  --output outputs/analysis `
  --grid-size-km 25 `
  --top-hotspots 25
```

Without OpenStreetMap context:

```powershell
risk-assess analyze `
  --events data/raw/ukraine_conflict_events.csv `
  --output outputs/analysis `
  --grid-size-km 25 `
  --top-hotspots 25
```

### 2. Save Analysis to SQLite

```powershell
risk-assess save `
  --analysis outputs/analysis `
  --database outputs/risk_assessment.sqlite
```

### 3. Generate Risk Predictions

```powershell
risk-assess predict `
  --analysis outputs/analysis `
  --database outputs/risk_assessment.sqlite `
  --output outputs/predictions `
  --horizon-days 14 `
  --top-predictions 30
```

## Run with a Config File

You can also copy the example config and run commands with `--config`:

```powershell
Copy-Item config.example.toml config.toml
risk-assess --config config.toml analyze
risk-assess --config config.toml save
risk-assess --config config.toml predict
```

Update `config.toml` if your local data paths are different.

## Outputs

Analysis outputs are written to `outputs/analysis/`:

- `clean_events.csv`
- `grid_summary.csv`
- `monthly_summary.csv`
- `density_summary.csv`
- `sensitivity_analysis.csv`
- `hotspots.csv`
- `amenity_exposure.csv`
- `summary.json`
- `sensitivity_summary.json`
- `maps/index.html`
- `maps/raw_events_clustered.html`
- `maps/hotspots.html`
- `maps/severity.html`
- `maps/infrastructure_exposure.html`
- `maps/priority_ranking.html`
- `maps/density_heatmap.html`

Prediction outputs are written to `outputs/predictions/`:

- `risk_predictions.csv`
- `model.joblib`
- `prediction_summary.json`

SQLite output:

- `outputs/risk_assessment.sqlite`

To view the generated maps locally:

```powershell
python -m http.server 8765 --bind 127.0.0.1 --directory outputs\analysis\maps
```

Open:

```text
http://127.0.0.1:8765/index.html
```

## Tests

Install development dependencies and run the test suite:

```powershell
python -m pip install -e ".[gpkg,dev]"
python -m pytest
```

The smoke test runs the full analyze-save-predict workflow using small fixture data.

## Project Structure

```text
spatial_risk_assessment/   Python package and CLI implementation
tests/                     Smoke tests and fixture data
data/raw/                  Local raw data, ignored by Git
outputs/                   Generated analysis and prediction files, ignored by Git
config.example.toml        Example configuration file
pyproject.toml             Package metadata and dependencies
```

## Notes

- This project does not download Kaggle or OpenStreetMap data automatically.
- Keep raw data in `data/raw/`; this directory is ignored by Git.
- Keep generated files in `outputs/`; this directory is ignored by Git.
- The event loader accepts common conflict-event column names and normalizes them internally.
- If a severity column is missing, severity is estimated from fatality, casualty, and event-type fields when available.
- The grid uses approximate latitude and longitude bins sized by kilometers, which is suitable for local exploratory spatial analysis.
