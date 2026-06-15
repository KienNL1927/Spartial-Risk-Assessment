# Custom Score Guide

This document explains the custom scores created by the Spatial Risk Assessment project. These scores are derived from the input conflict-event CSV and OpenStreetMap infrastructure data.

## Input Data Used for Scoring

The scoring system uses two main inputs:

1. Conflict event data:

```text
data/raw/russia_ukraine_conflict.csv
```

Important fields:

- event date
- latitude
- longitude
- location / admin region
- event type
- sub-event type
- notes or description
- fatalities, casualties, injuries, or similar impact fields if available

2. OpenStreetMap infrastructure data:

```text
data/raw/osm/ukraine-latest-free.gpkg
```

Infrastructure categories extracted from OSM:

- healthcare
- education
- shelter
- transport station
- residential
- road

## Normalization

Most grid-level scores are normalized to a 0-100 scale.

This means values are compared across all grid cells:

```text
normalized_value =
  (value - minimum_value) / (maximum_value - minimum_value) * 100
```

Interpretation:

- `0` means the lowest value among all grid cells.
- `100` means the highest value among all grid cells.
- Values between 0 and 100 show relative position.

Important note: these scores are relative to the current dataset. A score of 80 does not mean 80% probability. It means the cell is high compared with other cells in this analysis.

## 1. Event Severity Score

**Column name:**

```text
severity
```

**Output file:**

```text
outputs/analysis/clean_events.csv
```

**Purpose:**

The severity score estimates how serious each conflict event is.

**Input data used:**

- `event_type`
- `sub_event_type`
- `notes` or description text
- casualty/fatality/injury fields if available

**Scoring logic:**

The project starts with a base severity value and increases it based on event keywords.

General logic:

| Event information | Severity effect |
| --- | --- |
| protest, demonstration, strategic development | low severity |
| battle, armed clash, attack | medium-high severity |
| explosion, shelling, artillery, missile, drone, air strike, mortar, bomb | high severity |
| civilian, hospital, school, infrastructure, residential | very high concern |

If casualty or fatality data exists, severity is increased using:

```text
log(1 + casualties) * 2
```

The final event severity is clipped to a controlled range:

```text
1 to 10
```

**Interpretation:**

A higher `severity` means the event is considered more serious for risk assessment.

## 2. Risk Score

**Column name:**

```text
risk_score
```

**Output file:**

```text
outputs/analysis/grid_summary.csv
```

**Purpose:**

The risk score measures historical conflict risk for each grid cell.

**Input data used:**

From cleaned conflict events:

- number of events in the grid cell
- total event severity in the grid cell
- number of active conflict days in the grid cell

**Formula:**

```text
risk_score =
  0.45 * normalized_event_count
+ 0.45 * normalized_severity_sum
+ 0.10 * normalized_active_days
```

**Components:**

| Component | Meaning |
| --- | --- |
| `event_count` | How many conflict events happened in the grid cell. |
| `severity_sum` | Total severity of all events in the grid cell. |
| `active_days` | How many unique days had at least one event. |

**Interpretation:**

A high `risk_score` means the grid cell has a strong historical conflict pattern: many events, high total severity, and/or frequent activity across time.

## 3. Exposure Score

**Column name:**

```text
exposure_score
```

**Output file:**

```text
outputs/analysis/grid_summary.csv
```

**Purpose:**

The exposure score measures how much civilian or support infrastructure is near a risky grid cell.

**Input data used:**

From OpenStreetMap:

- nearby residential features
- nearby transport stations
- nearby healthcare features
- nearby education features

The project counts infrastructure features within the configured exposure radius, currently 20 km for hotspot exposure reporting.

**Formula:**

```text
exposure_score =
  0.35 * normalized_nearby_residential
+ 0.20 * normalized_nearby_transport_station
+ 0.25 * normalized_nearby_healthcare
+ 0.20 * normalized_nearby_education
```

**Components:**

| Component | Meaning |
| --- | --- |
| `nearby_residential` | Residential features near the grid cell. |
| `nearby_transport_station` | Stations, stops, terminals, or transport features near the grid cell. |
| `nearby_healthcare` | Hospitals, clinics, doctors, pharmacies, or similar features. |
| `nearby_education` | Schools, kindergartens, colleges, universities, or similar features. |

**Interpretation:**

A high `exposure_score` means the conflict-risk area is close to many civilian or support infrastructure features.

## 4. Accessibility Score

**Column name:**

```text
accessibility_score
```

**Output file:**

```text
outputs/analysis/grid_summary.csv
```

**Purpose:**

The accessibility score measures support-access concern around a grid cell.

It considers both:

- access through nearby roads
- distance gaps to shelters and healthcare

**Input data used:**

From OpenStreetMap:

- nearest road distance
- nearest shelter distance
- nearest healthcare distance

**Formula:**

```text
accessibility_score =
  0.35 * road_access
+ 0.35 * shelter_gap
+ 0.30 * healthcare_gap
```

**Components:**

| Component | Meaning |
| --- | --- |
| `road_access` | Higher when the grid cell is closer to a road. |
| `shelter_gap` | Higher when the grid cell is farther from a shelter. |
| `healthcare_gap` | Higher when the grid cell is farther from healthcare. |

**Interpretation:**

A high `accessibility_score` means the area has important access or support considerations. Being close to roads matters for movement and infrastructure protection, while being far from shelters or healthcare increases civilian-support concern.

## 5. Priority Score

**Column name:**

```text
priority_score
```

**Output files:**

```text
outputs/analysis/grid_summary.csv
outputs/analysis/hotspots.csv
```

**Purpose:**

The priority score is the final ranking score used to answer:

> Which areas should be prioritized for monitoring, civilian support, or infrastructure protection?

**Input data used:**

- `risk_score`
- `exposure_score`
- `accessibility_score`

**Formula:**

```text
priority_score =
  0.60 * risk_score
+ 0.25 * exposure_score
+ 0.15 * accessibility_score
```

**Interpretation:**

A high `priority_score` means the grid cell has:

- high historical conflict risk
- meaningful civilian/infrastructure exposure
- important access or support concerns

This is the main score used for hotspot ranking.

## 6. Event Density Score Fields

**Column names:**

```text
event_density_per_100km2
severity_density_per_100km2
density_z_score
density_rank
density_level
```

**Output file:**

```text
outputs/analysis/density_summary.csv
```

**Purpose:**

These fields support the advanced spatial density analysis and density heatmap.

**Input data used:**

From `grid_summary.csv`:

- `event_count`
- `severity_sum`
- grid size in kilometers

**Formula examples:**

For a 25 km grid:

```text
cell_area = 25 * 25 = 625 km2
```

```text
event_density_per_100km2 =
  event_count / cell_area * 100
```

```text
severity_density_per_100km2 =
  severity_sum / cell_area * 100
```

**Interpretation:**

These fields show how concentrated conflict events are after accounting for grid-cell area.

`density_rank` ranks cells by event density.  
`density_level` converts density into categories such as low, moderate, high, and critical.

## 7. Predicted Events

**Column name:**

```text
predicted_events
```

**Output file:**

```text
outputs/predictions/risk_predictions.csv
```

**Purpose:**

This is the model-predicted number of events for each grid cell in the next prediction horizon.

**Current prediction horizon:**

```text
14 days
```

**Model used:**

```text
RandomForestRegressor
```

**Input features used by the model:**

- `events_7d`
- `events_30d`
- `severity_7d`
- `severity_30d`
- `days_since_last_event`
- `risk_score`
- `exposure_score`
- `accessibility_score`
- `priority_score`

**Interpretation:**

A higher `predicted_events` value means the model expects more conflict events in that grid cell during the next 14 days.

## 8. Predicted Severity

**Column name:**

```text
predicted_severity
```

**Output file:**

```text
outputs/predictions/risk_predictions.csv
```

**Purpose:**

Predicted severity estimates the severity associated with the predicted future events.

**Formula:**

```text
predicted_severity =
  predicted_events * recent_average_severity
```

Where:

```text
recent_average_severity =
  severity_30d / events_30d
```

If there were no events in the last 30 days, the fallback average severity is 1.

**Interpretation:**

A higher `predicted_severity` means the predicted future activity is expected to have greater impact based on recent severity patterns.

## 9. Predicted Risk Score

**Column name:**

```text
predicted_risk_score
```

**Output file:**

```text
outputs/predictions/risk_predictions.csv
```

**Purpose:**

The predicted risk score combines the model prediction with historical priority information.

**Input data used:**

- `predicted_events`
- `predicted_severity`
- `priority_score`

**Formula:**

```text
predicted_risk_score =
  0.45 * normalized_predicted_events
+ 0.30 * normalized_predicted_severity
+ 0.25 * priority_score
```

**Interpretation:**

A high `predicted_risk_score` means the grid cell has high short-term predicted risk and/or high historical priority.

## 10. Risk Level

**Column name:**

```text
risk_level
```

**Output file:**

```text
outputs/predictions/risk_predictions.csv
```

**Purpose:**

Risk level converts `predicted_risk_score` into an easy-to-read category.

**Rules:**

| Predicted risk score | Risk level |
| ---: | --- |
| 0-25 | low |
| 25-50 | moderate |
| 50-75 | high |
| 75-100 | critical |

**Interpretation:**

Use `risk_level` for presentation and quick communication. Use `predicted_risk_score` when you need more precise ranking.

## 11. Model Evaluation: MAE

**Metric name:**

```text
MAE
```

**Output file:**

```text
outputs/predictions/prediction_summary.json
```

**Purpose:**

MAE means Mean Absolute Error. It measures the average absolute difference between actual event counts and predicted event counts on the model test split.

**Formula:**

```text
MAE = average(|actual_events - predicted_events|)
```

**Latest value:**

```text
MAE = 1.2520
```

**Interpretation:**

The model is off by about 1.25 events on average on the test examples.

Important note: MAE evaluates the model, but the final `risk_predictions.csv` is not the 25% test split. The final prediction file contains the top current grid cells predicted to have high near-term risk.

## 12. Main Output Files Containing Scores

| File | Score fields |
| --- | --- |
| `outputs/analysis/clean_events.csv` | `severity` |
| `outputs/analysis/grid_summary.csv` | `risk_score`, `exposure_score`, `accessibility_score`, `priority_score` |
| `outputs/analysis/hotspots.csv` | top grid cells ranked by `priority_score` |
| `outputs/analysis/amenity_exposure.csv` | infrastructure counts and nearest distances for hotspots |
| `outputs/analysis/density_summary.csv` | density score fields |
| `outputs/predictions/risk_predictions.csv` | `predicted_events`, `predicted_severity`, `predicted_risk_score`, `risk_level` |
| `outputs/predictions/prediction_summary.json` | model method and MAE |

## 13. Important Limitations

- These scores are analytical indicators, not ground-truth measurements.
- Scores depend on the quality and completeness of the conflict dataset.
- OSM infrastructure coverage may be incomplete or uneven.
- Grid cells use approximate latitude/longitude binning.
- `priority_score` and `predicted_risk_score` are relative ranking tools, not probabilities.
- The prediction model estimates near-term grid-level risk, not exact future event locations.

## 14. Short Presentation Explanation

Use this short explanation in slides:

> The project creates several custom scores from conflict events and OSM infrastructure. `severity` estimates the seriousness of each event. `risk_score` summarizes historical conflict intensity per grid cell. `exposure_score` measures nearby civilian infrastructure. `accessibility_score` captures road access and distance to support services. These are combined into `priority_score`, which ranks areas for monitoring or support. The prediction step then uses recent event history and these scores to calculate `predicted_risk_score` and classify each area as low, moderate, high, or critical risk.

