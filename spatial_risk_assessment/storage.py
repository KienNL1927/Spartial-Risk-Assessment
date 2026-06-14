from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from .utils import ensure_dir, write_json

TABLE_FILES = {
    "clean_events": "clean_events.csv",
    "grid_summary": "grid_summary.csv",
    "monthly_summary": "monthly_summary.csv",
    "density_summary": "density_summary.csv",
    "sensitivity_analysis": "sensitivity_analysis.csv",
    "hotspots": "hotspots.csv",
    "amenity_exposure": "amenity_exposure.csv",
}


def save_analysis_to_sqlite(analysis_dir: str | Path, database_path: str | Path) -> dict[str, int]:
    source = Path(analysis_dir)
    if not source.exists():
        raise FileNotFoundError(f"Analysis directory not found: {source}")

    database = Path(database_path)
    ensure_dir(database.parent)

    row_counts: dict[str, int] = {}
    with sqlite3.connect(database) as connection:
        for table_name, filename in TABLE_FILES.items():
            csv_path = source / filename
            if not csv_path.exists():
                continue
            frame = pd.read_csv(csv_path)
            frame.to_sql(table_name, connection, if_exists="replace", index=False)
            row_counts[table_name] = len(frame)
        _create_indexes(connection)

    write_json(database.with_suffix(".manifest.json"), {"database": str(database), "tables": row_counts})
    return row_counts


def load_table(database_path: str | Path, table_name: str) -> pd.DataFrame:
    database = Path(database_path)
    if not database.exists():
        raise FileNotFoundError(f"Database not found: {database}")
    with sqlite3.connect(database) as connection:
        return pd.read_sql_query(f"SELECT * FROM {table_name}", connection)


def _create_indexes(connection: sqlite3.Connection) -> None:
    cursor = connection.cursor()
    tables = {
        row[0]
        for row in cursor.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    }
    if "clean_events" in tables:
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_clean_events_grid ON clean_events(grid_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_clean_events_date ON clean_events(event_date)")
    if "grid_summary" in tables:
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_grid_summary_priority ON grid_summary(priority_score)")
    if "density_summary" in tables:
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_density_summary_rank ON density_summary(density_rank)")
    connection.commit()
