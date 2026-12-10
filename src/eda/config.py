"""Shared path configuration and DuckDB helpers for full-dataset EDA."""

from __future__ import annotations

from pathlib import Path
import duckdb


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "raindrop_volume_processed"

RAW_DATASET = PROCESSED_DIR / "raindrop_volume_dataset.csv"
DEDUP_DATASET = PROCESSED_DIR / "raindrop_volume_deduplicated.csv"

EDA_DIR = PROJECT_ROOT / "reports" / "eda"
METRICS_DIR = EDA_DIR / "metrics"
VIZ_DIR = EDA_DIR / "visualizations"
DUCKDB_TEMP_DIR = PROCESSED_DIR / "duckdb_temp"


def ensure_output_dirs() -> None:
    """Create output directories if they do not exist."""
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    DUCKDB_TEMP_DIR.mkdir(parents=True, exist_ok=True)


def csv_scan_sql(csv_path: Path) -> str:
    """Return a DuckDB read_csv SQL expression safe for large multi-GB CSVs."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")
    posix = csv_path.resolve().as_posix().replace("'", "''")
    return (
        f"read_csv('{posix}', header=true, delim=',', "
        "auto_detect=true, parallel=false, strict_mode=false)"
    )


def get_duckdb_connection(
    db_path: Path | str = ":memory:",
    memory_limit: str = "4GB",
    threads: int = 4,
) -> duckdb.DuckDBPyConnection:
    """Open a configured DuckDB connection with bounded memory and spill dir."""
    DUCKDB_TEMP_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    con.execute(f"SET memory_limit = '{memory_limit}'")
    con.execute(f"SET threads = {threads}")
    temp_posix = DUCKDB_TEMP_DIR.resolve().as_posix().replace("'", "''")
    con.execute(f"SET temp_directory = '{temp_posix}'")
    return con
