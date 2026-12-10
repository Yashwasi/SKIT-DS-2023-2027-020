SKIT-DS-2023-2027-020
# Rain Drop Volume Prediction Using AI
===

# 

# \## Project Overview

# 

# Rain Drop Volume Prediction Using AI is a project focused on analyzing raindrop data and developing a machine learning model to predict raindrop volume.

# 

# The project uses data analysis, preprocessing, visualization, and machine learning techniques to explore relationships between raindrop characteristics and volume.

# 

# \## Objectives

# 

# \- Collect and prepare raindrop datasets.

# \- Explore and understand the dataset.

# \- Identify missing values and duplicate records.

# \- Perform data preprocessing and feature engineering.

# \- Develop and evaluate machine learning models for raindrop volume prediction.

# \- Visualize dataset insights and model results.

# 

# \## Technologies Used

# 

# \- \*\*Programming Language:\*\* Python

# \- \*\*Data Analysis:\*\* Pandas, NumPy

# \- \*\*Data Visualization:\*\* Matplotlib, Plotly

# \- \*\*Machine Learning:\*\* Scikit-learn, XGBoost

# \- \*\*Deep Learning:\*\* PyTorch

# \- \*\*Version Control:\*\* Git and GitHub

# 

# \
## Dataset

The project uses raindrop measurement data containing the following fields:

- `DateTime`
- `Diameter_mm`
- `Velocity_m_s`
- `Volume_mm3`
- `Condition`
- `SourceFile`

The original master dataset contains 13,830,190 rows from 17 source files.

### Data Cleaning

Exact duplicate rows were identified by comparing all six columns.

- Original rows: 13,830,190
- Exact duplicate occurrences removed: 1,368,866
- Rows after deduplication: 12,461,324
- Remaining exact duplicate rows: 0

The cleaned dataset is saved locally as:

`data/raindrop_volume_deduplicated.csv`

The original dataset is preserved. Large dataset files are not stored in this GitHub repository. Obtain the dataset from the project team and update local file paths in scripts if necessary.

# \## Project Structure

# 

# ```text

# SKIT-DS-2023-2027-020/

# ├── data/

# ├── models/

# ├── notebooks/

# ├── src/

# │   └── clean\_data.py

# ├── check\_duplicates.py

# ├── count\_source\_rows.py

# ├── generate\_report.py

# ├── verify\_master\_data.py

# ├── requirements.txt

# ├── .gitignore

# └── README.md

# ```

# 

# \## Setup Instructions

# 

# \### 1. Clone the repository

# 

# ```bash

# git clone https://github.com/Yashwasi/SKIT-DS-2023-2027-020.git

# cd SKIT-DS-2023-2027-020

# ```

# 

# \### 2. Create and activate a virtual environment

# 

# Windows PowerShell:

# 

# ```powershell

# python -m venv .venv

# .\\.venv\\Scripts\\Activate.ps1

# ```

# 

# \### 3. Install dependencies

# 

# ```bash

# pip install -r requirements.txt

# ```

# 

# \### 4. Configure the dataset

# 

# Place the master ZIP dataset in the appropriate location and update `ZIP\_PATH` or `zip\_path` in the relevant Python scripts to match your computer.

# 

# \## Available Scripts

# 

# | Script | Purpose |

# |---|---|

# | `count\_source\_rows.py` | Counts total rows and rows per source file. |

# | `verify\_master\_data.py` | Checks row counts, missing values, source files, and duplicate candidates. |

# | `check\_duplicates.py` | Estimates duplicate candidates using row hashes. |

# | `src/clean\_data.py` | Creates a working CSV copy from the ZIP dataset without modifying the original archive. |

# | `generate\_report.py` | Generates a PDF report using available Git history. |

# 

# Run a script from the repository root, for example:

# 

# ```powershell

# python count\_source\_rows.py

# ```

# 

# \*\*Note:\*\* `clean\_data.py` currently copies the dataset; it does not remove duplicates or perform actual data cleaning. Duplicate candidates should be investigated before removing any records.

# 

# \## Team Contributions

# 

# The project involves dataset preparation, data analysis, machine learning, backend development, dashboard development, and testing.

# 

# Individual responsibilities are assigned among team members according to the project plan.

# 

# \## Future Scope

# 

# \- Improve data preprocessing and feature engineering.

# \- Compare different machine learning models.

# \- Improve model evaluation and visualization.

# \- Explore rainfall intensity prediction as a possible future extension.

# 

## FastAPI Backend & PostgreSQL Integration

The project includes a FastAPI REST backend (`api/main.py`) integrated with PostgreSQL 19 (`raindrop_db`) via SQLAlchemy ORM (`database/`).

> **Note:** On this Windows PostgreSQL 19 environment, the database runs in standard PostgreSQL relational mode (the optional TimescaleDB extension is not installed for PG 19). Also note that `Volume_mm3` in the dataset follows the mathematical spherical formula $V = (\pi / 6) \times d^3$, so ML regression models approximate this known relationship while unsupervised clustering provides regime discovery.

### Running the API Locally

Ensure `.env` is configured from `.env.example` and PostgreSQL is running, then start the server from the repository root:

```powershell
python -m uvicorn api.main:app --reload --port 8000
```

Interactive Swagger API documentation is available at: `http://localhost:8000/docs`

### Available Endpoints

| Method | Endpoint | Purpose | Success Codes |
|---|---|---|---|
| `GET` | `/` | Project metadata and uptime | `200` |
| `GET` | `/health` | Application liveness probe | `200` |
| `GET` | `/health/database` | PostgreSQL connectivity and latency check | `200`, `503` |
| `POST` | `/predict` | Volume prediction (formula + XGBoost) with DB audit log | `200`, `422` |
| `POST` | `/predict/volume` | Compare formula, XGBoost, and PyTorch NN | `200`, `422` |
| `POST` | `/predict/batch` | Batch volume prediction (max 1,000 drops) | `200`, `422` |
| `GET` | `/predictions/history` | Paginated, date-filtered prediction audit history | `200`, `400`, `422`, `503` |
| `POST` | `/observations` | Create a raindrop observation linked to a station | `201`, `400`, `422`, `503` |
| `GET` | `/observations` | List observations (pagination, station, condition, date range) | `200`, `400`, `422`, `503` |
| `GET` | `/observations/{observation_id}` | Retrieve a single observation by ID | `200`, `404`, `422`, `503` |
| `PATCH` | `/observations/{observation_id}` | Partially update mutable observation fields | `200`, `400`, `404`, `422`, `503` |
| `DELETE` | `/observations/{observation_id}` | Delete an observation record cleanly | `200`, `404`, `422`, `503` |
| `GET` | `/models/info` | Loaded ML model metadata | `200` |
| `POST` | `/validate` | Validate a single measurement row against physical bounds | `200`, `422` |
| `GET` | `/dataset/stats` | Summary statistics from the local deduplicated dataset sample | `200`, `503` |

### Example Requests & Responses

**Create Observation (`POST /observations`):**

```json
{
  "observed_at": "2026-12-06T09:30:00",
  "station_id": "RD1_Foliated_Cedar",
  "diameter_mm": 1.25,
  "velocity_m_s": 4.10,
  "volume_mm3": 1.02265,
  "condition": "Foliated_Cedar1a_015",
  "source_file": "RD1_EachDrop.csv"
}
```

Response (`201 Created`):

```json
{
  "observation_id": 1,
  "observed_at": "2026-12-06T09:30:00",
  "station_id": "RD1_Foliated_Cedar",
  "diameter_mm": 1.25,
  "velocity_m_s": 4.1,
  "volume_mm3": 1.02265,
  "condition": "Foliated_Cedar1a_015",
  "source_file": "RD1_EachDrop.csv"
}
```

**Query Prediction History (`GET /predictions/history?limit=10&offset=0`):**

- Query params: `limit` (`1–500`, default `50`), `offset` (`>= 0`, default `0`), `start_time` (ISO 8601), `end_time` (ISO 8601).
- Omits internal `client_ip` metadata from JSON responses.

### Running Automated Tests

```powershell
python -m unittest discover -s tests -v
```

*(Database-backed unit tests also run isolated in-memory SQLite tests, while live PostgreSQL tests automatically skip if the local PostgreSQL server is offline).*

# \## Repository

# 

# GitHub: https://github.com/Yashwasi/SKIT-DS-2023-2027-020



