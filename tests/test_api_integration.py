"""
tests/test_api_integration.py
-----------------------------
Integration and unit tests for FastAPI backend, ML model inference, and database layer.
Covers:
- GET /health and GET /health/database liveness/readiness probes.
- POST /predict valid requests, input boundaries, missing fields, and physical bounds.
- Model loading failure handling and fallback.
- Optional persistence mode when PostgreSQL is unavailable.
- Mocked database persistence and request_id propagation.
- OpenAPI documentation generation.
"""

from __future__ import annotations

import datetime
import math
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from api.main import app, _spherical_volume, get_db_session


class TestFastAPIIntegration(unittest.TestCase):
    """End-to-end integration tests for FastAPI application."""

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    # -------------------------------------------------------------------------
    # 1. Health Endpoints
    # -------------------------------------------------------------------------

    def test_health_liveness_endpoint(self):
        """GET /health returns 200 OK and status 'ok'."""
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data.get("status"), "ok")
        self.assertIn("timestamp", data)

    @patch("database.connection.check_database_health")
    def test_database_health_endpoint_offline(self, mock_health):
        """
        GET /health/database returns HTTP 503 when PostgreSQL is offline,
        providing structured diagnostic details without leaking credentials.
        """
        mock_health.return_value = {
            "status": "unhealthy",
            "is_connected": False,
            "safe_url": "postgresql://postgres:***@localhost:5432/raindrop_db",
            "error": "Connection refused",
        }
        response = self.client.get("/health/database")
        self.assertEqual(response.status_code, 503)
        data = response.json()
        self.assertIn("status", data)
        self.assertFalse(data.get("is_connected"))
        self.assertIn("safe_url", data)
        self.assertNotIn("password", str(data.get("safe_url")).lower())
        self.assertIn("error", data)

    @patch("database.connection.check_database_health")
    def test_database_health_endpoint_online(self, mock_health):
        """
        GET /health/database returns HTTP 200 when PostgreSQL is healthy and connected.
        """
        mock_health.return_value = {
            "status": "healthy",
            "is_connected": True,
            "latency_ms": 1.25,
            "timescaledb_extension": False,
            "timescaledb_version": None,
            "port_listening": True,
            "safe_url": "postgresql://postgres:***@localhost:5432/raindrop_db",
            "error": None,
        }
        response = self.client.get("/health/database")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data.get("status"), "healthy")
        self.assertTrue(data.get("is_connected"))
        self.assertIn("latency_ms", data)

    # -------------------------------------------------------------------------
    # 2. Valid Prediction Request & Response Structure
    # -------------------------------------------------------------------------

    def test_valid_prediction_request(self):
        """
        POST /predict with valid physical measurements returns 200 OK,
        theoretical volume, XGBoost prediction, and execution latency.
        """
        payload = {"diameter_mm": 1.20, "velocity_m_s": 3.80}
        response = self.client.post("/predict", json=payload)

        self.assertEqual(response.status_code, 200)
        data = response.json()

        # Check required fields
        self.assertEqual(data["diameter_mm"], 1.20)
        self.assertEqual(data["velocity_m_s"], 3.80)
        self.assertEqual(data["inputs"]["diameter_mm"], 1.20)
        self.assertEqual(data["inputs"]["velocity_m_s"], 3.80)

        # Check theoretical formula V = (pi/6) * d^3
        expected_formula_vol = round((math.pi / 6.0) * (1.20 ** 3), 8)
        self.assertAlmostEqual(data["formula_volume_mm3"], expected_formula_vol, places=6)

        # Check XGBoost model prediction
        self.assertIsNotNone(data["predicted_volume_mm3"])
        self.assertGreater(data["predicted_volume_mm3"], 0.0)
        self.assertEqual(data["predicted_volume_mm3"], data["xgb_volume_mm3"])

        # Check latency and status
        self.assertGreater(data["latency_ms"], 0.0)
        self.assertEqual(data["status"], "success")

    def test_prediction_response_schema_completeness(self):
        """Ensure all required fields exist in PredictResponse."""
        payload = {"diameter_mm": 0.85, "velocity_m_s": 2.90}
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()

        expected_keys = {
            "request_id",
            "diameter_mm",
            "velocity_m_s",
            "inputs",
            "formula_volume_mm3",
            "predicted_volume_mm3",
            "xgb_volume_mm3",
            "latency_ms",
            "status",
            "database_audit",
        }
        self.assertTrue(expected_keys.issubset(set(data.keys())))

    # -------------------------------------------------------------------------
    # 3. Input Validation & HTTP Errors
    # -------------------------------------------------------------------------

    def test_missing_input_fields(self):
        """Missing required fields must return 422 Unprocessable Entity."""
        # Empty body
        r1 = self.client.post("/predict", json={})
        self.assertEqual(r1.status_code, 422)

        # Missing velocity_m_s
        r2 = self.client.post("/predict", json={"diameter_mm": 1.5})
        self.assertEqual(r2.status_code, 422)

        # Missing diameter_mm
        r3 = self.client.post("/predict", json={"velocity_m_s": 4.0})
        self.assertEqual(r3.status_code, 422)

    def test_invalid_diameter_boundaries(self):
        """Non-positive or excessive diameters must return 422."""
        # Negative diameter
        r1 = self.client.post("/predict", json={"diameter_mm": -1.0, "velocity_m_s": 3.0})
        self.assertEqual(r1.status_code, 422)

        # Zero diameter
        r2 = self.client.post("/predict", json={"diameter_mm": 0.0, "velocity_m_s": 3.0})
        self.assertEqual(r2.status_code, 422)

        # Exceeds maximum disdrometer limit (> 15.0 mm)
        r3 = self.client.post("/predict", json={"diameter_mm": 18.5, "velocity_m_s": 3.0})
        self.assertEqual(r3.status_code, 422)

    def test_invalid_velocity_boundaries(self):
        """Non-positive or excessive velocities must return 422."""
        # Negative velocity
        r1 = self.client.post("/predict", json={"diameter_mm": 1.0, "velocity_m_s": -2.0})
        self.assertEqual(r1.status_code, 422)

        # Zero velocity
        r2 = self.client.post("/predict", json={"diameter_mm": 1.0, "velocity_m_s": 0.0})
        self.assertEqual(r2.status_code, 422)

        # Exceeds atmospheric terminal maximum (> 25.0 m/s)
        r3 = self.client.post("/predict", json={"diameter_mm": 1.0, "velocity_m_s": 35.0})
        self.assertEqual(r3.status_code, 422)

    # -------------------------------------------------------------------------
    # 4. Model Failure Handling & Safe Degradation
    # -------------------------------------------------------------------------

    @patch("api.main._predict_xgb", return_value=None)
    def test_model_loading_or_prediction_failure(self, mock_predict):
        """
        When the ML model fails to load or predict, the API must:
        - Return HTTP 200 without crashing.
        - Set status to 'model_unavailable'.
        - Set predicted_volume_mm3 to None.
        - Still calculate and return theoretical formula_volume_mm3.
        """
        payload = {"diameter_mm": 1.5, "velocity_m_s": 4.0}
        response = self.client.post("/predict", json=payload)

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "model_unavailable")
        self.assertIsNone(data["predicted_volume_mm3"])
        self.assertIsNone(data["xgb_volume_mm3"])
        # Theoretical formula must still be provided
        self.assertAlmostEqual(data["formula_volume_mm3"], _spherical_volume(1.5), places=6)

    # -------------------------------------------------------------------------
    # 5. Database Integration & Audit Logging
    # -------------------------------------------------------------------------

    @patch("database.connection.log_prediction_audit", return_value=(None, "skipped (database unavailable)"))
    def test_database_unavailable_optional_persistence(self, mock_audit):
        """
        When PostgreSQL is offline, predictions continue seamlessly in
        optional-persistence mode. request_id must be None and database_audit
        must accurately report 'skipped (database unavailable)'.
        """
        payload = {"diameter_mm": 1.10, "velocity_m_s": 3.20}
        response = self.client.post("/predict", json=payload)

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIsNone(data["request_id"])
        self.assertIn("skipped", data["database_audit"].lower())
        mock_audit.assert_called_once()

    def test_database_live_persistence(self):
        """
        When live PostgreSQL is reachable, POST /predict persists an audit log
        and returns a valid integer request_id with database_audit 'persisted'.
        """
        from database.connection import probe_tcp_port
        from database.config import db_config
        is_up, _ = probe_tcp_port(db_config.host, db_config.port, timeout_sec=0.2)
        if not is_up:
            self.skipTest("Live database not reachable")

        payload = {"diameter_mm": 1.10, "velocity_m_s": 3.20}
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIsNotNone(data["request_id"])
        self.assertIsInstance(data["request_id"], int)
        self.assertEqual(data["database_audit"], "persisted")

    @patch("database.connection.log_prediction_audit", return_value=(4242, "persisted"))
    def test_database_audit_logging_mocked_success(self, mock_audit):
        """
        When database connection is available, the endpoint captures the audit log ID
        and reports status 'persisted'.
        """
        payload = {"diameter_mm": 1.45, "velocity_m_s": 4.60}
        response = self.client.post("/predict", json=payload)

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["request_id"], 4242)
        self.assertEqual(data["database_audit"], "persisted")
        mock_audit.assert_called_once()

    # -------------------------------------------------------------------------
    # 6. Additional Endpoints (/predict/volume, /predict/batch, /validate, /)
    # -------------------------------------------------------------------------

    def test_root_endpoint_metadata(self):
        """GET / returns project metadata, team info, and running status."""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data.get("status"), "running")
        self.assertIn("project", data)
        self.assertIn("team", data)

    def test_predict_volume_endpoint(self):
        """POST /predict/volume returns formula volume and model comparison."""
        payload = {"diameter_mm": 1.0, "velocity_m_s": 3.0}
        response = self.client.post("/predict/volume", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["diameter_mm"], 1.0)
        self.assertAlmostEqual(data["volume_formula_mm3"], _spherical_volume(1.0), places=6)
        self.assertIn("formula", data["models_available"])

    def test_predict_batch_endpoint(self):
        """POST /predict/batch handles multiple valid raindrop samples."""
        payload = {
            "samples": [
                {"diameter_mm": 0.8, "velocity_m_s": 2.5},
                {"diameter_mm": 1.5, "velocity_m_s": 4.5},
            ]
        }
        response = self.client.post("/predict/batch", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["count"], 2)
        self.assertEqual(len(data["predictions"]), 2)

    def test_validate_data_row_endpoint(self):
        """POST /validate checks physical boundaries and detects non-positive values."""
        # Valid row
        r_valid = self.client.post(
            "/validate",
            json={"diameter_mm": 1.0, "velocity_m_s": 3.0, "volume_mm3": 0.523599},
        )
        self.assertEqual(r_valid.status_code, 200)
        self.assertTrue(r_valid.json()["is_valid"])

        # Invalid row (negative diameter)
        r_invalid = self.client.post(
            "/validate",
            json={"diameter_mm": -1.0, "velocity_m_s": 3.0, "volume_mm3": 0.5},
        )
        self.assertEqual(r_invalid.status_code, 200)
        self.assertFalse(r_invalid.json()["is_valid"])
        self.assertGreater(len(r_invalid.json()["issues"]), 0)

    # -------------------------------------------------------------------------
    # 7. OpenAPI Documentation
    # -------------------------------------------------------------------------

    def test_openapi_schema_generation(self):
        """Verify OpenAPI JSON schema includes /predict and /health/database."""
        response = self.client.get("/openapi.json")
        self.assertEqual(response.status_code, 200)
        schema = response.json()

        paths = schema.get("paths", {})
        self.assertIn("/predict", paths)
        self.assertIn("/predictions/history", paths)
        self.assertIn("/observations", paths)
        self.assertIn("/observations/{observation_id}", paths)
        self.assertIn("/health", paths)
        self.assertIn("/health/database", paths)
        self.assertIn("post", paths["/predict"])
        self.assertIn("get", paths["/predictions/history"])
        self.assertIn("post", paths["/observations"])
        self.assertIn("get", paths["/observations"])

    def test_validate_handles_large_and_zero_values(self):
        """POST /validate handles missing/zero fields gracefully without 500 errors."""
        r = self.client.post("/validate", json={"diameter_mm": 0.0, "velocity_m_s": 0.0})
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertFalse(data["is_valid"])
        self.assertGreaterEqual(len(data["issues"]), 3)


class TestObservationAndHistoryEndpoints(unittest.TestCase):
    """
    Isolated database-backed API tests using an in-memory SQLite engine
    with StaticPool so TestClient threads share a deterministic, clean schema
    without touching live PostgreSQL data.
    """

    def setUp(self):
        from sqlalchemy import create_engine, event
        from sqlalchemy.orm import sessionmaker
        from sqlalchemy.pool import StaticPool
        from database.models import Base, PredictionAuditLog, Station

        self.engine = create_engine(
            "sqlite:///:memory:",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )

        # Enable SQLite foreign-key enforcement to match PostgreSQL FK constraints
        @event.listens_for(self.engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        Base.metadata.create_all(self.engine)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)

        # Seed two baseline stations and audit logs for isolated tests
        with self.SessionLocal() as db:
            db.add_all([
                Station(
                    station_id="ST_CEDAR",
                    station_name="Cedar Station",
                    canopy_type="Foliated Cedar",
                ),
                Station(
                    station_id="ST_OPEN",
                    station_name="Open Field Station",
                    canopy_type="Open Field",
                ),
            ])
            db.add_all([
                PredictionAuditLog(
                    requested_at=datetime.datetime(2026, 12, 1, 10, 0, 0, tzinfo=datetime.timezone.utc),
                    input_diameter_mm=1.0,
                    input_velocity_m_s=3.0,
                    formula_volume_mm3=0.523599,
                    xgb_volume_mm3=0.518,
                    latency_ms=1.1,
                    client_ip="10.0.0.1",
                ),
                PredictionAuditLog(
                    requested_at=datetime.datetime(2026, 12, 5, 12, 0, 0, tzinfo=datetime.timezone.utc),
                    input_diameter_mm=1.5,
                    input_velocity_m_s=4.5,
                    formula_volume_mm3=1.767146,
                    xgb_volume_mm3=1.742,
                    latency_ms=1.3,
                    client_ip="10.0.0.2",
                ),
                PredictionAuditLog(
                    requested_at=datetime.datetime(2026, 12, 9, 15, 0, 0, tzinfo=datetime.timezone.utc),
                    input_diameter_mm=2.0,
                    input_velocity_m_s=6.0,
                    formula_volume_mm3=4.18879,
                    xgb_volume_mm3=4.11,
                    latency_ms=0.9,
                    client_ip="10.0.0.3",
                ),
            ])
            db.commit()

        def _override_db():
            session = self.SessionLocal()
            try:
                yield session
            finally:
                session.close()

        app.dependency_overrides[get_db_session] = _override_db
        self.client = TestClient(app)

    def tearDown(self):
        app.dependency_overrides.clear()
        self.engine.dispose()

    def _create_sample_obs(self, **overrides):
        payload = {
            "observed_at": "2026-12-06T09:30:00",
            "station_id": "ST_CEDAR",
            "diameter_mm": 1.25,
            "velocity_m_s": 4.10,
            "volume_mm3": 1.02265,
            "condition": "Foliated_Cedar1a_015",
            "source_file": "RD1_EachDrop.csv",
        }
        payload.update(overrides)
        return self.client.post("/observations", json=payload)

    # -------------------------------------------------------------------------
    # Observation CRUD & Filtering Tests
    # -------------------------------------------------------------------------

    def test_create_and_retrieve_observation(self):
        """POST /observations creates a record (201) and GET /observations/{id} retrieves it."""
        resp = self._create_sample_obs()
        self.assertEqual(resp.status_code, 201)
        created = resp.json()
        obs_id = created["observation_id"]
        self.assertGreaterEqual(obs_id, 1)
        self.assertEqual(created["station_id"], "ST_CEDAR")
        self.assertEqual(created["diameter_mm"], 1.25)

        get_resp = self.client.get(f"/observations/{obs_id}")
        self.assertEqual(get_resp.status_code, 200)
        self.assertEqual(get_resp.json()["observation_id"], obs_id)

    def test_observation_pagination_station_date_and_condition_filters(self):
        """GET /observations supports limit/offset pagination and station, condition & date filters."""
        self._create_sample_obs(
            observed_at="2026-12-01T08:00:00",
            station_id="ST_CEDAR",
            condition="Light_Rain",
        )
        self._create_sample_obs(
            observed_at="2026-12-05T10:00:00",
            station_id="ST_OPEN",
            condition="Heavy_Rain",
        )
        self._create_sample_obs(
            observed_at="2026-12-08T14:00:00",
            station_id="ST_CEDAR",
            condition="Heavy_Rain",
        )

        # Pagination
        page_resp = self.client.get("/observations?limit=2&offset=1")
        self.assertEqual(page_resp.status_code, 200)
        page_data = page_resp.json()
        self.assertEqual(page_data["total"], 3)
        self.assertEqual(page_data["limit"], 2)
        self.assertEqual(page_data["offset"], 1)
        self.assertEqual(len(page_data["items"]), 2)

        # Station filter
        st_resp = self.client.get("/observations?station_id=ST_OPEN")
        self.assertEqual(st_resp.status_code, 200)
        self.assertEqual(st_resp.json()["total"], 1)
        self.assertEqual(st_resp.json()["items"][0]["station_id"], "ST_OPEN")

        # Condition filter
        cond_resp = self.client.get("/observations?condition=Heavy_Rain")
        self.assertEqual(cond_resp.status_code, 200)
        self.assertEqual(cond_resp.json()["total"], 2)

        # Date-range filter
        dt_resp = self.client.get(
            "/observations?start_time=2026-12-04T00:00:00&end_time=2026-12-07T23:59:59"
        )
        self.assertEqual(dt_resp.status_code, 200)
        self.assertEqual(dt_resp.json()["total"], 1)
        self.assertEqual(dt_resp.json()["items"][0]["station_id"], "ST_OPEN")

        # Invalid inverted date range
        bad_range = self.client.get(
            "/observations?start_time=2026-12-09T00:00:00&end_time=2026-12-01T00:00:00"
        )
        self.assertEqual(bad_range.status_code, 400)

    def test_update_and_delete_observation(self):
        """PATCH updates mutable fields safely; DELETE removes observation and preserves station."""
        created = self._create_sample_obs().json()
        obs_id = created["observation_id"]

        # Valid partial update
        patch_resp = self.client.patch(
            f"/observations/{obs_id}",
            json={"velocity_m_s": 4.95, "station_id": "ST_OPEN"},
        )
        self.assertEqual(patch_resp.status_code, 200)
        updated = patch_resp.json()
        self.assertEqual(updated["velocity_m_s"], 4.95)
        self.assertEqual(updated["station_id"], "ST_OPEN")
        self.assertEqual(updated["observed_at"], created["observed_at"])

        # Empty update payload rejected
        empty_patch = self.client.patch(f"/observations/{obs_id}", json={})
        self.assertEqual(empty_patch.status_code, 422)

        # Update with nonexistent station rejected
        bad_station_patch = self.client.patch(
            f"/observations/{obs_id}",
            json={"station_id": "UNKNOWN_STATION"},
        )
        self.assertEqual(bad_station_patch.status_code, 400)

        # Delete observation
        del_resp = self.client.delete(f"/observations/{obs_id}")
        self.assertEqual(del_resp.status_code, 200)
        self.assertEqual(del_resp.json()["status"], "deleted")

        # Confirm observation no longer exists
        missing_get = self.client.get(f"/observations/{obs_id}")
        self.assertEqual(missing_get.status_code, 404)

        # Confirm parent station ST_OPEN still exists (FK integrity preserved)
        from database.models import Station
        with self.SessionLocal() as db:
            self.assertIsNotNone(db.query(Station).filter_by(station_id="ST_OPEN").first())

    def test_observation_invalid_inputs_and_missing_records(self):
        """Invalid payloads, unknown stations, and missing observation IDs return 4xx errors."""
        # Missing required fields
        r_missing = self.client.post("/observations", json={"station_id": "ST_CEDAR"})
        self.assertEqual(r_missing.status_code, 422)

        # Invalid numerical bounds (negative diameter, velocity > 25)
        r_neg_d = self._create_sample_obs(diameter_mm=-0.5)
        self.assertEqual(r_neg_d.status_code, 422)
        r_high_v = self._create_sample_obs(velocity_m_s=30.0)
        self.assertEqual(r_high_v.status_code, 422)

        # Blank string rejected
        r_blank = self._create_sample_obs(condition="   ")
        self.assertEqual(r_blank.status_code, 422)

        # Invalid foreign key station_id
        r_bad_fk = self._create_sample_obs(station_id="DOES_NOT_EXIST")
        self.assertEqual(r_bad_fk.status_code, 400)

        # Missing observation GET / PATCH / DELETE
        self.assertEqual(self.client.get("/observations/999999").status_code, 404)
        self.assertEqual(
            self.client.patch("/observations/999999", json={"velocity_m_s": 3.0}).status_code,
            404,
        )
        self.assertEqual(self.client.delete("/observations/999999").status_code, 404)

        # Invalid path ID (< 1)
        self.assertEqual(self.client.get("/observations/0").status_code, 422)

    # -------------------------------------------------------------------------
    # Prediction History & DB Error Handling Tests
    # -------------------------------------------------------------------------

    def test_prediction_history_pagination_filtering_and_privacy(self):
        """GET /predictions/history returns paginated newest-first audit logs without client_ip."""
        resp = self.client.get("/predictions/history?limit=2&offset=0")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["total"], 3)
        self.assertEqual(len(data["items"]), 2)
        # Newest-first ordering
        self.assertEqual(data["items"][0]["input_diameter_mm"], 2.0)
        self.assertEqual(data["items"][1]["input_diameter_mm"], 1.5)
        # Internal client_ip must not be exposed
        self.assertNotIn("client_ip", data["items"][0])

        # Offset check
        page2 = self.client.get("/predictions/history?limit=2&offset=2").json()
        self.assertEqual(len(page2["items"]), 1)
        self.assertEqual(page2["items"][0]["input_diameter_mm"], 1.0)

        # Date range filter
        filtered = self.client.get(
            "/predictions/history?start_time=2026-12-02T00:00:00Z&end_time=2026-12-08T00:00:00Z"
        )
        self.assertEqual(filtered.status_code, 200)
        f_data = filtered.json()
        self.assertEqual(f_data["total"], 1)
        self.assertEqual(f_data["items"][0]["input_diameter_mm"], 1.5)

        # Invalid date range
        bad_range = self.client.get(
            "/predictions/history?start_time=2026-12-10T00:00:00Z&end_time=2026-12-01T00:00:00Z"
        )
        self.assertEqual(bad_range.status_code, 400)

    def test_database_failure_handling_returns_safe_503(self):
        """When DB is unreachable or raises SQLAlchemyError, endpoints return 503 safely."""
        # Remove SQLite override so real get_db_session dependency runs
        app.dependency_overrides.clear()

        with patch("database.connection.probe_tcp_port", return_value=(False, "Connection refused")):
            r_obs = self.client.get("/observations")
            self.assertEqual(r_obs.status_code, 503)
            self.assertNotIn("password", r_obs.text.lower())

            r_hist = self.client.get("/predictions/history")
            self.assertEqual(r_hist.status_code, 503)
            self.assertNotIn("password", r_hist.text.lower())

        # Simulate mid-query SQLAlchemyError
        from sqlalchemy.exc import OperationalError

        mock_session = MagicMock()
        mock_session.query.side_effect = OperationalError("SELECT 1", {}, Exception("db crash"))

        def _failing_db():
            yield mock_session

        app.dependency_overrides[get_db_session] = _failing_db
        r_err = self.client.get("/observations")
        self.assertEqual(r_err.status_code, 503)
        self.assertIn("unavailable", r_err.json()["detail"].lower())
        mock_session.rollback.assert_called()


class TestLiveObservationAndHistoryPostgreSQL(unittest.TestCase):
    """
    Live PostgreSQL integration tests for /observations and /predictions/history.
    Automatically skipped when PostgreSQL on localhost:5432 is unreachable.
    All created test observations are cleaned up in finally blocks.
    """

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def _skip_if_offline(self):
        from database.config import db_config
        from database.connection import probe_tcp_port
        ok, _ = probe_tcp_port(db_config.host, db_config.port, timeout_sec=0.3)
        if not ok:
            self.skipTest("PostgreSQL live server is not accessible on localhost:5432.")

    def test_live_observation_crud_lifecycle_and_history(self):
        """Execute full POST -> GET -> PATCH -> DELETE lifecycle against live raindrop_db."""
        self._skip_if_offline()
        app.dependency_overrides.clear()
        created_id = None

        try:
            create_resp = self.client.post(
                "/observations",
                json={
                    "observed_at": "2026-12-10T11:22:33",
                    "station_id": "RD1_Foliated_Cedar",
                    "diameter_mm": 1.42,
                    "velocity_m_s": 4.35,
                    "volume_mm3": 1.4992,
                    "condition": "LIVE_API_TEST_CONDITION",
                    "source_file": "api_integration_live_test.csv",
                },
            )
            self.assertEqual(create_resp.status_code, 201, create_resp.text)
            created_id = create_resp.json()["observation_id"]

            # Query filtered listing
            list_resp = self.client.get(
                "/observations?station_id=RD1_Foliated_Cedar&condition=LIVE_API_TEST_CONDITION"
            )
            self.assertEqual(list_resp.status_code, 200)
            self.assertGreaterEqual(list_resp.json()["total"], 1)

            # Update mutable field
            patch_resp = self.client.patch(
                f"/observations/{created_id}",
                json={"velocity_m_s": 4.40},
            )
            self.assertEqual(patch_resp.status_code, 200)
            self.assertEqual(patch_resp.json()["velocity_m_s"], 4.40)

            # Check live prediction history endpoint
            hist_resp = self.client.get("/predictions/history?limit=5&offset=0")
            self.assertEqual(hist_resp.status_code, 200)
            hist_data = hist_resp.json()
            self.assertIn("items", hist_data)
            self.assertIn("total", hist_data)
        finally:
            if created_id is not None:
                self.client.delete(f"/observations/{created_id}")


if __name__ == "__main__":
    unittest.main()
