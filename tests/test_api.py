"""FastAPI TestClient tests for VeriStat Phase 2 backend endpoints and security controls."""

from __future__ import annotations

import io
import json
import tempfile
import time
from pathlib import Path

import httpx
import numpy as np
import openpyxl
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import backend.main as backend_main
from backend.job_store import JobStore


@pytest.fixture(autouse=True)
def _isolated_backend_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolate SQLite JobStore and reset slowapi limiter storage for every test."""
    test_store = JobStore(db_path=tmp_path / "test_jobs.db", ttl_seconds=60)
    monkeypatch.setattr(backend_main, "job_store", test_store)
    backend_main.limiter._storage.reset()
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    yield


@pytest.fixture()
def client() -> TestClient:
    return TestClient(backend_main.app)


def _poll_until_done(client: TestClient, job_id: str, timeout_s: float = 10.0) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        resp = client.get(f"/api/status/{job_id}")
        assert resp.status_code == 200
        payload = resp.json()
        if payload["status"] in {"completed", "failed"}:
            return payload
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish within {timeout_s}s")


class TestHealthAndSamples:
    """Verify service health, security headers, CORS, and sample metadata endpoints."""

    def test_health_and_security_headers(self, client: TestClient):
        resp = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
        assert resp.status_code == 200
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"
        assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"
        data = resp.json()
        assert data["status"] == "ok"
        assert data["version"]
        assert data["engine_version"]

        # Root /health alias for platform health checks
        alias = client.get("/health")
        assert alias.status_code == 200
        assert alias.json()["status"] == "ok"

    def test_samples_lists_four_demo_datasets(self, client: TestClient):
        resp = client.get("/api/samples")
        assert resp.status_code == 200
        samples = resp.json()["samples"]
        names = [s["name"] for s in samples]
        assert names == [
            "clean_saas_revenue",
            "trapped_simpson_marketing",
            "trapped_clinical_continuous_paradox",
            "trapped_fintech_leakage",
        ]
        for s in samples:
            assert s["description"]
            assert "default_target_col" in s

    def test_analyze_sample_and_poll_completion(self, client: TestClient):
        sub = client.post("/api/analyze/sample/trapped_simpson_marketing")
        assert sub.status_code == 202
        job_id = sub.json()["job_id"]

        result = _poll_until_done(client, job_id)
        assert result["status"] == "completed"
        report = result["report"]
        assert report["truth_score"] < 65
        assert report["risk_tier"] == "High Hallucination Risk"
        assert "M3" in report["triggered_modules"]

    def test_analyze_unknown_sample_returns_404(self, client: TestClient):
        resp = client.post("/api/analyze/sample/nonexistent_demo")
        assert resp.status_code == 404


class TestFileUploadAndSecurity:
    """Verify CSV/XLSX async upload, sheet preview, MIME validation, size limits, and rate limiting."""

    def test_csv_upload_and_zero_retention_cleanup(self, client: TestClient):
        rng = np.random.default_rng(42)
        n = 150
        df = pd.DataFrame(
            {
                "customer_id": [f"C-{i:04d}" for i in range(n)],
                "segment": rng.choice(["A", "B", "C"], size=n),
                "spend": np.round(rng.normal(250, 40, size=n), 2),
                "converted": rng.binomial(1, 0.3, size=n),
            }
        )
        csv_bytes = df.to_csv(index=False).encode("utf-8")

        before_dirs = set(Path(tempfile.gettempdir()).glob("veristat_upload_*"))
        sub = client.post(
            "/api/analyze",
            files={"file": ("clean_upload.csv", csv_bytes, "text/csv")},
            data={"target_col": "converted"},
        )
        assert sub.status_code == 202
        job_id = sub.json()["job_id"]

        result = _poll_until_done(client, job_id)
        assert result["status"] == "completed"
        assert result["report"]["truth_score"] >= 85
        assert result["report"]["target_col"] == "converted"

        after_dirs = set(Path(tempfile.gettempdir()).glob("veristat_upload_*"))
        assert after_dirs == before_dirs

    def test_xlsx_multisheet_preview_upload_and_polling(self, client: TestClient):
        wb = openpyxl.Workbook()
        ws_cover = wb.active
        ws_cover.title = "Summary"
        ws_cover.append(["Cover Sheet"])

        ws_data = wb.create_sheet("Transactions")
        ws_data.append(["Banner Title"])
        ws_data.append(["tx_id", "tier", "amount", "churned"])
        rng = np.random.default_rng(9)
        for i in range(100):
            ws_data.append([f"T-{i}", ["Gold", "Silver"][i % 2], float(rng.normal(500, 60)), int(i % 3 == 0)])

        buf = io.BytesIO()
        wb.save(buf)
        wb.close()
        xlsx_bytes = buf.getvalue()
        xlsx_mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

        preview = client.post(
            "/api/preview-sheets",
            files={"file": ("multisheet.xlsx", xlsx_bytes, xlsx_mime)},
        )
        assert preview.status_code == 200
        assert preview.json()["sheet_names"] == ["Summary", "Transactions"]

        sub = client.post(
            "/api/analyze",
            files={"file": ("multisheet.xlsx", xlsx_bytes, xlsx_mime)},
            data={"target_col": "churned", "sheet_name": "Transactions"},
        )
        assert sub.status_code == 202
        result = _poll_until_done(client, sub.json()["job_id"])
        assert result["status"] == "completed"
        assert result["report"]["ingestion"]["sheet_name"] == "Transactions"
        assert result["report"]["row_count"] == 100

    def test_preview_sheets_rejects_non_xlsx(self, client: TestClient):
        resp = client.post(
            "/api/preview-sheets",
            files={"file": ("data.csv", b"a,b\n1,2\n", "text/csv")},
        )
        assert resp.status_code == 400

    def test_invalid_file_extension_returns_400(self, client: TestClient):
        resp = client.post(
            "/api/analyze",
            files={"file": ("payload.json", b'{"a": 1}', "application/json")},
        )
        assert resp.status_code == 400

    def test_mismatched_mime_content_type_returns_400(self, client: TestClient):
        resp = client.post(
            "/api/analyze",
            files={"file": ("fake.csv", b"a,b\n1,2\n", "image/png")},
        )
        assert resp.status_code == 400

    def test_oversized_upload_returns_413(self, client: TestClient, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(backend_main, "MAX_UPLOAD_BYTES", 1024)
        resp = client.post(
            "/api/analyze",
            files={"file": ("too_big.csv", b"a,b\n" + b"1,2\n" * 400, "text/csv")},
        )
        assert resp.status_code == 413

    def test_unknown_job_status_returns_404(self, client: TestClient):
        resp = client.get("/api/status/does-not-exist")
        assert resp.status_code == 404

    def test_rate_limit_enforced_at_10_per_minute(self, client: TestClient):
        statuses = []
        for _ in range(11):
            resp = client.post("/api/analyze/sample/clean_saas_revenue")
            statuses.append(resp.status_code)
        assert statuses[:10] == [202] * 10
        assert statuses[10] == 429


class TestExplainEndpointAndPrivacy:
    """Verify /api/explain/{job_id} deterministic fallback, timeout resilience, and PII privacy."""

    def test_explain_deterministic_fallback_without_api_keys(self, client: TestClient):
        n = 120
        df = pd.DataFrame(
            {
                "contact_email": [f"secret_user_{i}@example.com" for i in range(n)],
                "segment": ["A", "B", "C"] * 40,
                "spend": np.linspace(100, 500, n),
            }
        )
        sub = client.post(
            "/api/analyze",
            files={"file": ("pii_test.csv", df.to_csv(index=False).encode("utf-8"), "text/csv")},
        )
        job_id = sub.json()["job_id"]
        _poll_until_done(client, job_id)

        exp = client.post(f"/api/explain/{job_id}")
        assert exp.status_code == 200
        body = exp.json()
        assert body["provider"] == "deterministic_fallback"
        assert "secret_user_" not in body["summary"]
        assert "contact_email" in " ".join(body["key_recommendations"])

    def test_explain_falls_back_cleanly_on_llm_timeout(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("GROQ_API_KEY", "gsk_fake_test_key")
        orig_post = httpx.Client.post

        def _timeout_post(self_client, url, *args, **kwargs):
            if "groq.com" in str(url):
                raise httpx.TimeoutException("Timed out after 5s")
            return orig_post(self_client, url, *args, **kwargs)

        monkeypatch.setattr(httpx.Client, "post", _timeout_post)

        sub = client.post("/api/analyze/sample/trapped_fintech_leakage")
        job_id = sub.json()["job_id"]
        _poll_until_done(client, job_id)

        exp = client.post(f"/api/explain/{job_id}")
        assert exp.status_code == 200
        assert exp.json()["provider"] == "deterministic_fallback"

    def test_explain_groq_success_sends_only_anonymized_metrics(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("GROQ_API_KEY", "gsk_fake_test_key")
        captured_payloads: list[dict] = []

        class _MockResp:
            status_code = 200

            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict:
                return {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "summary": "Dataset exhibits non-linear target leakage and collinearity.",
                                        "key_recommendations": ["Drop leaking feature.", "Remove redundant VIF columns."],
                                    }
                                )
                            }
                        }
                    ]
                }

        orig_post = httpx.Client.post

        def _mock_post(self_client, url, *args, **kwargs):
            if "groq.com" in str(url):
                captured_payloads.append(kwargs.get("json", {}))
                return _MockResp()
            return orig_post(self_client, url, *args, **kwargs)

        monkeypatch.setattr(httpx.Client, "post", _mock_post)

        n = 100
        df = pd.DataFrame(
            {
                "user_email": [f"raw_private_john_{i}@corp.org" for i in range(n)],
                "x": np.linspace(1, 50, n),
                "y": np.linspace(2, 100, n),
            }
        )
        sub = client.post(
            "/api/analyze",
            files={"file": ("privacy_check.csv", df.to_csv(index=False).encode("utf-8"), "text/csv")},
        )
        job_id = sub.json()["job_id"]
        _poll_until_done(client, job_id)

        exp = client.post(f"/api/explain/{job_id}")
        assert exp.status_code == 200
        assert exp.json()["provider"] == "groq"
        assert captured_payloads
        sent_text = json.dumps(captured_payloads[0])
        assert "raw_private_john_" not in sent_text
        assert "truth_score" in sent_text


class TestJobStoreTTL:
    """Verify SQLite JobStore TTL purge removes expired jobs."""

    def test_expired_jobs_are_purged(self, tmp_path: Path):
        store = JobStore(db_path=tmp_path / "ttl.db", ttl_seconds=1)
        store.create_job("old-job")
        time.sleep(1.2)
        assert store.get_job("old-job") is None
