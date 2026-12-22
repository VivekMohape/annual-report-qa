import threading
import time

import pytest
from fastapi.testclient import TestClient

from annual_report_qa.config import Settings
from annual_report_qa.library import ReportLibrary
from annual_report_qa.llm import LLMError
from annual_report_qa.web import create_app
from tests.test_engine import ScriptedProvider, answered


def wait_until_processed(client, report_id):
    for _ in range(500):
        status = client.get(f"/api/reports/{report_id}").json()
        if status["state"] != "processing":
            return status
        time.sleep(0.01)
    pytest.fail("Processing did not finish")


def upload(client, content, name="meridian.pdf"):
    return client.post("/api/reports", files={"file": (name, content, "application/pdf")})


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path, plan_queries=False))) as client:
        yield client


def test_upload_ask_and_view_source(tmp_path, report_path, report):
    chunk = next(c for c in report.chunks if "Revenue from operations" in c.text)
    line = next(i for i, x in enumerate(chunk.lines, 1) if x.text.startswith("Revenue"))
    provider = ScriptedProvider(answered("Revenue was Rs. 9,440.80 crore.", chunk.id, line))
    settings = Settings(data_dir=tmp_path, plan_queries=False)
    with TestClient(create_app(settings, provider)) as client:
        assert client.get("/").status_code == 200
        report_id = upload(client, report_path.read_bytes()).json()["document_id"]
        assert wait_until_processed(client, report_id)["page_count"] == 9

        url = f"/api/reports/{report_id}/questions"
        body = client.post(url, json={"question": "What was revenue?"}).json()
        assert body["found"]
        [citation] = body["citations"]
        assert (citation["page"], citation["printed_label"]) == (5, "115")

        mark = ",".join(str(value) for value in citation["marks"][0])
        image = client.get(f"/api/reports/{report_id}/pages/5.png", params={"mark": mark})
        assert image.headers["content-type"] == "image/png"


def test_library_survives_a_restart(tmp_path, report_path):
    with TestClient(create_app(Settings(data_dir=tmp_path))) as client:
        report_id = upload(client, report_path.read_bytes()).json()["document_id"]
        wait_until_processed(client, report_id)
    assert [s.document_id for s in ReportLibrary(tmp_path).statuses()] == [report_id]


def test_same_file_is_not_processed_twice(client, report_path):
    first = upload(client, report_path.read_bytes()).json()
    wait_until_processed(client, first["document_id"])
    assert upload(client, report_path.read_bytes(), "copy.pdf").json()["state"] == "ready"
    assert len(client.get("/api/reports").json()) == 1


def test_missing_key_is_explained(client, report_path):
    report_id = upload(client, report_path.read_bytes()).json()["document_id"]
    wait_until_processed(client, report_id)
    response = client.post(f"/api/reports/{report_id}/questions", json={"question": "Revenue?"})
    assert response.status_code == 503
    assert "OPENAI_API_KEY" in response.json()["detail"]


def test_bad_requests(client, report_path):
    assert upload(client, b"hello").status_code == 415
    assert client.get("/api/reports/unknown").status_code == 404
    report_id = upload(client, report_path.read_bytes()).json()["document_id"]
    wait_until_processed(client, report_id)
    pages = f"/api/reports/{report_id}/pages"
    assert client.get(f"{pages}/99.png").status_code == 404
    assert client.get(f"{pages}/1.png?mark=a,b").status_code == 422


def test_damaged_pdf_reports_failure(client):
    report_id = upload(client, b"%PDF-1.7 broken").json()["document_id"]
    assert wait_until_processed(client, report_id)["state"] == "failed"


def test_oversized_upload_is_refused(tmp_path, report_path):
    content = report_path.read_bytes() + b" " * 1024 * 1024
    with TestClient(create_app(Settings(data_dir=tmp_path, max_upload_mb=1))) as client:
        response = upload(client, content)
    assert response.status_code == 413
    assert "1 MB" in response.json()["detail"]


def test_question_before_processing_finishes_is_explained(client, monkeypatch, report_path):
    release = threading.Event()
    monkeypatch.setattr("annual_report_qa.library.build_index", lambda *_: release.wait(10))
    report_id = upload(client, report_path.read_bytes()).json()["document_id"]
    response = client.post(f"/api/reports/{report_id}/questions", json={"question": "Revenue?"})
    release.set()
    assert response.status_code == 404
    assert "still being processed" in response.json()["detail"]


def test_provider_failure_reaches_the_reader(tmp_path, report_path):
    provider = ScriptedProvider(LLMError("OpenAI (m): rate limit or quota reached"))
    settings = Settings(data_dir=tmp_path, plan_queries=False)
    with TestClient(create_app(settings, provider)) as client:
        report_id = upload(client, report_path.read_bytes()).json()["document_id"]
        wait_until_processed(client, report_id)
        url = f"/api/reports/{report_id}/questions"
        response = client.post(url, json={"question": "Revenue?"})
    assert response.status_code == 502
    assert "quota" in response.json()["detail"]
