from fastapi.testclient import TestClient

from voice_agent_eval_lab import __version__
from voice_agent_eval_lab.api import app


def test_openapi_version_matches_package_version():
    response = TestClient(app).get("/openapi.json")

    assert response.status_code == 200
    assert response.json()["info"]["version"] == __version__


def test_create_and_fetch_run(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICE_EVAL_REPORT_DIR", str(tmp_path))
    client = TestClient(app)
    created = client.post("/runs", json={"scenario": "basic_booking", "adapter": "cascade"})
    assert created.status_code == 201
    payload = created.json()
    fetched = client.get(f"/runs/{payload['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["evaluation"]["tool_recall"] == 1


def test_missing_run():
    assert TestClient(app).get("/runs/unknown").status_code == 404


def test_create_and_fetch_compare(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICE_EVAL_REPORT_DIR", str(tmp_path))
    client = TestClient(app)
    created = client.post(
        "/compare",
        json={"scenario": "basic_booking", "adapters": ["cascade", "realtime"]},
    )
    assert created.status_code == 201
    payload = created.json()
    assert [run["adapter"] for run in payload["runs"]] == ["cascade", "realtime"]
    fetched = client.get(f"/compare/{payload['id']}")
    assert fetched.status_code == 200


def test_compare_accepts_degraded_demo_adapter(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICE_EVAL_REPORT_DIR", str(tmp_path))
    response = TestClient(app).post(
        "/compare",
        json={"scenario": "arjun_cancel", "adapters": ["cascade", "degraded"]},
    )
    assert response.status_code == 201
    runs = {run["adapter"]: run for run in response.json()["runs"]}
    assert runs["cascade"]["evaluation"]["overall_score"] == 1.0
    assert runs["degraded"]["evaluation"]["overall_score"] < 0.60


def test_missing_compare():
    assert TestClient(app).get("/compare/unknown").status_code == 404


def test_list_scenarios():
    response = TestClient(app).get("/scenarios")
    assert response.status_code == 200
    assert "basic_booking" in response.json()


def test_api_supports_yml_scenarios_and_rejects_ambiguity(tmp_path, monkeypatch):
    scenarios = tmp_path / "scenarios"
    scenarios.mkdir()
    (scenarios / "alpha.yml").write_text(
        "id: alpha\ntitle: Alpha\nturns:\n  - user: Hello\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("VOICE_EVAL_SCENARIO_DIR", str(scenarios))
    monkeypatch.setenv("VOICE_EVAL_REPORT_DIR", str(tmp_path / "reports"))
    client = TestClient(app)

    listed = client.get("/scenarios")
    assert listed.status_code == 200
    assert listed.json() == ["alpha"]

    created = client.post("/runs", json={"scenario": "alpha", "adapter": "cascade"})
    assert created.status_code == 201
    assert created.json()["scenario_id"] == "alpha"

    (scenarios / "alpha.yaml").write_text(
        "id: alpha_yaml\ntitle: Alpha YAML\nturns:\n  - user: Hello\n",
        encoding="utf-8",
    )
    ambiguous_list = client.get("/scenarios")
    assert ambiguous_list.status_code == 400
    assert "Ambiguous scenario 'alpha'" in ambiguous_list.json()["detail"]

    ambiguous_run = client.post("/runs", json={"scenario": "alpha", "adapter": "cascade"})
    assert ambiguous_run.status_code == 400
    assert "Ambiguous scenario 'alpha'" in ambiguous_run.json()["detail"]
