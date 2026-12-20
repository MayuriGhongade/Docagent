from fastapi.testclient import TestClient


def test_api_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("STORE_DIR", str(tmp_path))
    import importlib
    from app import config
    importlib.reload(config)
    from app import api
    importlib.reload(api)
    c = TestClient(api.app)
    assert c.get("/health").json()["chunks"] == 0
    r = c.post("/ingest", files={"file": ("note.txt", b"The office wifi password rotates every 90 days. Ask IT for the new one.")})
    assert r.json()["chunks_added"] >= 1
    a = c.post("/ask", json={"question": "How often does the wifi password rotate?"}).json()
    assert "90 days" in a["answer"] and a["sources"] == ["note.txt"]
    assert c.post("/ingest", files={"file": ("x.exe", b"zz")}).status_code == 400
