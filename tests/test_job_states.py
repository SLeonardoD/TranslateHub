import threading
import time
from dataclasses import replace

from fastapi.testclient import TestClient

import app.main as main
from app.services import translation
from tests.test_logging import lines, log_file  # noqa: F401

BODY = {"text": "x", "source_lang": "en", "target_lang": "es"}
STATES = ("RECEIVED", "PROCESSING", "COMPLETED", "FAILED", "CANCELLED", "REJECTED")


def states(path, request_id):
    return [
        state
        for line in lines(path)
        if f"[{request_id}]" in line
        for state in STATES
        if f"translator.access: {state} " in line
    ]


def two_requests(manager, monkeypatch):
    monkeypatch.setattr(translation, "model_manager", manager)
    manager.delay = 0.4
    results = []
    with TestClient(main.app) as c:
        first = threading.Thread(target=lambda: results.append(c.post("/translate", json=BODY)))
        first.start()
        time.sleep(0.15)
        second = c.post("/translate", json=BODY)
        first.join()
    return results[0], second


def test_queued_jobs_log_the_three_states(manager, monkeypatch, log_file):  # noqa: F811
    for response in two_requests(manager, monkeypatch):
        rid = response.headers["x-request-id"]
        assert states(log_file, rid) == ["RECEIVED", "PROCESSING", "COMPLETED"]
    assert any("queue_ahead=1" in line for line in lines(log_file))


def test_full_queue_is_only_rejected(manager, monkeypatch, log_file):  # noqa: F811
    monkeypatch.setattr(main, "settings", replace(main.settings, max_pending_requests=1))
    if hasattr(main.app.state, "queue"):
        del main.app.state.queue
    _, second = two_requests(manager, monkeypatch)
    assert states(log_file, second.headers["x-request-id"]) == ["REJECTED"]


def test_server_error_is_failed(manager, monkeypatch, log_file):  # noqa: F811
    monkeypatch.setattr(translation, "model_manager", manager)
    monkeypatch.setattr(manager, "translate_batch", lambda *a, **k: 1 / 0)
    with TestClient(main.app, raise_server_exceptions=False) as c:
        rid = c.post("/translate", json=BODY).headers["x-request-id"]
    assert states(log_file, rid) == ["RECEIVED", "PROCESSING", "FAILED"]
