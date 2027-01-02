"""The tests make no API calls, but the guardrail configuration refuses to load without a key."""
import os

os.environ.setdefault("OPENROUTER_PILOT_KEY", "not-a-real-key")

import pytest


@pytest.fixture(autouse=True)
def usage_file(monkeypatch, tmp_path):
    """Keep test questions out of the real usage log, and never call the router."""
    from ai_security import usage_log
    monkeypatch.setenv("ROUTE_LONG_ANSWERS", "0")
    monkeypatch.setattr(usage_log, "LOG_FILE", tmp_path / "logs" / "usage.jsonl")
    return usage_log.LOG_FILE
