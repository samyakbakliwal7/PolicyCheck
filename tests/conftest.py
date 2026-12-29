"""The tests make no API calls, but the guardrail configuration refuses to load without a key."""
import os

os.environ.setdefault("OPENROUTER_PILOT_KEY", "not-a-real-key")
