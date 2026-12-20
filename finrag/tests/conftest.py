"""Test process safeguards shared by the FinRAG suite."""

from __future__ import annotations

import os

# A developer may enable LangSmith in their local .env. Keep unit-test prompts,
# fixtures, and synthetic document text local unless a test explicitly opts in.
os.environ.setdefault("LANGSMITH_TRACING", "false")
# Fresh clones and CI have no .env file, while importing backend.main constructs
# the default ASGI app and validates FINRAG_INDEX_VERSION at import time.
os.environ.setdefault("FINRAG_INDEX_VERSION", "phase1-v2")
