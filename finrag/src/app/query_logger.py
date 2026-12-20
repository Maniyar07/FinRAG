from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from src.config import LOGS_DIR


def build_query_logger(logs_dir: Path = LOGS_DIR) -> logging.Logger:
    logs_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("finrag.query")
    logger.setLevel(logging.INFO)
    log_path = (logs_dir / "query_traces.jsonl").resolve()
    if not any(
        isinstance(handler, logging.FileHandler)
        and getattr(handler, "baseFilename", None) == str(log_path)
        for handler in logger.handlers
    ):
        handler = logging.FileHandler(log_path, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def record_query_trace(logger: logging.Logger, trace: dict) -> None:
    logger.info(
        json.dumps(
            {"timestamp_utc": datetime.now(UTC).isoformat(), **trace},
            ensure_ascii=True,
            sort_keys=True,
        )
    )
