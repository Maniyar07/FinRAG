from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import asdict
from time import monotonic, perf_counter
from typing import Any

from fastapi import Request

from backend.errors import ApiProblem
from src.config import REQUEST_DEADLINE_SECONDS
from src.request_runtime import RequestAborted, RequestControl, request_control
from src.schemas import ChatResult, PendingClarification, Scope
from src.telemetry import RequestMetrics, collect_usage

LOGGER = logging.getLogger(__name__)
SSE_HEARTBEAT_SECONDS = 10.0


async def _measured_ask(
    service: Any,
    question: str,
    *,
    ui_scope: Scope,
    previous_scope: Scope,
    history: list[dict],
    pending_clarification: PendingClarification | None,
    conversation_id: str | None = None,
    request_id: str | None = None,
    trace_id: str | None = None,
    limiter: asyncio.Semaphore | None = None,
    pending_workers: dict | None = None,
    request: Request | None = None,
) -> tuple[ChatResult, RequestMetrics]:
    with collect_usage() as usage:
        started = perf_counter()
        ask_kwargs: dict[str, Any] = {
            "ui_scope": ui_scope,
            "previous_scope": previous_scope,
            "history": history,
            "pending_clarification": pending_clarification,
            "request_id": request_id,
            "trace_id": trace_id,
        }
        if conversation_id is not None:
            ask_kwargs["thread_id"] = conversation_id
        control = RequestControl(monotonic() + REQUEST_DEADLINE_SECONDS)

        async def work():
            queued = perf_counter()
            async with limiter or asyncio.Semaphore(1):
                usage.record_stage("finrag.api_queue", (perf_counter() - queued) * 1000)
                executing = perf_counter()
                try:
                    with request_control(control):
                        return await asyncio.to_thread(
                            service.ask, question, **ask_kwargs
                        )
                finally:
                    usage.record_stage(
                        "finrag.api_execution", (perf_counter() - executing) * 1000
                    )

        worker = asyncio.create_task(work())
        if pending_workers is not None:
            pending_workers[worker] = control

        def finished(task):
            if pending_workers is not None:
                pending_workers.pop(task, None)
            if not task.cancelled():
                task.exception()  # Observe failures from disconnected clients.
            if control.cancelled.is_set():
                LOGGER.info(
                    "Request worker completed after cancellation: %s",
                    json.dumps(
                        {
                            "request_id": request_id,
                            "metrics": asdict(
                                usage.snapshot(
                                    latency_ms=(perf_counter() - started) * 1000
                                )
                            ),
                        }
                    ),
                )

        worker.add_done_callback(finished)
        try:
            while request is not None and not worker.done():
                if await request.is_disconnected():
                    raise asyncio.CancelledError
                if monotonic() >= control.deadline:
                    raise TimeoutError
                await asyncio.wait({worker}, timeout=0.25)
            result = await asyncio.wait_for(
                asyncio.shield(worker), max(0.001, control.deadline - monotonic())
            )
        except asyncio.CancelledError:
            control.cancelled.set()
            raise
        except (TimeoutError, RequestAborted) as error:
            control.cancelled.set()
            raise ApiProblem(
                504, "request_timeout", "The request exceeded its time limit."
            ) from error
        latency_ms = (perf_counter() - started) * 1000
    return result, usage.snapshot(latency_ms=latency_ms)


def _sse(event: str, data: dict[str, Any], *, event_id: int | None = None) -> str:
    parts = [f"event: {event}"]
    if event_id is not None:
        parts.append(f"id: {event_id}")
    parts.append(
        "data: " + json.dumps(data, ensure_ascii=True, separators=(",", ":"))
    )
    return "\n".join(parts) + "\n\n"
