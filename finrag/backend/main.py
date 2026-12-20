from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend.errors import ApiProblem, _request_ids, register_exception_handlers
from backend.models import (
    CatalogueResponse,
    ChatRequest,
    ChatResponse,
    ErrorResponse,
    HealthResponse,
)
from backend.request_runner import SSE_HEARTBEAT_SECONDS, _measured_ask, _sse
from backend.scope_validation import (
    _chat_response,
    _manager,
    _prepare_call,
    _service_for_request,
)
from backend.service_manager import ServiceFactory, ServiceManager
from src.app.chat_service import ChatService
from src.config import (
    LANGSMITH_API_KEY_CONFIGURED,
    LANGSMITH_PROJECT,
    LANGSMITH_TRACING_ENABLED,
    MAX_CONCURRENT_REQUESTS,
)
from src.schemas import ChatResult
from src.telemetry import RequestMetrics

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"


def _configured_cors_origins(
    explicit: list[str] | tuple[str, ...] | None,
) -> list[str]:
    if explicit is None:
        raw = os.getenv("FINRAG_CORS_ORIGINS", "")
        values = [value.strip() for value in raw.split(",") if value.strip()]
    else:
        values = [str(value).strip() for value in explicit if str(value).strip()]

    origins: list[str] = []
    for value in values:
        if value == "*":
            raise ValueError("FINRAG_CORS_ORIGINS cannot contain a wildcard.")
        parsed = urlsplit(value)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
            or parsed.path not in {"", "/"}
        ):
            raise ValueError(f"Invalid CORS origin: {value!r}.")
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin not in origins:
            origins.append(origin)
    return origins


def create_app(
    *,
    service_factory: ServiceFactory = ChatService,
    index_versions: tuple[str, ...] | list[str] | None = None,
    allow_traces: bool | None = None,
    cors_origins: list[str] | tuple[str, ...] | None = None,
) -> FastAPI:
    manager = ServiceManager(
        service_factory=service_factory,
        index_versions=index_versions,
        allow_traces=allow_traces,
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        await asyncio.to_thread(manager.start)
        application.state.service_manager = manager
        application.state.request_limiter = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
        application.state.pending_workers = {}
        try:
            yield
        finally:
            pending_workers = dict(application.state.pending_workers)
            for control in pending_workers.values():
                control.cancelled.set()
            if pending_workers:
                await asyncio.gather(*pending_workers, return_exceptions=True)
            await asyncio.to_thread(manager.close)
            application.state.service_manager = None

    application = FastAPI(
        title="FinRAG API",
        version="1.0.0",
        docs_url=None,
        redoc_url=None,
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )

    origins = _configured_cors_origins(cors_origins)
    if origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type", "X-Request-ID"],
            max_age=600,
        )

    @application.middleware("http")
    async def request_context(request: Request, call_next):
        request.state.request_id = uuid4().hex
        request.state.trace_id = uuid4().hex[:16]
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        response.headers["X-Request-ID"] = request.state.request_id
        response.headers["X-Trace-ID"] = request.state.trace_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'; "
            "object-src 'none'; img-src 'self' data:; style-src 'self'; script-src 'self'; "
            "connect-src 'self'"
        )
        return response

    register_exception_handlers(application)

    @application.get(
        "/api/health",
        response_model=HealthResponse,
        response_model_exclude_none=True,
    )
    async def health(request: Request) -> HealthResponse:
        service_manager = _manager(request)
        return HealthResponse(
            status="ok",
            service_ready=service_manager.ready,
            default_index=service_manager.default_index,
            index_count=len(service_manager.index_versions),
            langsmith_tracing_enabled=LANGSMITH_TRACING_ENABLED,
            langsmith_api_key_configured=LANGSMITH_API_KEY_CONFIGURED,
            langsmith_project=LANGSMITH_PROJECT,
        )

    @application.get(
        "/api/catalogue",
        response_model=CatalogueResponse,
        response_model_exclude_none=True,
    )
    async def catalogue(request: Request) -> CatalogueResponse:
        service_manager = _manager(request)
        return CatalogueResponse(
            default_index=service_manager.default_index,
            trace_available=service_manager.allow_traces,
            indexes=service_manager.catalogue(),
        )

    @application.post(
        "/api/chat",
        response_model=ChatResponse,
        response_model_exclude_none=True,
        responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    )
    async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
        service_manager = _manager(request)
        service = _service_for_request(service_manager, payload)
        ui_scope, previous_scope, history, pending = _prepare_call(service, payload)
        request_id, trace_id = _request_ids(request)
        result, metrics = await _measured_ask(
            service,
            payload.question,
            ui_scope=ui_scope,
            previous_scope=previous_scope,
            history=history,
            pending_clarification=pending,
            conversation_id=payload.conversation_id,
            request_id=request_id,
            trace_id=trace_id,
            limiter=request.app.state.request_limiter,
            pending_workers=request.app.state.pending_workers,
            request=request,
        )
        return _chat_response(
            result,
            metrics=metrics,
            request=request,
            include_trace=payload.include_trace,
            allow_traces=service_manager.allow_traces,
        )

    @application.post(
        "/api/chat/stream",
        response_class=StreamingResponse,
        responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    )
    async def chat_stream(payload: ChatRequest, request: Request) -> StreamingResponse:
        service_manager = _manager(request)
        service = _service_for_request(service_manager, payload)
        ui_scope, previous_scope, history, pending = _prepare_call(service, payload)
        request_id, trace_id = _request_ids(request)

        async def events():
            ask_task: asyncio.Task[tuple[ChatResult, RequestMetrics]] | None = None
            try:
                if await request.is_disconnected():
                    return
                yield _sse(
                    "stage",
                    {
                        "stage": "request_validated",
                        "message": "Request and filters validated",
                    },
                    event_id=1,
                )
                if await request.is_disconnected():
                    return
                yield _sse(
                    "stage",
                    {
                        "stage": "finrag_pipeline",
                        "message": "Resolving scope and retrieving grounded evidence",
                    },
                    event_id=2,
                )
                ask_task = asyncio.create_task(
                    _measured_ask(
                        service,
                        payload.question,
                        ui_scope=ui_scope,
                        previous_scope=previous_scope,
                        history=history,
                        pending_clarification=pending,
                        conversation_id=payload.conversation_id,
                        request_id=request_id,
                        trace_id=trace_id,
                        request=request,
                        limiter=request.app.state.request_limiter,
                        pending_workers=request.app.state.pending_workers,
                    )
                )
                while not ask_task.done():
                    done, _ = await asyncio.wait(
                        {ask_task}, timeout=SSE_HEARTBEAT_SECONDS
                    )
                    if await request.is_disconnected():
                        ask_task.cancel()
                        return
                    if not done:
                        yield ": heartbeat\n\n"

                result, metrics = await ask_task
                if await request.is_disconnected():
                    return
                yield _sse(
                    "stage",
                    {
                        "stage": "response_ready",
                        "message": "Validating response metadata and citations",
                    },
                    event_id=3,
                )
                response = _chat_response(
                    result,
                    metrics=metrics,
                    request=request,
                    include_trace=payload.include_trace,
                    allow_traces=service_manager.allow_traces,
                )
                yield _sse(
                    "result",
                    response.model_dump(mode="json", exclude_none=True),
                    event_id=4,
                )
            except asyncio.CancelledError:
                if ask_task is not None and not ask_task.done():
                    ask_task.cancel()
                raise
            except ApiProblem as error:
                error_request_id, error_trace_id = _request_ids(request)
                if not await request.is_disconnected():
                    yield _sse(
                        "error",
                        {
                            "error": {
                                "code": error.code,
                                "message": error.message,
                                "request_id": error_request_id,
                                "trace_id": error_trace_id,
                            }
                        },
                    )
            except Exception:
                error_request_id, error_trace_id = _request_ids(request)
                LOGGER.exception(
                    "Unhandled streaming API error (request_id=%s).",
                    error_request_id,
                )
                if not await request.is_disconnected():
                    yield _sse(
                        "error",
                        {
                            "error": {
                                "code": "stream_error",
                                "message": "The request could not be completed.",
                                "request_id": error_request_id,
                                "trace_id": error_trace_id,
                            }
                        },
                    )
            finally:
                if ask_task is not None and not ask_task.done():
                    ask_task.cancel()

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @application.get("/", include_in_schema=False)
    async def frontend() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html", media_type="text/html")

    application.mount(
        "/static",
        StaticFiles(directory=FRONTEND_DIR, html=False, check_dir=True),
        name="static",
    )
    return application


app = create_app()
