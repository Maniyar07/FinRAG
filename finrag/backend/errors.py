from __future__ import annotations

import logging
import re
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

LOGGER = logging.getLogger(__name__)
REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class ApiProblem(Exception):
    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def _request_ids(request: Request) -> tuple[str, str]:
    request_id = getattr(request.state, "request_id", uuid4().hex)
    trace_id = getattr(request.state, "trace_id", uuid4().hex[:16])
    return request_id, trace_id


def _error_response(
    request: Request,
    *,
    status_code: int,
    code: str,
    message: str,
    details: list[dict[str, str]] | None = None,
) -> JSONResponse:
    request_id, trace_id = _request_ids(request)
    payload: dict[str, object] = {
        "error": {
            "code": code,
            "message": message,
            "request_id": request_id,
            "trace_id": trace_id,
        }
    }
    if details:
        payload["error"]["details"] = details
    return JSONResponse(status_code=status_code, content=payload)


def register_exception_handlers(application: FastAPI) -> None:
    @application.exception_handler(ApiProblem)
    async def api_problem_handler(request: Request, error: ApiProblem) -> JSONResponse:
        return _error_response(
            request,
            status_code=error.status_code,
            code=error.code,
            message=error.message,
        )

    @application.exception_handler(RequestValidationError)
    async def validation_handler(
        request: Request, error: RequestValidationError
    ) -> JSONResponse:
        details = [
            {
                "field": ".".join(str(part) for part in item.get("loc", ())),
                "message": str(item.get("msg", "Invalid value.")),
                "type": str(item.get("type", "validation_error")),
            }
            for item in error.errors()
        ]
        return _error_response(
            request,
            status_code=422,
            code="validation_error",
            message="The request payload is invalid.",
            details=details,
        )

    @application.exception_handler(HTTPException)
    async def http_error_handler(request: Request, error: HTTPException) -> JSONResponse:
        message = str(error.detail) if isinstance(error.detail, str) else "Request failed."
        return _error_response(
            request,
            status_code=error.status_code,
            code="http_error",
            message=message,
        )

    @application.exception_handler(Exception)
    async def unexpected_error_handler(request: Request, error: Exception) -> JSONResponse:
        request_id, _ = _request_ids(request)
        LOGGER.exception("Unhandled API error (request_id=%s).", request_id)
        return _error_response(
            request,
            status_code=500,
            code="internal_error",
            message="The request could not be completed.",
        )
