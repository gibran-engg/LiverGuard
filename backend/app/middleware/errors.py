"""Uniform error responses: {"error": {"code", "message", "details"}}. Input values are never echoed or logged."""
from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from liverguard.errors import InferenceError, InputValidationError, LiverGuardError, ModelUnavailableError

log = logging.getLogger("liverguard.api")

HTTP_STATUS = {InputValidationError: 422, ModelUnavailableError: 503, InferenceError: 500}


def error_body(code: str, message: str, details=None) -> dict:
    return {"error": {"code": code, "message": message, "details": details or []}}


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(LiverGuardError)
    async def _domain(_: Request, e: LiverGuardError):
        status = next((s for k, s in HTTP_STATUS.items() if isinstance(e, k)), 500)
        return JSONResponse(status_code=status, content=error_body(e.code, e.message, e.details))

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, e: RequestValidationError):
        details = [dict(code=err.get("type", "invalid"), field=".".join(str(x) for x in err.get("loc", [])[1:]) or None,
                        message=err.get("msg", "invalid value")) for err in e.errors()]   # no "input" echo
        return JSONResponse(status_code=422, content=error_body("invalid_request", "Request validation failed.",
                                                                details))

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, e: Exception):
        log.exception("unhandled error")
        return JSONResponse(status_code=500, content=error_body("internal_error", "Unexpected internal error."))
