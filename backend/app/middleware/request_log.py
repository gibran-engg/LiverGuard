"""Request logging and body-size limit.

Logs method, path, status, duration and a request id only. Request bodies (blood values, images) are never logged.
"""
from __future__ import annotations

import logging
import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

log = logging.getLogger("liverguard.api")


class RequestLogMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, max_body_bytes: int):
        super().__init__(app)
        self.max_body_bytes = max_body_bytes

    async def dispatch(self, request, call_next):
        rid = uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > self.max_body_bytes:
            resp = JSONResponse(status_code=413, content={"error": {
                "code": "request_too_large", "message": f"Request body exceeds {self.max_body_bytes} bytes.",
                "details": []}})
        else:
            resp = await call_next(request)
        resp.headers["X-Request-ID"] = rid
        log.info("%s %s %s %.0fms id=%s", request.method, request.url.path, resp.status_code,
                 (time.perf_counter() - t0) * 1000, rid)
        return resp
