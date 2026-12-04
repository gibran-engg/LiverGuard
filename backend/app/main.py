"""LiverGuard research API.

    uvicorn backend.app.main:app --reload          (from the project root)

Interactive API docs: http://127.0.0.1:8000/docs . The frontend (frontend/) is served at / when present.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from liverguard import DISCLAIMER, __version__
from liverguard.config.settings import Settings, get_settings
from liverguard.services import PredictionService

from .middleware.errors import register_error_handlers
from .middleware.request_log import RequestLogMiddleware
from .routes import health, predict


class FrontendFiles(StaticFiles):
    """Static frontend that browsers revalidate on every load (ETag), so an updated UI is never served stale."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


def create_app(settings: Settings | None = None, service: PredictionService | None = None) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if service is None:
            app.state.service = PredictionService(settings)
        app.state.service.load_models()          # failures are recorded per model, never fatal
        yield

    app = FastAPI(title="LiverGuard research API", version=__version__, lifespan=lifespan,
                  description=DISCLAIMER + "\n\nEvery prediction is returned with its warnings and limitations; "
                              "see docs/ARCHITECTURE.md for the output format.")
    app.state.settings = settings
    if service is not None:
        app.state.service = service
    app.add_middleware(RequestLogMiddleware, max_body_bytes=settings.max_upload_bytes + 256 * 1024)
    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_methods=["GET", "POST"],
                           allow_headers=["*"])
    register_error_handlers(app)
    app.include_router(health.router, prefix="/api")
    app.include_router(predict.router, prefix="/api")
    if settings.serve_frontend and (settings.frontend_dir / "index.html").exists():
        app.mount("/", FrontendFiles(directory=settings.frontend_dir, html=True), name="frontend")
    return app


app = create_app()
