from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from realtime_multilingual_asr_router.api.rest import router as rest_router
from realtime_multilingual_asr_router.api.websocket import router as websocket_router
from realtime_multilingual_asr_router.components import load_components


def _configure_logging() -> None:
    level_name = os.getenv("LR_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(levelname)s: %(name)s: %(message)s",
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    _configure_logging()
    app.state.components = load_components()
    yield


def create_app() -> FastAPI:
    app = FastAPI(lifespan=lifespan)
    app.include_router(rest_router)
    app.include_router(websocket_router)

    frontend_dir = Path(__file__).resolve().parents[2] / "frontend"

    @app.get("/", include_in_schema=False)
    async def frontend_index() -> FileResponse:
        return FileResponse(frontend_dir / "index.html")

    app.mount("/static", StaticFiles(directory=frontend_dir), name="frontend")

    return app


app = create_app()
