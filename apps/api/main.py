"""SANJEH v3.2 FastAPI Application + Mounted Plotly Dash Studio at /dash/."""
from __future__ import annotations

import asyncio
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from a2wsgi import WSGIMiddleware
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from apps.api.analytics_studio.dash_app import create_dash_app
from apps.api.core.config import get_settings
from apps.api.core.performance import SseSafeGZipMiddleware
from apps.api.core.security import (
    RateLimiterStore,
    RequestSizeLimitMiddleware,
    SecurityHeadersMiddleware,
    SlidingWindowRateLimitMiddleware,
    sanitize_validation_errors,
)
from apps.api.routers.v1 import router as v1_router, warm_default_caches

logger = logging.getLogger("sanjeh.api")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        summary = await asyncio.to_thread(warm_default_caches)
        logger.info("Pre-warmed %s default snapshots in %sms", summary["warmed_count"], summary["elapsed_ms"])
    except Exception as exc:
        logger.warning("Startup cache warm-up skipped: %s", exc)
    yield


settings = get_settings()

app = FastAPI(
    title="SANJEH 8-Module Decision Intelligence, Analytics & Topology API",
    version="6.3.0",
    description="Modular FastAPI + Mounted Plotly Dash (/dash/) + Adaptive Walk-Forward & Causal HMM Engine (M1-M8).",
    lifespan=lifespan,
)

rate_limiter_store = RateLimiterStore()
app.state.rate_limiter = rate_limiter_store

# Starlette evaluates middlewares in LIFO order: last added = outermost.
app.add_middleware(
    SseSafeGZipMiddleware,
    minimum_size=500,
    compresslevel=5,
)
app.add_middleware(
    SlidingWindowRateLimitMiddleware,
    rpm=settings.rate_limit_rpm,
    store=rate_limiter_store,
)
app.add_middleware(
    RequestSizeLimitMiddleware,
    max_json_bytes=settings.max_json_body_bytes,
    max_upload_bytes=settings.max_upload_bytes,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
    allow_headers=[
        "Authorization",
        "Content-Type",
        "X-Requested-With",
        "X-Org-Id",
        "X-Request-Id",
        "X-Sanjeh-Signature",
    ],
    expose_headers=[
        "X-Request-Id",
        "X-Sanjeh-Cache",
        "Content-Disposition",
        "X-RateLimit-Limit",
        "X-RateLimit-Remaining",
    ],
)
app.add_middleware(
    SecurityHeadersMiddleware,
    allowed_frame_origins=settings.cors_origins,
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "detail": "ساختار یا مقادیر ورودی نامعتبر است.",
            "code": "VALIDATION_ERROR",
            "errors": sanitize_validation_errors(list(exc.errors())),
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    req_id = getattr(request.state, "request_id", "unknown")
    logger.exception("Unhandled API error [request_id=%s]: %s", req_id, exc)
    return JSONResponse(
        status_code=500,
        content={
            "detail": "خطای داخلی سرور رخ داد.",
            "code": "INTERNAL_SERVER_ERROR",
            "request_id": req_id,
        },
    )


app.include_router(v1_router)

# Mount real Python Plotly Dash workbench at /dash/
dash_app = create_dash_app()
app.mount("/dash", WSGIMiddleware(dash_app.server))


@app.get("/", tags=["Platform"])
async def root() -> dict[str, str]:
    return {
        "service": "SANJEH Decision Intelligence API v6.0",
        "docs": "/docs",
        "health": "/api/v1/health",
        "dash_studio": "/dash/",
    }
