from __future__ import annotations

import logging
import time
from contextvars import ContextVar
from typing import Any
from uuid import uuid4

from fastapi import Request
from starlette.middleware.base import RequestResponseEndpoint
from starlette.responses import Response

REQUEST_ID_HEADER = "X-Request-ID"
_request_id: ContextVar[str] = ContextVar("request_id", default="-")
_configured = False


def configure_logging(level: str = "INFO") -> None:
    global _configured
    if not _configured:
        old_factory = logging.getLogRecordFactory()

        def record_factory(*args: Any, **kwargs: Any) -> logging.LogRecord:
            record = old_factory(*args, **kwargs)
            record.request_id = _request_id.get()
            return record

        logging.setLogRecordFactory(record_factory)
        logging.basicConfig(
            level=_level(level),
            format=("%(asctime)s %(levelname)s [%(request_id)s] %(name)s: %(message)s"),
        )
        _configured = True
    logging.getLogger().setLevel(_level(level))


async def request_logging_middleware(
    request: Request, call_next: RequestResponseEndpoint
) -> Response:
    request_id = request.headers.get(REQUEST_ID_HEADER) or uuid4().hex
    token = _request_id.set(request_id)
    logger = logging.getLogger("app.request")
    started = time.perf_counter()
    request_info = {
        "method": request.method,
        "path": request.url.path,
        "query": bool(request.url.query),
        "client": request.client.host if request.client else None,
    }
    logger.info("request_started %s", request_info)
    try:
        response = await call_next(request)
    except Exception:
        elapsed_ms = _elapsed_ms(started)
        logger.exception("request_failed duration_ms=%s %s", elapsed_ms, request_info)
        _request_id.reset(token)
        raise

    elapsed_ms = _elapsed_ms(started)
    response.headers[REQUEST_ID_HEADER] = request_id
    logger.info(
        "request_finished method=%s path=%s status=%s duration_ms=%s content_length=%s",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
        response.headers.get("content-length"),
    )
    _request_id.reset(token)
    return response


def text_summary(value: str | None) -> dict[str, int | bool]:
    text = value or ""
    return {
        "present": bool(text.strip()),
        "chars": len(text),
        "lines": len(text.splitlines()) if text else 0,
    }


def file_summary(
    filename: str | None, content_type: str | None, size_bytes: int | None = None
) -> dict[str, Any]:
    return {
        "filename": filename or "",
        "content_type": content_type or "",
        "size_bytes": size_bytes,
    }


def _elapsed_ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def _level(level: str) -> int:
    resolved = logging.getLevelName(level.upper())
    return resolved if isinstance(resolved, int) else logging.INFO
