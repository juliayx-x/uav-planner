import logging
import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware

log = logging.getLogger("uav_api.requests")


class RequestLogMiddleware(BaseHTTPMiddleware):
    """Give every request an id, time it, and log one line per request.

    The id comes from the caller's X-Request-ID header if there is one, so a
    request can be followed across services; it's echoed back in the response.
    """

    async def dispatch(self, request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.1f}"
        log.info("%s %s %s %d %.1fms", request_id, request.method, request.url.path,
                 response.status_code, elapsed_ms)
        return response
