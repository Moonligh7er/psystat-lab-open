"""The statistics that can run in the user's browser (Pyodide), as a FastAPI app.

The web app's "Compute in this browser" setting sends requests for these paths to a Web
Worker that runs this app instead of the server (psystat-app/services/browserCompute.ts).
It is the same router code the server runs, mounted at the same prefixes, with the same
response encoding and validation errors (app.compute_core), so a result doesn't depend on
where it was computed. backend/scripts/pyodide_parity/ checks that against the server.

Only routers that need nothing beyond numpy, scipy and statsmodels, and whose results
match the server's in the parity check, belong here. No auth, rate limits or database:
the computation happens on the user's own device with their own data.
"""

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.responses import JSONResponse

from app.compute_core import NumpySafeResponse, validation_errors

# module name -> URL prefix, exactly as app.main mounts them (tests/test_browser_app.py checks).
BROWSER_ROUTERS = {
    "stats": "/api/stats",
    "nonparametric": "/api/nonparametric",
    "effect_size": "/api/effect-size",
    "power_analysis": "/api/power",
    "assumptions": "/api/assumptions",
    "equivalence": "/api/equivalence",
    "extended_stats": "/api/extended-stats",
    "apa_formatter": "/api/apa",   # the APA write-up the results screen requests automatically
}

# Paths of those routers that stay on the server, and why (found by the parity check).
SERVER_ONLY = {
    "/api/power/t-test": "scipy 1.18's noncentral t gives NaN at very large df in Pyodide, so solving "
                         "for n or the effect size fails where the server (scipy 1.14) succeeds",
}

# Besides the routers, the Python files the browser needs (paths relative to backend/).
# Includes modules the routers import inside functions (extended_stats -> novel_dialectical).
SUPPORT_FILES = ["app/__init__.py", "app/compute_core.py", "app/errors.py", "app/browser_app.py",
                 "app/routers/_limits.py", "app/routers/novel_dialectical.py"]


def source_files() -> list[str]:
    return SUPPORT_FILES + [f"app/routers/{m}.py" for m in BROWSER_ROUTERS]


def _run_sync_inline() -> None:
    """Pyodide can't start threads, so FastAPI's thread pool for plain `def` endpoints (and
    sync dependencies) is replaced by a direct call. One worker runs one request at a time."""
    import fastapi.concurrency
    import fastapi.dependencies.utils
    import fastapi.routing
    import starlette.concurrency

    async def run_in_threadpool(func, *args, **kwargs):
        return func(*args, **kwargs)

    for module in (fastapi.routing, fastapi.dependencies.utils, fastapi.concurrency, starlette.concurrency):
        if hasattr(module, "run_in_threadpool"):
            module.run_in_threadpool = run_in_threadpool


def create_app(routers: dict | None = None) -> FastAPI:
    import importlib
    import sys

    if sys.platform == "emscripten":
        _run_sync_inline()
    app = FastAPI(default_response_class=NumpySafeResponse, docs_url=None, redoc_url=None, openapi_url=None)
    for module, prefix in (routers or BROWSER_ROUTERS).items():
        app.include_router(importlib.import_module(f"app.routers.{module}").router, prefix=prefix)

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception):
        # The web app shows this as an in-browser failure; it never retries on the server.
        return JSONResponse(status_code=500, content={"detail": "Internal error while computing in the browser."})

    @app.exception_handler(RequestValidationError)
    async def _invalid(request: Request, exc: RequestValidationError):
        return JSONResponse(status_code=422, content={"detail": validation_errors(exc)})

    return app


def post_paths(app: FastAPI) -> list[str]:
    """The POST paths the app serves."""
    # From the OpenAPI schema: recent FastAPI keeps included routers as lazy wrappers in app.routes.
    return sorted(p for p, ops in app.openapi()["paths"].items() if "post" in ops)


def browser_paths(app: FastAPI) -> list[str]:
    """What the web app may send to the browser: every POST path except SERVER_ONLY."""
    return [p for p in post_paths(app) if p not in SERVER_ONLY]


async def call(app: FastAPI, path: str, body: bytes) -> tuple[int, bytes]:
    """Run one POST through the app in-process (ASGI, no network) and return (status, body)."""
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
        "scheme": "http", "path": path, "raw_path": path.encode(), "query_string": b"", "root_path": "",
        "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
        "client": ("127.0.0.1", 0), "server": ("browser", 80),
    }
    sent = False
    status, chunks = 500, []

    async def receive():
        nonlocal sent
        if sent:
            return {"type": "http.disconnect"}
        sent = True
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        nonlocal status
        if message["type"] == "http.response.start":
            status = message["status"]
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    try:
        await app(scope, receive, send)
    except Exception:
        # Starlette re-raises an unhandled error after its 500 handler has sent the response.
        if not chunks:
            return 500, b'{"detail": "Internal error while computing in the browser."}'
    return status, b"".join(chunks)
