"""Response encoding and validation-error formatting shared by the server (app.main) and the
in-browser compute app (app.browser_app), so a result is serialised identically wherever it
was computed."""

import json

import numpy as np
from fastapi import encoders as _fastapi_encoders
from fastapi.responses import JSONResponse

# Routers without a response_model are serialised by FastAPI's jsonable_encoder
# before the response class sees them, and it rejects numpy scalars that are not
# Python subclasses (np.bool_, np.int64, np.float32, ...). Register them once here
# so a stray numpy value can never turn a result into a 500.
_fastapi_encoders.ENCODERS_BY_TYPE.update({
    np.bool_: bool,
    **{t: int for t in (np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64)},
    **{t: float for t in (np.float16, np.float32)},
    np.ndarray: lambda a: a.tolist(),
})


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types."""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def sanitize(obj):
    """Recursively convert numpy types to native Python types."""
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        if v != v or v in (float("inf"), float("-inf")):  # NaN / ±inf are not valid JSON
            return None
        return v
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return sanitize(obj.tolist())
    if isinstance(obj, float) and (obj != obj or obj in (float("inf"), float("-inf"))):
        return None
    return obj


class NumpySafeResponse(JSONResponse):
    def render(self, content) -> bytes:
        return json.dumps(sanitize(content), cls=NumpyEncoder).encode("utf-8")


def validation_errors(exc) -> list:
    """A RequestValidationError's errors without the submitted values (FastAPI's default
    response echoes them)."""
    return [{"loc": list(e.get("loc", ()))[:6], "msg": str(e.get("msg", ""))[:300], "type": e.get("type")}
            for e in exc.errors()[:20]]
