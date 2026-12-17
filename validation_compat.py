"""Keep 422 validation-error responses identical to the pre-upgrade service.

Why this file exists
--------------------
The security upgrade moved FastAPI 0.112 + pydantic v1 to FastAPI 0.168 +
pydantic v2 (the old versions have known CVEs). pydantic v2 reports request
validation errors in a new shape:

    v1 (old): {"loc": ["body", "text"], "msg": "field required", "type": "value_error.missing"}
    v2 (new): {"type": "missing", "loc": ["body", "text"], "msg": "Field required", "input": {...}}

Callers (orchestration service, frontend) may read `msg` / `type`, so this
handler rewrites v2 errors back to the exact v1 text. Error types that the old
service already returned in the new shape (e.g. `json_invalid`) and any type not
listed below are passed through unchanged.
"""

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

# pydantic v2 error type -> (v1 msg, v1 type). Covers every field type the request
# models use (str, bool) plus the body-level "not an object" case.
_BOOL_ERROR = ("value could not be parsed to a boolean", "type_error.bool")
_DICT_ERROR = ("value is not a valid dict", "type_error.dict")
_V1_ERRORS = {
    "missing": ("field required", "value_error.missing"),
    "string_type": ("str type expected", "type_error.str"),
    "bool_type": _BOOL_ERROR,
    "bool_parsing": _BOOL_ERROR,
    "model_attributes_type": _DICT_ERROR,
    "model_type": _DICT_ERROR,
    "dict_type": _DICT_ERROR,
}

_NONE_NOT_ALLOWED = ("none is not an allowed value", "type_error.none.not_allowed")
_FIELD_REQUIRED = _V1_ERRORS["missing"]


def to_v1_error(err: dict) -> dict:
    """Convert one pydantic v2 error dict to the pydantic v1 shape."""
    v2_type = err.get("type")
    if v2_type not in _V1_ERRORS:
        return err  # unknown / already-compatible type: leave as-is

    loc = list(err.get("loc", ()))
    value = err.get("input")

    if v2_type == "missing":
        msg, typ = _FIELD_REQUIRED
    elif value is None and loc == ["body"]:
        # JSON body `null`: v1 treated it as a missing body.
        msg, typ = _FIELD_REQUIRED
    elif value is None:
        # `null` sent for a required str/bool field.
        msg, typ = _NONE_NOT_ALLOWED
    else:
        msg, typ = _V1_ERRORS[v2_type]

    return {"loc": loc, "msg": msg, "type": typ}


def _validation_exception_handler(request: Request, exc: RequestValidationError):
    # Plain function: nothing to await. Starlette accepts sync exception handlers.
    detail = [to_v1_error(e) for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(detail)})


def install(app: FastAPI) -> None:
    app.add_exception_handler(RequestValidationError, _validation_exception_handler)
