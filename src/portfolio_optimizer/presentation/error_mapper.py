import math
from collections.abc import Mapping, Sequence

from portfolio_optimizer.domain.errors import (
    DomainError,
    InfeasiblePortfolioError,
    InvalidInputError,
    InvalidReturnsDataError,
    SolverTimeoutError,
)


def _sanitize_json_value(value: object) -> object:
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        return str(value) if not math.isfinite(value) else value
    if isinstance(value, Mapping):
        return {str(key): _sanitize_json_value(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_sanitize_json_value(item) for item in value]
    return str(value)


def _error_payload(code: str, details: object) -> dict[str, object]:
    return {"error": {"code": code, "details": _sanitize_json_value(details)}}


def map_domain_error(error: DomainError) -> tuple[int, dict[str, object], dict[str, str]]:
    match error:
        case InvalidInputError(code="file_too_large"):
            return 413, _error_payload(error.code, error.details), {}
        case SolverTimeoutError():
            return 503, _error_payload(error.code, error.details), {"Retry-After": "5"}
        case InvalidInputError() | InvalidReturnsDataError() | InfeasiblePortfolioError():
            return 422, _error_payload(error.code, error.details), {}
        case _:
            return 500, _error_payload("internal_error", {}), {}


_HTTP_STATUS_CODES: dict[int, str] = {
    400: "bad_request",
    404: "not_found",
    405: "method_not_allowed",
}


def map_request_validation_error(errors: Sequence[object]) -> tuple[int, dict[str, object]]:
    return 422, _error_payload("request_validation_error", {"errors": list(errors)})


def map_http_exception(status_code: int, detail: object) -> tuple[int, dict[str, object]]:
    code = _HTTP_STATUS_CODES.get(status_code, "http_error")
    return status_code, _error_payload(code, {"detail": detail})
