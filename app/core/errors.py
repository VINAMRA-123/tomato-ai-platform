"""OpenAI-style error responses.

Every error leaving the gateway has the shape
{"error": {"message": ..., "type": ..., "code": ...}} so OpenAI SDKs can parse it.
"""

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


class GatewayError(Exception):
    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        error_type: str = "invalid_request_error",
        headers: dict[str, str] | None = None,
        extra: dict | None = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.error_type = error_type
        self.headers = headers or {}
        self.extra = extra or {}  # machine-readable detail merged into the error object


def error_body(message: str, error_type: str, code: str, extra: dict | None = None) -> dict:
    return {"error": {"message": message, "type": error_type, "code": code, **(extra or {})}}


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(GatewayError)
    async def _gateway_error(_: Request, exc: GatewayError):
        return JSONResponse(
            status_code=exc.status_code,
            content=error_body(exc.message, exc.error_type, exc.code, exc.extra),
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError):
        first = exc.errors()[0] if exc.errors() else {}
        location = ".".join(str(p) for p in first.get("loc", []) if p != "body")
        message = f"Invalid request: {location}: {first.get('msg', 'invalid value')}"
        return JSONResponse(
            status_code=400,
            content=error_body(message, "invalid_request_error", "invalid_request"),
        )
