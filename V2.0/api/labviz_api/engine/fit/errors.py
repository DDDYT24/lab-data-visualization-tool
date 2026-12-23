"""Validation error shared by classic processing and fitting."""

from typing import Any


class ProcessingError(ValueError):
    """`message` is the English text for logs and for callers without the codes; the browser words
    the code with the values `refusals.PARAMS` names."""

    def __init__(self, message: str, code: str = "processing-failed", **params: str | int) -> None:
        super().__init__(message)
        self.code = code
        self.params = params

    def body(self) -> dict[str, Any]:
        return {"code": self.code, "message": str(self), "params": self.params}
