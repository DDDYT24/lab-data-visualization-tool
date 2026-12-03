"""Validation error shared by classic processing and fitting."""


class ProcessingError(ValueError):
    def __init__(self, message: str, code: str = "processing-failed") -> None:
        super().__init__(message)
        self.code = code
