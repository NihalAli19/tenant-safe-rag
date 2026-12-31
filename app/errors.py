"""Errors that map to an HTTP status. Messages are shown to the caller, so they must not
reveal records the caller cannot see."""


class ServiceError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


class NotAuthenticated(ServiceError):
    def __init__(self) -> None:
        super().__init__(401, "unauthorized", "Send a valid API key in the X-API-Key header.")


class PermissionDenied(ServiceError):
    def __init__(self, message: str) -> None:
        super().__init__(403, "forbidden", message)


class DuplicateDocument(ServiceError):
    def __init__(self, message: str) -> None:
        super().__init__(409, "duplicate_document", message)


class InvalidDocument(ServiceError):
    def __init__(self, message: str) -> None:
        super().__init__(422, "invalid_document", message)


class SourceNotFound(ServiceError):
    """Hidden, other-tenant and absent records all give exactly this error."""

    def __init__(self) -> None:
        super().__init__(404, "source_not_found", "No source with this ID is available to you.")
