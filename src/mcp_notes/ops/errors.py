"""What the exceptions that an operation meets mean."""

# By class name, as importing some of the classes would load a vector backend
_CODES = {
    "EmbeddingServiceError": "embedding_service_error",
    "EmbeddingMigrationError": "migration_failed",
    "QdrantConnectionError": "qdrant_error",
    "ResponseHandlingException": "qdrant_error",
    "UnexpectedResponse": "qdrant_error",
    "DatabaseError": "database_error",
    "TimeoutError": "timeout",
    "ConnectionError": "service_unavailable",
    "OSError": "file_access_error",
}


# Every other request would fail too until the service is back
_OUTAGES = {
    "CircuitBreakerOpenError",
    "ConnectionError",
    "QdrantConnectionError",
    "ResponseHandlingException",
}


def is_outage(error: BaseException) -> bool:
    """Whether Qdrant or the embedding service cannot be reached."""
    return any(cls.__name__ in _OUTAGES for cls in type(error).__mro__)


def error_code(error: BaseException) -> str:
    """Name what failed, for a caller that reads errors as JSON."""
    # Pydantic names the model that a wrong environment variable does not fit.
    if str(getattr(error, "title", "")).endswith("Settings"):
        return "config_error"
    names = [cls.__name__ for cls in type(error).__mro__]
    return next((_CODES[name] for name in names if name in _CODES), "internal_error")
