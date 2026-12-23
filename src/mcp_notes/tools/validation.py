"""Argument errors shared by the tools that select an operation with ``action``."""

from vector_core.errors import ErrorCode, error_response


def missing_arguments(action: str, **values: object) -> dict:
    """Name the arguments that the action needs but did not receive."""
    missing = [name for name, value in values.items() if value is None]
    return error_response(ErrorCode.INVALID_INPUT, f"{action} requires {', '.join(missing)}")
