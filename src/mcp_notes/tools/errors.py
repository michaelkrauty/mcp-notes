"""Errors of the tools, as the dicts that wrap_mcp_error_envelope turns into MCP errors."""

import functools
import logging
from collections.abc import Awaitable, Callable

from vector_core import is_set
from vector_core.cli_utils import make_error_payload
from vector_core.errors import ErrorCode, error_response

from mcp_notes.ops.errors import error_code

logger = logging.getLogger(__name__)


def report_exceptions[**P](function: Callable[P, Awaitable[dict]]) -> Callable[P, Awaitable[dict]]:
    """Return what a tool raises, so that every failure has a code."""

    @functools.wraps(function)
    async def call(*args: P.args, **kwargs: P.kwargs) -> dict:
        try:
            return await function(*args, **kwargs)
        except Exception as e:
            logger.warning(f"{function.__name__} failed", exc_info=True)
            return make_error_payload(error_code(e), str(e) or type(e).__name__)

    return call


def missing_arguments(action: str, **values: object) -> dict:
    """Name the arguments that the action needs but did not receive."""
    missing = [name for name, value in values.items() if value is None]
    return error_response(ErrorCode.INVALID_INPUT, f"{action} requires {', '.join(missing)}")


def unexpected_arguments(action: str, **values: object) -> dict | None:
    """Return an error that names the arguments the action received but would ignore."""
    ignored = [name for name, value in values.items() if value is not None and is_set(value)]
    if not ignored:
        return None
    return error_response(ErrorCode.INVALID_INPUT, f"{action} does not accept {', '.join(ignored)}")
