"""Facts, stored and indexed by vector-core so that servers can share them.

Names are resolved on first use, so reading facts loads no vector backend.
"""

from typing import TYPE_CHECKING, Any

import vector_core.facts

if TYPE_CHECKING:
    from vector_core.facts import *  # noqa: F403

__all__ = vector_core.facts.__all__  # noqa: PLE0605


def __getattr__(name: str) -> Any:
    return getattr(vector_core.facts, name)
