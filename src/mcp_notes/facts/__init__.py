"""Facts, stored and indexed by vector-core so that servers can share them.

Names are resolved on first use, so reading facts loads no vector backend.
"""

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import vector_core.facts

if TYPE_CHECKING:
    from uuid import UUID

    from vector_core.facts import *  # noqa: F403
    from vector_core.facts import FactStore, SourceStatus

__all__ = vector_core.facts.__all__  # noqa: PLE0605


def __getattr__(name: str) -> Any:
    return getattr(vector_core.facts, name)


def set_source_status(
    store: "FactStore", fact_id: "UUID", status: "SourceStatus", source_id: "UUID | None" = None
) -> int:
    """Set the status of one fact's sources, or of only one of them, and return their number.

    FactStore selects sources only by what they refer to, and would change them for
    every other fact that cites them too.
    """
    now = datetime.now(UTC).isoformat()
    selected, params = "fact_id = ?", [str(fact_id)]
    if source_id is not None:
        selected += " AND source_id = ?"
        params.append(str(source_id))
    connection = store._get_conn()
    with connection:
        # The indexed fact shows the status of its sources, so it has changed too.
        connection.execute(
            "UPDATE facts SET modified = ? WHERE id IN "
            f"(SELECT fact_id FROM fact_sources WHERE {selected} AND status != ?)",
            (now, *params, status.value),
        )
        return connection.execute(
            f"UPDATE fact_sources SET status = ?, verified_at = ? WHERE {selected}",
            (status.value, now, *params),
        ).rowcount
