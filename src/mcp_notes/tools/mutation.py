"""Compatibility exports for the shared collection mutation guard."""

from mcp_notes.ops._mutation import collection_mutation
from mcp_notes.ops._mutation import prepare_collection_mutation as _prepare
from mcp_notes.singletons import get_indexer

__all__ = ["collection_mutation", "prepare_collection_mutation"]


async def prepare_collection_mutation() -> None:
    await _prepare(get_indexer)
