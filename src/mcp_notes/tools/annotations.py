"""What the tools declare to clients. All of them work on local data only."""

from typing import Annotated

from mcp.types import ToolAnnotations
from pydantic import Field

READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)
# Adds data, or changes only what can be derived again
MUTATING = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)
# Overwrites or deletes data
DESTRUCTIVE = ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=False)

Limit = Annotated[int, Field(ge=1)]
SearchLimit = Annotated[int, Field(ge=1, le=100)]
# Strict, as true would count as 1.0 otherwise
Confidence = Annotated[float, Field(ge=0.0, le=1.0, strict=True)]
