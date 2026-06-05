"""
Lightweight CrewAI-style tool wrapper and Pydantic models for the existing RAG implementation.

This module provides:
- a minimal @tool decorator that marks a function as an agent-usable tool (keeps metadata on the function)
- rag_tool(query: str) -> str : a thin wrapper around rag.demo_run
- Pydantic models: ParsedError, RootCause, ResolutionRunbook

The decorator is intentionally lightweight so it can be used in environments without a full CrewAI runtime.
"""
from typing import Callable, Optional, Any
from functools import wraps

from pydantic import BaseModel, Field, validator

# Import the existing RAG demo_run function
try:
    from rag import demo_run
except Exception:  # pragma: no cover - best-effort import
    demo_run = None


def tool(name: Optional[str] = None, description: str = ""):
    """Minimal decorator to mark a callable as a CrewAI-like tool.

    Usage:
        @tool(name="rag_search", description="Search Snowflake docs and return resolutions")
        def rag_tool(query: str) -> str: ...

    The decorator attaches metadata to the function so an agent runtime can discover tools by attribute.
    """
    def decorator(fn: Callable):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            print(f"[tool] invoking {fn.__name__} with args={len(args)} kwargs={list(kwargs.keys())}")
            return fn(*args, **kwargs)

        # Attach metadata used by agent runtimes to discover and inspect tools
        wrapper._is_tool = True
        wrapper._tool_name = name or fn.__name__
        wrapper._tool_description = description
        wrapper._original = fn
        return wrapper

    return decorator


class ParsedError(BaseModel):
    """Structured representation of a parsed Snowflake error."""
    error_code: Optional[str] = Field(None, description="Snowflake error code (e.g. 100050 or 22000)")
    object_name: Optional[str] = Field(None, description="Affected object name (table, schema, stage, etc.)")
    failing_sql: Optional[str] = Field(None, description="The SQL statement that failed or caused the error")
    error_explanation: Optional[str] = Field(None, description="Short explanation extracted from the log (error message and context)")


class RootCause(BaseModel):
    """Primary root cause with a bounded confidence score (0.0 - 1.0)."""
    primary_cause: str = Field(..., description="Concise explanation of the root cause")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Confidence in the root cause, between 0.0 and 1.0")

    @validator("confidence_score")
    def clamp_confidence(cls, v):
        print(f"[validator] clamp_confidence called with v={v}")
        # Ensure confidence is in [0,1]
        if v is None:
            raise ValueError("confidence_score must be provided")
        if v < 0.0:
            return 0.0
        if v > 1.0:
            return 1.0
        return v


class ResolutionRunbook(BaseModel):
    """A suggested resolution and, when applicable, the SQL fix to run."""
    explanation: str = Field(..., description="Human-readable explanation of the resolution approach")
    sql_fix: Optional[str] = Field(None, description="SQL statement(s) to apply as the fix, if applicable")


@tool(name="rag_search", description="RAG-based Snowflake troubleshooting: pass an error/query string and receive a resolution string")
def rag_tool(query: str) -> str:
    """Thin wrapper around rag.demo_run. Returns the resolution string produced by the RAG pipeline.

    If rag.demo_run is not importable in the execution environment, raises a RuntimeError with a helpful message.
    """
    print(f"[rag_tool] called with query length={len(query) if query is not None else 0}")
    if demo_run is None:
        raise RuntimeError(
            "rag.demo_run could not be imported. Ensure rag.py is on PYTHONPATH and dependencies are installed."
        )
    return demo_run(query)
