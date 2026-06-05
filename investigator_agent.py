"""
investigator_agent.py

Defines the investigator CrewAI agent that uses the rag_tool to investigate a ParsedError
and return a RootCause model. The agent is explicitly equipped only with the rag_tool.

Usage:
    from investigator_agent import investigator_task
    root = investigator_task(parsed_error)
    print(root.json())
"""
from dataclasses import dataclass
from typing import Dict, Any, Optional, Union
import re

from crew_tool import rag_tool, RootCause, ParsedError
from error_parser_agent import TaskSpec, AgentSpec


# Agent metadata
investigator = AgentSpec(
    name="investigator",
    role="Snowflake Database Administrator",
    goal=(
        "Take a parsed Snowflake error (ParsedError) and determine the most likely root cause "
        "by querying Snowflake docs and community content using the RAG tool. Output a RootCause "
        "model with a concise primary_cause and a confidence_score between 0.0 and 1.0."
    ),
    tasks={},
)

investigator_task_spec = TaskSpec(
    name="find_root_cause",
    description=(
        "Analyze the ParsedError output from the error_parser task, formulate a focused query "
        "to the rag_search tool, and return findings as a RootCause model. The task MUST use the "
        "rag_search tool and produce a validated RootCause instance."
    ),
    variables={"parsed_error": "ParsedError model or dict from error_parser"},
    output_model=RootCause,
)

investigator.tasks[investigator_task_spec.name] = investigator_task_spec


def _build_query(pe: ParsedError) -> str:
    print(f"[investigator] _build_query invoked for error_code={pe.error_code}")
    parts = ["Snowflake error analysis request:"]
    if pe.error_code:
        parts.append(f"Error code: {pe.error_code}")
    if pe.object_name:
        parts.append(f"Object: {pe.object_name}")
    if pe.failing_sql:
        parts.append(f"Failing SQL: {pe.failing_sql}")
    parts.append("Please identify the most likely root cause and any references to Snowflake docs or community posts."
                 " Provide a concise explanation and indicate confidence if possible.")
    return "\n".join(parts)


def _extract_confidence(text: str) -> float:
    print(f"[investigator] _extract_confidence invoked (text_len={len(text)})")
    # Look for explicit percent or decimal confidences in text
    m = re.search(r"(\b\d{1,3})\s*%", text)
    if m:
        val = int(m.group(1))
        return max(0.0, min(1.0, val / 100.0))
    m = re.search(r"\b(confidence|likely)\s*[:=]?\s*(0?\.?\d+)\b", text, flags=re.IGNORECASE)
    if m:
        try:
            v = float(m.groups()[-1])
            if v > 1.0:
                # maybe expressed as percent without % sign
                if v <= 100:
                    return max(0.0, min(1.0, v / 100.0))
                return 1.0
            return max(0.0, min(1.0, v))
        except Exception:
            pass
    # Heuristic: presence of "definitely"/"highly likely" -> 0.9, "possible"/"may be" -> 0.5
    lower = text.lower()
    if any(w in lower for w in ("definitely", "highly likely", "very likely", "certain")):
        return 0.9
    if any(w in lower for w in ("likely", "probable", "most likely")):
        return 0.75
    if any(w in lower for w in ("possible", "may be", "could be")):
        return 0.45
    # default moderate confidence when rag returns any content
    return 0.5


def investigator_task(parsed_error: Union[ParsedError, Dict[str, Any]]) -> RootCause:
    """Task entrypoint: accept a ParsedError (or dict), query rag_tool, and return RootCause.

    The function builds a focused query from the parsed_error, calls rag_tool (rag_search),
    and converts the textual answer into a RootCause model. The model is validated by Pydantic.
    """
    print("[investigator] investigator_task invoked")
    # Normalize parsed_error into ParsedError
    if isinstance(parsed_error, dict):
        pe = ParsedError(**parsed_error)
    elif isinstance(parsed_error, ParsedError):
        pe = parsed_error
    else:
        raise ValueError("parsed_error must be a ParsedError instance or dict")

    query = _build_query(pe)

    # Use only the provided rag_tool for external knowledge
    try:
        answer = rag_tool(query)
    except Exception as e:
        # If tool fails, return a low-confidence RootCause indicating the failure
        print(f"[investigator] rag_tool failed: {e}")
        return RootCause(primary_cause=f"RAG tool call failed: {e}", confidence_score=0.0)

    # Derive primary cause: take the first paragraph or the whole answer if short
    primary = answer.strip()
    if not primary:
        primary = "No findings from RAG search"

    # Use first line/paragraph as concise cause if answer is long
    if "\n\n" in primary:
        primary = primary.split("\n\n")[0].strip()
    elif "\n" in primary:
        primary = primary.split("\n")[0].strip()

    # Extract a confidence score heuristically from the answer text
    confidence = _extract_confidence(answer)

    rc = RootCause(primary_cause=primary, confidence_score=confidence)
    print(f"[investigator] investigator_task returning RootCause confidence={rc.confidence_score}")
    return rc


# CLI demo
if __name__ == "__main__":
    from error_parser_agent import error_parser_task

    demo_log = (
        "snowflake.connector.errors.ProgrammingError: 100050 (22000): String Ankitha Radhakrishna Compliance "
        "Verification Audit - Notes: User registration requested from unverified IP address...' is too long" 
        "and would be truncated\nSQL: SELECT count(*) FROM dev.users;"
    )
    parsed = error_parser_task(demo_log)
    root = investigator_task(parsed)
    print(root.json())
