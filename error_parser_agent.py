"""
error_parser_agent.py

Defines a simple CrewAI Agent metadata object (error_parser) and a Task that
parses raw Snowflake error logs into the ParsedError Pydantic model provided
by crew_tool. The task function enforces output via the model and returns the
ParsedError instance.

Usage:
    from error_parser_agent import error_parser_task
    parsed = error_parser_task(raw_error_log)
    print(parsed.json())
"""
from dataclasses import dataclass
from typing import Dict, Any, Optional
import re

from crew_tool import ParsedError


@dataclass
class TaskSpec:
    name: str
    description: str
    variables: Dict[str, str]
    output_model: Any


@dataclass
class AgentSpec:
    name: str
    role: str
    goal: str
    tasks: Dict[str, TaskSpec]


# Agent metadata for CrewAI
error_parser = AgentSpec(
    name="error_parser",
    role="Snowflake Error Diagnostician",
    goal=(
        "Extract standardized error metrics (error code, object name, failing SQL) "
        "from raw Snowflake log strings so downstream agents can reason and act."
    ),
    tasks={},  # filled below
)


# Task definition: takes {raw_error_log} and returns a ParsedError
error_parser_task_spec = TaskSpec(
    name="parse_raw_error",
    description=(
        "Parse the provided raw_error_log and return a ParsedError model with fields: "
        "error_code, object_name, failing_sql, and error_explanation. The implementation MUST return a valid "
        "ParsedError instance (or raise on invalid output). The error_explanation should capture the relevant "
        "Snowflake/ProgrammingError block or the 'ERROR - Task failed with exception' line for downstream use."
    ),
    variables={"raw_error_log": "string containing the raw Snowflake error/log text"},
    output_model=ParsedError,
)

# attach to agent metadata
error_parser.tasks[error_parser_task_spec.name] = error_parser_task_spec


def _find_error_code(text: str) -> Optional[str]:
    print("[error_parser] _find_error_code invoked")
    # Heuristic: look for patterns like 'ProgrammingError: 100050 (22000):' or 'ERROR 100050:'
    m = re.search(r"ProgrammingError[:\s]+(?P<code>\d{3,6})", text, flags=re.IGNORECASE)
    if not m:
        m = re.search(r"\bERROR\b[:\s]*(?P<code>\d{3,6})", text, flags=re.IGNORECASE)
    if not m:
        # fallback: first 3-6 digit group near the start of the log
        m = re.search(r"\b(?P<code>\d{3,6})\b", text)
    if m:
        print(f"[error_parser] found error_code={m.group('code')}")
        return m.group("code")
    return None


def _find_object_name(text: str) -> Optional[str]:
    print("[error_parser] _find_object_name invoked")
    # Try to find objects from common patterns, including 'COPY INTO <name>'
    patterns = [
        r"\bCOPY\s+INTO\s+[`\"]?(?P<name>[A-Za-z0-9_.\$:-]+)[`\"]?",
        r"on\s+table\s+[`\"]?(?P<name>[A-Za-z0-9_.$-:]+)[`\"]?",
        r"table\s+[`\"]?(?P<name>[A-Za-z0-9_.$-:]+)[`\"]?",
        r"stage\s+[`\"]?(?P<name>[A-Za-z0-9_.$-:]+)[`\"]?",
        r"schema\s+[`\"]?(?P<name>[A-Za-z0-9_.$-:]+)[`\"]?",
        r"object\s+[`\"]?(?P<name>[A-Za-z0-9_.$-:]+)[`\"]?",
        r"/([A-Za-z0-9_./$-]+\.sql)",
    ]
    for patt in patterns:
        m = re.search(patt, text, flags=re.IGNORECASE)
        if m:
            name = m.group("name") if "name" in m.groupdict() else m.group(1)
            print(f"[error_parser] found object_name={name}")
            return name
    return None


def _find_failing_sql(text: str) -> Optional[str]:
    print("[error_parser] _find_failing_sql invoked")
    # Prefer explicit 'Executing SQL Statement:' log pattern which often contains the full SQL
    m = re.search(r"Executing SQL Statement:\s*(?P<s>.+?;)", text, flags=re.IGNORECASE | re.DOTALL)
    if m:
        s = m.group("s").strip()
        print(f"[error_parser] captured failing_sql via Executing SQL Statement (len={len(s)})")
        return s

    # Look for SQL statements by searching for common SQL verbs and capture until semicolon
    sql_kw = r"(?i)\b(SELECT|INSERT|UPDATE|DELETE|MERGE|CREATE|ALTER|DROP|COPY|TRUNCATE)\b"
    m = re.search(sql_kw + r"[\s\S]*?;", text, flags=re.IGNORECASE)
    if m:
        sql = m.group(0).strip()
        print(f"[error_parser] captured failing_sql via generic capture (len={len(sql)})")
        return sql

    # fallback: look for quoted SQL after phrases like 'statement' or 'query'
    m = re.search(r"statement\s*[:=]\s*[`\"](?P<s>.+?)[`\"]", text, flags=re.IGNORECASE | re.DOTALL)
    if m:
        return m.group("s").strip()
    return None


def _find_error_explanation(text: str) -> Optional[str]:
    print("[error_parser] _find_error_explanation invoked")
    # Try multiple markers to capture the relevant error explanation and context
    markers = [
        "ProgrammingError",
        "ERROR - Task failed with exception:",
        "Snowflake execution encountered a database error",
    ]
    for marker in markers:
        idx = text.find(marker)
        if idx != -1:
            # Try to capture until a natural end like 'Finished' or return the rest
            end_idx = text.find('Finished', idx)
            if end_idx != -1:
                snippet = text[idx:end_idx + len('Finished')].strip()
                print(f"[error_parser] captured error_explanation (len={len(snippet)})")
                return snippet
            snippet = text[idx:].strip()
            print(f"[error_parser] captured error_explanation (len={len(snippet)})")
            return snippet
    return None


def parse_raw_error(raw_error_log: str) -> ParsedError:
    """Parse the raw_error_log and return a validated ParsedError instance.

    This function applies multiple heuristics to extract an error_code, object_name,
    failing_sql, and an error_explanation. Missing fields are set to None. The return value
    is a ParsedError model (validated). If the model validation fails, a ValueError is raised.
    """
    if not raw_error_log:
        raise ValueError("raw_error_log must be a non-empty string")

    # Normalize whitespace
    txt = raw_error_log.strip()
    print(f"[error_parser] parse_raw_error invoked (len={len(txt)})")

    code = _find_error_code(txt)
    obj = _find_object_name(txt)
    sql = _find_failing_sql(txt)
    explanation = _find_error_explanation(txt)

    parsed = ParsedError(error_code=code, object_name=obj, failing_sql=sql, error_explanation=explanation)
    print(f"[error_parser] parse_raw_error produced ParsedError: error_code={parsed.error_code} object_name={parsed.object_name}")
    # Pydantic will validate types on construction; return the model
    return parsed


def error_parser_task(raw_error_log: str) -> ParsedError:
    """Task entrypoint: accepts {raw_error_log} and returns a ParsedError model.

    The task enforces output by returning a ParsedError instance; callers can
    call .json() or .dict() to serialize.
    """
    print("[error_parser] error_parser_task invoked")
    return parse_raw_error(raw_error_log)


# Convenience CLI demo
if __name__ == "__main__":
    demo = (
        "snowflake.connector.errors.ProgrammingError: 100050 (22000): String Ankitha Radhakrishna Compliance "
        "Verification Audit - Notes: User registration requested from unverified IP address, pending manual override "
        "by senior compliance manager...' is too long and would be truncated [2026-06-04, 14:32:14 UTC] {taskinstance.py:2698} "
        "ERROR - Task failed with exception\nSQL: SELECT * FROM public.users WHERE id = 123;"
    )
    p = error_parser_task(demo)
    print(p.json())
