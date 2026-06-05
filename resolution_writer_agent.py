"""
resolution_writer_agent.py

Defines the resolution_writer CrewAI agent that consumes the investigator's RootCause
and (optionally) the original parsed error to produce a ResolutionRunbook containing a
markdown-formatted explanation and the exact SQL to apply as a fix.

Usage:
    from resolution_writer_agent import resolution_writer_task
    runbook = resolution_writer_task(root_cause, parsed_error)
    print(runbook.json())
"""
from dataclasses import dataclass
from typing import Dict, Any, Optional, Union
import re

from crew_tool import ResolutionRunbook, RootCause, ParsedError
from error_parser_agent import TaskSpec, AgentSpec


# Agent metadata
resolution_writer = AgentSpec(
    name="resolution_writer",
    role="Data Engineering Lead",
    goal=(
        "Produce a clean, actionable runbook: a markdown-formatted explanation and the exact SQL "
        "required to remediate the Snowflake error identified by upstream agents."
    ),
    tasks={},
)

resolution_writer_task_spec = TaskSpec(
    name="write_resolution_runbook",
    description=(
        "Consume the RootCause output from the investigator task (and optionally the original ParsedError), "
        "then produce a ResolutionRunbook containing a markdown explanation and the exact SQL fix. "
        "The SQL should be ready-to-run where possible, or include clearly marked placeholders when object/column names "
        "are missing."
    ),
    variables={
        "investigator_result": "RootCause model or dict returned from investigator",
        "parsed_error": "Optional ParsedError model or dict from error_parser (recommended for specificity)",
    },
    output_model=ResolutionRunbook,
)

resolution_writer.tasks[resolution_writer_task_spec.name] = resolution_writer_task_spec


def _suggest_sql_for_too_long(object_name: Optional[str], failing_sql: Optional[str]) -> str:
    print("[resolution_writer] _suggest_sql_for_too_long invoked")
    # If object_name present, suggest increasing column size or truncating values
    tbl = object_name or "<table_name>"
    # Attempt to guess a column name from the failing_sql (very heuristic)
    col = None
    if failing_sql:
        # look for patterns like "<col> = '..." or "SELECT <col>" or WHERE <col>
        m = re.search(r"\bWHERE\s+([A-Za-z0-9_]+)\b", failing_sql, flags=re.IGNORECASE)
        if m:
            col = m.group(1)
        else:
            m2 = re.search(r"SELECT\s+([A-Za-z0-9_,\s]+)\s+FROM", failing_sql, flags=re.IGNORECASE)
            if m2:
                cols = m2.group(1).split(',')
                col = cols[0].strip()
    col = col or "<column_name>"

    # Provide both investigative queries and two remediation options
    find_offenders = f"SELECT * FROM {tbl} WHERE LENGTH({col}) > <max_length>;"
    truncate_update = f"-- Truncate values longer than the allowed maximum (unsafe: may lose data)\nUPDATE {tbl} SET {col} = LEFT({col}, <max_length>) WHERE LENGTH({col}) > <max_length>;"
    alter_column = f"-- Preferred: increase column size if schema change is acceptable\nALTER TABLE {tbl} ALTER COLUMN {col} SET DATA TYPE VARCHAR(<new_size>);"

    return "\n\n".join([find_offenders, truncate_update, alter_column])


def _generic_sql_placeholder() -> str:
    print("[resolution_writer] _generic_sql_placeholder invoked")
    return (
        "-- Replace <table> and <column> with actual names from the ParsedError or schema\n"
        "SELECT * FROM <table> WHERE <predicate> LIMIT 100;\n\n"
        "-- Example remediation (inspect first, then run):\n"
        "BEGIN TRANSACTION;\n-- Investigate and backup rows, then apply fix\nCOMMIT;"
    )


def resolution_writer_task(investigator_result: Union[RootCause, Dict[str, Any]], parsed_error: Optional[Union[ParsedError, Dict[str, Any]]] = None) -> ResolutionRunbook:
    """Task entrypoint: consume investigator RootCause (and optional ParsedError) and return a ResolutionRunbook.

    The function produces a human-friendly markdown explanation and an SQL fix. When details are missing, placeholders
    are included and clearly documented so operators can fill them in before running.
    """
    print("[resolution_writer] resolution_writer_task invoked")
    # Normalize inputs
    if isinstance(investigator_result, dict):
        ir = RootCause(**investigator_result)
    elif isinstance(investigator_result, RootCause):
        ir = investigator_result
    else:
        raise ValueError("investigator_result must be a RootCause or dict")

    pe = None
    if parsed_error is not None:
        if isinstance(parsed_error, dict):
            pe = ParsedError(**parsed_error)
        elif isinstance(parsed_error, ParsedError):
            pe = parsed_error
        else:
            raise ValueError("parsed_error must be a ParsedError or dict if provided")

    # Build markdown explanation
    title = f"# Resolution Runbook\n\n**Diagnosis:** {ir.primary_cause}\n\n"
    confidence_line = f"**Confidence:** {ir.confidence_score:.2f}\n\n"

    context_lines = []
    if pe:
        if pe.error_code:
            context_lines.append(f"- Error code: `{pe.error_code}`")
        if pe.object_name:
            context_lines.append(f"- Object: `{pe.object_name}`")
        if pe.failing_sql:
            context_lines.append("- Failing SQL:\n\n```sql\n" + pe.failing_sql.strip() + "\n```\n")
        if pe.error_explanation:
            context_lines.append("- Error explanation:\n\n" + pe.error_explanation.strip() + "\n")
    else:
        context_lines.append("- No parsed error details were provided. Provide ParsedError for a more specific SQL fix.")

    context = "\n".join(context_lines) + "\n\n"

    # Heuristic to choose SQL fix strategy from primary_cause text
    p = ir.primary_cause.lower()
    sql_fix = None
    if any(k in p for k in ("too long", "truncated", "exceeds", "exceed")):
        sql_fix = _suggest_sql_for_too_long(pe.object_name if pe else None, pe.failing_sql if pe else None)
        explanation_extra = (
            "The error indicates a value length issue. Two remediation paths are suggested:\n"
            "1) Increase the target column size (recommended when schema changes are acceptable).\n"
            "2) Truncate existing values to conform to the current limit (destructive — backup first).\n"
        )
    elif any(k in p for k in ("permission", "privilege", "access denied", "permission denied")):
        tbl = pe.object_name if pe and pe.object_name else "<object>"
        sql_fix = (
            f"-- Grant minimal required privileges to the role/user\nGRANT USAGE ON DATABASE <db> TO ROLE <role>;\n"
            f"GRANT USAGE ON SCHEMA <schema> TO ROLE <role>;\nGRANT SELECT ON {tbl} TO ROLE <role>;"
        )
        explanation_extra = (
            "The error appears permission-related. Apply the least-privilege grants needed and validate access. "
            "Replace placeholders <db>, <schema>, and <role> with real values."
        )
    elif any(k in p for k in ("syntax error", "sql syntax error", "syntax")) or (pe and pe.failing_sql):
        # If failing_sql provided, suggest corrected SQL placeholder and safety checks
        if pe and pe.failing_sql:
            sql_fix = pe.failing_sql.strip()
            explanation_extra = (
                "The failing SQL is provided. Review the statement for syntax issues and run it in a transaction or on a development copy first."
            )
            # If SQL appears SELECT, recommend running in LIMIT mode for testing
            if re.match(r"(?i)\s*select", sql_fix):
                sql_fix = sql_fix  # keep as-is; operator to validate
        else:
            sql_fix = _generic_sql_placeholder()
            explanation_extra = "The exact failing SQL was not supplied; provide it to get a precise fix."
    else:
        # Generic guidance: include investigator primary text and placeholder SQL
        sql_fix = _generic_sql_placeholder()
        explanation_extra = (
            "No specific remediation pattern recognized — provide ParsedError details for a targeted fix. "
            "The SQL below contains placeholders to be filled by the operator."
        )

    # Compose final markdown explanation
    explanation = (
        title + confidence_line + "## Context\n\n" + context + "## Recommended Fix\n\n" + explanation_extra + "\n\n"
        "### SQL to run (example)\n\n```sql\n" + (sql_fix if sql_fix else _generic_sql_placeholder()) + "\n```\n\n"
        "### Verification\n\nRun the investigative queries first, confirm results, then apply the remediation on a development or backup copy before applying to production."
    )

    # The sql_fix field should contain the raw SQL (no markdown fences) for programmatic execution;
    # provide the most concrete SQL we can. If multiple commands, separate with \n\n
    raw_sql = sql_fix if sql_fix else _generic_sql_placeholder()

    rr = ResolutionRunbook(explanation=explanation, sql_fix=raw_sql)
    return rr

# CLI demo
if __name__ == "__main__":
    # small demo using earlier agents
    from error_parser_agent import error_parser_task
    from investigator_agent import investigator_task

    demo_log = (
        "snowflake.connector.errors.ProgrammingError: 100050 (22000): String Too long: value would be truncated\n"
        "SQL: INSERT INTO analytics.events (user_id, event_data) VALUES (1, '...');"
    )
    parsed = error_parser_task(demo_log)
    root = investigator_task(parsed)
    runbook = resolution_writer_task(root, parsed)
    print(runbook.json())
