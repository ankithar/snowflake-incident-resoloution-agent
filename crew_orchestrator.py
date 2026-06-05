"""
Simple Crew orchestrator that runs agents sequentially: error_parser -> investigator -> resolution_writer.

Provides a Crew.process.sequential workflow and a kickoff entrypoint for CLI/demo use.
"""
from dataclasses import dataclass
from typing import Any, Dict

from error_parser_agent import error_parser_task
from investigator_agent import investigator_task
from resolution_writer_agent import resolution_writer_task


@dataclass
class Crew:
    """Orchestrates a simple sequential workflow for the three agents."""

    def kickoff(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Run the workflow sequentially.

        Expects inputs to contain 'raw_error_log'. Returns a dict with keys:
        - parsed_error: ParsedError
        - root_cause: RootCause
        - runbook: ResolutionRunbook
        """
        print("[crew] kickoff invoked")
        raw = inputs.get('raw_error_log')
        if not raw:
            raise ValueError("Provide inputs with key 'raw_error_log' containing the raw log string")

        print(f"[crew] received raw_error_log length={len(raw)}")
        # Stage 1: parse error
        parsed = error_parser_task(raw)

        # Stage 2: investigate (uses RAG tool internally)
        root = investigator_task(parsed)

        # Stage 3: write resolution runbook
        runbook = resolution_writer_task(root, parsed)

        print("[crew] workflow completed")
        return {
            'parsed_error': parsed,
            'root_cause': root,
            'runbook': runbook,
        }


# Convenience Process builder
class Process:
    @staticmethod
    def sequential() -> Crew:
        print("[crew] building sequential process")
        return Crew()


if __name__ == "__main__":
    # Dummy raw Snowflake error for kickoff
    raw_error = (
        """[2026-06-04, 16:45:24 UTC] {snowflake_operator.py:90} INFO - Executing SQL Statement:
    COPY INTO financial_db.finance.invoice_records
    FROM @financial_db.finance.s3_billing_stage/unprocessed/
    FILE_FORMAT = (TYPE = CSV FIELD_DELIMITER = ',' SKIP_HEADER = 1)
    ON_ERROR = 'ABORT_STATEMENT';
[2026-06-04, 16:45:27 UTC] {snowflake_operator.py:102} ERROR - Snowflake execution encountered a database error.
Traceback (most recent call last):
  File "/home/airflow/.local/lib/python3.11/site-packages/airflow/providers/snowflake/operators/snowflake.py", line 95, in execute
    self.hook.run(self.sql, autocommit=self.autocommit)
  File "/home/airflow/.local/lib/python3.11/site-packages/airflow/providers/snowflake/hooks/snowflake.py", line 328, in run
    cur.execute(sql)
  File "/home/airflow/.local/lib/python3.11/site-packages/snowflake/connector/cursor.py", line 1153, in execute
    Error.check_error_to_raise(self._connection, response)
  File "/home/airflow/.local/lib/python3.11/site-packages/snowflake/connector/errors.py", line 273, in check_error_to_raise
    raise ProgrammingError(
snowflake.connector.errors.ProgrammingError: 100038 (22018): Numeric value '$1,250.50' is not recognized
Category: Data Parsing Error
File: 'unprocessed/billing_cycles_202606.csv', Row 452, Character 18
Column: INVOICE_RECORDS[TOTAL_AMOUNT__C]
[2026-06-04, 16:45:27 UTC] {taskinstance.py:2698} ERROR - Task failed with exception: Numeric value '$1,250.50' is not recognized"""
    )

    crew = Process.sequential()
    try:
        result = crew.kickoff({'raw_error_log': raw_error})

        print('\n--- Parsed Error ---')
        print(result['parsed_error'].json())
        print('\n--- Root Cause ---')
        print(result['root_cause'].json())
        print('\n--- Resolution Runbook (markdown) ---')
        print(result['runbook'].explanation)
    except Exception as e:
        print('Crew execution failed:', e)
