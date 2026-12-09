
import sqlite3
from pathlib import Path

# Locate the existing employee database
BASE_DIR = Path(__file__).resolve().parents[1]
DB_PATH = BASE_DIR / "database" / "employees.db"

MAX_ROWS = 100
QUERY_TIMEOUT_SECONDS = 5


def execute_readonly_query(sql: str):
    """
    Validate and execute a read-only SQL query.

    Returns:
        Dictionary containing columns, rows and status.
    """

    if not sql or not sql.strip():
        return {
            "success": False,
            "error": "SQL query cannot be empty."
        }

    if not DB_PATH.exists():
        return {
            "success": False,
            "error": "Database file does not exist."
        }

    connection = None

    try:
        # Open database in read-only mode
        connection = sqlite3.connect(
            DB_PATH.resolve().as_uri() + "?mode=ro",
            uri=True
        )

        connection.row_factory = sqlite3.Row

        # Allow only SELECT-related SQLite operations.
        allowed_actions = {
            sqlite3.SQLITE_SELECT,
            sqlite3.SQLITE_READ,
            sqlite3.SQLITE_FUNCTION,
        }

        if hasattr(sqlite3, "SQLITE_RECURSIVE"):
            allowed_actions.add(sqlite3.SQLITE_RECURSIVE)

        def authorize(action, arg1, arg2, database, trigger):
            if action in allowed_actions:
                return sqlite3.SQLITE_OK

            return sqlite3.SQLITE_DENY

        connection.set_authorizer(authorize)

        # Interrupt queries that exceed the execution time limit
        connection.set_progress_handler(
            lambda: 1,
            500000
        )

        # Execute only one SQL statement
        cursor = connection.execute(sql.strip())

        # Read at most MAX_ROWS + 1 records
        rows = cursor.fetchmany(MAX_ROWS + 1)

        truncated = len(rows) > MAX_ROWS
        rows = rows[:MAX_ROWS]

        columns = [
            description[0]
            for description in cursor.description
        ] if cursor.description else []

        return {
            "success": True,
            "columns": columns,
            "rows": [dict(row) for row in rows],
            "row_count": len(rows),
            "truncated": truncated
        }

    except sqlite3.DatabaseError as error:
        message = str(error)

        if "interrupted" in message.lower():
            message = "Query exceeded the allowed execution time."

        return {
            "success": False,
            "error": message
        }

    except Exception as error:
        return {
            "success": False,
            "error": str(error)
        }

    finally:
        if connection is not None:
            connection.close()


if __name__ == "__main__":

    test_queries = [
        "SELECT * FROM employees",
        "SELECT AVG(salary) AS average_salary FROM employees",
        "DELETE FROM employees",
        "SELECT * FROM unknown_table"
    ]

    for query in test_queries:
        print("\nQuery:", query)

        result = execute_readonly_query(query)

        if result["success"]:
            print("Status: SUCCESS")
            print("Rows:", result["row_count"])
            print("Columns:", result["columns"])
        else:
            print("Status: REJECTED / ERROR")
            print("Reason:", result["error"])
