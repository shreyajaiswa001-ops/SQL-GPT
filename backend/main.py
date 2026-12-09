
import time

from backend.inference import generate_sql
from backend.sql_validator import execute_readonly_query
from database.database import get_schema


def process_question(question: str):
    """
    Complete SQL-GPT pipeline:
    Question -> GPT -> SQL -> Validation -> Execution -> Results
    """

    if not question or not question.strip():
        return {
            "success": False,
            "error": "Please enter a question."
        }

    start_time = time.perf_counter()

    try:
        # Step 1: Generate SQL using our trained GPT
        generated_sql = generate_sql(question)

        if not generated_sql or not generated_sql.strip():
            return {
                "success": False,
                "error": "The model did not generate a SQL query."
            }

        # Step 2: Execute through the read-only SQL validator
        result = execute_readonly_query(generated_sql)

        execution_time = round(
            time.perf_counter() - start_time, 3
        )

        # Step 3: Return complete response
        return {
            "success": result["success"],
            "question": question,
            "sql": generated_sql,
            "columns": result.get("columns", []),
            "results": result.get("rows", []),
            "row_count": result.get("row_count", 0),
            "truncated": result.get("truncated", False),
            "execution_time": execution_time,
            "error": result.get("error")
        }

    except Exception as error:
        return {
            "success": False,
            "question": question,
            "error": str(error),
            "sql": None
        }


def check_backend():
    """Check whether the database schema is accessible."""

    try:
        schema = get_schema()

        return {
            "status": "ready",
            "schema": schema
        }

    except Exception as error:
        return {
            "status": "error",
            "message": str(error)
        }


if __name__ == "__main__":

    print("================================")
    print("       SQL-GPT BACKEND")
    print("================================")

    status = check_backend()
    print("\nBackend Status:", status["status"])

    question = input("\nEnter your question: ")

    response = process_question(question)

    print("\nGenerated SQL:")
    print(response.get("sql"))

    if response["success"]:
        print("\nQuery executed successfully!")
        print("Rows returned:", response["row_count"])
        print("Execution time:", response["execution_time"], "seconds")

        print("\nResults:")
        for row in response["results"]:
            print(row)

    else:
        print("\nQuery failed:")
        print(response.get("error"))
