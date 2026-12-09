
import sqlite3
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Database and schema paths
DB_PATH = BASE_DIR / "database" / "employees.db"
SCHEMA_PATH = BASE_DIR / "data" / "schema.sql"


def get_connection():
    """Create a connection to the SQLite database."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row

    return connection


def initialize_database():
    """Create the employee table and insert sample records."""

    if not SCHEMA_PATH.exists():
        raise FileNotFoundError(
            f"Schema file not found: {SCHEMA_PATH}"
        )

    schema = SCHEMA_PATH.read_text(encoding="utf-8")

    employees = [
        (1, "Rahul Sharma", "IT", 95000, 5, "Pune"),
        (2, "Priya Patel", "HR", 65000, 4, "Mumbai"),
        (3, "Aarav Mehta", "IT", 85000, 6, "Delhi"),
        (4, "Sneha Kulkarni", "Finance", 72000, 5, "Pune"),
        (5, "Aditya Verma", "Marketing", 55000, 3, "Nagpur"),
        (6, "Neha Shah", "IT", 110000, 8, "Mumbai"),
        (7, "Rohan Desai", "HR", 48000, 2, "Pune"),
        (8, "Ananya Rao", "Finance", 90000, 7, "Bangalore"),
        (9, "Karan Joshi", "Marketing", 62000, 4, "Delhi"),
        (10, "Isha Nair", "IT", 78000, 5, "Chennai"),
        (11, "Vikram Singh", "Operations", 58000, 3, "Pune"),
        (12, "Meera Iyer", "Finance", 105000, 9, "Chennai"),
        (13, "Arjun Patil", "Operations", 68000, 6, "Mumbai"),
        (14, "Kavya Reddy", "Marketing", 75000, 5, "Hyderabad"),
        (15, "Sahil Gupta", "IT", 125000, 10, "Delhi"),
        (16, "Pooja More", "HR", 52000, 3, "Nagpur"),
        (17, "Dev Malhotra", "Finance", 83000, 6, "Pune"),
        (18, "Riya Kapoor", "Operations", 71000, 5, "Bangalore"),
        (19, "Manav Shah", "IT", 99000, 7, "Hyderabad"),
        (20, "Tanya Bose", "Marketing", 46000, 2, "Chennai"),
    ]

    connection = get_connection()

    try:
        cursor = connection.cursor()

        # Create table using the supplied schema
        schema = schema.replace(
            "CREATE TABLE employees",
            "CREATE TABLE IF NOT EXISTS employees"
        )
        cursor.executescript(schema)

        # Insert records only when the table is empty
        cursor.execute("SELECT COUNT(*) FROM employees")
        count = cursor.fetchone()[0]

        if count == 0:
            cursor.executemany(
                """
                INSERT INTO employees
                (id, name, department, salary, experience, city)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                employees
            )

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()

    print("Database initialized successfully!")


def get_schema():
    """Return the database schema for the GPT model."""
    return SCHEMA_PATH.read_text(encoding="utf-8")


def fetch_all_employees():
    """Fetch employee records for database testing."""
    connection = get_connection()

    try:
        cursor = connection.execute(
            "SELECT * FROM employees"
        )
        return [dict(row) for row in cursor.fetchall()]

    finally:
        connection.close()


if __name__ == "__main__":
    initialize_database()

    print("\nDatabase Schema:")
    print(get_schema())

    print("\nEmployee Records:")
    for employee in fetch_all_employees():
        print(employee)
