
import streamlit as st
import pandas as pd
import sys
from pathlib import Path

# Make the project root accessible
BASE_DIR = Path(__file__).resolve().parents[1]

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.main import process_question
from database.database import get_schema, fetch_all_employees


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="SQL-GPT | AI Database Assistant",
    page_icon="🗄️",
    layout="wide"
)


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .main-title {
        font-size: 34px;
        font-weight: 700;
        color: #172033;
    }

    .subtitle {
        color: #667085;
        font-size: 15px;
    }

    .sql-box {
        background: #F3F5F7;
        padding: 16px;
        border-radius: 10px;
        border: 1px solid #E5E7EB;
    }

    div[data-testid="stMetric"] {
        background: #F8FAFC;
        border: 1px solid #E5E7EB;
        padding: 14px;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)


# ---------------- SESSION STATE ----------------

if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.title("🗄️ SQL-GPT")

    st.caption("Natural Language Database Assistant")

    st.divider()

    st.subheader("Database Status")

    try:
        employees = fetch_all_employees()
        st.success("SQLite Connected")
        st.metric("Total Employees", len(employees))

    except Exception as error:
        st.error(f"Database Error: {error}")

    st.divider()

    st.subheader("Available Tables")

    st.code("employees", language="text")

    if st.button("View Database Schema", use_container_width=True):
        st.session_state.show_schema = True

    if st.button("Hide Database Schema", use_container_width=True):
        st.session_state.show_schema = False

    st.divider()

    st.subheader("Model Information")

    st.write("Architecture: GPT Transformer")
    st.write("Parameters: 4.27 Million")
    st.write("Layers: 4")
    st.write("Attention Heads: 4")
    st.write("Tokenizer: Custom BPE")

    st.caption("Custom-trained model. No external LLM API.")


# ---------------- MAIN HEADER ----------------

st.markdown(
    '<div class="main-title">Ask your database.</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Retrieve information using natural language instead of writing SQL.'
    '</div>',
    unsafe_allow_html=True
)

st.write("")


# ---------------- SCHEMA VIEW ----------------

if st.session_state.get("show_schema", False):

    st.subheader("Database Schema")

    try:
        st.code(get_schema(), language="sql")
    except Exception as error:
        st.error(str(error))


# ---------------- QUESTION INPUT ----------------

st.subheader("Enter your question")

examples = [
    "Show all employees",
    "Find employees from the IT department",
    "What is the average salary?",
    "Find the highest salary",
    "Count all employees",
    "Show employees from Pune"
]

selected_example = st.selectbox(
    "Try an example question",
    ["Choose an example..."] + examples
)

default_question = (
    selected_example
    if selected_example != "Choose an example..."
    else ""
)

question = st.text_area(
    "Natural language question",
    value=default_question,
    placeholder="Example: Show employees earning more than 50000",
    height=100,
    key="question_input"
)

generate_button = st.button(
    "Generate SQL →",
    type="primary",
    use_container_width=True
)


# ---------------- PROCESS QUESTION ----------------

if generate_button:

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        with st.spinner("Your custom GPT model is generating SQL..."):

            result = process_question(question)

        st.session_state.last_result = result

        st.session_state.history.insert(
            0,
            {
                "question": question,
                "sql": result.get("sql"),
                "success": result.get("success", False)
            }
        )


# ---------------- DISPLAY RESULTS ----------------

result = st.session_state.last_result

if result:

    st.divider()

    st.subheader("Generated SQL")

    if result.get("sql"):

        st.code(result["sql"], language="sql")

    else:

        st.warning("The model did not generate SQL.")

    if result.get("success"):

        st.success("SQL query executed successfully!")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Rows Returned",
                result.get("row_count", 0)
            )

        with col2:
            st.metric(
                "Execution Time",
                f'{result.get("execution_time", 0)} sec'
            )

        st.subheader("Query Results")

        rows = result.get("results", [])
        columns = result.get("columns", [])

        if rows:
            df = pd.DataFrame(rows, columns=columns)

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )

            if result.get("truncated"):
                st.warning("Only the first 100 rows are displayed.")

        else:
            st.info("Query executed successfully. No matching records.")

        # Download results
        if rows:
            csv = df.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Results as CSV",
                data=csv,
                file_name="sql_gpt_results.csv",
                mime="text/csv"
            )

    else:

        st.error("SQL execution failed.")

        st.write(result.get("error", "Unknown error"))


# ---------------- QUERY HISTORY ----------------

st.divider()

st.subheader("Recent Query History")

if st.session_state.history:

    for index, item in enumerate(st.session_state.history[:5]):

        with st.expander(item["question"]):

            st.code(item["sql"] or "No SQL generated", language="sql")

            if item["success"]:
                st.success("Executed successfully")
            else:
                st.error("Execution failed")

else:

    st.caption("Your recent questions will appear here.")


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "SQL-GPT | Custom-Trained GPT Transformer | "
    "PyTorch + SQLite + Streamlit"
)
