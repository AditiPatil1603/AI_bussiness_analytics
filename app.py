"""
Enterprise AI Assistant
========================
A single Streamlit app demonstrating three core capabilities of an
"AI assistant for a company":

1. Policy Q&A       -> Retrieval-Augmented Generation (RAG) style search over documents
2. Sales Analytics  -> Natural language -> SQL query -> chart
3. Report Generator -> Auto-generated weekly PDF report

Run with:  streamlit run app.py
"""

import re
import sqlite3
from datetime import date, timedelta

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from fpdf import FPDF

from llm_utils import generate_augmented_answer
from rag_engine import build_or_load_vectorstore, answer_policy_question as rag_answer_policy_question

DB_PATH = "data/sales.db"
POLICY_PATH = "data/policies.txt"

st.set_page_config(page_title="Enterprise AI Assistant", page_icon="🤖", layout="wide")


# ----------------------------------------------------------------------------
# MODULE 1: POLICY Q&A  (RAG - Retrieval Augmented Generation)
# ----------------------------------------------------------------------------
@st.cache_resource
def load_policy_index():
    """
    Builds (or loads from disk) a LangChain-managed FAISS vector database
    over the policy document chunks.

    This is the 'Retrieval' half of RAG, upgraded from TF-IDF to a real
    vector database: each chunk is embedded with a free local HuggingFace
    sentence-embedding model (all-MiniLM-L6-v2), stored in a FAISS index,
    and retrieved by semantic similarity search rather than keyword/word-
    overlap matching - so it understands paraphrases and synonyms, not
    just literal word overlap. See rag_engine.py for the full pipeline.
    """
    return build_or_load_vectorstore()


def answer_policy_question(question, top_k=1):
    vectorstore = load_policy_index()
    return rag_answer_policy_question(vectorstore, question, top_k=top_k)


# ----------------------------------------------------------------------------
# MODULE 2: TEXT-TO-SQL SALES ANALYTICS
# ----------------------------------------------------------------------------
def run_query(sql, params=()):
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(sql, conn, params=params)
    conn.close()
    return df


def nl_to_sql(question: str):
    """
    A lightweight intent-based Natural-Language-to-SQL translator.

    In production this step is usually done by an LLM prompted with the
    database schema (few-shot text-to-SQL). Here we implement the same
    IDEA with transparent, debuggable keyword/intent matching so the
    logic is 100% explainable and needs no external API key or internet
    access to run reliably during a demo.

    Returns: (sql_string, params, human_readable_description)
    """
    q = question.lower()
    today = date.today()

    # --- date range detection ---
    if "this month" in q:
        start = today.replace(day=1)
        date_filter = "sale_date >= ?"
        params = [start.isoformat()]
        period_desc = f"since {start.isoformat()}"
    elif "last 7 days" in q or "this week" in q or "weekly" in q:
        start = today - timedelta(days=7)
        date_filter = "sale_date >= ?"
        params = [start.isoformat()]
        period_desc = f"in the last 7 days"
    elif "last month" in q:
        first_this_month = today.replace(day=1)
        last_month_end = first_this_month - timedelta(days=1)
        last_month_start = last_month_end.replace(day=1)
        date_filter = "sale_date BETWEEN ? AND ?"
        params = [last_month_start.isoformat(), last_month_end.isoformat()]
        period_desc = "last month"
    else:
        date_filter = "1=1"
        params = []
        period_desc = "all time"

    # --- intent detection ---
    if "how many" in q and "sale" in q:
        sql = f"SELECT COUNT(*) AS total_sales FROM sales WHERE {date_filter}"
        desc = f"Counting number of sales {period_desc}"

    elif "revenue" in q or "total sales" in q or "total amount" in q:
        if "region" in q:
            sql = f"""SELECT region, ROUND(SUM(amount),2) AS revenue
                      FROM sales WHERE {date_filter}
                      GROUP BY region ORDER BY revenue DESC"""
            desc = f"Revenue by region {period_desc}"
        elif "category" in q:
            sql = f"""SELECT category, ROUND(SUM(amount),2) AS revenue
                      FROM sales WHERE {date_filter}
                      GROUP BY category ORDER BY revenue DESC"""
            desc = f"Revenue by category {period_desc}"
        else:
            sql = f"SELECT ROUND(SUM(amount),2) AS total_revenue FROM sales WHERE {date_filter}"
            desc = f"Total revenue {period_desc}"

    elif "top" in q and ("salesperson" in q or "salesperso" in q or "seller" in q):
        limit_match = re.search(r"top (\d+)", q)
        limit = int(limit_match.group(1)) if limit_match else 5
        sql = f"""SELECT salesperson, ROUND(SUM(amount),2) AS revenue
                  FROM sales WHERE {date_filter}
                  GROUP BY salesperson ORDER BY revenue DESC LIMIT {limit}"""
        desc = f"Top {limit} salespeople by revenue {period_desc}"

    elif "product" in q and ("top" in q or "best" in q):
        sql = f"""SELECT product, SUM(quantity) AS units_sold, ROUND(SUM(amount),2) AS revenue
                  FROM sales WHERE {date_filter}
                  GROUP BY product ORDER BY revenue DESC LIMIT 5"""
        desc = f"Top-selling products {period_desc}"

    else:
        # fallback: overall summary
        sql = f"""SELECT COUNT(*) AS total_sales, ROUND(SUM(amount),2) AS total_revenue
                  FROM sales WHERE {date_filter}"""
        desc = f"General sales summary {period_desc} (fallback: question not fully understood)"

    return sql, params, desc


# ----------------------------------------------------------------------------
# MODULE 3: REPORT GENERATOR
# ----------------------------------------------------------------------------
def generate_weekly_report_pdf():
    start = date.today() - timedelta(days=7)
    df = run_query("SELECT * FROM sales WHERE sale_date >= ?", [start.isoformat()])

    total_revenue = df["amount"].sum() if not df.empty else 0
    total_orders = len(df)
    by_region = df.groupby("region")["amount"].sum().sort_values(ascending=False)

    # chart
    chart_path = "weekly_report_chart.png"
    plt.figure(figsize=(6, 3.5))
    by_region.plot(kind="bar", color="#4C72B0")
    plt.title("Revenue by Region (Last 7 Days)")
    plt.ylabel("Revenue (INR)")
    plt.tight_layout()
    plt.savefig(chart_path)
    plt.close()

    # PDF
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Weekly Sales Report", ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 8, f"Period: {start.isoformat()} to {date.today().isoformat()}", ln=True)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Summary", ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 8, f"Total Orders: {total_orders}", ln=True)
    pdf.cell(0, 8, f"Total Revenue: INR {total_revenue:,.2f}", ln=True)
    pdf.ln(4)

    pdf.image(chart_path, w=170)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Revenue by Region", ln=True)
    pdf.set_font("Helvetica", "", 11)
    for region, revenue in by_region.items():
        pdf.cell(0, 7, f"{region}: INR {revenue:,.2f}", ln=True)

    output_path = "weekly_report.pdf"
    pdf.output(output_path)
    return output_path


# ----------------------------------------------------------------------------
# STREAMLIT UI
# ----------------------------------------------------------------------------
st.title("🤖 Enterprise AI Assistant")
st.caption("A demo platform: Document Q&A · Text-to-SQL Analytics · Automated Reporting")

# ----------------------------------------------------------------------------
# SIDEBAR: Optional LLM Generation Settings (completes the RAG pipeline)
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ LLM Settings (optional)")
    st.caption(
        "By default, the Policy Assistant works purely via retrieval "
        "(no external calls). Enable this to add a real LLM 'Generation' "
        "step on top of the retrieved context — completing the RAG pipeline."
    )
    use_llm = st.checkbox("Enable LLM-powered answer generation", value=False)

    provider = None
    api_key = ""
    model_name = ""
    base_url = ""

    if use_llm:
        provider = st.selectbox(
            "Provider",
            [
                "Anthropic Claude",
                "OpenAI GPT",
                "Free / OpenAI-compatible (Groq, OpenRouter, Ollama)",
            ],
        )

        if provider in ("Anthropic Claude", "OpenAI GPT"):
            api_key = st.text_input("API Key", type="password")
            model_name = st.text_input(
                "Model name (optional, uses a sensible default if blank)"
            )
        else:
            st.caption(
                "Groq/OpenRouter need a free API key from their site. "
                "Local Ollama needs no key — just leave it blank and set "
                "the base URL to http://localhost:11434/v1"
            )
            api_key = st.text_input("API Key (leave blank for local Ollama)", type="password")
            base_url = st.text_input(
                "Base URL", value="https://api.groq.com/openai/v1"
            )
            model_name = st.text_input(
                "Model name", value="llama-3.1-8b-instant"
            )

        st.caption("⚠️ Your key is only used in-memory for this session, never stored or logged.")

tab1, tab2, tab3 = st.tabs(["📄 Policy Assistant", "📊 Sales Analytics", "📑 Report Generator"])

# --- TAB 1: Policy Q&A ---
with tab1:
    st.subheader("Ask about company policy")
    st.write("Example: *How many leaves do I get?* / *Can I work from home?* / *How do I claim expenses?*")
    question = st.text_input("Your question", key="policy_q")
    if question:
        results = answer_policy_question(question, top_k=1)
        top_result = results[0]

        # --- Step 1: Retrieval (always happens, no external calls) ---
        st.caption(
            f"🔎 Retrieved source: **{top_result['section']}** "
            f"(similarity score: {top_result['score']})"
        )

        # --- Step 2: Optional Generation step (real LLM call) ---
        if use_llm and (api_key or provider == "Free / OpenAI-compatible (Groq, OpenRouter, Ollama)"):
            with st.spinner(f"Asking {provider} to compose an answer from the retrieved context..."):
                try:
                    generated = generate_augmented_answer(
                        question=question,
                        context=top_result["content"],
                        provider=provider,
                        api_key=api_key,
                        model=model_name,
                        base_url=base_url,
                    )
                    st.success("**AI-generated answer (grounded in retrieved policy text):**")
                    st.write(generated)
                except Exception as e:
                    st.error(f"LLM call failed ({e}). Falling back to raw retrieved text below.")
                    st.info(top_result["content"])
        else:
            # Retrieval-only fallback (default / no LLM configured)
            st.info(top_result["content"])
            if not use_llm:
                st.caption(
                    "💡 Enable 'LLM-powered answer generation' in the sidebar "
                    "to have an AI model turn this into a natural-language answer."
                )

        st.caption("Retrieval method: LangChain RAG pipeline — HuggingFace sentence-embeddings + FAISS vector database (semantic similarity search).")

# --- TAB 2: Text-to-SQL ---
with tab2:
    st.subheader("Ask about sales data in plain English")
    st.write("Example: *How many sales happened this month?* / *Show revenue by region* / *Top 5 salespeople this month*")
    sales_q = st.text_input("Your question", key="sales_q")
    if sales_q:
        sql, params, desc = nl_to_sql(sales_q)
        st.info(f"**Interpreted as:** {desc}")
        st.code(sql, language="sql")
        df = run_query(sql, params)
        st.dataframe(df, use_container_width=True)

        if len(df) > 1 and df.shape[1] == 2:
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.bar(df.iloc[:, 0].astype(str), df.iloc[:, 1])
            ax.set_ylabel(df.columns[1])
            plt.xticks(rotation=30, ha="right")
            st.pyplot(fig)

# --- TAB 3: Report Generator ---
with tab3:
    st.subheader("Generate the weekly sales report")
    st.write("Aggregates the last 7 days of sales, builds a chart, and exports a PDF.")
    if st.button("Generate Weekly Report"):
        with st.spinner("Generating report..."):
            path = generate_weekly_report_pdf()
        st.success("Report generated successfully!")
        with open(path, "rb") as f:
            st.download_button("Download PDF Report", f, file_name="weekly_report.pdf")
        st.caption(
            "In a production system this PDF would be emailed automatically to the manager "
            "via an SMTP/Gmail API integration on a weekly cron schedule."
        )
