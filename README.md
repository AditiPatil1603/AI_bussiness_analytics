# Enterprise AI Assistant

A working demo of an internal "ChatGPT for your company" — one Streamlit app
with three modules that mirror the three examples in the job's AI-assistant
concept:

| Module | What it does | Technique |
|---|---|---|
| Policy Assistant | Answers HR/policy questions from documents | LangChain RAG pipeline: HuggingFace sentence-embeddings + FAISS vector database |
| Sales Analytics | Answers data questions in plain English | Text-to-SQL (intent detection + query templates) over SQLite |
| Report Generator | Builds a weekly PDF sales report | Pandas aggregation + Matplotlib chart + FPDF |

---

## 1. How to run it

```bash
cd enterprise-ai-assistant
pip install -r requirements.txt      # or: pip install -r requirements.txt --break-system-packages
python3 setup_db.py                  # creates data/sales.db with sample data
streamlit run app.py                 # opens the app in your browser
```

No API keys needed anywhere in the app by default. The one exception:
the **first time** you run it, the Policy Assistant needs internet access
to download the free HuggingFace embedding model (`all-MiniLM-L6-v2`,
~80MB, one-time) and to build the FAISS index (`data/faiss_index/`) — after
that, both are cached on disk and every later run works fully offline.

---

## 2. Architecture (how to draw/explain it)

```
                ┌─────────────────────────┐
                │        Streamlit UI      │
                │  (3 tabs / interfaces)   │
                └──────────┬───────────────┘
                           │
       ┌───────────────────┼───────────────────┐
       ▼                   ▼                   ▼
┌─────────────┐    ┌───────────────┐    ┌────────────────┐
│ Policy Q&A  │    │ Text-to-SQL   │    │ Report Builder │
│  (RAG)      │    │ Analytics     │    │                │
├─────────────┤    ├───────────────┤    ├────────────────┤
│ policies.txt│    │ nl_to_sql()   │    │ pandas agg.    │
│  ↓ chunked  │    │  ↓ intent +   │    │  ↓             │
│ HuggingFace │    │  date parsing │    │ matplotlib     │
│ embeddings  │    │  ↓            │    │  chart (PNG)   │
│  ↓          │    │ SQL query     │    │  ↓             │
│ FAISS       │    │  ↓            │    │ FPDF report    │
│ vector DB   │    │ sales.db      │    │  (PDF)         │
│  ↓          │    │ (SQLite)      │    └────────────────┘
│ top chunk   │    │  ↓            │
│ returned    │    │ DataFrame +   │
│ as answer   │    │ chart         │
└─────────────┘    └───────────────┘
```

The Policy Q&A pipeline is implemented in `rag_engine.py` using LangChain
as the orchestration layer: `policies.txt` is split into per-section
`Document` objects, embedded with the free local HuggingFace model
`sentence-transformers/all-MiniLM-L6-v2`, and stored in a FAISS vector
index (`data/faiss_index/`, built once and reused on later runs). A user's
question is embedded the same way and matched against the index with
FAISS's similarity search, replacing the earlier TF-IDF/keyword-overlap
approach with genuine semantic search — so it understands paraphrases and
synonyms, not just literal shared words.

