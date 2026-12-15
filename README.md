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

**One-sentence description for each module (say this out loud to yourself
a few times before the interview):**

- *"The Policy Assistant is a LangChain-based RAG pipeline: I split company
  documents into chunks, embed each chunk with a free local HuggingFace
  sentence-embedding model, store the vectors in a FAISS vector database,
  and retrieve the most semantically similar chunk to the user's question
  — instead of a general-purpose LLM generating free text, this keeps
  answers grounded and traceable back to a source section."*

- *"The Sales Analytics module mimics text-to-SQL: it detects the intent of
  a natural language question (count, revenue, top-N) and the time period
  mentioned, maps that to a parameterized SQL template, runs it against a
  SQLite database, and renders the result as a table and chart."*

- *"The Report Generator aggregates the last 7 days of sales with pandas,
  builds a chart with matplotlib, and assembles both into a downloadable PDF
  with FPDF — in production this would run on a weekly cron job and email
  the PDF to the manager via an SMTP or Gmail API integration."*

---

## 3. Why it's built this way (be ready to justify these choices)

- **HuggingFace sentence-embeddings + FAISS instead of TF-IDF** — the app
  uses a real transformer embedding model (`all-MiniLM-L6-v2`, free, runs
  locally on CPU, ~80MB, no API key) and stores vectors in a FAISS index
  via LangChain, so retrieval is genuine semantic search rather than
  word-overlap matching — it understands paraphrases and synonyms (e.g. "time
  off" retrieving the Leave Policy). The index is built once and cached to
  disk (`data/faiss_index/`), so subsequent app runs load instantly instead
  of re-embedding. **If asked "how would you improve this?"** → say: chunk
  more carefully (add overlap, size limits), add a natural-language
  generation step on top of the retrieved chunk (already supported via the
  optional LLM sidebar), and for very large document sets move from a local
  FAISS file to a managed vector DB (Pinecone, Chroma server, or pgvector).

- **Rule-based intent matching instead of an LLM for text-to-SQL** — same
  reasoning: deterministic, explainable, and doesn't need an API key to
  demo reliably. **If asked "how would you improve this?"** → say: replace
  `nl_to_sql()` with a call to an LLM (Claude/GPT) given the database schema
  as context, using few-shot examples, and add SQL-injection safety checks
  and a read-only DB user before executing anything it generates.

- **SQLite instead of Postgres/MySQL** — zero setup, single file, perfect
  for a demo; in a real company you'd point the same `run_query()` logic at
  a proper data warehouse.

- **No real email sending** — kept the demo self-contained; the code comment
  in the Report tab explains where an SMTP/Gmail API call would go.

Being upfront about these trade-offs (scoped for a working demo vs. what
you'd do with more time) reads as engineering maturity, not a weakness.

---

## 4. Likely interview questions + how to answer

**Q: What is RAG and why use it instead of fine-tuning?**
A: RAG (Retrieval-Augmented Generation) retrieves relevant context from a
knowledge base at query time and feeds it to a model, rather than baking
facts into model weights via fine-tuning. It's cheaper, updates instantly
when documents change, and reduces hallucination because answers are
grounded in retrieved text.

**Q: Walk me through what happens when I type a question in your Policy tab.**
A: Explain the flow top-to-bottom from the architecture diagram above.

**Q: Why FAISS + sentence-embeddings instead of TF-IDF?**
A: TF-IDF only matches on shared words, so it misses paraphrases (e.g. a
question about "time off" wouldn't match a policy that only says "leave").
Sentence-transformer embeddings map text into a vector space that captures
meaning, so semantically similar phrasings land close together even with
no words in common. FAISS then gives fast, scalable nearest-neighbor
search over those vectors, and LangChain provides the plumbing to chunk,
embed, store, and query them with a few lines of code.

**Q: How would you scale this to thousands of documents?**
A: The same FAISS-backed pipeline already scales reasonably far; for very
large corpora, move to an approximate-nearest-neighbor index (FAISS IVF/HNSW)
or a managed vector database (Pinecone, Chroma, pgvector), and chunk
documents more carefully (add overlap, enforce size limits) so no single
chunk is too large or too small for good retrieval.

**Q: How would you secure the text-to-SQL feature in production?**
A: Never let a generated query run with write privileges — use a read-only
DB role, validate/allow-list generated SQL, parametrize all values, and log
every generated query for audit.

**Q: What's the difference between this and calling ChatGPT directly?**
A: A general chatbot has no access to your company's private data. This
system grounds answers in the company's own documents and database, so
answers are accurate, current, and auditable — that's the whole point of an
enterprise AI assistant vs. a generic LLM.

**Q: What would you add with more time?**
A: Real LLM-based generation on top of retrieval, authentication/role-based
access (so a query only returns data the user is allowed to see), a proper
vector database, conversation memory for follow-up questions, and actual
email delivery of the PDF report on a schedule.

---

## 5. Honesty note for the interview

If asked directly "did you build this alone," be straightforward: say you
built it using AI-assisted development (a completely normal, expected
practice for engineers now) and that you focused your prep time on
understanding the architecture and being able to extend it — then demonstrate
that by answering the "how would you improve this" questions above in your
own words. Interviewers care far more about whether you understand *why*
something works than whether every line was typed by hand.
