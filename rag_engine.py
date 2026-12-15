"""
rag_engine.py
=============
Adds a real LangChain-based RAG (Retrieval-Augmented Generation) pipeline
to the Policy Assistant, replacing the previous TF-IDF + cosine-similarity
retrieval with proper vector-database-backed semantic search:

    policies.txt --split into chunks--> LangChain Document objects
                                            |
                                            v
                       HuggingFace sentence-embedding model
                 (free, local, no API key - all-MiniLM-L6-v2)
                                            |
                                            v
                          FAISS vector database (local)
                                            |
                                            v
                 vectorstore.similarity_search(question)
                        -> top matching chunk(s), with
                           a similarity score + source section
                                            |
                                            v
        (existing, unchanged) llm_utils.generate_augmented_answer()
        optionally turns the retrieved chunk into a natural-language
        answer - exactly as before.

Everything in this file is free and runs 100% locally. The embedding
model (~80MB) downloads once from HuggingFace on first run and is then
cached on disk, so every run after that needs no internet connection and
no API key for retrieval itself. Only the optional LLM "generation" step
(unchanged, in llm_utils.py) needs a key, and only if you pick a paid
provider in the sidebar.
"""

import os
import re

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

POLICY_PATH = "data/policies.txt"
INDEX_DIR = "data/faiss_index"

# Free, local, no API key. Downloads once from HuggingFace and is cached
# on disk afterwards (~80MB, runs fine on CPU).
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def _load_and_chunk_policies(path=POLICY_PATH):
    """
    Split the policy document into chunks, one per '### ' section header
    (same chunking rule the app used before), and wrap each chunk as a
    LangChain Document so it carries its source section as metadata -
    this is what powers the "Retrieved source: <section>" citation
    already shown in the UI.
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()

    sections = re.split(r"\n(?=### )", raw.strip())
    documents = []
    for sec in sections:
        title = sec.split("\n")[0].replace("### ", "").strip()
        documents.append(
            Document(page_content=sec.strip(), metadata={"section": title})
        )
    return documents


def get_embeddings():
    """Loads the free local HuggingFace sentence-embedding model."""
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL_NAME)


def build_or_load_vectorstore(force_rebuild=False):
    """
    Builds a FAISS vector database from the policy chunks, or loads a
    previously-built one from disk (data/faiss_index) if it already
    exists. Rebuilding only happens once per fresh checkout, or when
    force_rebuild=True (e.g. after editing policies.txt).
    """
    embeddings = get_embeddings()

    index_file = os.path.join(INDEX_DIR, "index.faiss")
    if not force_rebuild and os.path.exists(index_file):
        return FAISS.load_local(
            INDEX_DIR, embeddings, allow_dangerous_deserialization=True
        )

    documents = _load_and_chunk_policies()
    vectorstore = FAISS.from_documents(documents, embeddings)
    os.makedirs(INDEX_DIR, exist_ok=True)
    vectorstore.save_local(INDEX_DIR)
    return vectorstore


def answer_policy_question(vectorstore, question, top_k=1):
    """
    Runs a semantic vector similarity search over the FAISS index and
    returns results in the same {section, content, score} shape the rest
    of app.py already expects, so the Streamlit UI needs no changes.

    FAISS returns L2 distance (smaller = more similar); we convert that
    to a bounded 0-1 "similarity" score purely for display purposes.
    """
    results_with_scores = vectorstore.similarity_search_with_score(question, k=top_k)

    results = []
    for doc, distance in results_with_scores:
        similarity = 1 / (1 + float(distance))
        results.append(
            {
                "section": doc.metadata.get("section", "Unknown"),
                "content": doc.page_content,
                "score": round(similarity, 3),
            }
        )
    return results
