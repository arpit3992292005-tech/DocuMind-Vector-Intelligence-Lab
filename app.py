import os
import time
import statistics
from io import BytesIO
from typing import List, Dict, Any, Tuple

import faiss
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from docx import Document
from sentence_transformers import SentenceTransformer

load_dotenv()

st.set_page_config(
    page_title="DocuMind Research Lab",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
DEFAULT_GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

# ----------------------------- Styling -------------------------------------
st.markdown("""
<style>
    .stApp { background: #080e1b; }
    [data-testid="stSidebar"] { background: #101a2d; }
    .hero { padding: 1.2rem 1.4rem; border: 1px solid #263957; border-radius: 18px;
            background: linear-gradient(120deg,#14243e,#101a2d); margin-bottom: 1rem; }
    .eyebrow { color:#43d9c0; font-size:.78rem; font-weight:700; letter-spacing:.12em; }
    .hero h1 { margin:.35rem 0; color:#f2f6ff; font-size:2.1rem; }
    .hero p { color:#aebbd0; margin:0; }
    .metric-card { background:#14223a; border:1px solid #263957; border-radius:14px;
                   padding: .9rem 1rem; min-height:100px; }
    .metric-label { color:#9fb0ca; font-size:.8rem; }
    .metric-value { color:#f4f7ff; font-size:1.55rem; font-weight:750; margin-top:.2rem; }
    .small-note { color:#9fb0ca; font-size:.83rem; }
    div[data-testid="stMetric"] { background:#14223a; border:1px solid #263957;
        padding:12px 14px; border-radius:12px; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading embedding model (first run may take a moment)…")
def load_embedding_model(model_name: str):
    return SentenceTransformer(model_name)


def groq_client():
    """Create a Groq client using the app owner's server-side secret only."""
    key = os.getenv("GROQ_API_KEY")
    if not key:
        try:
            key = st.secrets.get("GROQ_API_KEY")
        except Exception:
            key = None
    if not key:
        return None
    return Groq(api_key=key)


# ----------------------------- Documents -----------------------------------
def extract_documents(files) -> Tuple[List[str], List[Dict[str, Any]]]:
    chunks, metadata = [], []
    chunk_size = st.session_state.get("chunk_size", 900)
    overlap = st.session_state.get("chunk_overlap", 140)

    for uploaded in files:
        name = uploaded.name.lower()
        data = uploaded.getvalue()
        pages = []

        if name.endswith(".pdf"):
            reader = PdfReader(BytesIO(data))
            for page_no, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    pages.append((page_no, text))
        elif name.endswith((".txt", ".md")):
            pages = [(None, data.decode("utf-8", errors="ignore"))]
        elif name.endswith(".docx"):
            doc = Document(BytesIO(data))
            pages = [(None, "\n".join(p.text for p in doc.paragraphs if p.text.strip()))]
        else:
            raise ValueError(f"Unsupported file type: {uploaded.name}")

        for page_no, text in pages:
            clean = " ".join(text.split())
            start = 0
            while start < len(clean):
                end = min(start + chunk_size, len(clean))
                if end < len(clean):
                    boundary = clean.rfind(" ", start, end)
                    if boundary > start + int(chunk_size * .65):
                        end = boundary
                piece = clean[start:end].strip()
                if piece:
                    chunks.append(piece)
                    metadata.append({
                        "source": uploaded.name,
                        "page": page_no,
                        "chunk": sum(1 for m in metadata if m["source"] == uploaded.name) + 1,
                    })
                if end >= len(clean):
                    break
                start = max(end - overlap, start + 1)

    if not chunks:
        raise ValueError("No readable text found. Scanned/image-only PDFs need OCR first.")
    return chunks, metadata


def embed_texts(texts: List[str]) -> np.ndarray:
    model = load_embedding_model(EMBEDDING_MODEL)
    return model.encode(
        texts, batch_size=32, show_progress_bar=False,
        convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")


# ----------------------------- Indexes -------------------------------------
def build_faiss_index(kind: str, vectors: np.ndarray, cfg: Dict[str, int]):
    """Build an inner-product FAISS index over normalized embeddings."""
    n, dim = vectors.shape
    started = time.perf_counter()

    if kind == "Flat":
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)

    elif kind == "IVF":
        nlist = int(cfg["nlist"])
        if n < max(nlist, 2):
            raise ValueError(f"IVF needs at least {nlist} vectors for nlist={nlist}. Reduce nlist or upload more text.")
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
        # Permit smaller experimental collections; results should still be interpreted cautiously.
        index.cp.min_points_per_centroid = 1
        index.cp.max_points_per_centroid = max(100000, n)
        index.train(vectors)
        index.add(vectors)
        index.nprobe = min(int(cfg["nprobe"]), nlist)

    elif kind == "HNSW":
        m = int(cfg["hnsw_m"])
        index = faiss.IndexHNSWFlat(dim, m, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = int(cfg["ef_construction"])
        index.hnsw.efSearch = int(cfg["ef_search"])
        index.add(vectors)

    else:
        raise ValueError(f"Unknown index type: {kind}")

    build_ms = (time.perf_counter() - started) * 1000
    serialized_bytes = len(faiss.serialize_index(index))
    return index, build_ms, serialized_bytes


def search_index(index, query_vectors: np.ndarray, top_k: int):
    started = time.perf_counter()
    scores, ids = index.search(query_vectors, top_k)
    elapsed_ms = (time.perf_counter() - started) * 1000
    return scores, ids, elapsed_ms


def retrieve(question: str, top_k: int):
    q = embed_texts([question])
    scores, ids = st.session_state.active_index.search(q, top_k)
    found = []
    for score, idx in zip(scores[0], ids[0]):
        if idx < 0:
            continue
        meta = st.session_state.metadata[int(idx)]
        found.append({
            "text": st.session_state.chunks[int(idx)],
            "source": meta["source"],
            "page": meta.get("page"),
            "chunk": meta["chunk"],
            "score": float(score),
        })
    return found


def answer_question(question: str, retrieved: List[Dict[str, Any]], model_name: str, history):
    client = groq_client()
    if client is None:
        raise ValueError("The chatbot service is not configured yet. The app owner must add GROQ_API_KEY in Streamlit Cloud → App settings → Secrets.")

    context = "\n\n".join(
        f"[Source {i}: {x['source']}, page {x['page'] or 'N/A'}, chunk {x['chunk']}]\n{x['text']}"
        for i, x in enumerate(retrieved, 1)
    )
    system = (
        "You are DocuMind, a careful document QA assistant. Answer only from the supplied "
        "document context. If the answer is absent, say you could not find it. Do not invent "
        "facts or citations. Cite sources using [Source 1] style."
    )
    messages = [{"role": "system", "content": system}]

    # Streamlit chat entries also store UI-only fields such as "sources".
    # Groq's chat API accepts only supported message fields, so send only
    # role/content pairs from the conversation history.
    clean_history = []
    for item in history[-6:]:
        role = item.get("role")
        content = item.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            clean_history.append({"role": role, "content": content})

    messages.extend(clean_history)
    messages.append({"role": "user", "content": f"DOCUMENT CONTEXT:\n{context}\n\nQUESTION:\n{question}"})
    result = client.chat.completions.create(
        model=model_name, messages=messages, temperature=0.2, max_completion_tokens=1200
    )
    return result.choices[0].message.content or "No answer was generated."


# ----------------------------- Benchmarking --------------------------------
def benchmark_all(vectors: np.ndarray, query_vectors: np.ndarray, top_k: int,
                  cfg: Dict[str, int]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Flat results are the exact reference; approximate recall is overlap@K."""
    rows = []
    details = {}
    exact, _, _ = build_faiss_index("Flat", vectors, cfg)
    _, exact_ids, _ = search_index(exact, query_vectors, top_k)
    exact_sets = [set(row[row >= 0].tolist()) for row in exact_ids]

    for kind in ("Flat", "IVF", "HNSW"):
        try:
            idx, build_ms, index_bytes = build_faiss_index(kind, vectors, cfg)
            if kind == "HNSW":
                idx.hnsw.efSearch = int(cfg["ef_search"])
            if kind == "IVF":
                idx.nprobe = min(int(cfg["nprobe"]), int(cfg["nlist"]))
            latencies, recalls = [], []
            all_ids = []
            for qi, qv in enumerate(query_vectors):
                t0 = time.perf_counter()
                _, ids = idx.search(qv.reshape(1, -1), top_k)
                latencies.append((time.perf_counter() - t0) * 1000)
                got = set(ids[0][ids[0] >= 0].tolist())
                denom = len(exact_sets[qi])
                recalls.append(len(got & exact_sets[qi]) / denom if denom else 1.0)
                all_ids.append(ids[0].tolist())
            rows.append({
                "Index": kind,
                "Recall@K": float(np.mean(recalls)) if recalls else 0.0,
                "Mean latency (ms)": float(np.mean(latencies)) if latencies else 0.0,
                "p95 latency (ms)": float(np.percentile(latencies, 95)) if latencies else 0.0,
                "Build time (ms)": build_ms,
                "Serialized index (MB)": index_bytes / (1024 * 1024),
                "Status": "OK",
            })
            details[kind] = {"recalls": recalls, "latencies": latencies, "ids": all_ids}
        except Exception as exc:
            rows.append({
                "Index": kind, "Recall@K": np.nan, "Mean latency (ms)": np.nan,
                "p95 latency (ms)": np.nan, "Build time (ms)": np.nan,
                "Serialized index (MB)": np.nan, "Status": str(exc),
            })
    return pd.DataFrame(rows), details


# ----------------------------- Session state -------------------------------
defaults = {
    "active_index": None, "chunks": [], "metadata": [], "embeddings": None,
    "processed_files": [], "messages": [],
    "active_index_name": "Flat", "chunk_size": 900, "chunk_overlap": 140,
    "benchmark_df": None, "benchmark_details": None, "benchmark_queries": [],
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ----------------------------- Sidebar -------------------------------------
with st.sidebar:
    st.markdown("## 🧠 DocuMind")
    st.caption("Vector Retrieval Research Lab")
    st.divider()

    st.markdown("### 1 · LLM service")
    st.caption("AI service is configured by the app owner. No personal API key is needed.")
    groq_model = st.selectbox(
        "Groq model",
        ["openai/gpt-oss-20b", "llama-3.3-70b-versatile",
         "llama-3.1-8b-instant", "openai/gpt-oss-120b"],
        index=0,
    )

    st.divider()
    st.markdown("### 2 · Document ingestion")
    uploads = st.file_uploader(
        "Upload PDF, TXT, MD or DOCX",
        type=["pdf", "txt", "md", "docx"],
        accept_multiple_files=True,
    )
    st.session_state.chunk_size = st.slider("Chunk size (characters)", 300, 1600, 900, 100)
    st.session_state.chunk_overlap = st.slider("Chunk overlap", 0, 400, 140, 20)

    st.divider()
    st.markdown("### 3 · Index configuration")
    index_choice = st.selectbox("Active index", ["Flat", "IVF", "HNSW"])
    nlist = st.slider("IVF · nlist (clusters)", 2, 64, 8)
    nprobe = st.slider("IVF · nprobe (clusters searched)", 1, 64, 3)
    hnsw_m = st.slider("HNSW · M (connections)", 8, 48, 16, 4)
    ef_construction = st.slider("HNSW · efConstruction", 20, 300, 100, 10)
    ef_search = st.slider("HNSW · efSearch", 10, 300, 64, 10)
    top_k = st.slider("Retrieved chunks (Top-K)", 1, 10, 4)

    cfg = {
        "nlist": nlist, "nprobe": nprobe, "hnsw_m": hnsw_m,
        "ef_construction": ef_construction, "ef_search": ef_search,
    }
    build_clicked = st.button("⚡ Build selected index", type="primary",
                              use_container_width=True, disabled=not uploads)
    if build_clicked:
        try:
            with st.spinner("Extracting text, embedding chunks and building index…"):
                chunks, metadata = extract_documents(uploads)
                vectors = embed_texts(chunks)
                index, build_ms, index_bytes = build_faiss_index(index_choice, vectors, cfg)
                st.session_state.chunks = chunks
                st.session_state.metadata = metadata
                st.session_state.embeddings = vectors
                st.session_state.active_index = index
                st.session_state.active_index_name = index_choice
                st.session_state.processed_files = [f.name for f in uploads]
                st.session_state.messages = []
                st.session_state.active_build_ms = build_ms
                st.session_state.active_index_bytes = index_bytes
                st.session_state.benchmark_df = None
            st.success(f"{index_choice} index ready · {len(chunks)} chunks")
        except Exception as exc:
            st.error(str(exc))

    if st.session_state.active_index is not None:
        st.success(f"{st.session_state.active_index_name} index ready")
        st.caption(f"{len(st.session_state.chunks):,} chunks · {len(st.session_state.processed_files)} documents")
        if st.button("Clear documents and index", use_container_width=True):
            for k, v in {
                "active_index": None, "chunks": [], "metadata": [], "embeddings": None,
                "processed_files": [], "messages": [], "benchmark_df": None,
                "benchmark_details": None,
            }.items():
                st.session_state[k] = v
            st.rerun()


# ----------------------------- Main UI -------------------------------------
st.markdown("""
<div class="hero">
  <div class="eyebrow">RETRIEVAL-AUGMENTED GENERATION · EXPERIMENTAL WORKBENCH</div>
  <h1>DocuMind Research Lab</h1>
  <p>Build vector indexes, ask questions over documents, and compare retrieval quality, latency and index size.</p>
</div>
""", unsafe_allow_html=True)

tab_chat, tab_bench, tab_guide = st.tabs(["💬 Document Chat", "📊 Benchmark Lab", "📘 Methodology"])

with tab_chat:
    if st.session_state.active_index is None:
        st.info("Upload one or more documents in the sidebar, choose an index, then click **Build selected index**.")
        c1, c2, c3 = st.columns(3)
        c1.metric("Index strategies", "3", "Flat · IVF · HNSW")
        c2.metric("Evaluation goals", "3", "Recall · Latency · Memory")
        c3.metric("Pipeline", "RAG", "Retrieve → Generate")
        st.markdown("#### Workflow")
        st.write("**Upload → Extract → Chunk → Embed → Index → Retrieve → Groq answer**")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Active index", st.session_state.active_index_name)
        m2.metric("Indexed chunks", f"{len(st.session_state.chunks):,}")
        m3.metric("Build time", f"{st.session_state.active_build_ms:.1f} ms")
        m4.metric("Serialized size", f"{st.session_state.active_index_bytes / 1048576:.2f} MB")

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("sources"):
                    with st.expander("Retrieved evidence"):
                        for src in msg["sources"]:
                            page = f" · page {src['page']}" if src.get("page") else ""
                            st.markdown(f"**{src['source']}{page} · chunk {src['chunk']} · score {src['score']:.3f}**")
                            st.write(src["text"])

        question = st.chat_input("Ask a question about your uploaded documents…")
        if question:
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                try:
                    start = time.perf_counter()
                    retrieved = retrieve(question, top_k)
                    retrieval_ms = (time.perf_counter() - start) * 1000
                    answer = answer_question(question, retrieved, groq_model, st.session_state.messages[:-1])
                    st.markdown(answer)
                    st.caption(f"Retrieval only: {retrieval_ms:.2f} ms · index: {st.session_state.active_index_name}")
                    with st.expander("Retrieved evidence"):
                        for src in retrieved:
                            page = f" · page {src['page']}" if src.get("page") else ""
                            st.markdown(f"**{src['source']}{page} · chunk {src['chunk']} · score {src['score']:.3f}**")
                            st.write(src["text"])
                    st.session_state.messages.append({
                        "role": "assistant", "content": answer, "sources": retrieved
                    })
                except Exception as exc:
                    st.error(f"Could not answer: {exc}")

with tab_bench:
    st.markdown("### Compare Flat, IVF and HNSW on the same workload")
    st.caption("Flat search supplies the exact-neighbour reference. Approximate recall is measured as overlap with Flat's top-K results.")
    if st.session_state.embeddings is None:
        st.info("Build an index from the sidebar first. The benchmark reuses the same embeddings and chunks.")
    else:
        default_q = "What are the main concepts discussed in this document?\nSummarize the key points.\nWhat evidence supports the main conclusion?"
        query_text = st.text_area(
            "Benchmark queries (one question per line)",
            value=default_q, height=130,
            help="Use representative questions whose relevant passages are known or can be inspected.",
        )
        b_topk = st.slider("Benchmark Top-K", 1, 10, 5, key="benchmark_topk")
        if st.button("▶ Run benchmark", type="primary"):
            queries = [q.strip() for q in query_text.splitlines() if q.strip()]
            if not queries:
                st.warning("Enter at least one benchmark question.")
            else:
                try:
                    with st.spinner("Embedding benchmark queries and testing all index strategies…"):
                        qvecs = embed_texts(queries)
                        df, details = benchmark_all(st.session_state.embeddings, qvecs, b_topk, cfg)
                        st.session_state.benchmark_df = df
                        st.session_state.benchmark_details = details
                        st.session_state.benchmark_queries = queries
                except Exception as exc:
                    st.error(f"Benchmark failed: {exc}")

        if st.session_state.benchmark_df is not None:
            df = st.session_state.benchmark_df
            st.markdown("#### Benchmark results")
            st.dataframe(
                df.style.format({
                    "Recall@K": "{:.3f}", "Mean latency (ms)": "{:.3f}",
                    "p95 latency (ms)": "{:.3f}", "Build time (ms)": "{:.1f}",
                    "Serialized index (MB)": "{:.3f}",
                }, na_rep="—"),
                use_container_width=True, hide_index=True
            )
            valid = df[df["Status"] == "OK"].set_index("Index")
            if not valid.empty:
                left, right = st.columns(2)
                with left:
                    st.markdown("**Mean retrieval latency (ms)**")
                    st.bar_chart(valid[["Mean latency (ms)"]])
                with right:
                    st.markdown("**Recall@K vs Flat reference**")
                    st.bar_chart(valid[["Recall@K"]])
                st.markdown("**Serialized index size (MB)**")
                st.bar_chart(valid[["Serialized index (MB)"]])
                st.download_button(
                    "⬇ Download benchmark CSV",
                    df.to_csv(index=False).encode("utf-8"),
                    file_name="documind_benchmark_results.csv",
                    mime="text/csv",
                )
            st.warning(
                "Interpretation note: Recall@K here measures overlap with Flat's exact top-K neighbours, "
                "not human-labelled semantic relevance. For a stronger research evaluation, create a "
                "labelled query set with known relevant chunks and report that Recall@K separately. "
                "Latency is measured locally in this running app; hosting hardware affects results."
            )

with tab_guide:
    st.markdown("### What each index does")
    a, b, c = st.columns(3)
    with a:
        st.markdown("#### Flat")
        st.write("Compares the query with every stored vector. Exact nearest-neighbour baseline; search work grows with collection size.")
    with b:
        st.markdown("#### IVF")
        st.write("Clusters vectors into `nlist` partitions and searches selected partitions. `nprobe` controls how many clusters are searched.")
    with c:
        st.markdown("#### HNSW")
        st.write("Navigates a proximity graph. `M` controls graph connectivity; `efConstruction` affects build quality; `efSearch` controls query effort.")
    st.divider()
    st.markdown("### Metrics used")
    st.write("""
    - **Recall@K (index agreement):** fraction of Flat's exact top-K neighbours also found by the tested index.
    - **Mean / p95 latency:** time spent executing vector search for benchmark queries; excludes LLM generation.
    - **Build time:** time to construct the index after embeddings already exist.
    - **Serialized index size:** FAISS serialized index bytes, used as a reproducible proxy for index memory footprint.
    """)
    st.info("All methods use the same normalized Sentence Transformer embeddings and inner-product similarity, making the comparison more controlled.")

st.markdown("---")
st.caption("DocuMind Research Lab · Flat / IVF / HNSW · Retrieval metrics are local measurements, not pre-filled sample results.")
