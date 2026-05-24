# ══════════════════════════════════════════════════════════════════════════
#  RAG Web Application  |  Powered by LangChain + OpenAI + ChromaDB
#  Run in Colab:  !streamlit run app.py &  (+ localtunnel for public URL)
# ══════════════════════════════════════════════════════════════════════════

# ── STEP 2: Import libraries ──────────────────────────────────────────────
import os
import time
import tempfile
import streamlit as st

from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.schema import Document

# ── Page Configuration ────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Assistant",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ── Custom CSS — GitHub-dark aesthetic with blue accents ──────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

    :root {
        --bg: #0d1117;
        --surface: #161b22;
        --border: #30363d;
        --accent: #58a6ff;
        --accent2: #3fb950;
        --danger: #f85149;
        --text: #e6edf3;
        --muted: #8b949e;
        --font-body: 'DM Sans', sans-serif;
        --font-mono: 'Space Mono', monospace;
    }

    html, body, [class*="css"] {
        font-family: var(--font-body);
        background-color: var(--bg);
        color: var(--text);
    }

    /* ── Header ── */
    .app-header {
        background: linear-gradient(135deg, #1a2332 0%, #0d1117 100%);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 28px 32px;
        margin-bottom: 24px;
    }
    .app-header h1 {
        font-family: var(--font-mono);
        font-size: 1.8rem;
        color: var(--accent);
        margin: 0 0 6px 0;
        letter-spacing: -0.5px;
    }
    .app-header p {
        color: var(--muted);
        font-size: 0.9rem;
        margin: 0;
    }

    /* ── Answer box ── */
    .answer-box {
        background: linear-gradient(135deg, #0d2136 0%, #0d1117 100%);
        border: 1px solid var(--accent);
        border-left: 4px solid var(--accent);
        border-radius: 10px;
        padding: 20px 24px;
        margin-top: 16px;
        font-size: 1rem;
        line-height: 1.7;
        color: var(--text);
    }
    .answer-label {
        font-family: var(--font-mono);
        font-size: 0.7rem;
        color: var(--accent2);
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 8px;
    }
    .section-label {
        font-family: var(--font-mono);
        font-size: 0.72rem;
        color: var(--accent);
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 12px;
    }
    .badge-success {
        background: #0d2e1a;
        border: 1px solid var(--accent2);
        color: var(--accent2);
        border-radius: 6px;
        padding: 4px 12px;
        font-size: 0.82rem;
        font-family: var(--font-mono);
    }
    .badge-warn {
        background: #2d1e00;
        border: 1px solid #e3b341;
        color: #e3b341;
        border-radius: 6px;
        padding: 4px 12px;
        font-size: 0.82rem;
        font-family: var(--font-mono);
    }

    /* ── Input + Button overrides ── */
    .stTextInput > div > div > input {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 8px;
        color: var(--text);
        font-family: var(--font-body);
        padding: 10px 14px;
        font-size: 0.95rem;
    }
    .stTextInput > div > div > input:focus {
        border-color: var(--accent);
        box-shadow: 0 0 0 2px rgba(88, 166, 255, 0.15);
    }
    .stButton > button {
        background: var(--accent);
        color: #0d1117;
        font-family: var(--font-mono);
        font-weight: 700;
        font-size: 0.85rem;
        letter-spacing: 0.5px;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        width: 100%;
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        background: #79c0ff;
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(88, 166, 255, 0.3);
    }
    .stFileUploader {
        background: var(--surface);
        border: 1px dashed var(--border);
        border-radius: 10px;
        padding: 8px;
    }
    #MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════
# ── STEP 3 & 4: Document loading + smart chunking ─────────────────────────
# ══════════════════════════════════════════════════════════════════════════

def load_documents(file_path: str, source_name: str = "document") -> list[Document]:
    """
    Load a plain-text file and enrich each Document with metadata.
    Metadata includes: source filename, file path, word count, char count.
    """
    try:
        loader    = TextLoader(file_path, encoding="utf-8")
        documents = loader.load()

        for i, doc in enumerate(documents):
            doc.metadata.update({
                "source":     source_name,
                "file_path":  file_path,
                "doc_index":  i,
                "char_count": len(doc.page_content),
                "word_count": len(doc.page_content.split()),
            })
        return documents

    except Exception as e:
        raise RuntimeError(f"Failed to load document: {e}")


def chunk_documents(documents: list[Document]) -> list[Document]:
    """
    Split documents using RecursiveCharacterTextSplitter.

    Enhancement over base code:
      - chunk_overlap=80 preserves context at chunk boundaries
      - Recursive splitting: paragraph → sentence → word → character
      - Each chunk tagged with its index + total (for attribution)
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=80,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i
        chunk.metadata["chunk_total"] = len(chunks)

    return chunks


# ══════════════════════════════════════════════════════════════════════════
# ── STEP 5: Embeddings + Persistent Vector Store ──────────────────────────
# ══════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def build_vector_store(
    file_path:   str,
    source_name: str,
    persist_dir: str = "./chroma_db",
):
    """
    Build a ChromaDB vector store from the given file.

    Enhancements:
      - Uses text-embedding-3-small (1536-dim, cost-efficient)
      - Persists to disk: re-running skips re-embedding
      - MMR retrieval for diverse, non-redundant results
      - Returns (retriever, chunk_count, source_name)
    """
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set.")

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=api_key,
    )

    docs   = load_documents(file_path, source_name)
    chunks = chunk_documents(docs)

    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name="rag_collection",
    )
    vectordb.persist()  # Save embeddings to disk for reuse

    retriever = vectordb.as_retriever(
        search_type="mmr",           # Maximal Marginal Relevance
        search_kwargs={"k": 4},      # Top-4 relevant chunks
    )
    return retriever, len(chunks), source_name


# ══════════════════════════════════════════════════════════════════════════
# ── STEP 6: RAG Chain ─────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════

def build_rag_chain(retriever):
    """
    Build a RetrievalQA chain.

    Enhancements over base code:
      - gpt-4o-mini: faster + cheaper than gpt-3.5-turbo with better quality
      - temperature=0: deterministic, factual answers (no hallucination drift)
      - return_source_documents=True: enables source attribution in the UI
    """
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        openai_api_key=os.environ["OPENAI_API_KEY"],
        max_tokens=600,
    )

    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        verbose=False,
    )


def query_rag(qa_chain, question: str) -> dict:
    """Run a RAG query. Returns {answer, sources, error}."""
    try:
        result = qa_chain.invoke({"query": question})
        return {
            "answer":  result["result"],
            "sources": result.get("source_documents", []),
            "error":   None,
        }
    except Exception as e:
        return {"answer": None, "sources": [], "error": str(e)}


# ══════════════════════════════════════════════════════════════════════════
# ── STEP 7: Streamlit UI ──────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════

# ── Sidebar ───────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    st.markdown("---")

    st.markdown("**🔑 OpenAI API Key**")
    api_key_input = st.text_input(
        label="API Key",
        value=os.environ.get("OPENAI_API_KEY", ""),
        type="password",
        placeholder="sk-...",
        label_visibility="collapsed",
        help="Get yours at platform.openai.com",
    )
    if api_key_input:
        os.environ["OPENAI_API_KEY"] = api_key_input

    st.markdown("---")
    st.markdown("**🧠 Model Stack**")
    st.markdown("""
- **LLM**: `gpt-4o-mini`
- **Embeddings**: `text-embedding-3-small`
- **Vector DB**: ChromaDB (persistent)
- **Retrieval**: MMR, top-4 chunks
- **Chunks**: 400 chars / 80 overlap
    """)

    st.markdown("---")
    st.markdown("**📖 What is RAG?**")
    st.caption(
        "Retrieval-Augmented Generation. Your document is chunked, "
        "embedded into a vector database, and retrieved at query time "
        "to ground the LLM's answer in your data — reducing hallucination."
    )


# ── Main Area ─────────────────────────────────────────────────────────────
st.markdown("""
<div class='app-header'>
    <h1>🤖 RAG Assistant</h1>
    <p>Upload a document · Ask anything · Get grounded, cited answers</p>
</div>
""", unsafe_allow_html=True)

# Session state
if "retriever" not in st.session_state:
    st.session_state.retriever   = None
    st.session_state.qa_chain    = None
    st.session_state.chunk_count = 0
    st.session_state.source_name = ""
    st.session_state.history     = []


# ── Section 1: Document source ─────────────────────────────────────────────
st.markdown("<div class='section-label'>📂 Document Source</div>", unsafe_allow_html=True)

source_mode = st.radio(
    "Source",
    options=["Use default data.txt", "Upload my own .txt file"],
    horizontal=True,
    label_visibility="collapsed",
)

uploaded_file = None
file_path     = None
source_name   = "data.txt"

if source_mode == "Upload my own .txt file":
    uploaded_file = st.file_uploader(
        "Upload a .txt file",
        type=["txt"],
        help="Plain text files only (.txt). Max recommended: 1 MB.",
    )
    if uploaded_file:
        source_name = uploaded_file.name

st.markdown("")

# Build button + status
build_col, status_col = st.columns([1, 2])

with build_col:
    build_clicked = st.button("⚡ Build Index", use_container_width=True)

with status_col:
    if st.session_state.retriever:
        st.markdown(
            f"<span class='badge-success'>✓ Ready · {st.session_state.chunk_count} chunks · {st.session_state.source_name}</span>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<span class='badge-warn'>○ Not indexed yet</span>",
            unsafe_allow_html=True,
        )

# ── Build Index Logic ──────────────────────────────────────────────────────
if build_clicked:
    # Guard: API key
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key or not api_key.startswith("sk-"):
        st.error("❌ Valid OpenAI API key required. Enter it in the sidebar.")
        st.stop()

    # Resolve file path
    if source_mode == "Use default data.txt":
        if not os.path.exists("data.txt"):
            st.error("❌ data.txt not found. Create it or switch to file upload.")
            st.stop()
        file_path   = "data.txt"
        source_name = "data.txt"
    else:
        if not uploaded_file:
            st.warning("⚠️ Please upload a .txt file first.")
            st.stop()
        # Write upload to temp file
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".txt")
        tmp.write(uploaded_file.read())
        tmp.close()
        file_path   = tmp.name
        source_name = uploaded_file.name

    # Build with spinner
    with st.spinner("🔄 Chunking · Embedding · Indexing… (~10-30s)"):
        try:
            build_vector_store.clear()   # Evict cache for fresh file
            retriever, chunk_count, src = build_vector_store(file_path, source_name)
            qa_chain = build_rag_chain(retriever)

            st.session_state.retriever   = retriever
            st.session_state.qa_chain    = qa_chain
            st.session_state.chunk_count = chunk_count
            st.session_state.source_name = source_name
            st.session_state.history     = []

            st.success(f"✅ Index built! {chunk_count} chunks indexed from `{source_name}`")
            st.rerun()

        except Exception as e:
            st.error(f"❌ Build failed: {e}")
            st.stop()

st.markdown("---")


# ── Section 2: Ask a Question ─────────────────────────────────────────────
st.markdown("<div class='section-label'>💬 Ask a Question</div>", unsafe_allow_html=True)

if not st.session_state.retriever:
    st.info("👆 Build an index first using the section above.")
    st.stop()

# Query input row
query_col, btn_col = st.columns([4, 1])

with query_col:
    user_query = st.text_input(
        label="Query",
        placeholder="e.g. What is Flutter used for? How does RAG work?",
        label_visibility="collapsed",
        key="query_input",
    )
with btn_col:
    ask_clicked = st.button("Ask →", use_container_width=True)

# Example queries
st.markdown("**Try an example:**")
ex_cols   = st.columns(3)
examples  = [
    "What is Flutter used for?",
    "How does RAG reduce hallucination?",
    "What is ChromaDB?",
]
for i, ex in enumerate(examples):
    if ex_cols[i].button(ex, key=f"ex_{i}", use_container_width=True):
        user_query  = ex
        ask_clicked = True


# ── Query execution ────────────────────────────────────────────────────────
if ask_clicked and user_query.strip():
    with st.spinner("🤔 Retrieving context · Generating answer…"):
        start  = time.time()
        result = query_rag(st.session_state.qa_chain, user_query.strip())
        elapsed = round(time.time() - start, 2)

    if result["error"]:
        st.error(f"❌ {result['error']}")
    else:
        # Answer
        st.markdown("<div class='answer-label'>✦ Answer</div>", unsafe_allow_html=True)
        st.markdown(
            f"<div class='answer-box'>{result['answer']}</div>",
            unsafe_allow_html=True,
        )

        # Metrics row
        m1, m2, m3 = st.columns(3)
        m1.caption(f"⏱ {elapsed}s")
        m2.caption(f"📦 {len(result['sources'])} chunks retrieved")
        m3.caption(f"📄 {st.session_state.source_name}")

        # Source chunks expander
        if result["sources"]:
            with st.expander("📚 View retrieved source chunks", expanded=False):
                for i, doc in enumerate(result["sources"]):
                    idx   = doc.metadata.get("chunk_index", "?") + 1
                    total = doc.metadata.get("chunk_total", "?")
                    src   = doc.metadata.get("source", "—")
                    st.markdown(f"**Chunk {i+1}** · `{src}` · chunk {idx}/{total}")
                    st.text_area(
                        label=f"chunk_{i}",
                        value=doc.page_content,
                        height=100,
                        disabled=True,
                        label_visibility="collapsed",
                    )

        # Save to session history
        st.session_state.history.append({
            "q": user_query,
            "a": result["answer"],
            "t": elapsed,
        })

elif ask_clicked:
    st.warning("⚠️ Please type a question before clicking Ask.")


# ── Session history ────────────────────────────────────────────────────────
if len(st.session_state.history) > 1:
    st.markdown("---")
    st.markdown("<div class='section-label'>🕓 Session History</div>", unsafe_allow_html=True)
    for item in reversed(st.session_state.history[:-1]):
        with st.expander(f"Q: {item['q']}  ({item['t']}s)", expanded=False):
            st.markdown(item["a"])
