import hashlib
import io
import os
import re
from typing import Dict, List, Tuple

import faiss
import numpy as np
import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer


# ---------------------------------------------------------------------
# App configuration
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="DocuMind AI | Chat with your PDFs",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
MAX_PDF_MB = 25


# ---------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --ink: #172033;
        --muted: #718096;
        --purple: #7657F6;
        --cyan: #16C6D9;
        --surface: #FFFFFF;
    }
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background:
          radial-gradient(circle at 8% 5%, rgba(118,87,246,.12), transparent 27%),
          radial-gradient(circle at 95% 12%, rgba(22,198,217,.10), transparent 24%),
          #F6F8FC;
    }
    [data-testid="stHeader"] { background: rgba(246,248,252,.75); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #171B35 0%, #24264B 55%, #202A48 100%);
        border-right: 1px solid rgba(255,255,255,.08);
    }
    [data-testid="stSidebar"] * { color: #F5F6FF; }
    [data-testid="stSidebar"] .stCaption { color: #B9C1E0 !important; }
    [data-testid="stSidebar"] input {
        background: rgba(255,255,255,.10) !important;
        color: white !important;
        border: 1px solid rgba(255,255,255,.18) !important;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background: rgba(255,255,255,.10);
        border-color: rgba(255,255,255,.18);
    }
    .hero {
        padding: 1.55rem 1.7rem;
        border-radius: 24px;
        color: white;
        background: linear-gradient(115deg, #5D4AE8 0%, #7657F6 48%, #17BFD2 100%);
        box-shadow: 0 18px 45px rgba(91,83,210,.20);
        position: relative;
        overflow: hidden;
        animation: riseIn .65s ease-out both;
    }
    .hero:after {
        content: "";
        position: absolute;
        width: 240px; height: 240px;
        border: 1px solid rgba(255,255,255,.18);
        border-radius: 50%;
        right: -65px; top: -130px;
        box-shadow: 0 0 0 28px rgba(255,255,255,.045),
                    0 0 0 58px rgba(255,255,255,.035);
    }
    .hero h1 {
        font-family: 'Space Grotesk', sans-serif;
        font-size: clamp(1.8rem, 4vw, 2.7rem);
        line-height: 1.08;
        margin: 0 0 .55rem 0;
        letter-spacing: -.04em;
    }
    .hero p { color: rgba(255,255,255,.88); margin: 0; font-size: 1rem; }
    .eyebrow {
        display: inline-block;
        font-size: .72rem;
        font-weight: 800;
        letter-spacing: .12em;
        text-transform: uppercase;
        padding: .35rem .65rem;
        border-radius: 999px;
        background: rgba(255,255,255,.16);
        margin-bottom: .8rem;
    }
    .metric-card {
        background: rgba(255,255,255,.88);
        border: 1px solid #E8ECF5;
        border-radius: 17px;
        padding: 1rem 1.1rem;
        box-shadow: 0 8px 24px rgba(28,39,75,.045);
        min-height: 94px;
        animation: riseIn .7s ease-out both;
    }
    .metric-label { color: #7B849B; font-size: .78rem; font-weight: 700; }
    .metric-value { color: #202944; font-size: 1.35rem; font-weight: 800; margin-top: .2rem; }
    .section-title {
        font-family: 'Space Grotesk', sans-serif;
        color: #202944; font-size: 1.12rem; font-weight: 700;
        margin: .35rem 0 .65rem 0;
    }
    .hint-card {
        background: white; border: 1px solid #E8ECF5; border-radius: 18px;
        padding: 1.15rem; box-shadow: 0 8px 24px rgba(28,39,75,.04);
    }
    .hint-card strong { color: #252D49; }
    .hint-card p { color: #778198; margin: .35rem 0 0 0; font-size: .9rem; }
    .stButton > button, .stDownloadButton > button {
        border-radius: 12px; border: 0; font-weight: 700;
        transition: transform .18s ease, box-shadow .18s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        transform: translateY(-2px); box-shadow: 0 8px 18px rgba(90,80,200,.15);
    }
    [data-testid="stChatMessage"] {
        background: rgba(255,255,255,.88);
        border: 1px solid #E9EDF5;
        border-radius: 16px;
        padding: .7rem .9rem;
        animation: riseIn .25s ease-out both;
    }
    div[data-testid="stFileUploader"] {
        background: rgba(255,255,255,.72);
        border: 1px dashed #B8BCEB;
        border-radius: 16px;
        padding: .6rem;
    }
    @keyframes riseIn {
        from { opacity: 0; transform: translateY(12px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @media (max-width: 700px) {
        .hero { padding: 1.25rem; border-radius: 18px; }
        .hero p { font-size: .9rem; }
        .metric-card { min-height: 80px; padding: .8rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Cached open-source embedding model and tokenizer
# ---------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the open-source embedding model...")
def load_embedding_components():
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")
    tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_NAME)
    return embedding_model, tokenizer


def split_into_token_chunks(
    text: str,
    tokenizer,
    chunk_size: int = 220,
    overlap: int = 40,
) -> List[str]:
    """Split text into token-aware overlapping chunks."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if not token_ids:
        return []

    chunks = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(token_ids), step):
        piece_ids = token_ids[start : start + chunk_size]
        if not piece_ids:
            break
        piece = tokenizer.decode(piece_ids, skip_special_tokens=True).strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(token_ids):
            break
    return chunks


def extract_pdf_pages(pdf_bytes: bytes) -> List[Tuple[int, str]]:
    """Return (1-based page number, extracted text) for each non-empty page."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        page_text = page_text.strip()
        if page_text:
            pages.append((page_number, page_text))
    return pages


def build_vector_store(pdf_bytes: bytes, chunk_size: int, overlap: int):
    embedding_model, tokenizer = load_embedding_components()
    pages = extract_pdf_pages(pdf_bytes)

    chunks: List[str] = []
    metadata: List[Dict] = []
    for page_number, page_text in pages:
        page_chunks = split_into_token_chunks(
            page_text, tokenizer, chunk_size=chunk_size, overlap=overlap
        )
        for chunk_number, chunk in enumerate(page_chunks, start=1):
            chunks.append(chunk)
            metadata.append(
                {"page": page_number, "chunk": chunk_number}
            )

    if not chunks:
        raise ValueError(
            "No selectable text was found. This PDF may contain scanned images. "
            "Please upload a text-based PDF."
        )

    vectors = embedding_model.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index, chunks, metadata, len(pages)


def retrieve_chunks(question: str, index, chunks, metadata, top_k: int):
    embedding_model, _ = load_embedding_components()
    query_vector = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    scores, indices = index.search(query_vector, min(top_k, len(chunks)))
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        results.append(
            {
                "text": chunks[int(idx)],
                "page": metadata[int(idx)]["page"],
                "chunk": metadata[int(idx)]["chunk"],
                "score": float(score),
            }
        )
    return results


def get_default_api_key() -> str:
    """Read an optional server-side key from Streamlit secrets or environment."""
    try:
        secret_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        secret_key = ""
    return secret_key or os.getenv("GROQ_API_KEY", "")


def generate_answer(
    question: str,
    retrieved: List[Dict],
    history: List[Dict],
    api_key: str,
    model_name: str,
    temperature: float,
) -> str:
    client = Groq(api_key=api_key)

    context_blocks = []
    for item in retrieved:
        context_blocks.append(
            f"[Source: page {item['page']}]\n{item['text']}"
        )
    context = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "You are DocuMind, a careful PDF question-answering assistant. "
        "Answer the user's question using the supplied document context. "
        "Do not invent facts or pretend the document says something it does not. "
        "If the answer is not present in the context, clearly say that you could "
        "not find it in the uploaded document. You may explain or summarize the "
        "provided information, but distinguish document facts from general "
        "background knowledge. Refer to source page numbers when useful."
    )

    messages = [{"role": "system", "content": system_prompt}]
    # Keep a small amount of prior conversation for follow-up questions.
    for message in history[-6:]:
        if message.get("role") in ("user", "assistant"):
            messages.append(
                {"role": message["role"], "content": message["content"]}
            )

    messages.append(
        {
            "role": "user",
            "content": (
                f"DOCUMENT CONTEXT:\n{context}\n\n"
                f"USER QUESTION:\n{question}\n\n"
                "Give a clear, useful answer. If the context is insufficient, "
                "say so rather than guessing."
            ),
        }
    )

    completion = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=temperature,
        max_completion_tokens=1800,
    )
    return completion.choices[0].message.content or "The model returned an empty response."


# ---------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------
for key, initial_value in {
    "messages": [],
    "faiss_index": None,
    "chunks": [],
    "metadata": [],
    "document_hash": None,
    "document_name": None,
    "page_count": 0,
}.items():
    if key not in st.session_state:
        st.session_state[key] = initial_value


# ---------------------------------------------------------------------
# Sidebar settings
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ✦ DocuMind AI")
    st.caption("Your private document intelligence workspace")
    st.markdown("---")

    st.markdown("### 🔐 Groq connection")
    default_key = get_default_api_key()
    user_api_key = st.text_input(
        "Groq API key",
        value="",
        type="password",
        placeholder="Paste your own key if needed",
        help="Your manually entered key takes priority over the server-side key.",
    )
    api_key = user_api_key.strip() or default_key
    if api_key:
        st.success("API key available")
    else:
        st.warning("Add a Groq API key to start chatting.")

    model_name = st.text_input(
        "Model ID",
        value=DEFAULT_GROQ_MODEL,
        help="Choose a model ID currently enabled for your Groq account.",
    ).strip()

    st.markdown("---")
    st.markdown("### ⚙️ Retrieval settings")
    chunk_size = st.slider("Chunk size (tokens)", 100, 450, 220, 10)
    overlap = st.slider("Chunk overlap (tokens)", 0, 100, 40, 5)
    top_k = st.slider("Relevant chunks to retrieve", 1, 8, 4)
    temperature = st.slider("Answer creativity", 0.0, 1.0, 0.2, 0.1)

    st.markdown("---")
    st.markdown("### 🧠 Open-source components")
    st.caption("Embeddings: all-MiniLM-L6-v2")
    st.caption("Vector search: FAISS CPU")
    st.caption("Inference: Groq-hosted open-weight LLM")
    st.markdown("---")
    if st.button("🗑️ Clear chat history", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    if st.button("↻ Reset document", use_container_width=True):
        st.session_state.faiss_index = None
        st.session_state.chunks = []
        st.session_state.metadata = []
        st.session_state.document_hash = None
        st.session_state.document_name = None
        st.session_state.page_count = 0
        st.session_state.messages = []
        st.rerun()
    st.caption("Tip: Never share your API key or commit it to GitHub.")


# ---------------------------------------------------------------------
# Main interface
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">RAG-powered document assistant</div>
      <h1>Understand your documents.<br>Ask anything.</h1>
      <p>Upload a PDF, retrieve the right context, and get grounded answers in seconds.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.write("")

metric1, metric2, metric3 = st.columns(3)
with metric1:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">DOCUMENT</div>'
        f'<div class="metric-value">{ "Ready" if st.session_state.faiss_index is not None else "Not uploaded" }</div></div>',
        unsafe_allow_html=True,
    )
with metric2:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">TEXT CHUNKS</div>'
        f'<div class="metric-value">{len(st.session_state.chunks):,}</div></div>',
        unsafe_allow_html=True,
    )
with metric3:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">PDF PAGES</div>'
        f'<div class="metric-value">{st.session_state.page_count:,}</div></div>',
        unsafe_allow_html=True,
    )

st.write("")
left, right = st.columns([1.08, 1.92], gap="large")

with left:
    st.markdown('<div class="section-title">📄 Add your document</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        accept_multiple_files=False,
        help=f"Maximum recommended size: {MAX_PDF_MB} MB.",
    )
    if uploaded_file is not None:
        pdf_bytes = uploaded_file.getvalue()
        if len(pdf_bytes) > MAX_PDF_MB * 1024 * 1024:
            st.error(f"Please upload a PDF smaller than {MAX_PDF_MB} MB.")
        else:
            current_hash = hashlib.sha256(pdf_bytes).hexdigest()
            if current_hash != st.session_state.document_hash:
                st.info(f"Selected: **{uploaded_file.name}**")
                if st.button("✨ Process PDF and create vector index", type="primary", use_container_width=True):
                    try:
                        if overlap >= chunk_size:
                            st.error("Chunk overlap must be smaller than chunk size.")
                        else:
                            with st.spinner("Extracting text, tokenizing, embedding and indexing..."):
                                index, chunks, metadata, page_count = build_vector_store(
                                    pdf_bytes, chunk_size, overlap
                                )
                            st.session_state.faiss_index = index
                            st.session_state.chunks = chunks
                            st.session_state.metadata = metadata
                            st.session_state.document_hash = current_hash
                            st.session_state.document_name = uploaded_file.name
                            st.session_state.page_count = page_count
                            st.session_state.messages = []
                            st.success(f"Your PDF is ready! Indexed {len(chunks)} chunks.")
                            st.rerun()
                    except Exception as exc:
                        st.error(f"Could not process this PDF: {exc}")
            else:
                st.success(f"Indexed document: {st.session_state.document_name}")
    else:
        st.markdown(
            """
            <div class="hint-card">
              <strong>How it works</strong>
              <p>1. Upload a text-based PDF.</p>
              <p>2. DocuMind extracts and chunks the text.</p>
              <p>3. Embeddings are stored in a FAISS index.</p>
              <p>4. Ask questions and see the source pages.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if st.session_state.faiss_index is not None:
        st.success(f"Active document: {st.session_state.document_name}")
        st.caption(f"{len(st.session_state.chunks)} chunks · {st.session_state.page_count} pages")


with right:
    st.markdown('<div class="section-title">💬 Chat with your PDF</div>', unsafe_allow_html=True)

    if st.session_state.faiss_index is None:
        st.markdown(
            """
            <div class="hint-card">
              <strong>Your document chat will appear here.</strong>
              <p>Upload and process a PDF to begin. Try asking for summaries, definitions,
              important points, comparisons, or explanations from the document.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("📌 View retrieved sources"):
                    for source in message["sources"]:
                        st.markdown(
                            f"**Page {source['page']}** · Similarity: "
                            f"{source['score']:.3f}\n\n{source['text']}"
                        )

    if st.session_state.faiss_index is not None:
        prompt = st.chat_input("Ask a question about your PDF...")
        if prompt:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                if not api_key:
                    answer = "Please add your Groq API key in the sidebar before asking questions."
                    st.warning(answer)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer}
                    )
                elif not model_name:
                    answer = "Please enter a Groq model ID in the sidebar."
                    st.warning(answer)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer}
                    )
                else:
                    try:
                        with st.spinner("Searching your document and generating an answer..."):
                            retrieved = retrieve_chunks(
                                prompt,
                                st.session_state.faiss_index,
                                st.session_state.chunks,
                                st.session_state.metadata,
                                top_k,
                            )
                            # Exclude the just-added user turn from history because
                            # the current question is appended separately with context.
                            history = st.session_state.messages[:-1]
                            answer = generate_answer(
                                prompt,
                                retrieved,
                                history,
                                api_key,
                                model_name,
                                temperature,
                            )
                        st.markdown(answer)
                        with st.expander("📌 View retrieved sources"):
                            for source in retrieved:
                                st.markdown(
                                    f"**Page {source['page']}** · Similarity: "
                                    f"{source['score']:.3f}\n\n{source['text']}"
                                )
                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": answer,
                                "sources": retrieved,
                            }
                        )
                    except Exception as exc:
                        error_message = (
                            f"Groq or retrieval error: {exc}\n\n"
                            "Check that your API key is valid and the model ID is "
                            "currently supported by your Groq account."
                        )
                        st.error(error_message)
                        st.session_state.messages.append(
                            {"role": "assistant", "content": error_message}
                        )

st.markdown("---")
st.caption(
    "DocuMind AI · Built with Streamlit, Sentence Transformers, FAISS and Groq. "
    "Uploaded documents and the FAISS index are held in the app session memory."
)
