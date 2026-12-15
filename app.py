import os
import re
import tempfile
import streamlit as st
import numpy as np
import faiss

from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

/* Main page */
.stApp {
    background-color: #F7F9FD;
    color: #202944;
}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Main text */
h1, h2, h3, h4, p, label {
    color: #202944 !important;
}

/* Hero section */
.hero {
    background: linear-gradient(135deg, #4F46E5, #06B6D4);
    padding: 30px;
    border-radius: 18px;
    color: white !important;
    margin-bottom: 25px;
}

.hero h1 {
    color: white !important;
    font-size: 38px;
}

.hero p {
    color: white !important;
    font-size: 17px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #171B36;
}

section[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

/* Sidebar input fields */
section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] textarea {
    background-color: #FFFFFF !important;
    color: #202944 !important;
}

/* Main input fields */
.stTextInput input,
.stTextArea textarea,
.stChatInput textarea {
    background-color: #FFFFFF !important;
    color: #202944 !important;
    border: 1px solid #CBD5E1 !important;
}

/* Buttons */
.stButton button {
    background: linear-gradient(135deg, #4F46E5, #06B6D4);
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 10px 20px;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 12px;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background-color: #FFFFFF;
    border-radius: 12px;
    padding: 10px;
}

</style>
""", unsafe_allow_html=True)


# ---------------- SESSION STATE ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "index" not in st.session_state:
    st.session_state.index = None

if "document_ready" not in st.session_state:
    st.session_state.document_ready = False


# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>📚 DocuMind AI</h1>
    <p>Your Documents. Your Knowledge. One AI.</p>
    <p>Upload your PDF and ask questions using Artificial Intelligence.</p>
</div>
""", unsafe_allow_html=True)


# ---------------- SIDEBAR SETTINGS ----------------

with st.sidebar:

    st.title("⚙️ Settings")

    st.subheader("Groq API Configuration")

    api_key = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="Enter your Groq API key"
    )

    model_name = st.selectbox(
        "Select AI Model",
        [
            "openai/gpt-oss-20b",
            "openai/gpt-oss-120b"
        ]
    )

    st.divider()

    st.subheader("Embedding Model")

    embedding_model_name = "sentence-transformers/all-MiniLM-L6-v2"

    st.info(
        "Embedding Model: all-MiniLM-L6-v2"
    )

    st.divider()

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

    if st.button("🔄 Reset Document"):
        st.session_state.chunks = []
        st.session_state.index = None
        st.session_state.document_ready = False
        st.session_state.messages = []
        st.rerun()


# ---------------- LOAD EMBEDDING MODEL ----------------

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )


# ---------------- PDF TEXT EXTRACTION ----------------

def extract_pdf_text(pdf_file):

    reader = PdfReader(pdf_file)

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text()

        if text:
            pages.append({
                "page": page_number,
                "text": text
            })

    return pages


# ---------------- TEXT CHUNKING ----------------

def create_chunks(pages, chunk_size=500, overlap=100):

    chunks = []

    for page in pages:

        text = page["text"]

        words = text.split()

        start = 0

        while start < len(words):

            end = start + chunk_size

            chunk_text = " ".join(words[start:end])

            chunks.append({
                "text": chunk_text,
                "page": page["page"]
            })

            start += chunk_size - overlap

    return chunks


# ---------------- CREATE VECTOR DATABASE ----------------

def create_vector_database(chunks):

    model = load_embedding_model()

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype="float32"
    )

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index


# ---------------- SEARCH RELEVANT CHUNKS ----------------

def search_documents(question, index, chunks, top_k=4):

    model = load_embedding_model()

    question_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    question_embedding = np.asarray(
        question_embedding,
        dtype="float32"
    )

    scores, indices = index.search(
        question_embedding,
        min(top_k, len(chunks))
    )

    results = []

    for idx in indices[0]:

        if idx >= 0:
            results.append(chunks[idx])

    return results


# ---------------- GENERATE AI ANSWER ----------------

def generate_answer(question, context, api_key, model_name):

    client = Groq(api_key=api_key)

    prompt = f"""
You are DocuMind AI, an intelligent document assistant.

Answer the user's question using the provided document context.

Instructions:
1. Give clear and easy-to-understand answers.
2. Use information from the document.
3. If the answer is not available in the document, clearly say so.
4. Do not invent information.
5. Mention relevant page numbers when possible.

DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:
"""

    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.3,
        max_tokens=1500
    )

    return response.choices[0].message.content


# ---------------- PDF UPLOAD SECTION ----------------

st.subheader("📄 Upload Your PDF")

uploaded_file = st.file_uploader(
    "Choose a PDF document",
    type=["pdf"]
)

if uploaded_file is not None:

    if st.button("🚀 Process Document"):

        with st.spinner("Reading and processing your PDF..."):

            try:

                pages = extract_pdf_text(uploaded_file)

                if not pages:
                    st.error(
                        "No readable text found in this PDF."
                    )

                else:

                    chunks = create_chunks(pages)

                    index = create_vector_database(chunks)

                    st.session_state.chunks = chunks

                    st.session_state.index = index

                    st.session_state.document_ready = True

                    st.session_state.messages = []

                    st.success(
                        f"Document processed successfully! "
                        f"{len(pages)} pages and "
                        f"{len(chunks)} text chunks created."
                    )

            except Exception as e:

                st.error(f"Processing error: {str(e)}")


# ---------------- CHAT SECTION ----------------

st.divider()

st.subheader("💬 Ask Questions About Your Document")

if st.session_state.document_ready:

    st.success("Your document is ready. Ask your question below.")

    # Display previous messages
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    # User question
    question = st.chat_input(
        "Ask something about your PDF..."
    )

    if question:

        if not api_key:

            st.warning(
                "Please enter your Groq API key in the sidebar."
            )

        else:

            st.session_state.messages.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):

                with st.spinner("Searching your document..."):

                    try:

                        relevant_chunks = search_documents(
                            question,
                            st.session_state.index,
                            st.session_state.chunks
                        )

                        context_parts = []

                        for chunk in relevant_chunks:

                            context_parts.append(
                                f"Page {chunk['page']}:\n"
                                f"{chunk['text']}"
                            )

                        context = "\n\n".join(context_parts)

                        answer = generate_answer(
                            question,
                            context,
                            api_key,
                            model_name
                        )

                        st.markdown(answer)

                        # Show sources
                        source_pages = sorted(
                            set(
                                chunk["page"]
                                for chunk in relevant_chunks
                            )
                        )

                        st.caption(
                            "Sources: Pages "
                            + ", ".join(map(str, source_pages))
                        )

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer
                        })

                    except Exception as e:

                        st.error(
                            f"An error occurred: {str(e)}"
                        )

else:

    st.info(
        "Please upload and process a PDF before asking questions."
    )


# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    "<center>Built with ❤️ using Streamlit, Groq, "
    "Sentence Transformers and FAISS</center>",
    unsafe_allow_html=True
)
