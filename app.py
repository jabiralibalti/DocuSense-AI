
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
    layout="wide"
)


# ---------------- SECURE CONFIGURATION ----------------

try:
    GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
    GROQ_MODEL = st.secrets["GROQ_MODEL"]
except KeyError:
    st.error(
        "Configuration missing. Please add GROQ_API_KEY "
        "and GROQ_MODEL in Streamlit Secrets."
    )
    st.stop()


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background-color: #F7F9FD;
    color: #202944;
}

.main .block-container {
    padding-top: 2rem;
}

h1, h2, h3, p, label {
    color: #202944 !important;
}

.hero {
    background: linear-gradient(135deg, #4F46E5, #06B6D4);
    padding: 30px;
    border-radius: 18px;
    margin-bottom: 25px;
}

.hero h1, .hero p {
    color: white !important;
}

section[data-testid="stSidebar"] {
    background-color: #171B36;
}

section[data-testid="stSidebar"] * {
    color: white !important;
}

.stTextInput input,
.stChatInput textarea {
    background-color: white !important;
    color: #202944 !important;
}

.stButton button {
    background: linear-gradient(135deg, #4F46E5, #06B6D4);
    color: white !important;
    border: none;
    border-radius: 10px;
}

[data-testid="stChatMessage"] {
    background-color: white;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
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
    <p>Upload your PDF and ask questions using AI.</p>
</div>
""", unsafe_allow_html=True)


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.title("📚 DocuMind AI")
    st.write("AI PDF Assistant")
    st.divider()

    st.success("AI configuration loaded securely.")

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

    if st.button("🔄 Reset Document"):
        st.session_state.chunks = []
        st.session_state.index = None
        st.session_state.document_ready = False
        st.session_state.messages = []
        st.rerun()


# ---------------- EMBEDDING MODEL ----------------

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )


# ---------------- PDF EXTRACTION ----------------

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

        words = page["text"].split()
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


# ---------------- VECTOR DATABASE ----------------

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


# ---------------- DOCUMENT SEARCH ----------------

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


# ---------------- GROQ AI RESPONSE ----------------

def generate_answer(question, context):

    client = Groq(api_key=GROQ_API_KEY)

    prompt = f"""
You are DocuMind AI, an intelligent PDF assistant.

Answer the user's question using the document context.

Instructions:
1. Use simple and clear language.
2. Give accurate answers.
3. Do not invent information.
4. If the answer is not in the document, say so.
5. Mention relevant page numbers.

DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:
"""

    response = client.chat.completions.create(
        model=GROQ_MODEL,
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


# ---------------- PDF UPLOAD ----------------

st.subheader("📄 Upload Your PDF")

uploaded_file = st.file_uploader(
    "Choose a PDF document",
    type=["pdf"]
)

if uploaded_file is not None:

    if st.button("🚀 Process Document"):

        with st.spinner("Processing your document..."):

            try:

                pages = extract_pdf_text(uploaded_file)

                if not pages:
                    st.error("No readable text found in this PDF.")

                else:

                    chunks = create_chunks(pages)
                    index = create_vector_database(chunks)

                    st.session_state.chunks = chunks
                    st.session_state.index = index
                    st.session_state.document_ready = True
                    st.session_state.messages = []

                    st.success(
                        f"PDF processed successfully! "
                        f"{len(pages)} pages and "
                        f"{len(chunks)} chunks created."
                    )

            except Exception as e:
                st.error(f"Processing error: {str(e)}")


# ---------------- CHAT SECTION ----------------

st.divider()

st.subheader("💬 Ask Questions About Your Document")

if st.session_state.document_ready:

    st.success("Your document is ready!")

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Ask something about your PDF..."
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                try:

                    relevant_chunks = search_documents(
                        question,
                        st.session_state.index,
                        st.session_state.chunks
                    )

                    context = "\n\n".join(
                        [
                            f"Page {chunk['page']}:\n{chunk['text']}"
                            for chunk in relevant_chunks
                        ]
                    )

                    answer = generate_answer(
                        question,
                        context
                    )

                    st.markdown(answer)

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
                    st.error(f"AI error: {str(e)}")

else:

    st.info(
        "Upload and process a PDF before asking questions."
    )


# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    "<center>Built with Streamlit, Groq, FAISS "
    "and Sentence Transformers</center>",
    unsafe_allow_html=True
)
