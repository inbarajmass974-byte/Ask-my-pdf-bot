import os
import numpy as np
import streamlit as st
import faiss

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from google import genai


# -----------------------------
# PAGE CONFIGURATION
# -----------------------------

st.set_page_config(
    page_title="Ask My PDF Bot",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Ask My PDF Bot")
st.write("Upload your PDFs and ask questions based only on their content.")


# -----------------------------
# GEMINI API
# -----------------------------

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.warning("Gemini API key is not configured.")
    st.info(
        "Set the GEMINI_API_KEY environment variable in your terminal, "
        "then restart Streamlit."
    )
    st.stop()

client = genai.Client(api_key=api_key)

MODEL_NAME = "gemini-2.5-flash"


# -----------------------------
# LOAD EMBEDDING MODEL
# -----------------------------

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


embedding_model = load_embedding_model()


# -----------------------------
# PDF TEXT EXTRACTION
# -----------------------------

def extract_pdf_text(uploaded_files):

    documents = []

    for uploaded_file in uploaded_files:

        reader = PdfReader(uploaded_file)

        for page_number, page in enumerate(reader.pages, start=1):

            text = page.extract_text()

            if text and text.strip():

                documents.append({
                    "source": uploaded_file.name,
                    "page": page_number,
                    "text": text.strip()
                })

    return documents


# -----------------------------
# TEXT CHUNKING
# -----------------------------

def create_chunks(documents, chunk_size=1000, overlap=200):

    chunks = []

    for document in documents:

        text = document["text"]

        start = 0

        while start < len(text):

            end = start + chunk_size

            chunk_text = text[start:end].strip()

            if chunk_text:

                chunks.append({
                    "text": chunk_text,
                    "source": document["source"],
                    "page": document["page"]
                })

            start += chunk_size - overlap

    return chunks


# -----------------------------
# CREATE FAISS INDEX
# -----------------------------

def create_faiss_index(chunks):

    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    embeddings = np.array(
        embeddings,
        dtype="float32"
    )

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index


# -----------------------------
# SEARCH DOCUMENTS
# -----------------------------

def search_documents(question, index, chunks, top_k=5):

    question_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )

    question_embedding = np.array(
        question_embedding,
        dtype="float32"
    )

    scores, indices = index.search(
        question_embedding,
        min(top_k, len(chunks))
    )

    results = []

    for score, index_number in zip(scores[0], indices[0]):

        if index_number == -1:
            continue

        results.append({
            "text": chunks[index_number]["text"],
            "source": chunks[index_number]["source"],
            "page": chunks[index_number]["page"],
            "score": float(score)
        })

    return results


# -----------------------------
# GENERATE ANSWER
# -----------------------------

def generate_answer(question, retrieved_chunks, chat_history):

    context_parts = []

    for i, chunk in enumerate(retrieved_chunks, start=1):

        context_parts.append(
            f"""
SOURCE {i}
Document: {chunk['source']}
Page: {chunk['page']}

Content:
{chunk['text']}
"""
        )

    context = "\n".join(context_parts)

    previous_conversation = ""

    for message in chat_history[-6:]:

        previous_conversation += (
            f"{message['role'].upper()}: "
            f"{message['content']}\n"
        )

    prompt = f"""
You are a document question-answering assistant.

Your job is to answer the user's question ONLY using the
information contained in the provided document context.

IMPORTANT RULES:

1. Do not use outside knowledge.
2. Do not invent information.
3. If the answer is not present in the provided documents,
   say exactly:

   "I couldn't find this information in the uploaded documents."

4. Use conversational context when it helps understand
   the user's question.
5. Keep the answer clear and easy to understand.
6. Do not mention information that is not supported by
   the document context.

Previous conversation:
{previous_conversation}

Document context:
{context}

User question:
{question}

Answer:
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    return response.text


# -----------------------------
# SESSION STATE
# -----------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chunks" not in st.session_state:
    st.session_state.chunks = None

if "faiss_index" not in st.session_state:
    st.session_state.faiss_index = None


# -----------------------------
# SIDEBAR
# -----------------------------

with st.sidebar:

    st.header("📄 Document Upload")

    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    top_k = st.slider(
        "Number of retrieved chunks",
        min_value=3,
        max_value=8,
        value=5
    )

    if uploaded_files:

        st.write(
            f"**{len(uploaded_files)} PDF(s) selected**"
        )

        if st.button("🔨 Build Knowledge Base"):

            with st.spinner("Reading PDFs..."):

                documents = extract_pdf_text(uploaded_files)

            if not documents:

                st.error(
                    "No readable text was found in the PDFs."
                )

            else:

                with st.spinner("Creating document chunks..."):

                    chunks = create_chunks(documents)

                with st.spinner(
                    "Creating embeddings and FAISS index..."
                ):

                    index = create_faiss_index(chunks)

                st.session_state.chunks = chunks
                st.session_state.faiss_index = index

                st.success("Knowledge base created!")

                st.write(
                    f"Pages processed: {len(documents)}"
                )

                st.write(
                    f"Chunks created: {len(chunks)}"
                )


# -----------------------------
# DISPLAY CHAT HISTORY
# -----------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# -----------------------------
# CHAT INPUT
# -----------------------------

question = st.chat_input(
    "Ask a question about your PDFs..."
)


if question:

    if st.session_state.faiss_index is None:

        st.warning(
            "Please upload PDF files and click "
            "'Build Knowledge Base' first."
        )

        st.stop()

    # Display user question

    with st.chat_message("user"):

        st.markdown(question)

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })


    # Search relevant chunks

    with st.spinner("Searching documents..."):

        retrieved_chunks = search_documents(
            question,
            st.session_state.faiss_index,
            st.session_state.chunks,
            top_k
        )


    # Generate answer

    with st.chat_message("assistant"):

        with st.spinner("Generating answer..."):

            answer = generate_answer(
                question,
                retrieved_chunks,
                st.session_state.messages
            )

        st.markdown(answer)


        # Sources

        st.markdown("### 📑 Sources")

        seen_sources = set()

        for chunk in retrieved_chunks:

            source_key = (
                chunk["source"],
                chunk["page"]
            )

            if source_key not in seen_sources:

                st.write(
                    f"📄 **{chunk['source']}** — "
                    f"Page **{chunk['page']}**"
                )

                seen_sources.add(source_key)


    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })