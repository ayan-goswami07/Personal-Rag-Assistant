"""Personal RAG Assistant: chat with your PDFs using Gemini + FAISS."""

import json
import os
import tempfile
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

EMBEDDING_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"
INDEX_DIR = Path("faiss_index")
MANIFEST_PATH = INDEX_DIR / "indexed_files.json"
TOP_K = 5
BATCH_SIZE = 32
NOT_FOUND = "I couldn't find the answer to that in your uploaded documents."

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a document assistant. Answer the user's question using ONLY "
            "the context below, which comes from the user's uploaded PDF files. "
            "Do not use outside knowledge and do not guess. If the context does "
            f'not contain the answer, reply exactly: "{NOT_FOUND}"\n\n'
            "Context:\n{context}",
        ),
        ("human", "{question}"),
    ]
)

st.set_page_config(page_title="Personal RAG Assistant", page_icon="📚", layout="wide")

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    st.error("GEMINI_API_KEY not found. Add it to a `.env` file: `GEMINI_API_KEY=your_key`")
    st.stop()


# ---------- Models ----------
@st.cache_resource
def get_embeddings():
    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL, google_api_key=API_KEY)


@st.cache_resource
def get_llm():
    return ChatGoogleGenerativeAI(model=CHAT_MODEL, google_api_key=API_KEY, temperature=0)


# ---------- Index persistence ----------
def read_manifest():
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text())
    return []


def write_manifest(names):
    INDEX_DIR.mkdir(exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(sorted(set(names))))


def load_vectorstore():
    if "vectorstore" not in st.session_state:
        if (INDEX_DIR / "index.faiss").exists():
            st.session_state.vectorstore = FAISS.load_local(
                str(INDEX_DIR), get_embeddings(), allow_dangerous_deserialization=True
            )
        else:
            st.session_state.vectorstore = None
    return st.session_state.vectorstore


def index_pdfs(uploaded_files):
    """Load, chunk, embed and add new PDFs to the local FAISS index."""
    already = set(read_manifest())
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks, new_names = [], []

    for f in uploaded_files:
        if f.name in already:
            continue
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(f.getvalue())
            tmp_path = tmp.name
        try:
            pages = PyPDFLoader(tmp_path).load()
        finally:
            os.unlink(tmp_path)

        for page in pages:
            page.metadata = {"source": f.name, "page": int(page.metadata.get("page", 0)) + 1}
        file_chunks = splitter.split_documents(pages)
        if not file_chunks:
            st.warning(f"No extractable text in {f.name} (scanned PDF?). Skipped.")
            continue
        chunks.extend(file_chunks)
        new_names.append(f.name)

    if not chunks:
        return 0

    store = load_vectorstore()
    progress = st.progress(0.0, text="Embedding chunks...")
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i : i + BATCH_SIZE]
        if store is None:
            store = FAISS.from_documents(batch, get_embeddings())
        else:
            store.add_documents(batch)
        progress.progress(min((i + BATCH_SIZE) / len(chunks), 1.0), text="Embedding chunks...")
        time.sleep(0.2)  # be gentle with API rate limits
    progress.empty()

    INDEX_DIR.mkdir(exist_ok=True)
    store.save_local(str(INDEX_DIR))
    st.session_state.vectorstore = store
    write_manifest(list(already) + new_names)
    return len(new_names)


def clear_index():
    for p in INDEX_DIR.glob("*"):
        p.unlink()
    st.session_state.vectorstore = None
    st.session_state.messages = []


# ---------- Answering ----------
def answer_question(question):
    store = load_vectorstore()
    docs = store.similarity_search(question, k=TOP_K)
    context = "\n\n".join(
        f"[Source: {d.metadata['source']}, page {d.metadata['page']}]\n{d.page_content}"
        for d in docs
    )
    response = (PROMPT | get_llm()).invoke({"context": context, "question": question})
    text = response.content
    if isinstance(text, list):  # some responses return content blocks
        text = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in text)

    sources = sorted({(d.metadata["source"], d.metadata["page"]) for d in docs})
    return text.strip(), sources


def render_sources(sources, not_found=False):
    label = "Closest passages checked" if not_found else "Sources"
    st.caption(f"**{label}:**")
    for name, page in sources:
        st.caption(f"📄 {name}, page {page}")


# ---------- UI ----------
st.title("📚 Personal RAG Assistant")
st.caption(f"Chat with your PDFs · {CHAT_MODEL} · {EMBEDDING_MODEL} · local FAISS index")

with st.sidebar:
    st.header("Your documents")
    uploads = st.file_uploader("Upload PDF files", type="pdf", accept_multiple_files=True)
    if st.button("Index documents", type="primary", disabled=not uploads):
        with st.spinner("Indexing..."):
            try:
                added = index_pdfs(uploads)
                st.success(f"Indexed {added} new file(s)." if added else "Nothing new to index.")
            except Exception as e:
                st.error(f"Indexing failed: {e}")

    indexed = read_manifest()
    if indexed:
        st.subheader("Indexed files")
        for name in indexed:
            st.write(f"• {name}")
        if st.button("Clear index"):
            clear_index()
            st.rerun()
    else:
        st.info("No documents indexed yet.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            render_sources(msg["sources"], msg.get("not_found", False))

if question := st.chat_input("Ask a question about your documents"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if load_vectorstore() is None:
            reply, sources, not_found = "Please upload and index at least one PDF first.", [], False
            st.markdown(reply)
        else:
            with st.spinner("Searching your documents..."):
                try:
                    reply, sources = answer_question(question)
                except Exception as e:
                    reply, sources = f"Something went wrong: {e}", []
            not_found = reply.startswith(NOT_FOUND[:30])
            st.markdown(reply)
            if sources:
                render_sources(sources, not_found)
    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "sources": sources, "not_found": not_found}
    )
