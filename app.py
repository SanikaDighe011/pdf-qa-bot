import os
import time
import uuid
from dotenv import load_dotenv
load_dotenv(override=True)

import streamlit as st
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from google import genai

st.set_page_config(page_title="Ask My Documents", page_icon="📄")
st.title("📄 Ask My Documents")

# ---------- API key (from .env, or Streamlit secrets when deployed) ----------
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = None
if not api_key:
    st.error("No GEMINI_API_KEY found. Add it to your .env file.")
    st.stop()


# ---------- Load heavy things only once ----------
@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def get_llm(key):
    return genai.Client(api_key=key)


@st.cache_resource
def get_db():
    return chromadb.Client()


@st.cache_resource
def get_models(key):
    """List of Flash models to try, in order."""
    preferred = "gemini-3.8-flash"
    try:
        names = [
            m.name.replace("models/", "")
            for m in get_llm(key).models.list()
            if "generateContent" in (m.supported_actions or [])
        ]
    except Exception:
        names = []
    others = [
        n for n in names
        if "flash" in n and "image" not in n and "tts" not in n and n != preferred
    ]
    return [preferred] + others


embedder = load_embedder()
llm = get_llm(api_key)
db = get_db()
MODELS = get_models(api_key)


# ---------- Helper functions ----------
def chunk_text(text, size=300, overlap=50):
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        chunks.append(" ".join(words[start : start + size]))
        start = start + size - overlap
    return chunks


def build_index(files, pasted):
    chunks, metas = [], []

    for f in files:
        reader = PdfReader(f)
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            for c in chunk_text(text):
                chunks.append(c)
                metas.append({"source": f.name, "page": i + 1})

    if pasted.strip():
        for c in chunk_text(pasted):
            chunks.append(c)
            metas.append({"source": "pasted text", "page": 1})

    if not chunks:
        return None, 0

    collection = db.create_collection(f"kb_{uuid.uuid4().hex}")
    collection.add(
        documents=chunks,
        embeddings=embedder.encode(chunks).tolist(),
        metadatas=metas,
        ids=[f"c{i}" for i in range(len(chunks))],
    )
    return collection, len(chunks)


def call_gemini(prompt, rounds=3):
    last_error = ""
    for round_no in range(rounds):
        for name in MODELS:
            try:
                return llm.models.generate_content(model=name, contents=prompt).text
            except Exception as e:
                last_error = str(e)
                if "503" in last_error or "429" in last_error or "404" in last_error:
                    continue
                return f"Error from Gemini: {last_error}"
        time.sleep(10 * (round_no + 1))
    return f"Error from Gemini: {last_error}"


def ask(collection, question, k=4):
    k = min(k, collection.count())
    q_vec = embedder.encode([question]).tolist()
    res = collection.query(query_embeddings=q_vec, n_results=k)

    sources = list(zip(res["documents"][0], res["metadatas"][0]))
    context = ""
    for doc, meta in sources:
        context += f"[{meta['source']}, Page {meta['page']}]\n{doc}\n\n"

    prompt = f"""Answer the question using ONLY the context below.
If the answer is not in the context, say: "I couldn't find that in the documents."
Mention the file name and page numbers you used.

Context:
{context}

Question: {question}"""

    return call_gemini(prompt), sources


# ---------- Sidebar: add content ----------
with st.sidebar:
    st.header("1. Add your content")
    files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    pasted = st.text_area("Or paste text here", height=150)

    if st.button("Process documents"):
        if not files and not pasted.strip():
            st.warning("Please upload a PDF or paste some text first.")
        else:
            with st.spinner("Reading and indexing..."):
                collection, n = build_index(files, pasted)
            if collection is None:
                st.error("No text found. Scanned PDFs (photos) are not supported yet.")
            else:
                st.session_state["collection"] = collection
                st.session_state["messages"] = []
                st.success(f"Ready! Indexed {n} chunks.")

# ---------- Main area: chat ----------
if "messages" not in st.session_state:
    st.session_state["messages"] = []

for m in st.session_state["messages"]:
    with st.chat_message(m["role"]):
        st.write(m["content"])
        if m.get("sources"):
            with st.expander("Show sources"):
                for doc, meta in m["sources"]:
                    st.markdown(f"**{meta['source']}, Page {meta['page']}**")
                    st.write(doc)

if "collection" not in st.session_state:
    st.info("👈 Add a PDF or some text in the sidebar, then click **Process documents**.")
    st.stop()

question = st.chat_input("Ask a question about your documents")

if question:
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer, sources = ask(st.session_state["collection"], question)
        st.write(answer)
        with st.expander("Show sources"):
            for doc, meta in sources:
                st.markdown(f"**{meta['source']}, Page {meta['page']}**")
                st.write(doc)

    st.session_state["messages"].append(
        {"role": "assistant", "content": answer, "sources": sources}
    )