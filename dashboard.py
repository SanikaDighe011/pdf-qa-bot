import io
import os
import re
import time
import uuid
from dotenv import load_dotenv
load_dotenv(override=True)

import chromadb
import fitz                      # PyMuPDF (reads PDFs, renders pages)
import pandas as pd
import plotly.express as px
import pytesseract               # OCR bridge
import streamlit as st
from google import genai
from PIL import Image, ImageOps
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="Ask My Content", page_icon="🧠", layout="wide")
st.title("🧠 Ask My Content")
st.caption("Upload PDFs, text and a CSV, then ask anything in one chat.")

# ======================================================
# API key + Gemini
# ======================================================
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = None
if not api_key:
    st.error("No GEMINI_API_KEY found. Add it to your .env file.")
    st.stop()


@st.cache_resource
def get_llm(key):
    return genai.Client(api_key=key)


@st.cache_resource
def get_models(key):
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


def call_gemini(prompt, rounds=3):
    """Try each model; if busy, move on; wait and repeat a few rounds."""
    llm = get_llm(api_key)
    last_error = ""
    for round_no in range(rounds):
        for name in get_models(api_key):
            try:
                return llm.models.generate_content(model=name, contents=prompt).text
            except Exception as e:
                last_error = str(e)
                if "503" in last_error or "429" in last_error or "404" in last_error:
                    continue
                return f"ERROR: {last_error}"
        time.sleep(10 * (round_no + 1))
    return f"ERROR: {last_error}"


# ======================================================
# OCR helpers
# ======================================================
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(TESSERACT_PATH):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH


def tesseract_available():
    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def ocr_page(page):
    """Turn one PDF page into an image, then read the text from the image."""
    pix = page.get_pixmap(dpi=300)
    img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("L")
    img = ImageOps.autocontrast(img)
    return pytesseract.image_to_string(img)


def read_pdf_pages(f, use_ocr):
    """Return a list of (page_number, text) and how many pages needed OCR."""
    doc = fitz.open(stream=f.getvalue(), filetype="pdf")
    pages, ocr_count = [], 0
    for i, page in enumerate(doc):
        text = page.get_text() or ""
        if len(text.strip()) < 30 and use_ocr:      # almost empty -> probably a scan
            text = ocr_page(page)
            ocr_count += 1
        pages.append((i + 1, text))
    doc.close()
    return pages, ocr_count


# ======================================================
# Documents (RAG)
# ======================================================
@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def get_db():
    return chromadb.Client()


embedder = load_embedder()
db = get_db()


def chunk_text(text, size=300, overlap=50):
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        chunks.append(" ".join(words[start : start + size]))
        start = start + size - overlap
    return chunks


def build_index(files, pasted, use_ocr):
    chunks, metas = [], []
    ocr_total, empty_pages = 0, 0

    for f in files:
        pages, ocr_count = read_pdf_pages(f, use_ocr)
        ocr_total += ocr_count
        for page_no, text in pages:
            if not text.strip():
                empty_pages += 1
            for c in chunk_text(text):
                chunks.append(c)
                metas.append({"source": f.name, "page": page_no})

    if pasted.strip():
        for c in chunk_text(pasted):
            chunks.append(c)
            metas.append({"source": "pasted text", "page": 1})

    if not chunks:
        return None, 0, ocr_total, empty_pages

    collection = db.create_collection(f"kb_{uuid.uuid4().hex}")
    collection.add(
        documents=chunks,
        embeddings=embedder.encode(chunks).tolist(),
        metadatas=metas,
        ids=[f"c{i}" for i in range(len(chunks))],
    )
    return collection, len(chunks), ocr_total, empty_pages


def ask_docs(collection, question, k=4):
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

    answer = call_gemini(prompt)
    return {
        "role": "assistant",
        "kind": "docs",
        "content": answer,
        "sources": [(d, m) for d, m in sources],
    }


# ======================================================
# Data (pandas code written by Gemini)
# ======================================================
def load_csv(f):
    try:
        data = pd.read_csv(f)
    except UnicodeDecodeError:
        f.seek(0)
        data = pd.read_csv(f, encoding="latin-1")
    if "TotalCharges" in data.columns:      # Telco fix
        data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    return data


def describe_df(data):
    lines = []
    for c in data.columns:
        if (not pd.api.types.is_numeric_dtype(data[c])) and data[c].nunique() <= 10:
            vals = sorted(data[c].dropna().astype(str).unique().tolist())
            lines.append(f"- {c} (text), values: {vals}")
        else:
            lines.append(f"- {c} ({data[c].dtype})")
    return "\n".join(lines)


def clean_code(text):
    text = text.strip()
    text = re.sub(r"^```(?:python)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    return text


BLOCKED = [
    r"\bimport\b", r"__", r"\bopen\s*\(", r"\bexec\s*\(", r"\beval\s*\(",
    r"\bos\.", r"\bsys\.", r"subprocess", r"\binput\s*\(", r"\bcompile\s*\(",
    r"\bglobals\b", r"\blocals\b", r"\bgetattr\b", r"\bsetattr\b",
    r"\bto_csv\b", r"\bto_pickle\b", r"\bto_excel\b", r"\bread_\w+",
]


def is_safe(code):
    return not any(re.search(p, code) for p in BLOCKED)


SAFE_BUILTINS = {
    "len": len, "round": round, "sum": sum, "min": min, "max": max,
    "sorted": sorted, "abs": abs, "str": str, "int": int, "float": float,
    "list": list, "dict": dict, "range": range, "enumerate": enumerate,
    "zip": zip, "set": set, "bool": bool, "tuple": tuple,
}


def run_code(code, data):
    namespace = {"__builtins__": SAFE_BUILTINS, "df": data.copy(), "pd": pd, "px": px}
    exec(code, namespace)
    return namespace.get("result"), namespace.get("fig")


def build_data_prompt(question, data, previous_error=None, previous_code=None):
    prompt = f"""You are a data analyst. A pandas DataFrame named df is already loaded.

Columns:
{describe_df(data)}

First 3 rows:
{data.head(3).to_string()}

Write Python code that answers the question.
Rules:
- Use only pandas (pd) and plotly.express (px). Do NOT import anything.
- Do not read or write any files.
- Put the final answer in a variable named result (a number, string, Series or DataFrame).
- If a chart would help, also create a plotly figure in a variable named fig.
- Text columns contain the exact values listed above (for example "Yes"/"No").
- Return ONLY code. No explanations. No markdown fences.

Question: {question}"""
    if previous_error:
        prompt += f"""

Your previous code failed.
Previous code:
{previous_code}
Error: {previous_error}
Write corrected code."""
    return prompt


def ask_data(question, data):
    code, error, result, fig = None, None, None, None

    for attempt in range(2):                 # 1 try + 1 automatic fix
        raw = call_gemini(build_data_prompt(question, data, error, code))
        if raw.startswith("ERROR:"):
            return {"role": "assistant", "kind": "data",
                    "content": f"Sorry, Gemini had a problem. {raw}"}
        code = clean_code(raw)
        if not is_safe(code):
            error = "The generated code used something not allowed."
            continue
        try:
            result, fig = run_code(code, data)
            error = None
            break
        except Exception as e:
            error = f"{type(e).__name__}: {e}"

    msg = {"role": "assistant", "kind": "data", "code": code, "fig": fig}
    if error:
        msg["content"] = f"Sorry, I couldn't answer that. {error}"
        msg["fig"] = None
    elif isinstance(result, pd.Series):
        msg["table"] = result.to_frame()
    elif isinstance(result, pd.DataFrame):
        msg["table"] = result
    elif result is not None:
        msg["content"] = f"**Answer:** {result}"
    else:
        msg["content"] = "(The code ran but gave no result.)"
    return msg


# ======================================================
# Chat memory: turn a follow-up into a standalone question
# ======================================================
def short_text(m):
    if m["role"] == "user":
        return m["content"]
    if m.get("content"):
        return m["content"][:300]
    if m.get("table") is not None:
        return "(showed a table of results)"
    return "(showed a result)"


def make_standalone(question, history):
    """If there is earlier chat, rewrite the question so it makes sense alone."""
    if not history:
        return question

    lines = []
    for m in history[-6:]:                      # last 3 question/answer pairs
        who = "User" if m["role"] == "user" else "Assistant"
        lines.append(f"{who}: {short_text(m)}")
    chat = "\n".join(lines)

    prompt = f"""Here is a conversation, followed by a new message from the user.
Rewrite the new message as one complete, standalone question that can be understood
without the conversation. If it is already standalone, return it unchanged.
Return ONLY the question, nothing else.

Conversation:
{chat}

New message: {question}"""

    out = call_gemini(prompt)
    if out.startswith("ERROR:") or not out.strip():
        return question                         # fall back to the original
    return out.strip().strip('"')


# ======================================================
# Router: which tool should answer?
# ======================================================
DATA_WORDS = [
    "how many", "average", "mean", "count", "percentage", "percent", "total",
    "sum", "chart", "plot", "graph", "top ", "highest", "lowest", "maximum",
    "minimum", "median", "rate",
]


def route_question(question, has_docs, has_data, data):
    if has_docs and not has_data:
        return "docs"
    if has_data and not has_docs:
        return "data"

    prompt = f"""Decide where to look to answer the question.
Reply with exactly one word: DATA or DOCS.
DATA = counts, averages, percentages, rankings or charts from a table with these columns: {list(data.columns)}
DOCS = definitions, concepts, explanations or summaries from uploaded documents.

Question: {question}"""
    out = call_gemini(prompt)
    if out.startswith("ERROR:"):                      # fallback: simple keywords
        q = question.lower()
        return "data" if any(w in q for w in DATA_WORDS) else "docs"
    return "data" if "DATA" in out.upper() else "docs"


# ======================================================
# Sidebar: add content
# ======================================================
with st.sidebar:
    st.header("1. Add your content")
    pdfs = st.file_uploader("PDFs", type="pdf", accept_multiple_files=True)
    pasted = st.text_area("Or paste text", height=120)
    csv_file = st.file_uploader("CSV data", type="csv")

    use_ocr = st.checkbox("Read scanned pages with OCR", value=True)
    if use_ocr and not tesseract_available():
        st.warning("Tesseract was not found, so scanned pages will be skipped.")
        use_ocr = False

    if st.button("Process content"):
        if not pdfs and not pasted.strip() and csv_file is None:
            st.warning("Add a PDF, some text or a CSV first.")
        else:
            with st.spinner("Processing... scanned pages take a few seconds each."):
                st.session_state.pop("collection", None)
                st.session_state.pop("df", None)

                if pdfs or pasted.strip():
                    collection, n, ocr_total, empty_pages = build_index(
                        pdfs, pasted, use_ocr
                    )
                    if collection is None:
                        st.error(
                            "No text found. If your PDF is scanned, turn on OCR "
                            "and make sure Tesseract is installed."
                        )
                    else:
                        st.session_state["collection"] = collection
                        st.success(f"Documents ready ({n} chunks).")
                        if ocr_total:
                            st.info(f"OCR was used on {ocr_total} scanned page(s).")
                        if empty_pages:
                            st.warning(f"{empty_pages} page(s) had no readable text.")
                if csv_file is not None:
                    st.session_state["df"] = load_csv(csv_file)
                    st.success(f"Data ready ({len(st.session_state['df']):,} rows).")
                st.session_state["messages"] = []

    st.header("2. Where should I look?")
    mode = st.radio("Mode", ["Auto", "Documents", "Data"], horizontal=True)
    st.caption("Auto lets the AI decide. Switch manually if it picks wrong.")

    use_memory = st.checkbox("Remember the conversation (follow-up questions)", value=True)

    if st.button("Clear chat"):
        st.session_state["messages"] = []

# ======================================================
# State + new question
# ======================================================
if "messages" not in st.session_state:
    st.session_state["messages"] = []

has_docs = "collection" in st.session_state
has_data = "df" in st.session_state

if not has_docs and not has_data:
    st.info("👈 Add content in the sidebar and click **Process content**.")
    st.stop()

question = st.chat_input("Ask a question about your content")

if question:
    history = list(st.session_state["messages"])      # chat BEFORE this question
    st.session_state["messages"].append({"role": "user", "content": question})
    df = st.session_state.get("df")

    with st.spinner("Thinking..."):
        standalone = make_standalone(question, history) if use_memory else question

        if mode == "Documents" and has_docs:
            route = "docs"
        elif mode == "Data" and has_data:
            route = "data"
        else:
            route = route_question(standalone, has_docs, has_data, df)

        if route == "docs":
            reply = ask_docs(st.session_state["collection"], standalone)
        else:
            reply = ask_data(standalone, df)

    if standalone.strip().lower() != question.strip().lower():
        reply["rewritten"] = standalone
    st.session_state["messages"].append(reply)

# ======================================================
# Page: tabs
# ======================================================
tab_chat, tab_data = st.tabs(["💬 Chat", "📊 Data overview"])

with tab_chat:
    if not st.session_state["messages"]:
        st.write("Ask something like:")
        if has_docs:
            st.write("- *What is a surrogate key?*  then  *Explain that more simply*")
        if has_data:
            st.write("- *How many customers churned?*  then  *What about only senior citizens?*")

    for i, m in enumerate(st.session_state["messages"]):
        with st.chat_message(m["role"]):
            if m["role"] == "assistant":
                st.caption("📄 From documents" if m["kind"] == "docs" else "📊 From data")
                if m.get("rewritten"):
                    st.caption(f"💡 Understood as: {m['rewritten']}")
            if m.get("content"):
                st.write(m["content"])
            if m.get("table") is not None:
                st.dataframe(m["table"], use_container_width=True)
            if m.get("fig") is not None:
                st.plotly_chart(m["fig"], use_container_width=True, key=f"fig_{i}")
            if m.get("sources"):
                with st.expander("Show sources"):
                    for doc, meta in m["sources"]:
                        st.markdown(f"**{meta['source']}, Page {meta['page']}**")
                        st.write(doc)
            if m.get("code"):
                with st.expander("Show the code the AI wrote"):
                    st.code(m["code"], language="python")

with tab_data:
    if not has_data:
        st.info("Upload a CSV in the sidebar to see data here.")
    else:
        data = st.session_state["df"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", f"{len(data):,}")
        c2.metric("Columns", data.shape[1])
        c3.metric("Missing values", f"{int(data.isna().sum().sum()):,}")

        st.dataframe(data.head(50), use_container_width=True)

        col = st.selectbox("Quick chart: pick a column", data.columns)
        if pd.api.types.is_numeric_dtype(data[col]) and data[col].nunique() > 10:
            st.plotly_chart(px.histogram(data, x=col), use_container_width=True)
        else:
            counts = data[col].value_counts().head(15).reset_index()
            counts.columns = ["value", "count"]
            st.plotly_chart(
                px.bar(counts, x="value", y="count", title=f"Top values in {col}"),
                use_container_width=True,
            )