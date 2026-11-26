import os
import time
from dotenv import load_dotenv
load_dotenv(override=True)    # the key in .env now beats any old saved key

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb
from google import genai

# ---------- Check the key ----------
api_key = os.getenv("GEMINI_API_KEY")
print("Key found:", api_key is not None, "| length:", len(api_key) if api_key else 0)

# ---------- Connect to Gemini ----------
llm = genai.Client(api_key=api_key)

MODEL_NAME = "gemini-3.8-flash"
print("Using model:", MODEL_NAME)

# ---------- Read + chunk ----------
reader = PdfReader("document.pdf")

def chunk_text(text, size=300, overlap=50):
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        chunks.append(" ".join(words[start : start + size]))
        start = start + size - overlap
    return chunks

all_chunks, metadata = [], []
for i, page in enumerate(reader.pages):
    text = page.extract_text() or ""
    for chunk in chunk_text(text):
        all_chunks.append(chunk)
        metadata.append({"page": i + 1})

print("Total chunks:", len(all_chunks))

# ---------- Embed + store ----------
model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.Client()
collection = client.create_collection("pdf_docs")
collection.add(
    documents=all_chunks,
    embeddings=model.encode(all_chunks).tolist(),
    metadatas=metadata,
    ids=[f"chunk_{i}" for i in range(len(all_chunks))],
)

def call_gemini(prompt, tries=5):
    """Ask Gemini. If it is busy (503) or limited (429), wait and retry."""
    for attempt in range(tries):
        try:
            response = llm.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
            )
            return response.text
        except Exception as e:
            msg = str(e)
            busy = "503" in msg or "429" in msg
            if busy and attempt < tries - 1:
                wait = 5 * (attempt + 1)
                print(f"(Gemini is busy, retrying in {wait}s...)")
                time.sleep(wait)
            else:
                return f"Error from Gemini: {e}"

def ask(question):
    q_vec = model.encode([question]).tolist()
    res = collection.query(query_embeddings=q_vec, n_results=3)

    context = ""
    for doc, meta in zip(res["documents"][0], res["metadatas"][0]):
        context += f"[Page {meta['page']}]\n{doc}\n\n"

    prompt = f"""Answer the question using ONLY the context below.
If the answer is not in the context, say: "I couldn't find that in the document."
Mention the page numbers you used.

Context:
{context}

Question: {question}"""

    return call_gemini(prompt)

# ---------- Chat loop in the terminal ----------
print("Bot ready! Type 'quit' to stop.\n")
while True:
    q = input("You: ")
    if q.lower() == "quit":
        break
    print("Bot:", ask(q), "\n")