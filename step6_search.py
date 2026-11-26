from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb

# ---------- 1. Read + chunk (same as before) ----------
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

# ---------- 2. Embed and store ----------
model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.Client()
collection = client.create_collection("pdf_docs")

collection.add(
    documents=all_chunks,
    embeddings=model.encode(all_chunks).tolist(),
    metadatas=metadata,
    ids=[f"chunk_{i}" for i in range(len(all_chunks))],
)
print("Stored", collection.count(), "chunks\n")

# ---------- 3. Search ----------
def retrieve(question, k=3):
    question_vector = model.encode([question]).tolist()
    return collection.query(query_embeddings=question_vector, n_results=k)

question = "What is this document about?"     # change this to your own question
results = retrieve(question)

for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
    print(f"--- Page {meta['page']} ---")
    print(doc[:300])
    print()