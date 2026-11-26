from pypdf import PdfReader

reader = PdfReader("document.pdf")

# A function = a reusable recipe. This one cuts text into chunks.
def chunk_text(text, size=300, overlap=50):
    words = text.split()          # split text into a list of words
    chunks = []
    start = 0
    while start < len(words):
        piece = words[start : start + size]     # take 300 words
        chunks.append(" ".join(piece))          # glue them back into text
        start = start + size - overlap          # move forward, but step back 50
    return chunks

all_chunks = []     # the text pieces
metadata = []       # the page number of each piece (for citations later)

for i, page in enumerate(reader.pages):
    text = page.extract_text() or ""
    for chunk in chunk_text(text):
        all_chunks.append(chunk)
        metadata.append({"page": i + 1})

print("Total chunks:", len(all_chunks))
print("---- Chunk 0 ----")
print(all_chunks[0][:400])
print("From page:", metadata[0]["page"])