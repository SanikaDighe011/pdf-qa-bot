import io
import os
import fitz
import pytesseract
from PIL import Image, ImageOps
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(path):
    pytesseract.pytesseract.tesseract_cmd = path

print("1) Tesseract version:", pytesseract.get_tesseract_version())

doc = fitz.open("scan_test.pdf")
page = doc[0]
print("2) Normal text characters:", len(page.get_text().strip()), "(should be 0 for a scan)")

pix = page.get_pixmap(dpi=300)
img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("L")
img = ImageOps.autocontrast(img)
text = pytesseract.image_to_string(img)

print("3) OCR text:")
print(text)

print("4) Does OCR contain the facts?")
for word in ["Priya", "180", "7 AM", "railway"]:
    print("   ", word, "->", "FOUND" if word.lower() in text.lower() else "MISSING")

print("5) Does retrieval find the right line?")
model = SentenceTransformer("all-MiniLM-L6-v2")
lines = [l.strip() for l in text.splitlines() if l.strip()]
vecs = model.encode(lines)
for q in ["Who is the owner of the shop?", "How much is a large cold coffee?"]:
    sims = cosine_similarity(model.encode([q]), vecs)[0]
    print("   Q:", q, "-> best line:", lines[sims.argmax()])