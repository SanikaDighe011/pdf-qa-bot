import io
import os
import fitz                      # PyMuPDF
import pytesseract
from PIL import Image

path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(path):
    pytesseract.pytesseract.tesseract_cmd = path

print("Tesseract version:", pytesseract.get_tesseract_version())

doc = fitz.open("scan_test.pdf")
page = doc[0]

print("Normal text found:", len(page.get_text().strip()), "characters")

pix = page.get_pixmap(dpi=200)
img = Image.open(io.BytesIO(pix.tobytes("png")))
text = pytesseract.image_to_string(img)

print("OCR text found:", len(text.strip()), "characters")
print("---- First 300 characters ----")
print(text[:300])