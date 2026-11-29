import os
from PIL import Image, ImageDraw, ImageFont
import fitz   # PyMuPDF

lines = [
    "Moon Coffee Shop - Notes",
    "",
    "The shop opens at 7 AM and closes at 9 PM.",
    "The owner of the shop is Priya Sharma.",
    "The best selling item is cold coffee.",
    "A large cold coffee costs 180 rupees.",
    "The shop is located near the railway station.",
]

# Find a real font file (a tiny default font makes OCR fail)
font = None
for path in [r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\calibri.ttf",
             r"C:\Windows\Fonts\segoeui.ttf", "arial.ttf"]:
    try:
        font = ImageFont.truetype(path, 56)
        print("Using font:", path)
        break
    except Exception:
        continue
if font is None:
    font = ImageFont.load_default(size=56)
    print("Using default font")

img = Image.new("RGB", (1700, 1200), "white")
draw = ImageDraw.Draw(img)
y = 100
for line in lines:
    draw.text((80, y), line, fill="black", font=font)
    y += 100
img.save("scan_page.png")

# Put ONLY the image in the PDF (no real text inside)
doc = fitz.open()
page = doc.new_page(width=595, height=420)
page.insert_image(page.rect, filename="scan_page.png")
doc.save("scan_test.pdf")
print("Created scan_test.pdf")