from pypdf import PdfReader

# Open the PDF
reader = PdfReader("document.pdf")

# Go through each page and save (page number, text)
pages = []
for i, page in enumerate(reader.pages):
    text = page.extract_text()
    pages.append((i + 1, text))     # i starts at 0, so +1 for real page number

print("Total pages:", len(pages))
print("---- First 500 characters of page 1 ----")
print(pages[0][1][:500])