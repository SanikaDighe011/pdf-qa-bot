# 🧠 Ask My Content (RAG + Data Q&A Dashboard)

One chat for your PDFs, pasted text and CSV data. The app decides whether a question needs the documents (RAG) or the data (AI-written pandas code), and answers with sources.

## Features
- Upload multiple PDFs, paste text, or upload a CSV
- **RAG over documents:** embeddings + ChromaDB, answers only from your files, with file and page citations
- **Scanned PDF support (OCR)** with Tesseract
- **Ask your data:** Gemini writes pandas code, the app runs it, and shows exact answers and charts, with the code visible
- **Auto-routing** between documents and data, with a manual override
- **Chat memory:** follow-up questions are rewritten into standalone questions
- Automatic fallback between Gemini models when one is busy

## How it works
1. Extract text from each PDF page (OCR if the page is a scan)
2. Split into overlapping chunks and embed them (sentence-transformers)
3. Store them in ChromaDB and retrieve the closest chunks for a question
4. For data questions, Gemini writes pandas code that the app runs on the CSV
5. A router picks the right tool, and a rewriting step handles follow-ups

## Tech stack
Python, Streamlit, ChromaDB, sentence-transformers, Gemini API, pandas, Plotly, PyMuPDF, Tesseract OCR

## Setup
1. Clone the repo and open the folder
2. Create and activate a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate
   ```
3. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
4. For scanned PDFs, install Tesseract OCR (github.com/UB-Mannheim/tesseract/wiki)
5. Create a `.env` file containing one line:
   ```
   GEMINI_API_KEY=your-key-here
   ```
   Get a free key at aistudio.google.com/apikey
6. Run the dashboard:
   ```
   streamlit run dashboard.py
   ```

## Files
- `dashboard.py`: the combined app (documents + data + OCR + memory)
- `app.py`: the simpler PDF-only chat app
- `data_app.py`: CSV explorer with charts and AI questions
- `step8_bot.py`: the first terminal version
- `step1`–`step6`: learning scripts (bag of words, TF-IDF, embeddings, chunking, search)

## Limitations
- The generated-code runner blocks risky code but is not a full sandbox, so it is meant for local use
- OCR quality depends on the scan, and handwriting works poorly
- The free Gemini tier can be busy at times