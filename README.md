# 📄 Ask My Documents (PDF Q&A Bot using RAG)

Ask questions about your PDFs or pasted text. The app finds the most relevant parts of your documents using embeddings and a vector database, then Gemini answers using only those parts.

![App screenshot](screenshot.png)

## Features
- Upload multiple PDFs or paste text
- Answers come only from your documents, with file name and page citations
- "Show sources" box to verify where each answer came from
- Automatic fallback between Gemini models when one is busy

## How it works (RAG)
1. Extract text from the PDFs
2. Split the text into overlapping chunks
3. Convert chunks into embeddings (sentence-transformers)
4. Store them in a vector database (ChromaDB)
5. Embed the question and retrieve the closest chunks
6. Send the chunks and the question to Gemini, with instructions to answer only from that context

## Tech stack
Python, Streamlit, ChromaDB, sentence-transformers, Gemini API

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
4. Create a `.env` file in the project folder containing one line:
   ```
   GEMINI_API_KEY=your-key-here
   ```
   Get a free key at aistudio.google.com/apikey
5. Run the app:
   ```
   streamlit run app.py
   ```

## Files
- `app.py`: the Streamlit web app
- `step8_bot.py`: the simple terminal version
- `requirements.txt`: the libraries needed

## Limitations
- Scanned PDFs (photos of pages) are not supported yet
- The free Gemini tier can be busy at times