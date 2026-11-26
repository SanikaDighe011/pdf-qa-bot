# PDF Q&A Bot (RAG)

Ask questions about a PDF. The bot finds the most relevant parts using
embeddings + ChromaDB, then Gemini answers using only those parts.

## Setup
1. pip install -r requirements.txt
2. Create a .env file with: GEMINI_API_KEY=your-key
3. Put a PDF named document.pdf in the folder
4. python step8_bot.py