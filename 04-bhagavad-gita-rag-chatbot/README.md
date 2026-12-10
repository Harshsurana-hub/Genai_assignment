# Project-04: GitaGuide AI (Bhagavad-Gita RAG Chatbot)

A simple, beginner-friendly Retrieval-Augmented Generation (RAG) chatbot built in Python using the same stack as Projects 01 and 02 (`pypdf`, `langchain-text-splitters`, `sentence-transformers`, `chromadb`, `google-generativeai`, and `flask`).

## Project Structure

- `clean_pdf.py` — Extracts and cleans text from `/Users/harshsurana/Desktop/bhagavad-gita-in-english-source-file.pdf` into `cleaned_bhagavad_gita.txt`.
- `store_vectors.py` — Splits the cleaned text into chunks, creates embeddings with `all-MiniLM-L6-v2`, and stores them in `./chroma_db`.
- `chatbot.py` — Terminal (CLI) RAG chatbot using Gemini.
- `app.py` — Flask web server with a chat UI (`templates/index.html`, `static/css/style.css`, `static/js/app.js`).
- `.env` — Put your `GEMINI_API_KEY` here.

## Setup & Run

1. Activate the virtual environment:
   ```bash
   source .venv/bin/activate
   ```

2. Add your Gemini API key in `.env`:
   ```env
   GEMINI_API_KEY=your_actual_key_here
   ```

3. (Already run during setup, re-run if you change the PDF or chunk settings):
   ```bash
   python clean_pdf.py
   python store_vectors.py
   ```

4. Start the chatbot:
   - **Terminal chatbot:**
     ```bash
     python chatbot.py
     ```
   - **Web chatbot:**
     ```bash
     python app.py
     ```
     Then open `http://localhost:5000` in your browser.
