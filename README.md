# DocuMind

A RAG (Retrieval-Augmented Generation) app that lets you upload a PDF, Word (.docx) or text file and ask questions about it.

## Features
- Upload PDF, DOCX or TXT files
- Ask questions in plain English
- Answers are based on the retrieved parts of your document
- View the source chunks and similarity scores behind each answer
- Table extraction for PDF and Word files

## Pipeline
Document → Text extraction → Chunking → Embeddings → FAISS → Retrieval → LLM → Answer

## Tech stack
- Streamlit (interface)
- pdfplumber (PDF text and tables)
- python-docx (Word files)
- sentence-transformers, `all-MiniLM-L6-v2` (embeddings)
- FAISS (vector search)
- Groq, `openai/gpt-oss-120b` (answers)

## How it works
1. Text is extracted from the uploaded file.
2. It is split into chunks of up to 800 characters, with a 150-character overlap.
3. Each chunk is converted into an embedding and stored in FAISS.
4. The 4 chunks closest to your question are retrieved.
5. The model answers using those chunks.

## Run it locally
1. Create a virtual environment: `python -m venv venv`
2. Activate it: `venv\Scripts\activate` (Mac/Linux: `source venv/bin/activate`)
3. Install the libraries: `pip install -r requirements.txt`
4. Create a `.env` file containing `GROQ_API_KEY=your_key`
5. Start the app: `streamlit run app.py`

## What I improved
- **Tables:** columns in my PDF were getting mixed up, so tables are now read row by row and kept in their original place.
- **Page numbers:** the model mistook question numbers for page numbers, so the app now takes page numbers from the chunk data.

## Limitations
- Scanned PDFs and text inside images are not read.
- Old `.doc` files are not supported.
- The model sometimes adds general knowledge that isn't in the document. Check the sources shown.
- Retrieved text is sent to Groq, so avoid uploading confidential documents.