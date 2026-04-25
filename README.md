# Med_AI-platform
Med-AI platform for improving doctor patient interaction 
# Med AI Platform

Med AI Platform is a medical assistant project that combines speech processing, medical chat, retrieval-augmented generation (RAG), and prescription support in one system.

The backend is built with FastAPI and the frontend is a single HTML dashboard. The application is designed for experimentation and learning workflows in clinical-assistant style use cases.

## What This Project Does

- Transcribes medical audio using Whisper or Vosk
- Generates doctor-focused and patient-friendly summaries
- Performs speaker recognition from transcript text
- Answers medical questions using a chat endpoint with RAG context
- Extracts medicine names from transcript content
- Generates AI-assisted prescription drafts from transcript or typed symptoms
- Reads prescription images/PDFs with OCR and extracts medicine names

## How It Works

1. Audio or text input is sent to backend APIs.
2. The system uses LLM prompts to generate summaries and answers.
3. The RAG module retrieves relevant chunks from local medical PDFs.
4. Agent modules orchestrate chat, safety handling, and prescription flows.
5. The frontend displays transcript, summaries, chat responses, and prescription outputs.

## Main Components

- `backend/main.py`: FastAPI app and API routes
- `backend/rag_system.py`: local RAG pipeline (embeddings + FAISS + reranking)
- `backend/llm.py`: Groq LLM client wrapper
- `backend/agents/`: chat, safety, orchestration, and prescription logic
- `backend/prescription_reader.py`: OCR pipeline for prescriptions
- `frontend/index.html`: web dashboard UI

## Project Structure

```text
med-ai-platform/
  backend/
    main.py
    llm.py
    rag_system.py
    rag_config.py
    prescription_reader.py
    memory.py
    agents/
    langchain_setup/
    prompts/
    rag/
  frontend/
    index.html
  start-server.sh
```

## Prerequisites

- Python 3.10+
- macOS/Linux shell (examples use bash)
- Groq API key
- Optional for OCR support:
  - `tesseract`
  - `poppler`

## Installation

From project root:

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip

pip install fastapi uvicorn python-multipart pydantic python-dotenv groq
pip install sentence-transformers faiss-cpu numpy PyPDF2 pdfplumber pillow pytesseract
pip install langchain langchain-core langchain-community langchain-classic
```

Create `backend/.env`:

```env
GROQ_API_KEY=your_api_key_here
# Optional
# GROQ_MODEL=llama-3.1-8b-instant
```

## Run The App

Option 1 (quick start script):

```bash
bash start-server.sh
```

Option 2 (direct backend start):

```bash
cd backend
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Then open:

- API docs: `http://localhost:8000/docs`
- Frontend: open `frontend/index.html` in a browser

## Key API Endpoints

- `GET /` - health check
- `POST /transcribe` - audio transcription (`stt_engine=whisper|vosk`)
- `POST /summarize` - doctor and patient summaries
- `POST /summarize-symptoms` - summaries from symptom text
- `POST /speaker-recognition` - speaker labeling from text
- `POST /chat` - medical Q&A (with RAG-aware behavior)
- `POST /ai-prescription` - AI-assisted prescription draft
- `POST /prescription/read` - OCR for prescription image/PDF
- `POST /retrieve` - manual RAG retrieval
- `GET /rag/status` - RAG status
- `POST /rag/rebuild` - rebuild RAG index

## Example Requests

Chat:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"What is metformin used for?"}'
```

Retrieve context:

```bash
curl -X POST http://localhost:8000/retrieve \
  -H "Content-Type: application/json" \
  -d '{"query":"hypertension treatment","top_k":3}'
```

## Testing

Run the RAG test script:

```bash
python backend/run_tests.py
```

Additional test files are available at project root (`test_*.py`) for targeted checks.

## Important Note

This project provides AI-assisted outputs for educational and prototyping purposes. It is not a replacement for clinical judgment. Any medical recommendation must be reviewed by a qualified healthcare professional.
