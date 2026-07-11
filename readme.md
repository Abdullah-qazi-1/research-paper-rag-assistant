# Research Assistant

Read, question, and compare research papers in one place — an AI-powered assistant that lets you upload multiple academic papers and ask questions, summarize, compare, and extract methodology, limitations, and research gaps, all grounded strictly in the papers themselves.

## Demo Video

📺 [Watch the demo video](https://drive.google.com/file/d/1R4HUmp3Q633jkaqoo1Qv9EVoGa4pSUee/view?usp=sharing)

## Screenshot

![Research Assistant home screen](home.png)

## Features

- **Upload multiple PDF research papers** — automatic text extraction (column-aware, so two-column academic layouts are read correctly)
- **Ask** — free-form Q&A grounded strictly in the uploaded papers, with per-paper retrieval so every selected paper contributes to the answer
- **Summarize** — structured summary of a single paper (problem statement, methodology, findings, conclusion)
- **Compare** — side-by-side comparison of two papers (objective, methodology, dataset, results, limitations)
- **Research Gaps** — identifies gaps explicitly or implicitly mentioned across selected papers
- **Methodology** — extracts and explains the methodology/approach used
- **Limitations** — lists stated or implied limitations
- **Future Work** — suggests concrete next steps tied to each paper's gaps and limitations
- **Literature Review** — synthesizes a literature review across all selected papers
- **Export to PDF** — download any generated result as a PDF
- **Section-aware chunking** — text is split by detected sections (Abstract, Methodology, Results, etc.) so retrieval can be exact rather than purely similarity-based

## Tech Stack

**Backend**
- FastAPI — REST API
- ChromaDB — local persistent vector store
- Sentence-Transformers (`all-MiniLM-L6-v2`) — local embeddings, no API cost
- Groq (Llama 3.3 70B) — LLM for generation, via `langchain-groq`
- PyMuPDF (`fitz`) — column-aware PDF text extraction
- `fpdf2` — PDF export

**Frontend**
- Vanilla HTML/CSS/JavaScript — no framework, talks directly to the FastAPI backend

## Project Structure

```
multiple_research_paper_rag/
├── backend/
│   ├── api/                  # FastAPI route handlers
│   │   ├── routes_upload.py  # Upload, list, delete papers
│   │   ├── routes_query.py   # /ask endpoint
│   │   ├── routes_tasks.py   # Summarize, Compare, Gaps, Methodology, etc.
│   │   └── routes_export.py  # PDF export
│   ├── core/                 # Core RAG pipeline
│   │   ├── pdf_loader.py     # Column-aware PDF text extraction
│   │   ├── section_detector.py # Splits paper text into labeled sections
│   │   ├── chunking.py       # Token-bounded, section-aware chunking
│   │   ├── embeddings.py     # Local embedding model
│   │   ├── vectorstore.py    # ChromaDB wrapper (semantic + deterministic lookup)
│   │   ├── rag_chain.py      # Retrieval + prompt + LLM orchestration
│   │   ├── prompts.py        # Task-specific prompt templates
│   │   ├── pdf_export.py     # Result-to-PDF export
│   │   └── config.py         # Centralized settings
│   ├── models/                # Pydantic request/response schemas
│   ├── main.py                # FastAPI app entrypoint
│   └── requirements.txt
├── frontend/
│   ├── index.html
│   ├── script.js
│   └── style.css
└── setup.py
```

## Setup & Installation

### Prerequisites
- Python 3.10+
- A [Groq API key](https://console.groq.com) (free tier available)

### Backend

```bash
cd backend
python -m venv ../venv
../venv/Scripts/activate        # Windows
# source ../venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
```

Create a `.env` file inside `backend/`:

```
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
```

Run the backend:

```bash
uvicorn main:app --reload
```

The API will be available at `http://127.0.0.1:8000`.

### Frontend

Open `frontend/index.html` directly in your browser, or serve it with any static file server. Make sure `API_BASE_URL` in `script.js` points to your running backend.

## How Retrieval Works

- Each uploaded paper is split into labeled sections (Abstract, Methodology, Results, etc.) using heading detection.
- For direct questions about a known section (e.g. "give me the abstract"), the app does a **deterministic lookup** by section metadata — no semantic search needed, so it's exact.
- For open-ended questions, or when multiple papers are selected, retrieval happens **per paper** — every selected paper is guaranteed to contribute context to the final answer, instead of one global similarity search where one paper's chunks could crowd out the rest.

## License

This project was built for educational purposes.