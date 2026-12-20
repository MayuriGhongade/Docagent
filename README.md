# DocuAgent: RAG + Agentic Document Assistant

Ask questions about your own **PDF, TXT and Markdown** documents and get answers with sources.

DocuAgent uses a **LangGraph agent** that decides how to answer each question:

- 🔎 search your documents (RAG)
- 🧮 call a calculator tool
- 📄 list the documents that have been ingested
- 💬 reply to small talk

If retrieval looks weak, the agent **rewrites the query and retries once** before answering. If it still can't find support in your documents, it says *"I couldn't find this"* instead of making things up.

**Tech stack:** Python · LangGraph · FAISS · scikit-learn / sentence-transformers · FastAPI · Streamlit · pytest

---

## Features

- **Agentic routing**: a state machine picks between retrieval, tools and chit-chat.
- **Self-correcting retrieval**: relevance grading plus one automatic query rewrite and retry.
- **Grounded answers**: responses cite their source documents; no answer is better than a made-up one.
- **Works offline**: hashed embeddings and an extractive answer fallback need no API key.
- **Bring your own LLM**: any OpenAI-compatible API (Groq, OpenAI, Ollama, ...).
- **Visible reasoning**: the Streamlit UI shows sources and the agent's step-by-step trace.
- **Measurable quality**: a retrieval evaluation script reports Hit@k and MRR.

## Architecture

```
            +--> calculator tool ------------------+
question -> route --> list_documents tool ---------+--> answer
            +--> chitchat -------------------------+
            +--> retrieve -> grade --relevant--> generate (LLM or extractive) -> answer + sources
                     ^          |
                     +-rewrite--+ (not relevant, 1 retry)
```

| Module | Purpose |
|---|---|
| `app/chunking.py` | Sentence-aware chunking with overlap |
| `app/embeddings.py` | Offline hashed embeddings (default) or sentence-transformers (`EMBEDDING_BACKEND=st`) |
| `app/vectorstore.py` | FAISS inner-product index (cosine similarity on normalised vectors), saved to disk |
| `app/agent.py` | LangGraph state machine: route / retrieve / grade / rewrite / generate / tools |
| `app/llm.py` | Any OpenAI-compatible API; offline extractive fallback when no key is set |
| `app/loaders.py` | Loads PDF, TXT and MD files |
| `app/ingest.py` | Ingestion pipeline: load, chunk, embed, index |
| `app/api.py` | FastAPI backend |
| `ui.py` | Streamlit chat UI |
| `eval/run_eval.py` | Retrieval evaluation (Hit@k, MRR) |
| `tests/` | pytest test suite |

## Project structure

```
docuagent/
├── app/
│   ├── agent.py
│   ├── api.py
│   ├── chunking.py
│   ├── config.py
│   ├── embeddings.py
│   ├── ingest.py
│   ├── llm.py
│   ├── loaders.py
│   ├── tools.py
│   └── vectorstore.py
├── data/sample_docs/     # example documents
├── eval/                 # retrieval evaluation
├── tests/                # unit tests
├── ui.py                 # Streamlit app
├── requirements.txt
└── .env.example
```

## Getting started

### 1. Clone and set up the environment

```bash
git clone https://github.com/MayuriGhongade/Docagent.git
cd Docagent
python -m venv venv
```

Activate the virtual environment:

```bash
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1

# macOS / Linux
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
# Windows (PowerShell)
copy .env.example .env

# macOS / Linux
cp .env.example .env
```

Adding an LLM key is **optional**. Without one, DocuAgent falls back to extractive answers.

| Variable | Description |
|---|---|
| `LLM_API_KEY` | API key for your LLM provider (e.g. a free Groq key) |
| `LLM_BASE_URL` | Base URL of the OpenAI-compatible endpoint |
| `LLM_MODEL` | Model name to use |
| `EMBEDDING_BACKEND` | Set to `st` to use sentence-transformers instead of hashed embeddings |

### 3. Ingest your documents

```bash
python -m app.ingest data/sample_docs
```

Point it at any folder containing `.pdf`, `.txt` or `.md` files.

### 4. Run the app

Start the API in one terminal:

```bash
uvicorn app.api:app --reload
```

Start the UI in a second terminal:

```bash
streamlit run ui.py
```

Then open the URL Streamlit prints (usually http://localhost:8501).

## API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/ingest` | Ingest documents into the vector store |
| `POST` | `/ask` | Ask a question; returns the answer, sources and agent trace |
| `GET` | `/health` | Health check |

Interactive docs are available at http://localhost:8000/docs once the API is running.

## Better semantic search

The default hashed embeddings work offline but are keyword-oriented. For true semantic search:

```bash
pip install sentence-transformers
```

Then set `EMBEDDING_BACKEND=st` in your `.env` and re-run ingestion.

## Testing and evaluation

```bash
pytest -q                    # run the test suite
python -m eval.run_eval      # retrieval evaluation (Hit@k, MRR)
```

## Example questions

With the bundled sample documents (leave policy, expense policy, IT support FAQ), try:

- *"How many days of annual leave do I get?"*
- *"What is the limit for meal expenses?"*
- *"How do I reset my password?"*
- *"What is 15% of 2400?"* (routes to the calculator tool)
- *"What documents do you have?"* (routes to the list-documents tool)

