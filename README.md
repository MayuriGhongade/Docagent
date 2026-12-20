# DocuAgent: RAG + Agentic Document Assistant

Ask questions about your own PDF/TXT/MD documents. A **LangGraph agent** decides how to answer:
search the documents (RAG), call a calculator tool, list documents, or reply to small talk.
If retrieval looks weak, the agent **rewrites the query and retries once** before answering,
and it says "I couldn't find this" instead of making things up.

**Stack:** Python, LangGraph, FAISS, scikit-learn / sentence-transformers, FastAPI, Streamlit, pytest.

## Architecture

```
            +--> calculator tool ------------------+
question -> route --> list_documents tool ---------+--> answer
            +--> chitchat -------------------------+
            +--> retrieve -> grade --relevant--> generate (LLM or extractive) -> answer + sources
                     ^          |
                     +-rewrite--+ (not relevant, 1 retry)
```

- `app/chunking.py`  sentence-aware chunks with overlap
- `app/embeddings.py` offline hashed embeddings (default) or sentence-transformers (`EMBEDDING_BACKEND=st`)
- `app/vectorstore.py` FAISS inner-product index (cosine on normalised vectors), saved to disk
- `app/agent.py` LangGraph state machine (route / retrieve / grade / rewrite / generate / tools)
- `app/llm.py` any OpenAI-compatible API (Groq, OpenAI, Ollama...); offline extractive fallback with no key
- `app/api.py` FastAPI: `POST /ingest`, `POST /ask`, `GET /health`
- `ui.py` Streamlit chat UI showing sources and the agent's step-by-step trace
- `eval/run_eval.py` retrieval evaluation (Hit@k, MRR)

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env        # add LLM_API_KEY for real LLM answers (optional)
python -m app.ingest data/sample_docs
uvicorn app.api:app --reload          # terminal 1
streamlit run ui.py                   # terminal 2
pytest -q                             # tests
python -m eval.run_eval               # retrieval evaluation
```

For better semantic search: `pip install sentence-transformers` and set `EMBEDDING_BACKEND=st`.
To enable LLM answers: set `LLM_API_KEY` (and `LLM_BASE_URL`/`LLM_MODEL`), e.g. a free Groq key.

## What I tested (and what I did not)

- 10 pytest tests: chunking, safe calculator (rejects code injection), search, save/load, agent routing,
  out-of-scope refusal, source filtering, and the full API flow.
- Retrieval eval on 12 questions over 3 sample docs: Hit@4 = 1.0, MRR = 1.0. **Caveat:** the sample set is
  tiny (7 chunks), so this proves the pipeline works, not that it scales. Add your own documents and
  questions to `eval/qa.json` and re-run to get a meaningful number.
- Not yet tested: the LLM generation path against a live API (needs your key) and the Streamlit UI in a browser.

## Ideas to extend (good interview talking points)

- Hybrid search (BM25 + vectors) and a cross-encoder re-ranker
- LLM-based answer grading / faithfulness checks (RAGAS-style)
- Conversation memory, streaming responses, Docker + deployment
- A web-search or SQL tool for the agent

## Resume bullets (use only after you have run it yourself)

- Built DocuAgent, a RAG document assistant with a LangGraph agent that routes between retrieval, a calculator tool and small talk, with a query-rewrite retry when retrieval confidence is low.
- Implemented sentence-aware chunking, FAISS vector search and cited answers; exposed through a FastAPI backend and Streamlit UI.
- Wrote 10 pytest tests and a Hit@k / MRR retrieval evaluation script.

## Interview questions to prepare

1. Why chunk with overlap? What happens if chunks are too big or too small?
2. Hash embeddings vs sentence-transformers: trade-offs? When would you switch?
3. How does the agent decide the route, and what would you change to use an LLM router?
4. How do you reduce hallucination here? (grounding prompt, relevance grading, refusal)
5. How would you evaluate answer quality, not just retrieval?
6. How would you scale this to 100k documents? (vector DB, async ingestion, caching)
