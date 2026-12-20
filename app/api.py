"""FastAPI backend. Run: uvicorn app.api:app --reload"""
import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from .agent import ask, build_agent
from .ingest import ingest_file
from .vectorstore import VectorStore

app = FastAPI(title="DocuAgent", description="RAG + agentic document assistant")
store = VectorStore.load()
agent = build_agent(store)


class Question(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok", "documents": store.sources(), "chunks": len(store.chunks)}


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".pdf", ".txt", ".md"}:
        raise HTTPException(400, "Only .pdf, .txt, .md files are supported")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / Path(file.filename).name
        with open(path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        n = ingest_file(store, path)
    store.save()
    return {"file": file.filename, "chunks_added": n}


@app.post("/ask")
def ask_endpoint(body: Question):
    if not body.question.strip():
        raise HTTPException(400, "Question is empty")
    return ask(agent, body.question)
