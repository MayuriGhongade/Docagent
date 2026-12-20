"""Retrieval evaluation: Hit@k and MRR on a small labelled QA set.
Run from the project root: python -m eval.run_eval"""
import json
import sys
import tempfile
from pathlib import Path

from app import config
from app.ingest import ingest_dir
from app.vectorstore import VectorStore

ROOT = Path(__file__).resolve().parent.parent


def evaluate(k: int = config.TOP_K, verbose: bool = True) -> dict:
    qa = json.loads((ROOT / "eval" / "qa.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        store = VectorStore(Path(tmp))
        ingest_dir(store, ROOT / "data" / "sample_docs")
        hits = rr = ans = 0
        for item in qa:
            res = store.search(item["q"], k)
            rank = next((i + 1 for i, (c, _) in enumerate(res) if c.source == item["source"]), None)
            has_answer = any(item["must_contain"].lower() in c.text.lower() for c, _ in res)
            hits += rank is not None
            rr += 1 / rank if rank else 0
            ans += has_answer
            if verbose:
                print(f"{'OK ' if rank == 1 else 'MISS'} rank={rank} answer_in_topk={has_answer} | {item['q']}")
    n = len(qa)
    out = {"questions": n, f"hit@{k}": hits / n, "mrr": round(rr / n, 3), f"answer_in_top{k}": ans / n}
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    evaluate(int(sys.argv[1]) if len(sys.argv) > 1 else config.TOP_K)
