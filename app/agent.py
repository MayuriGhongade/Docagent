"""LangGraph agent: route -> (retrieve -> grade -> [rewrite -> retrieve] -> generate) | calculator | chitchat."""
import re
from typing import TypedDict

from langgraph.graph import END, StateGraph

from . import config, llm
from .tools import calculator, list_documents
from .vectorstore import VectorStore

MATH_RE = re.compile(r"^[\s\d\.\+\-\*/\(\)%\^]+$")
GREET_RE = re.compile(r"^\s*(hi|hello|hey|thanks|thank you|good (morning|evening))\b", re.I)


class AgentState(TypedDict, total=False):
    question: str
    query: str
    route: str
    hits: list
    relevant: bool
    attempts: int
    answer: str
    sources: list
    trace: list


def build_agent(store: VectorStore):
    def log(state, msg):
        return state.get("trace", []) + [msg]

    def route(state: AgentState):
        q = state["question"].strip().rstrip("?= ")
        q_expr = q.lower().replace("what is", "").replace("calculate", "").replace("^", "**").strip()
        if q_expr and MATH_RE.match(q_expr.replace("**", "^")) and any(c.isdigit() for c in q_expr):
            r = "calculator"
        elif GREET_RE.match(state["question"]):
            r = "chitchat"
        elif re.search(r"\b(list|which|what)\b.*\b(documents|files)\b", state["question"], re.I):
            r = "list_docs"
        else:
            r = "rag"
        return {"route": r, "query": state["question"], "attempts": 0,
                "trace": log(state, f"route -> {r}")}

    def retrieve(state: AgentState):
        hits = store.search(state["query"], config.TOP_K)
        top = hits[0][1] if hits else 0.0
        return {"hits": hits, "attempts": state.get("attempts", 0) + 1,
                "trace": log(state, f"retrieve('{state['query'][:50]}') top_score={top:.2f}")}

    def grade(state: AgentState):
        hits = state.get("hits", [])
        ok = bool(hits) and hits[0][1] >= config.MIN_SCORE
        return {"relevant": ok, "trace": log(state, f"grade -> {'relevant' if ok else 'not relevant'}")}

    def rewrite(state: AgentState):
        if llm.llm_available():
            q = llm.chat([{"role": "user", "content":
                           "Rewrite this question as a short search query for a document search. "
                           f"Reply with the query only.\n\nQuestion: {state['question']}"}])
        else:
            q = " ".join(llm.keywords(state["question"]))
        return {"query": q or state["question"], "trace": log(state, f"rewrite -> '{q[:50]}'")}

    def generate(state: AgentState):
        hits = state.get("hits", [])
        if not state.get("relevant"):
            return {"answer": "I couldn't find this in the uploaded documents.", "sources": [],
                    "trace": log(state, "generate -> no relevant context")}
        ctx = [c.text for c, _ in hits]
        if llm.llm_available():
            blocks = "\n\n".join(f"[{i+1}] ({c.source}) {c.text}" for i, (c, _) in enumerate(hits))
            ans = llm.chat([
                {"role": "system", "content": "Answer ONLY from the context. Cite sources like [1]. "
                 "If the context does not contain the answer, say you don't know."},
                {"role": "user", "content": f"Context:\n{blocks}\n\nQuestion: {state['question']}"}])
            mode = "llm"
        else:
            ans = llm.extractive_answer(state["question"], ctx)
            mode = "extractive"
        top = hits[0][1]  # keep only sources whose best chunk is close to the top score
        srcs = sorted({c.source for c, sc in hits if sc >= 0.5 * top})
        return {"answer": ans, "sources": srcs, "trace": log(state, f"generate ({mode})")}

    def calc(state: AgentState):
        expr = state["question"].lower().replace("what is", "").replace("calculate", "")
        expr = expr.replace("^", "**").strip().rstrip("?= ")
        try:
            val = calculator(expr)
            ans = f"{expr} = {val:g}"
        except Exception:
            ans = "I couldn't evaluate that expression."
        return {"answer": ans, "sources": [], "trace": log(state, "tool: calculator")}

    def list_docs(state: AgentState):
        docs = list_documents(store)
        return {"answer": "Documents: " + (", ".join(docs) if docs else "none uploaded yet."),
                "sources": [], "trace": log(state, "tool: list_documents")}

    def chitchat(state: AgentState):
        return {"answer": "Hi! Ask me anything about your uploaded documents.", "sources": [],
                "trace": log(state, "chitchat")}

    g = StateGraph(AgentState)
    for name, fn in [("route", route), ("retrieve", retrieve), ("grade", grade), ("rewrite", rewrite),
                     ("generate", generate), ("calculator", calc), ("list_docs", list_docs),
                     ("chitchat", chitchat)]:
        g.add_node(name, fn)
    g.set_entry_point("route")
    g.add_conditional_edges("route", lambda s: {"rag": "retrieve"}.get(s["route"], s["route"]),
                            {"retrieve": "retrieve", "calculator": "calculator",
                             "list_docs": "list_docs", "chitchat": "chitchat"})
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges(
        "grade", lambda s: "generate" if s["relevant"] or s["attempts"] >= 2 else "rewrite",
        {"generate": "generate", "rewrite": "rewrite"})
    g.add_edge("rewrite", "retrieve")
    for n in ("generate", "calculator", "list_docs", "chitchat"):
        g.add_edge(n, END)
    return g.compile()


def ask(agent, question: str) -> dict:
    out = agent.invoke({"question": question})
    return {"answer": out["answer"], "sources": out.get("sources", []), "trace": out.get("trace", [])}
