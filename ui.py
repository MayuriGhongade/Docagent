
"""Streamlit UI. Run (with the API running): streamlit run ui.py"""

import os
import httpx
import streamlit as st

# API configuration
API = os.getenv("API_URL", "http://localhost:8000")

# Page configuration
st.set_page_config(
    page_title="DocuAgent",
    page_icon="📄",
    layout="wide"
)

st.title("📄 DocuAgent")
st.caption("Ask questions about your documents. RAG + LangGraph agent.")

# Sidebar - Document Upload
with st.sidebar:
    st.header("Upload Documents")

    up = st.file_uploader(
        "Upload PDF / TXT / MD",
        type=["pdf", "txt", "md"]
    )

    if up and st.button("Ingest Document"):
        try:
            with st.spinner("Processing document..."):
                r = httpx.post(
                    f"{API}/ingest",
                    files={
                        "file": (
                            up.name,
                            up.getvalue()
                        )
                    },
                    timeout=120
                )

            if r.status_code == 200:
                st.success("Document ingested successfully!")
                st.json(r.json())
            else:
                st.error(f"Ingestion failed: {r.status_code}")
                st.error(r.text)

        except httpx.RequestError as e:
            st.error(f"API connection error: {e}")

    # API Health Check
    st.divider()
    st.subheader("API Status")

    try:
        health = httpx.get(
            f"{API}/health",
            timeout=5
        )

        if health.status_code == 200:
            st.success("API Connected")
            st.json(health.json())
        else:
            st.error(f"API Error: {health.status_code}")

    except httpx.RequestError:
        st.warning(
            "API not reachable. Start it with: "
            "uvicorn app.api:app --reload"
        )


# Main Chat Interface
st.subheader("Chat with your Documents")

q = st.chat_input("Ask a question about your documents...")

if q:
    st.chat_message("user").write(q)

    try:
        with st.spinner("Finding your answer..."):
            r = httpx.post(
                f"{API}/ask",
                json={"question": q},
                timeout=120
            )

        if r.status_code == 200:
            d = r.json()

            with st.chat_message("assistant"):
                st.write(d.get("answer", "No answer returned."))

                sources = d.get("sources", [])

                if sources:
                    st.caption(
                        "Sources: " + ", ".join(sources)
                    )

                with st.expander("Agent Trace"):
                    for step in d.get("trace", []):
                        st.code(step)

        else:
            st.error(f"Request failed: {r.status_code}")
            st.error(r.text)

    except httpx.RequestError as e:
        st.error(f"API connection error: {e}")

