"""
Part 4 - Streamlit UI for the Mini Knowledge Agent.

Run with:
    streamlit run streamlit_app.py
"""

import logging

import streamlit as st

from agent import answer_question

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

st.set_page_config(page_title="Knowledge Agent", page_icon="🧠", layout="centered")

st.title("🧠 Mini Knowledge Agent")
st.caption(
    "Ask a question - it's answered using articles scraped, enriched, and embedded "
    "from the knowledge base."
)

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Number of sources to retrieve", min_value=1, max_value=10, value=5)
    st.markdown("---")
    st.markdown(
        "**Pipeline:**\n\n"
        "1. Scrape → MongoDB (`main.py`)\n"
        "2. Enrich with Gemini (`enrich.py`)\n"
        "3. Embed + build FAISS index (`build_vector_index.py`)\n"
        "4. Search → Summarize → Respond (this app)"
    )

if "history" not in st.session_state:
    st.session_state.history = []

for entry in st.session_state.history:
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])

question = st.chat_input("Ask a question about the knowledge base...")

if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base and generating an answer..."):
            try:
                result = answer_question(question, top_k=top_k)
            except FileNotFoundError as exc:
                st.error(str(exc))
                st.stop()
            except Exception as exc:
                st.error(f"Something went wrong: {exc}")
                st.stop()

        st.markdown(result["answer"])

        if result["sources"]:
            with st.expander(f"📚 Sources ({len(result['sources'])})"):
                for src in result["sources"]:
                    st.markdown(
                        f"**[{src.get('title')}]({src.get('url')})**  \n"
                        f"Score: {src.get('score'):.3f} | "
                        f"Difficulty: {src.get('difficulty')} | "
                        f"Tags: {', '.join(src.get('tags') or [])}"
                    )

    st.session_state.history.append({"role": "assistant", "content": result["answer"]})
