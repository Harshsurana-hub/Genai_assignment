"""Streamlit web UI for the Employee Handbook & Workplace Policy Chatbot."""

import os
from pathlib import Path
import streamlit as st

from cli import build_or_load_index
from policy_bot.responder import answer_policy_question

st.set_page_config(page_title="PolicyGuard — Rulebook Assistant", page_icon="📘", layout="wide")

st.title("📘 PolicyGuard — Employee Handbook Assistant")
st.caption("BM25Okapi + MMR Diversity Reranking · Strictly grounded in workplace policy")

with st.sidebar:
    st.header("Handbook Index")
    pdf_path = Path(os.getenv("HANDBOOK_PDF", "./data/Employee Handbook and Workplace Policy Guide.pdf"))
    rebuild = st.button("Rebuild Index")
    index = build_or_load_index(pdf_path=pdf_path, rebuild=rebuild)
    st.success(f"Indexed {len(index.clauses)} policy clauses")
    top_k = st.slider("Clauses to retrieve", min_value=1, max_value=6, value=3)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask about attendance, leave, remote work, or workplace rules..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    matches = index.search(prompt, top_k=top_k)
    reply = answer_policy_question(prompt, matches)

    with st.chat_message("assistant"):
        st.markdown(reply.answer)
        if reply.matches:
            with st.expander("View Retrieved Policy Clauses"):
                for m in reply.matches:
                    st.markdown(
                        f"**{m.clause.section_title}** (Page {m.clause.page_number}, BM25={m.score})\n\n"
                        f"> {m.clause.text}"
                    )

    st.session_state.messages.append({"role": "assistant", "content": reply.answer})
