"""Streamlit web interface.  Run:  streamlit run app.py"""
import csv
import io
import os

import streamlit as st

import bot

st.set_page_config(page_title="Customer Support FAQ Bot", page_icon="💬")
st.title("💬 Customer Support FAQ Bot")
st.caption("Answers from the FAQ list. Unknown questions go to the support team.")

with st.sidebar:
    st.header("Settings")
    api_key = st.text_input(
        "Gemini API key", type="password", value=os.getenv("GEMINI_API_KEY", ""),
        help="Leave empty to run in offline keyword-matching mode.",
    ).strip()
    model = st.text_input("Model", value=os.getenv("GEMINI_MODEL", bot.DEFAULT_MODEL))
    st.info("Mode: AI (LLM)" if api_key else "Mode: Offline (keyword matching)")
    uploaded = st.file_uploader("Upload your own FAQ CSV", type="csv")
    if st.button("Clear chat"):
        st.session_state.messages = []

try:
    if uploaded:
        text = uploaded.getvalue().decode("utf-8-sig")
        faqs = bot.load_faqs(io.StringIO(text))
    else:
        faqs = bot.load_faqs()
except (ValueError, OSError, UnicodeDecodeError, csv.Error) as exc:
    st.error(f"Could not load the FAQ file: {exc}")
    st.stop()

st.session_state.setdefault("messages", [])

chat_tab, faq_tab, ticket_tab = st.tabs(["Chat", "FAQ list", "Escalated questions"])

# The input stays outside the tabs so that it remains at the bottom of the page.
question = st.chat_input("Type your question...")
if question and question.strip():
    history, last = [], None
    for m in st.session_state.messages:
        if m["role"] == "user":
            last = m["content"]
        elif last:
            history.append({"question": last, "answer": m["content"]})
    with st.spinner("Thinking..."):
        result = bot.get_response(question, faqs, api_key, model.strip(), history)
    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append({
        "role": "assistant", "content": result["answer"],
        "escalated": result["escalated"], "warning": result["warning"],
    })

with chat_tab:
    with st.chat_message("assistant"):
        st.write("Hello! How can I help you today?")
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            if m.get("warning"):
                st.caption(m["warning"])
            if m.get("escalated"):
                st.warning(m["content"])
            else:
                st.write(m["content"])

with faq_tab:
    st.dataframe(faqs, hide_index=True)

with ticket_tab:
    # Intended for the support staff (demo project, so there is no login).
    tickets = bot.read_escalations()
    if tickets:
        st.metric("Escalated questions", len(tickets))
        st.dataframe(tickets, hide_index=True)
        st.download_button(
            "Download CSV", data=bot.ESCALATION_PATH.read_bytes(),
            file_name="escalated_questions.csv", mime="text/csv",
        )
    else:
        st.write("No escalated questions yet.")
