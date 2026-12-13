import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.document_loader import load_and_split
from src.vector_store import create_retriever
from src.rag import create_chain, ask


project_dir = Path(__file__).resolve().parent
load_dotenv(project_dir / ".env")

st.set_page_config(
    page_title="AI Study Assistant",
    page_icon="📚",
)

st.title("📚 AI Study Assistant")

api_key = os.getenv("GROQ_API_KEY")
model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

st.caption(f"Upload your lectures and ask questions using {model_name}.")

if not api_key or api_key in ("your_api_key_here", "your_actual_api_key"):
    st.warning("Add your Groq API key to the .env file.")
    st.stop()


# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "chain" not in st.session_state:
    st.session_state.chain = None


# Upload PDF files
with st.sidebar:

    st.header("📂 Upload Lectures")

    uploaded_files = st.file_uploader(
        "Choose your PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("Process Documents"):

        if not uploaded_files:
            st.warning("Please upload at least one PDF.")

        else:
            with st.spinner("Processing documents..."):

                chunks = []

                for file in uploaded_files:
                    chunks.extend(load_and_split(file))

                if not chunks:
                    st.error("No text found in the uploaded PDFs.")
                    st.stop()

                retriever = create_retriever(chunks)
                chain = create_chain(api_key, model_name)

                st.session_state.retriever = retriever
                st.session_state.chain = chain
                st.session_state.messages = []

                st.success("Documents processed successfully!")
                st.write(f"Total PDFs: {len(uploaded_files)}")
                st.write(f"Total Chunks: {len(chunks)}")

    if st.button("Clear Chat"):
        st.session_state.messages = []


# Check if documents are processed
if st.session_state.retriever is None:
    st.info("Upload your lectures and click Process Documents to start.")
    st.stop()


# Display chat history and retrieved sources
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):

            with st.expander("📖 View Retrieved Sources"):

                for i, doc in enumerate(message["sources"], start=1):

                    file_name = Path(doc.metadata["source"]).name
                    page_number = doc.metadata["page"]

                    st.markdown(f"**Source {i}**")
                    st.text(f"File: {file_name}")
                    st.text(f"Page: {page_number}")

                    st.text(doc.page_content)

                    st.divider()


# Student question
question = st.chat_input("Ask anything about your lectures...")

if question and question.strip():

    question = question.strip()

    # Prepare the last 3 conversation turns.
    history = [
        {
            "role": message["role"],
            "content": message["content"]
        }
        for message in st.session_state.messages[-6:]
    ]

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Finding an answer..."):

            try:
                answer, docs = ask(
                    question,
                    st.session_state.retriever,
                    st.session_state.chain,
                    history=history,
                    return_sources=True
                )

            except Exception:
                st.error(
                    "Request failed. Check your API key, "
                    "model availability, quota and connection."
                )
                st.stop()

    # Save the question and answer with their sources.
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": docs
        }
    )

    st.rerun()
