# AI Study Assistant | Simple RAG with LangChain and Groq

Live demo: https://ai-study-assistant-rag-3cujibtj78cu6h2cwrcktq.streamlit.app/

Upload lecture PDFs, ask questions and inspect the passages behind each answer. The assistant uses retrieval-augmented generation (RAG) with local Hugging Face embeddings, FAISS and GPT-OSS 120B via Groq.

Ask **“What is CPU scheduling?”** and then **“Explain it with an example.”** The assistant uses up to three previous exchanges to interpret follow-ups. Open **View Retrieved Sources** to compare the answer with the original text and PDF page numbers.

Use Streamlit for one or more PDFs, or the terminal for a single PDF. Both interfaces share the same retrieval and generation code.

## Files

| File | Purpose |
| --- | --- |
| `src/document_loader.py` | Reads each PDF with pypdf, records the filename and page number, and splits the text into chunks. |
| `src/vector_store.py` | Embeds the chunks, builds an in-memory FAISS index and returns a retriever. |
| `src/rag.py` | Keeps source metadata separate from the prompt, builds the prompt and calls Groq through LangChain’s `ChatOpenAI` client. |
| `app.py` | Handles PDF uploads, document processing and chat in Streamlit. |
| `main.py` | Accepts a local PDF path and runs a question loop in the terminal. |
| `.env.example` | Provides a template for local API settings. |
| `pyproject.toml` | Declares the Python requirement and project dependencies. |
| `uv.lock` | Records resolved dependency versions for reproducible installs. |
| `assets/` | Contains the two screenshots in the demo below. |

## Run in VS Code

Use Python 3.12 and [install uv](https://docs.astral.sh/uv/getting-started/installation/). Open the project folder in VS Code and start a terminal in the directory containing `pyproject.toml`.

### Windows PowerShell

```powershell
uv sync
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

### macOS or Linux

```bash
uv sync
test -f .env || cp .env.example .env
```

Both setups keep an existing `.env` file. Select the project’s `.venv` interpreter in VS Code if you use the editor’s Run button.

### Configure Groq

Create a [Groq API key](https://console.groq.com/keys). Open `.env` and set these two variables, replacing any older OpenAI settings.

```dotenv
GROQ_API_KEY=your_actual_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

Replace the placeholder with your key. Keep `.env` in `.gitignore` and use placeholders only in `.env.example`. The Groq endpoint in `src/rag.py` should be `https://api.groq.com/openai/v1`.

### Start the Streamlit app

```sh
uv run streamlit run app.py
```

1. Open the local URL printed in the terminal.
2. Select one or more lecture PDFs in **Upload Lectures**.
3. Click **Process Documents**. The first run downloads the embedding model from Hugging Face.
4. Ask a question and open **View Retrieved Sources** below the answer to inspect the text, filenames and PDF page numbers.

**Clear Chat** removes the displayed messages and keeps the current index. After changing the files, click **Process Documents** again to rebuild the index and reset the conversation.

### Run the terminal app

```sh
uv run main.py
```

Enter the path to one PDF. Each answer is followed by the retrieved passages, filenames and page numbers. Type `clear` to reset the conversation while keeping the index, or `exit` to quit.

## Pipeline

### Indexing

1. `PdfReader` extracts text from each page. The loader skips empty pages and assigns each LangChain document a filename and a one-based PDF page number.
2. `RecursiveCharacterTextSplitter` splits each page into chunks of up to 500 characters with up to 100 characters of overlap.
3. `HuggingFaceEmbeddings` uses `sentence-transformers/all-MiniLM-L6-v2` locally to turn each chunk into a vector.
4. FAISS stores the vectors in memory. The app reuses this index across questions until the session ends or the user processes documents again.

### Answering a question

1. For the first question, FAISS searches using the question alone. On later turns, the app combines the previous user question with the current one and retrieves up to three chunks.
2. LangChain sends Groq the system instructions, up to three completed question-and-answer pairs, the retrieved text and the current question. The prompt asks the model to use history to understand the question and the retrieved text as evidence.
3. `StrOutputParser` returns the answer. The app reads filenames and page numbers directly from the retrieved documents’ metadata.
4. Streamlit stores the chunks alongside each answer in the session. Expand **View Retrieved Sources** under any answer to review its original chunks. The terminal prints them immediately.

The source list shows what the retriever selected. A passage can appear there even when it does not support the answer.

## Try these questions

Use a lecture on CPU scheduling and ask the first two questions in sequence.

| Question or action | What to check |
| --- | --- |
| What is CPU scheduling? | Compare the explanation with the retrieved pages. |
| Explain it again in simpler words. | The answer should stay on CPU scheduling. |
| Write three MCQs about the ready queue. Put the answers at the end. | Check each answer against the source text. |
| Clear the chat, then ask “What time is it in New York?” | The assistant should acknowledge that the lecture lacks live time information. |

## Demo
link if you need to try  demo:https://ai-study-assistant-rag-3cujibtj78cu6h2cwrcktq.streamlit.app/
These screenshots show the earlier interface. The current version displays pages in **View Retrieved Sources** below each response.

### An answer with a page citation

The assistant explains how the scheduler selects a process from the ready queue and cites page 6 of *Lecture 9 CPU Scheduling 1.pdf*.

![CPU Scheduling Answer](assets/Screenshot%202026-12-12%20232053.png)

### A question outside the lecture

When asked for the current time in New York, the assistant says it lacks enough information to answer.

![Out of Scope Question](assets/Screenshot%202026-12-12%20232129.png)

## Reading the code

Start with `load_and_split()` in `src/document_loader.py`. Follow the chunks into `create_retriever()` in `src/vector_store.py`. Then read `create_chain()` and `ask()` in `src/rag.py`. Finish with `main.py` for the simplest example of how the pieces fit together, or `app.py` for the Streamlit session logic.

## Validation and limitations

The screenshots document two manual checks on one lecture in the earlier interface. They do not test conversation memory or the new source panel.

- **Changing topics** can affect retrieval because the previous question is always included when history exists. Clear the chat before switching subjects.
- **Long conversations** remain visible in Streamlit, but only the last three completed exchanges reach the model. Restate older details when needed.
- **Lecture coverage** depends on the three retrieved chunks. Ask about individual topics when a full lecture spans many pages.
- **Page numbers** count PDF pages starting at 1. Printed slide numbers may differ.
- **PDF extraction** requires selectable text. Run OCR on image-only scans. If pypdf reports a missing AES dependency, run `uv add cryptography` and restart the app.

## Privacy

The machine running the app extracts PDF text, generates embeddings and searches the index. Groq receives the current question, retrieved text and up to three previous exchanges. The app keeps filename and page metadata out of the prompt, though those details may appear in lecture text or messages. Only upload material you have permission to share.

## 👨‍💻 Authors

- [Youssef Eldawey](https://github.com/youssefeldawey0)
- [Rawan Ibrahim](https://github.com/rawan071)

## Copyright

Copyright © 2026 Youssef Eldawey & Rawan Ibrahim.
All rights reserved.
