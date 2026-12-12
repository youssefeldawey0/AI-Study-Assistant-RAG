# AI Study Assistant | Simple RAG with LangChain and Groq

Ask questions about your lecture PDFs and check the answers against the cited pages. The assistant uses retrieval-augmented generation (RAG) to find relevant passages with local Hugging Face embeddings and FAISS. It sends those passages and your question to GPT-OSS 120B through the Groq API.

Use Streamlit to study several lectures together or run the terminal app to test one PDF. Both interfaces share the same retrieval and generation code.

## Files

| File | Purpose |
| --- | --- |
| `src/document_loader.py` | Reads each PDF with pypdf, records the filename and page number, and splits the text into chunks. |
| `src/vector_store.py` | Embeds the chunks, builds an in-memory FAISS index and returns a retriever. |
| `src/rag.py` | Formats retrieved passages with source labels, builds the prompt and calls Groq through LangChain’s `ChatOpenAI` client. |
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
4. Ask a question and compare the answer with the cited PDF page.

**Clear Chat** removes the displayed messages and keeps the current index. After changing the files, click **Process Documents** again to rebuild the index and reset the conversation.

### Run the terminal app

```sh
uv run main.py
```

Enter the path to one PDF when prompted. Ask questions in the same terminal and type `exit` to quit.

## Pipeline

### Indexing

1. `PdfReader` extracts text from each page. The loader skips empty pages and assigns each LangChain document a filename and a one-based PDF page number.
2. `RecursiveCharacterTextSplitter` splits each page into chunks of up to 500 characters with up to 100 characters of overlap.
3. `HuggingFaceEmbeddings` uses `sentence-transformers/all-MiniLM-L6-v2` locally to turn each chunk into a vector.
4. FAISS stores the vectors in memory. The app reuses this index across questions until the session ends or the user processes documents again.

### Answering a question

1. The retriever embeds the question and selects the three closest chunks from the index.
2. The app adds the filename and page number to each passage and combines them with the question.
3. The prompt asks GPT-OSS 120B to use only the supplied passages, cite supporting pages and acknowledge missing information.
4. `StrOutputParser` returns the answer as text for Streamlit or the terminal.

## Try these questions

These examples use an operating systems lecture on CPU scheduling. Upload your own lecture and adjust the questions to match its content.

| Question | What to check |
| --- | --- |
| What is CPU scheduling? | The answer explains how a process gets CPU time and cites the lecture. |
| When can a CPU scheduling decision occur? | Compare the listed process transitions with the slide. |
| Write three MCQs about the ready queue. Put the answers at the end. | Check each answer against the retrieved passages. |
| What time is it in New York? | The assistant should acknowledge that the lecture lacks live time information. |

## Demo

### An answer with a page citation

The assistant explains how the scheduler selects a process from the ready queue and cites page 6 of *Lecture 9 CPU Scheduling 1.pdf*.

![CPU scheduling explanation with a citation to page 6 of the uploaded lecture](assets/cpu-scheduling.webp)

### A question outside the lecture

When asked for the current time in New York, the assistant says it lacks enough information to answer.

![The assistant acknowledges that the lecture cannot answer a live time question](assets/out-of-scope.webp)

## Reading the code

Start with `load_and_split()` in `src/document_loader.py`. Follow the chunks into `create_retriever()` in `src/vector_store.py`. Then read `create_chain()` and `ask()` in `src/rag.py`. Finish with `main.py` for the simplest example of how the pieces fit together, or `app.py` for the Streamlit session logic.

## Validation and limitations

The screenshots show two manual checks with one lecture. They illustrate a cited answer and a response to an unrelated question. Retrieval accuracy across other PDFs remains unmeasured.

- **Check the evidence.** Compare the retrieved context printed in the terminal with the cited PDF page. If the relevant passage is missing, try a more specific question. If it is present, check whether the answer reflects it accurately.
- **Keep questions self-contained.** Streamlit displays earlier messages, but the model receives only the current question and its retrieved passages.
- **Ask about one topic at a time.** Three chunks may omit material needed for a whole-lecture summary or quiz.
- **Check PDF text extraction.** Image-only scans need OCR first. If pypdf reports a missing AES dependency, run `uv add cryptography` and restart the app.

## Privacy

Embedding and retrieval run on the machine hosting the app. Groq receives the question, retrieved passages, filenames and page numbers. The terminal may also display lecture excerpts. Only upload material you have permission to share.


## 👨‍💻 Authors

Developed by:

- [Youssef Eldawey](https://github.com/youssefeldawey0)
- [Rawan Ibrahim](https://github.com/rawan071)

## Copyright

Copyright © 2026 Youssef Eldawey & Rawan Ibrahim.
All rights reserved.