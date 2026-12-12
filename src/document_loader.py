from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from langchain_core.documents import Document

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_and_split(uploaded_file):

    # 1. Load the PDF as documents (text + metadata).
    uploaded_file.seek(0)
    reader = PdfReader(uploaded_file)

    documents = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text()

        if text and text.strip():
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": uploaded_file.name,
                        "page": i + 1
                    }
                )
            )

    # 2. Split the documents into small chunks (characters).
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
    )

    chunks = splitter.split_documents(documents)

    print(f"Loaded {len(documents)} pages and created {len(chunks)} chunks.")

    return chunks

    # 2. Split the documents into small chunks (characters).
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
    )
    chunks = splitter.split_documents(documents)

    print(f"Loaded {len(documents)} pages and created {len(chunks)} chunks.")
    return chunks
