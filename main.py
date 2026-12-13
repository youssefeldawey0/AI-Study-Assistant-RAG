import os
from pathlib import Path
from dotenv import load_dotenv

from src.document_loader import load_and_split
from src.vector_store import create_retriever
from src.rag import create_chain, ask


def main():
    project_dir = Path(__file__).resolve().parent
    load_dotenv(project_dir / ".env")

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key or api_key in ("your_api_key_here", "your_actual_api_key"):
        print("Add your Groq API key to the .env file.")
        return

    model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

    pdf_path = Path(input("Enter PDF path: ").strip().strip('"'))

    if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
        print("Invalid PDF path.")
        return

    # Load and split the PDF
    with open(pdf_path, "rb") as file:
        chunks = load_and_split(file)

    if not chunks:
        print("No text found in the PDF.")
        return

    # Index once, then reuse the retriever for every question.
    print("Preparing the vector store...")

    retriever = create_retriever(chunks)
    chain = create_chain(api_key, model_name)

    print(f"RAG ready! Model: {model_name}")

    # Initialize chat history
    history = []

    while True:

        question = input("\nAsk a question (or type exit): ").strip()

        if question.lower() == "exit":
            break

        if question.lower() == "clear":
            history.clear()
            print("Chat history cleared.")
            continue

        if not question:
            continue

        try:
            answer, docs = ask(
                question,
                retriever,
                chain,
                history=history,
                return_sources=True
            )

            print("\nAnswer:", answer)

            # Display retrieved sources
            print("\nRetrieved Sources:")

            for i, doc in enumerate(docs, start=1):

                file_name = Path(doc.metadata["source"]).name
                page_number = doc.metadata["page"]

                print(f"\nSource {i}")
                print(f"File: {file_name}")
                print(f"Page: {page_number}")
                print(doc.page_content)
                print("-" * 50)

            # Update chat history
            history.append({
                "role": "user",
                "content": question
            })

            history.append({
                "role": "assistant",
                "content": answer
            })

            # Keep the last 3 conversation turns
            history = history[-6:]

        except Exception as error:
            print("Request failed:", error)
            print("Check your API key, model availability, quota and connection.")


if __name__ == "__main__":
    main()
