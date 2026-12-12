from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


def create_retriever(chunks):
    # 3. Load a local embedding model.
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # 4. Embed the chunks and store their vectors and documents.
    vector_store = FAISS.from_documents(chunks, embeddings)

    # 5. Return the three closest chunks for each question.
    return vector_store.as_retriever(search_kwargs={"k": 3})
