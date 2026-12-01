import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import chromadb
from backend.vectorstore.embedder import embed_texts

client = chromadb.PersistentClient(path="data/vector_db")

collection = client.get_or_create_collection(name="research_papers")


def add_chunks(paper_id: str, chunks: list[str]):
    """
    Embeds and stores chunks for a given paper.
    """
    embeddings = embed_texts(chunks)
    ids = [f"{paper_id}_chunk_{i}" for i in range(len(chunks))]

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=chunks,
        metadatas=[{"paper_id": paper_id} for _ in chunks]
    )


def query_chunks(query_text: str, n_results: int = 3, paper_id: str = None):
    """
    Finds the most relevant chunks for a given query.
    """
    query_embedding = embed_texts([query_text])[0]

    where_filter = {"paper_id": paper_id} if paper_id else None

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        where=where_filter
    )

    return results["documents"][0]


if __name__ == "__main__":
    sample_chunks = [
        "The model achieved high accuracy on the test set using a CNN architecture.",
        "The dataset was collected from multiple hospitals across five countries.",
        "Future work includes testing on larger and more diverse datasets.",
    ]

    add_chunks("test_paper_1", sample_chunks)

    results = query_chunks("What dataset was used?", n_results=2, paper_id="test_paper_1")
    for r in results:
        print(r)
        print("---")