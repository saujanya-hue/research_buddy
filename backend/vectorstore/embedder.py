from sentence_transformers import SentenceTransformer

# Loaded once, reused for every embedding call
_model = SentenceTransformer("all-MiniLM-L6-v2")


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Converts a list of text chunks into a list of embedding vectors.
    Each vector is a list of floats representing the chunk's meaning.
    """
    embeddings = _model.encode(texts)
    return embeddings.tolist()


if __name__ == "__main__":
    sample_chunks = [
        "The model achieved high accuracy on the test set.",
        "The system performed very well during evaluation.",
        "The dataset was collected from multiple hospitals.",
    ]

    vectors = embed_texts(sample_chunks)

    print(f"Number of vectors: {len(vectors)}")
    print(f"Vector dimension: {len(vectors[0])}")
    print(f"First few numbers of vector 1: {vectors[0][:5]}")