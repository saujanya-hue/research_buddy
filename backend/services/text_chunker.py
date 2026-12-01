from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 150) -> list[str]:
    """
    Splits a long text into smaller overlapping chunks.
    - chunk_size: max characters per chunk
    - chunk_overlap: characters shared between consecutive chunks, to preserve context
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_text(text)
    return chunks


if __name__ == "__main__":
    sample_text = """This is a long research paper about deep learning.
    It discusses various methodologies used for image classification.
    The dataset used was collected from multiple hospitals.
    Results showed a 95% accuracy on the test set.
    """ * 20  # repeat to simulate a longer document

    chunks = chunk_text(sample_text)
    print(f"Total chunks: {len(chunks)}")
    print(f"First chunk:\n{chunks[0]}")
    print(f"\nSecond chunk:\n{chunks[1]}")