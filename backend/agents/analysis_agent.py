import sys
import os
import json

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from backend.services.text_chunker import chunk_text
from backend.vectorstore.chroma_client import add_chunks, query_chunks
from backend.services.llm_client import call_llm


ANALYSIS_QUESTION = "What is the objective, methodology, dataset, results, limitations, and future work of this study?"


def analyze_paper(paper_id: str, full_text: str) -> dict:
    """
    Chunks and stores a paper's text, retrieves the most relevant chunks once,
    then makes a SINGLE LLM call to extract all 6 structured fields as JSON.
    """
    chunks = chunk_text(full_text)
    add_chunks(paper_id, chunks)

    # One retrieval covering the whole analysis, instead of one per field
    relevant_chunks = query_chunks(ANALYSIS_QUESTION, n_results=6, paper_id=paper_id)
    context = "\n\n".join(relevant_chunks)

    prompt = f"""Based only on the following excerpts from a research paper, extract the following information.
Respond ONLY with a valid JSON object, no other text, using exactly these keys:
"objective", "methodology", "dataset", "results", "limitations", "future_work"

For any field not clearly stated in the excerpts, use the value "Not clearly stated in the available text."

Excerpts:
{context}

JSON:"""

    response = call_llm(prompt)

    # Clean up common LLM formatting artifacts (like ```json fences) before parsing
    cleaned = response.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()

    try:
        analysis = json.loads(cleaned)
    except json.JSONDecodeError:
        print(f"[ERROR] Failed to parse LLM response as JSON for {paper_id}")
        print(f"[DEBUG] Raw response: {response}")
        analysis = {field: "Parsing error" for field in
                    ["objective", "methodology", "dataset", "results", "limitations", "future_work"]}

    return analysis


if __name__ == "__main__":
    sample_text = """
    This study aims to develop a deep learning model for early Alzheimer's detection.
    We used a Convolutional Neural Network (CNN) architecture trained on brain MRI scans.
    The dataset used was the ADNI dataset, containing 800 patient scans collected over five years.
    Our model achieved 95% accuracy on the held-out test set, outperforming previous baselines.
    A key limitation of this work is the relatively small sample size and lack of diversity in the dataset.
    Future work includes validating the model on larger, more diverse patient populations
    and exploring multimodal approaches combining imaging with genetic data.
    """

    result = analyze_paper("sample_paper_1", sample_text)

    for field, answer in result.items():
        print(f"{field.upper()}: {answer}")
        print("---")