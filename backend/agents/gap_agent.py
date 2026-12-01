import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from backend.services.llm_client import call_llm


def find_research_gaps(papers: list[dict]) -> str:
    """
    Takes a list of analyzed paper dicts (title, published, objective, methodology,
    dataset, results, limitations, future_work) and identifies research gaps —
    patterns of what's missing, underexplored, or repeatedly flagged as a limitation.
    """
    paper_summaries = []
    for i, paper in enumerate(papers, 1):
        summary = f"""Paper {i}: {paper.get('title')} ({paper.get('published')})
Methodology: {paper.get('methodology')}
Dataset: {paper.get('dataset')}
Limitations: {paper.get('limitations')}
Future work suggested: {paper.get('future_work')}"""
        paper_summaries.append(summary)

    combined = "\n\n".join(paper_summaries)

    prompt = f"""You are a research analyst identifying gaps in a body of literature. Below are structured summaries of {len(papers)} research papers on a related topic.

{combined}

Analyze these papers and identify 2-4 concrete research gaps. A research gap should be based on actual evidence from the papers above, such as:
- A limitation mentioned by multiple papers that hasn't been solved
- A dataset, method, or combination of techniques that is notably absent or underused
- A "future work" suggestion appearing across multiple papers that nobody has yet acted on

For each gap, state:
1. The gap itself, in one clear sentence
2. Which papers/evidence support this being a real gap
3. Why addressing it would be valuable

Do not invent gaps that aren't supported by the given text. If the papers don't provide enough evidence for a gap, don't include it."""

    return call_llm(prompt)


if __name__ == "__main__":
    sample_papers = [
        {
            "title": "CNN-based Alzheimer's Detection",
            "published": "2020",
            "methodology": "Convolutional Neural Network trained on MRI scans",
            "dataset": "ADNI, 800 scans (MRI only)",
            "limitations": "Small dataset, limited diversity, single imaging modality",
            "future_work": "Explore combining MRI with genetic or clinical data",
        },
        {
            "title": "Vision Transformer for Alzheimer's Detection",
            "published": "2023",
            "methodology": "Vision Transformer (ViT) architecture on MRI scans",
            "dataset": "ADNI, 1200 scans (MRI only)",
            "limitations": "High computational cost, still single-modality",
            "future_work": "Investigate multimodal fusion approaches",
        },
        {
            "title": "Multimodal Hybrid Model for Alzheimer's Detection",
            "published": "2025",
            "methodology": "Hybrid CNN + Transformer combining MRI and PET imaging",
            "dataset": "ADNI + PET, 1500 scans",
            "limitations": "Expensive multimodal data collection, no genetic data included",
            "future_work": "Incorporate genetic and clinical history data alongside imaging",
        },
    ]

    result = find_research_gaps(sample_papers)
    print(result)