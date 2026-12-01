import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from backend.services.llm_client import call_llm


def compare_papers(papers: list[dict]) -> str:
    """
    Takes a list of paper dicts, each containing:
      - title, published (year)
      - objective, methodology, dataset, results, limitations, future_work (from analysis_agent)
    Returns an LLM-generated comparison and trend analysis.
    """
    # Build a readable summary block per paper for the prompt
    paper_summaries = []
    for i, paper in enumerate(papers, 1):
        summary = f"""Paper {i}: {paper.get('title')} ({paper.get('published')})
Methodology: {paper.get('methodology')}
Dataset: {paper.get('dataset')}
Results: {paper.get('results')}
Limitations: {paper.get('limitations')}"""
        paper_summaries.append(summary)

    combined = "\n\n".join(paper_summaries)

    prompt = f"""You are a research analyst. Below are structured summaries of {len(papers)} research papers on a related topic.

{combined}

Based on these summaries, provide:
1. A comparison of the methodologies and datasets used across papers.
2. Any visible trend over time (e.g., which methods became more common in later years, if publication years suggest a pattern).
3. Key differences in reported results or limitations.

Keep your answer concise and structured under clear headings."""

    return call_llm(prompt)


if __name__ == "__main__":
    sample_papers = [
        {
            "title": "CNN-based Alzheimer's Detection",
            "published": "2020",
            "methodology": "Convolutional Neural Network trained on MRI scans",
            "dataset": "ADNI, 800 scans",
            "results": "90% accuracy",
            "limitations": "Small dataset, limited diversity",
        },
        {
            "title": "Vision Transformer for Alzheimer's Detection",
            "published": "2023",
            "methodology": "Vision Transformer (ViT) architecture on MRI scans",
            "dataset": "ADNI, 1200 scans",
            "results": "95% accuracy",
            "limitations": "High computational cost",
        },
        {
            "title": "Multimodal Hybrid Model for Alzheimer's Detection",
            "published": "2025",
            "methodology": "Hybrid CNN + Transformer combining MRI and PET imaging",
            "dataset": "ADNI + PET, 1500 scans",
            "results": "98% accuracy",
            "limitations": "Expensive multimodal data collection",
        },
    ]

    result = compare_papers(sample_papers)
    print(result)