import sys
import os
import uuid

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from backend.agents.search_agent import run_search_agent
from backend.agents.analysis_agent import analyze_paper
from backend.agents.comparison_agent import compare_papers
from backend.agents.gap_agent import find_research_gaps
from backend.agents.idea_agent import generate_research_ideas
from backend.agents.planner_agent import create_research_plan
from backend.services.pdf_extractor import download_pdf, extract_text_from_pdf


def get_full_text_or_abstract(paper: dict, index: int) -> str:
    if paper.get("full_text"):
        return paper["full_text"]

    pdf_link = paper.get("pdf_link")
    if pdf_link:
        save_path = f"data/raw_pdfs/paper_{index}.pdf"
        downloaded = download_pdf(pdf_link, save_path)
        if downloaded:
            text = extract_text_from_pdf(downloaded)
            if text:
                return text

    link = paper.get("link", "")
    if "arxiv.org" in link:
        arxiv_pdf_url = link.replace("/abs/", "/pdf/")
        save_path = f"data/raw_pdfs/paper_{index}.pdf"
        downloaded = download_pdf(arxiv_pdf_url, save_path)
        if downloaded:
            text = extract_text_from_pdf(downloaded)
            if text:
                return text

    return paper.get("abstract") or ""

def run_pipeline(topic: str, max_results: int = 100) -> dict:
    run_id = uuid.uuid4().hex[:8]
    print(f"[PIPELINE] Running pipeline with ID: {run_id}")
    print(f"[PIPELINE] Searching for: {topic}")
    papers = run_search_agent(topic, max_results)
    print(f"[PIPELINE] Found {len(papers)} papers")

    analyzed_papers = []
    for i, paper in enumerate(papers):
        print(f"[PIPELINE] Analyzing paper {i+1}/{len(papers)}: {paper.get('title')}")
        text = get_full_text_or_abstract(paper, i)
        if not text:
            print(f"[PIPELINE] No usable text for this paper, skipping analysis")
            continue

        analysis = analyze_paper(f"{run_id}_paper_{i}", text)
        analysis["title"] = paper.get("title")
        analysis["published"] = paper.get("published")
        analyzed_papers.append(analysis)

    print(f"[PIPELINE] Comparing all {len(analyzed_papers)} analyzed papers")
    comparison = compare_papers(analyzed_papers) if analyzed_papers else "No papers available to compare."

    print("[PIPELINE] Identifying research gaps")
    gaps = find_research_gaps(analyzed_papers) if analyzed_papers else "No papers available to analyze for gaps."

    print("[PIPELINE] Generating research ideas")
    ideas = generate_research_ideas(gaps, topic)

    print("[PIPELINE] Creating research plan for the proposed ideas")
    plan = create_research_plan(ideas)

    return {
        "analyzed_papers": analyzed_papers,
        "comparison": comparison,
        "gaps": gaps,
        "ideas": ideas,
        "plan": plan,
    }

if __name__ == "__main__":
    result = run_pipeline("AI for Alzheimer's detection", max_results=5)

    print("\n=== COMPARISON ===")
    print(result["comparison"])

    print("\n=== RESEARCH GAPS ===")
    print(result["gaps"])

    print("\n=== RESEARCH IDEAS ===")
    print(result["ideas"])

    print("\n=== RESEARCH PLAN ===")
    print(result["plan"])