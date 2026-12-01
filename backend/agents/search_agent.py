import sys
import os
import math
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from sentence_transformers import CrossEncoder
from backend.services.arxiv_client import search_arxiv
from backend.services.semantic_scholar_client import search_semantic_scholar
from backend.services.pubmed_client import search_pubmed
from backend.agents.classifier_agent import classify_domain
from backend.vectorstore.embedder import embed_texts

MIN_SIMILARITY = 0.25    # first pass (fast embeddings): drop clearly unrelated papers
CE_MARGIN = 5.0     # second pass (cross-encoder): minimum score to keep a paper
CITATION_WEIGHT = 0.05   # how much citations matter compared with relevance

# Loaded once. The first run downloads this small model.
_reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", max_length=512)


def deduplicate(papers: list[dict]) -> list[dict]:
    seen_titles = set()
    unique_papers = []
    for paper in papers:
        title = paper.get("title")
        if not title:
            continue
        normalized = title.strip().lower()
        if normalized not in seen_titles:
            seen_titles.add(normalized)
            unique_papers.append(paper)
    return unique_papers


def _paper_text(paper: dict) -> str:
    return f"{paper.get('title') or ''}. {paper.get('abstract') or ''}".strip()


def score_similarity(topic: str, papers: list[dict]) -> list[dict]:
    """First pass: embedding similarity between the topic and each paper."""
    if not papers:
        return papers
    vectors = np.array(embed_texts([topic] + [_paper_text(p) for p in papers]))
    topic_vec, paper_vecs = vectors[0], vectors[1:]
    norms = np.linalg.norm(paper_vecs, axis=1) * np.linalg.norm(topic_vec) + 1e-9
    sims = paper_vecs @ topic_vec / norms
    for paper, sim in zip(papers, sims):
        paper["similarity"] = float(sim)
    return papers


def filter_by_similarity(papers: list[dict]) -> list[dict]:
    kept = [p for p in papers if p.get("similarity", 0) >= MIN_SIMILARITY]
    if len(kept) < 5:  # safety net: never return an almost empty list
        kept = sorted(papers, key=lambda p: p.get("similarity", 0), reverse=True)[:15]
    print(f"[DEBUG] Similarity filter kept {len(kept)} of {len(papers)} papers")
    return kept


def score_with_cross_encoder(topic: str, papers: list[dict]) -> list[dict]:
    """Second pass: the cross-encoder reads the topic and each paper together."""
    if not papers:
        return papers
    pairs = [(topic, _paper_text(p)) for p in papers]
    scores = _reranker.predict(pairs, show_progress_bar=False)
    for paper, score in zip(papers, scores):
        paper["ce_score"] = float(score)
    return papers


def filter_by_cross_encoder(papers: list[dict]) -> list[dict]:
    if not papers:
        return papers
    best = max(p.get("ce_score", 0) for p in papers)
    kept = [p for p in papers if p.get("ce_score", 0) >= best - CE_MARGIN]
    if len(kept) < 5:
        kept = sorted(papers, key=lambda p: p.get("ce_score", 0), reverse=True)[:15]

    kept_ids = {id(p) for p in kept}
    for p in sorted(papers, key=lambda x: x.get("ce_score", 0), reverse=True):
        if id(p) not in kept_ids:
            print(f"[DROPPED] ce={p.get('ce_score', 0):6.2f} | {p.get('title')}")

    print(f"[DEBUG] Cross-encoder filter kept {len(kept)} of {len(papers)} papers")
    return kept


def rank_papers(papers: list[dict]) -> list[dict]:
    """Relevance first, with a small boost for citations (not citations alone)."""
    def score(p):
        relevance = 1 / (1 + math.exp(-p.get("ce_score", 0)))
        citations = p.get("citation_count") or 0
        return relevance + CITATION_WEIGHT * math.log10(1 + citations)
    return sorted(papers, key=score, reverse=True)


def run_search_agent(topic: str, max_results: int = 100) -> list[dict]:
    topic = topic.strip().strip('"\'“”‘’')  # remove stray quote marks from copy-paste

    all_papers = []

    s2_results = search_semantic_scholar(topic, max_results)
    print(f"[DEBUG] Semantic Scholar returned: {len(s2_results)} papers")
    all_papers += s2_results

    sources = classify_domain(topic)
    print(f"[DEBUG] Classifier picked: {sources}")

    if "arxiv" in sources:
        arxiv_results = search_arxiv(topic, max_results)
        print(f"[DEBUG] arXiv returned: {len(arxiv_results)} papers")
        all_papers += arxiv_results

    if "pubmed" in sources:
        pubmed_results = search_pubmed(topic, max_results)
        print(f"[DEBUG] PubMed returned: {len(pubmed_results)} papers")
        all_papers += pubmed_results

    print(f"[DEBUG] Total before dedup: {len(all_papers)}")
    all_papers = deduplicate(all_papers)
    print(f"[DEBUG] Total after dedup: {len(all_papers)}")

    all_papers = score_similarity(topic, all_papers)
    all_papers = filter_by_similarity(all_papers)

    all_papers = score_with_cross_encoder(topic, all_papers)
    all_papers = filter_by_cross_encoder(all_papers)

    all_papers = rank_papers(all_papers)
    print(f"[DEBUG] Returning {len(all_papers)} relevant papers")
    return all_papers


if __name__ == "__main__":
    results = run_search_agent("hallucination detection in large language models", max_results=30)
    for r in results:
        print(f"ce={r.get('ce_score', 0):6.2f} | sim={r.get('similarity', 0):.2f} | cites={r.get('citation_count')} | {r.get('title')}")