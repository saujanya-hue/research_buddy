import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from backend.agents.search_agent import (
    search_semantic_scholar, search_arxiv, search_pubmed, classify_domain,
    deduplicate, score_similarity, score_with_cross_encoder,
    MIN_SIMILARITY, CE_MARGIN,
)

TOPIC = "hallucination detection in large language models"
MAX_RESULTS = 30
REVIEW_FILE = "data/cache/relevance_review.txt"


def source_of(paper: dict) -> str:
    link = (paper.get("link") or "").lower()
    if "arxiv.org" in link:
        return "arXiv"
    if "pubmed" in link:
        return "PubMed"
    return "SemScholar"


def main():
    papers = []
    papers += search_semantic_scholar(TOPIC, MAX_RESULTS)
    sources = classify_domain(TOPIC) or ["arxiv"]
    if "arxiv" in sources:
        papers += search_arxiv(TOPIC, MAX_RESULTS)
    if "pubmed" in sources:
        papers += search_pubmed(TOPIC, MAX_RESULTS)

    papers = deduplicate(papers)
    if not papers:
        print("No papers found.")
        return

    papers = score_similarity(TOPIC, papers)
    papers = score_with_cross_encoder(TOPIC, papers)

    passed_similarity = [p for p in papers if p["similarity"] >= MIN_SIMILARITY]
    best = max(p["ce_score"] for p in (passed_similarity or papers))
    cutoff = best - CE_MARGIN

    kept, dropped = [], []
    for p in papers:
        if p["similarity"] < MIN_SIMILARITY:
            p["reason"] = "low similarity"
            dropped.append(p)
        elif p["ce_score"] < cutoff:
            p["reason"] = "low cross-encoder score"
            dropped.append(p)
        else:
            kept.append(p)

    kept.sort(key=lambda p: p["ce_score"], reverse=True)
    dropped.sort(key=lambda p: p["ce_score"], reverse=True)

    counts = {}
    for p in papers:
        counts[source_of(p)] = counts.get(source_of(p), 0) + 1

    lines = [
        f"Topic: {TOPIC}",
        f"Papers by source: {counts}",
        f"Best cross-encoder score: {best:.2f} | cutoff: {cutoff:.2f}",
        "",
        f"=== KEPT ({len(kept)}) ===",
    ]
    for p in kept:
        lines.append(f"ce={p['ce_score']:6.2f} | sim={p['similarity']:.2f} | {source_of(p):10} | {p.get('title')}")
    lines += ["", f"=== DROPPED ({len(dropped)}) ==="]
    for p in dropped:
        lines.append(f"ce={p['ce_score']:6.2f} | sim={p['similarity']:.2f} | {source_of(p):10} | {p['reason']} | {p.get('title')}")

    print("\n".join(lines))

    os.makedirs(os.path.dirname(REVIEW_FILE), exist_ok=True)
    with open(REVIEW_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
        f.write("\n\n=== ABSTRACT SNIPPETS (dropped papers) ===\n")
        for p in dropped:
            f.write(f"\nce={p['ce_score']:.2f} | {p.get('title')}\n")
            f.write(f"    {(p.get('abstract') or '')[:300].strip()}\n")
    print(f"\nSaved to {REVIEW_FILE}")


if __name__ == "__main__":
    main()