import requests
import time
import os
import json
from dotenv import load_dotenv

load_dotenv(dotenv_path="backend/.env")

SEMANTIC_SCHOLAR_BASE_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
SEMANTIC_SCHOLAR_API_KEY = os.getenv("SEMANTIC_SCHOLAR_API_KEY")
CACHE_PATH = "data/cache/semantic_scholar_cache.json"


def _load_cache() -> dict:
    if os.path.exists(CACHE_PATH):
        try:
            with open(CACHE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def _save_cache(cache: dict):
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f)


def search_semantic_scholar(query: str, max_results: int = 5, retries: int = 4):
    """
    Search Semantic Scholar for papers matching the query.
    Successful results are cached on disk so repeated searches don't hit the API again.
    """
    cache_key = f"{query.strip().lower()}|{max_results}"
    cache = _load_cache()
    if cache_key in cache:
        print("[CACHE] Semantic Scholar: using saved results")
        return cache[cache_key]

    params = {
        "query": query.strip(),
        "limit": max_results,
        "fields": "title,authors,abstract,url,year,citationCount,openAccessPdf"
    }

    headers = {}
    if SEMANTIC_SCHOLAR_API_KEY:
        headers["x-api-key"] = SEMANTIC_SCHOLAR_API_KEY

    for attempt in range(retries):
        response = requests.get(SEMANTIC_SCHOLAR_BASE_URL, params=params, headers=headers)

        if response.status_code == 429:
            if attempt < retries - 1:
                wait_time = 15 * (attempt + 1)  # 15s, 30s, 45s
                print(f"[WARN] Rate limited, retrying in {wait_time}s...")
                time.sleep(wait_time)
            continue

        if response.status_code != 200:
            print(f"[ERROR] Semantic Scholar returned status {response.status_code}: {response.text}")
            return []

        data = response.json()
        results = []
        for paper in data.get("data", []):
            results.append({
                "title": paper.get("title"),
                "authors": [author.get("name") for author in paper.get("authors", [])],
                "abstract": paper.get("abstract"),
                "link": paper.get("url"),
                "published": paper.get("year"),
                "citation_count": paper.get("citationCount"),
                "pdf_link": paper.get("openAccessPdf", {}).get("url") if paper.get("openAccessPdf") else None,
            })

        if results:  # never cache empty results, or a throttled miss would stick forever
            cache[cache_key] = results
            _save_cache(cache)

        return results

    print("[ERROR] Semantic Scholar: max retries exceeded")
    return []


if __name__ == "__main__":
    papers = search_semantic_scholar("transformers for medical imaging", max_results=3)
    for p in papers:
        print(p)
        print("---")