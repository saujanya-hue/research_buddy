import requests
import feedparser
import time
import os
import json
import threading
from urllib.parse import quote

ARXIV_BASE_URL = "https://export.arxiv.org/api/query"
HEADERS = {"User-Agent": "research-agent-project/1.0 (student project)"}
CACHE_PATH = "data/cache/arxiv_cache.json"
MIN_INTERVAL = 3.5      # seconds between any two arXiv requests
REQUEST_TIMEOUT = 60    # seconds to wait for arXiv to answer

_lock = threading.Lock()
_last_request_time = 0.0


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


def _wait_turn():
    global _last_request_time
    with _lock:
        wait = MIN_INTERVAL - (time.time() - _last_request_time)
        if wait > 0:
            time.sleep(wait)
        _last_request_time = time.time()


def search_arxiv(query: str, max_results: int = 100, retries: int = 3):
    """
    Search arXiv. Successful results are saved on disk; timeouts and throttling are retried.
    """
    cache_key = f"{query.strip().lower()}|{max_results}"
    cache = _load_cache()
    if cache_key in cache:
        print("[CACHE] arXiv: using saved results")
        return cache[cache_key]

    url = f"{ARXIV_BASE_URL}?search_query=all:{quote(query.strip())}&start=0&max_results={max_results}"

    for attempt in range(retries):
        _wait_turn()
        try:
            response = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        except requests.RequestException as e:
            print(f"[ERROR] arXiv request failed: {e}")
            if attempt < retries - 1:
                wait_time = 10 * (attempt + 1)  # 10s, 20s
                print(f"[WARN] Retrying arXiv in {wait_time}s...")
                time.sleep(wait_time)
            continue

        print(f"[DEBUG] arXiv status: {response.status_code}")

        if response.status_code in (429, 503):
            if attempt < retries - 1:
                wait_time = 20 * (attempt + 1)  # 20s, 40s
                print(f"[WARN] arXiv throttled, retrying in {wait_time}s...")
                time.sleep(wait_time)
            continue

        if response.status_code != 200:
            print(f"[ERROR] arXiv returned status {response.status_code}")
            return []

        feed = feedparser.parse(response.content)
        results = []
        for entry in feed.entries:
            results.append({
                "title": entry.get("title"),
                "authors": [a.name for a in entry.get("authors", [])],
                "abstract": entry.get("summary"),
                "link": entry.get("link"),
                "published": entry.get("published"),
            })

        if results:  # never save empty results
            cache[cache_key] = results
            _save_cache(cache)

        return results

    print("[ERROR] arXiv: giving up after repeated failures")
    return []


if __name__ == "__main__":
    papers = search_arxiv("hallucination detection in large language models", max_results=30)
    print(f"Found {len(papers)} papers")
    for p in papers:
        print(p.get("title"))