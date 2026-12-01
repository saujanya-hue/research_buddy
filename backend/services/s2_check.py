import os
import time
import requests
from dotenv import load_dotenv

load_dotenv(dotenv_path="backend/.env")

KEY = os.getenv("SEMANTIC_SCHOLAR_API_KEY")
URL = "https://api.semanticscholar.org/graph/v1/paper/search"
params = {"query": "brain tumor", "limit": 5, "fields": "title"}

print("Key loaded:", bool(KEY), "| length:", len(KEY) if KEY else 0)

r = requests.get(URL, params=params, headers={"x-api-key": KEY} if KEY else {})
print("WITH KEY ->", r.status_code, r.text[:300])
print({k: v for k, v in r.headers.items() if "rate" in k.lower() or "retry" in k.lower()})

time.sleep(5)

r2 = requests.get(URL, params=params)
print("NO KEY   ->", r2.status_code, r2.text[:300])