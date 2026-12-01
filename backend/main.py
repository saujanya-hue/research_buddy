from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.agents.search_agent import run_search_agent
from backend.agents.orchestrator import run_pipeline

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/search")
def search(query: str, max_results: int = 100):
    results = run_search_agent(query, max_results)
    return {"results": results}


@app.get("/analyze")
def analyze(topic: str, max_results: int = 100):
    result = run_pipeline(topic, max_results)
    return result