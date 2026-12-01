import sys
import os

# Add project root to Python's path so `backend.*` imports work
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from backend.services.llm_client import call_llm


CLASSIFIER_PROMPT_TEMPLATE = """You are a research domain classifier. Given a research topic, decide which of these two sources are relevant to search:

- arxiv: relevant for Computer Science, AI/ML, Physics, Math, Statistics, and AI-methods topics regardless of application domain
- pubmed: relevant ONLY for topics that are fundamentally Medical, Healthcare, Clinical, or directly about human/animal biology and disease

Semantic Scholar is always included separately, so don't mention it.

Examples:
Topic: "LLM-based autonomous agents" -> arxiv
Topic: "AI for Alzheimer's detection" -> arxiv,pubmed
Topic: "AI-based soil nutrient prediction" -> arxiv
Topic: "Predicting crop yield using satellite imagery" -> arxiv
Topic: "Deep learning for cancer diagnosis" -> arxiv,pubmed

Topic: "{topic}"

Respond with ONLY a comma-separated list of the relevant source names from: arxiv, pubmed
Do not explain. Do not add extra text. Just the list.
"""


def classify_domain(topic: str) -> list[str]:
    """
    Uses the LLM to decide which sources (arxiv, pubmed) are relevant for a topic.
    Semantic Scholar is always included separately by the caller.
    """
    prompt = CLASSIFIER_PROMPT_TEMPLATE.format(topic=topic)
    response = call_llm(prompt)

    sources = [s.strip().lower() for s in response.strip().split(",")]

    valid_sources = {"arxiv", "pubmed"}
    sources = [s for s in sources if s in valid_sources]

    return sources


if __name__ == "__main__":
    test_topics = [
        "LLM-based autonomous agents",
        "AI for Alzheimer's detection",
        "AI-based soil nutrient prediction",
    ]
    for topic in test_topics:
        result = classify_domain(topic)
        print(f"{topic} -> {result}")