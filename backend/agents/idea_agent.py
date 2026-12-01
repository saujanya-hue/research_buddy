import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from backend.services.llm_client import call_llm


def generate_research_ideas(gap_analysis: str, topic: str) -> str:
    """
    Takes the gap analysis text (from gap_agent.py) and the original research topic,
    and generates 2-3 concrete, novel research ideas addressing those gaps.
    """
    prompt = f"""You are a research advisor helping a student identify a research direction.

The research topic being explored is: "{topic}"

Below is a gap analysis identifying what's missing in the current literature:

{gap_analysis}

Based on these gaps, propose 2-3 concrete research ideas a student or researcher could pursue. For EACH idea, provide:

1. **Idea Title** — a short, clear name for the proposed research
2. **Description** — what the research would actually do (1-3 sentences)
3. **Why it's novel** — specifically how it differs from what's already been done, referencing the gap it addresses
4. **Expected challenges** — realistic difficulties (data availability, computational cost, ethical concerns, etc.)
5. **Potential impact** — why this would matter if successful

Keep ideas grounded in the gaps identified above — do not propose something unrelated to the evidence provided. Ideas should be realistic for an academic or graduate-level research project, not a massive multi-year initiative."""

    return call_llm(prompt)


if __name__ == "__main__":
    sample_gap_analysis = """
    Gap 1: The Exclusion of Genetic and Clinical Data in Multimodal Frameworks
    Despite advancements in imaging models (CNN to ViT to hybrid MRI+PET), current research
    consistently fails to incorporate genetic and clinical history data alongside imaging.
    Multiple papers explicitly flagged this as a limitation and future work direction, yet none
    have acted on it.

    Gap 2: Over-reliance on Homogeneous or Expensive Data Sources
    Current models rely heavily on the ADNI dataset and face barriers related to dataset
    diversity and the high cost of acquiring specialized multimodal imaging like PET scans.
    """

    result = generate_research_ideas(sample_gap_analysis, "AI for Alzheimer's detection")
    print(result)