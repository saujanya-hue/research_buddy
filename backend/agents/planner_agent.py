import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from backend.services.llm_client import call_llm


def create_research_plan(idea_description: str) -> str:
    """
    Takes a single chosen research idea (its title + description + context)
    and generates a concrete experiment plan.
    """
    prompt = f"""You are a research methodology advisor. A student has chosen the following research idea to pursue:

{idea_description}

Create a concrete, actionable research plan with the following sections:

1. **Dataset(s):** Specific, real, publicly available datasets suitable for this idea (name actual datasets where possible, e.g., ADNI, OASIS, MIMIC-III — not generic placeholders).
2. **Model/Architecture:** The specific model(s) or architecture to implement.
3. **Baseline(s):** What existing method(s) should this be compared against, to demonstrate improvement.
4. **Evaluation Metrics:** Specific, appropriate metrics for this type of task (e.g., accuracy, F1-score, AUC-ROC, sensitivity/specificity — choose what's actually appropriate, don't just list all of them generically).
5. **Implementation Roadmap:** A realistic week-by-week or phase-by-phase breakdown suitable for an 8-12 week academic project timeline.
6. **Required Hardware/Resources:** Realistic compute requirements (e.g., "a single consumer GPU is sufficient" vs "requires cloud-based multi-GPU training").

Be specific and realistic — avoid vague statements like "collect appropriate data" or "train the model." Name actual datasets, actual metrics, and actual weekly milestones."""

    return call_llm(prompt)


if __name__ == "__main__":
    sample_idea = """
    Idea Title: Late-Fusion Multimodal Transformers Integrating Low-Cost Imaging, Genetics, and Clinical History
    Description: Build a multi-branch neural network combining structural MRI with clinical metadata
    (age, MMSE scores) and a condensed genetic risk score (APOE status), using cross-modal attention
    to fuse modalities for binary classification (CN vs. MCI/AD), without relying on expensive PET scans.
    """

    result = create_research_plan(sample_idea)
    print(result)