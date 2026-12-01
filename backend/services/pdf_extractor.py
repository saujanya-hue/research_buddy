import fitz  # PyMuPDF
import requests
import os

def download_pdf(pdf_url: str, save_path: str) -> str:
    """
    Downloads a PDF from a direct PDF URL.
    """
    try:
        response = requests.get(pdf_url, timeout=15)
    except requests.RequestException as e:
        print(f"[ERROR] Could not reach {pdf_url}: {e}")
        return None

    if response.status_code != 200:
        print(f"[ERROR] Failed to download PDF: status {response.status_code}")
        return None

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "wb") as f:
        f.write(response.content)

    print(f"[INFO] PDF downloaded successfully: {save_path}")

    return save_path

def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extracts all text from a PDF file, page by page.
    """
    doc = fitz.open(pdf_path)
    full_text = ""
    for page in doc:
        full_text += page.get_text()
    doc.close()
    return full_text


def process_paper(paper: dict, index: int) -> str:
    """
    Given a paper dict (from search_agent results), downloads its PDF
    (if it's an arXiv link) and extracts the text.
    Returns the extracted text, or None if not downloadable.
    """
    link = paper.get("link", "")

    if "arxiv.org" not in link:
        print(f"[SKIP] Not an arXiv link, skipping download: {paper.get('title')}")
        return None

    save_path = f"data/raw_pdfs/paper_{index}.pdf"
    downloaded = download_pdf(link, save_path)

    if not downloaded:
        return None

    return extract_text_from_pdf(downloaded)


if __name__ == "__main__":
    import sys
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    from backend.agents.search_agent import run_search_agent

    papers = run_search_agent("LLM-based autonomous agents", max_results=3)

    for i, paper in enumerate(papers):
        print(f"\n--- Processing: {paper.get('title')} ---")
        text = process_paper(paper, i)
        if text:
            print(f"Extracted {len(text)} characters")
            print(text[:500])