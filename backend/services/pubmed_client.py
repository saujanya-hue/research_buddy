import requests
import xml.etree.ElementTree as ET

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
ELINK_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/elink.fcgi"
PMC_EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def get_pmc_fulltext(pmid: str) -> str:
    """
    Checks if a PubMed article has a free full-text version on PMC.
    Returns the full text if available, otherwise None.
    """
    link_params = {
        "dbfrom": "pubmed",
        "db": "pmc",
        "id": pmid,
        "retmode": "json"
    }
    link_response = requests.get(ELINK_URL, params=link_params)
    link_data = link_response.json()

    try:
        linksets = link_data["linksets"][0]["linksetdbs"]
        pmc_id = linksets[0]["links"][0]
    except (KeyError, IndexError):
        return None  # no PMC full text available

    fetch_params = {
        "db": "pmc",
        "id": pmc_id,
        "retmode": "xml"
    }
    fetch_response = requests.get(PMC_EFETCH_URL, params=fetch_params)

    root = ET.fromstring(fetch_response.text)
    body = root.find(".//body")
    if body is None:
        return None

    full_text = "".join(body.itertext())
    return full_text


def search_pubmed(query: str, max_results: int = 100):
    """
    Search PubMed for papers matching the query.
    Returns a list of dicts with title, authors, abstract, link, published, full_text.
    """
    # Step 1: get matching PMIDs
    search_params = {
        "db": "pubmed",
        "term": query,
        "retmax": max_results,
        "retmode": "json"
    }
    search_response = requests.get(ESEARCH_URL, params=search_params)
    pmids = search_response.json()["esearchresult"]["idlist"]

    if not pmids:
        return []

    # Step 2: fetch details for those PMIDs
    fetch_params = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "retmode": "xml"
    }
    fetch_response = requests.get(EFETCH_URL, params=fetch_params)

    root = ET.fromstring(fetch_response.text)
    results = []

    for article in root.findall(".//PubmedArticle"):
        # Title
        title_el = article.find(".//ArticleTitle")
        title = title_el.text if title_el is not None else None

        # Abstract
        abstract_parts = article.findall(".//AbstractText")
        abstract = " ".join(part.text for part in abstract_parts if part.text) or None

        # Authors
        authors = []
        for author_el in article.findall(".//Author"):
            last = author_el.find("LastName")
            first = author_el.find("ForeName")
            if last is not None and first is not None:
                authors.append(f"{first.text} {last.text}")
            elif last is not None:
                authors.append(last.text)

        # PMID
        pmid_el = article.find(".//PMID")
        pmid = pmid_el.text if pmid_el is not None else None
        link = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else None

        # Published year
        year_el = article.find(".//PubDate/Year")
        published = year_el.text if year_el is not None else None

        # Try to get full text from PMC, fall back to None (abstract still available separately)
        full_text = get_pmc_fulltext(pmid) if pmid else None

        results.append({
            "title": title,
            "authors": authors,
            "abstract": abstract,
            "link": link,
            "published": published,
            "full_text": full_text,
        })

    return results


if __name__ == "__main__":
    papers = search_pubmed("Alzheimer's early detection AI", max_results=3)
    for p in papers:
        print(p.get("title"))
        print(f"Full text available: {p.get('full_text') is not None}")
        if p.get("full_text"):
            print(f"Full text length: {len(p.get('full_text'))} characters")
        print("---")