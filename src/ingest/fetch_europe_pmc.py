"""Ingest open-access BBB and GBM peptide articles from the Europe PMC REST API."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

from lxml import etree
import requests

EUROPE_PMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
EUROPE_PMC_FULLTEXT_TEMPLATE = (
    "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
)

DEFAULT_QUERY = (
    '(TITLE_ABS:"blood-brain barrier" OR TITLE_ABS:"BBB") '
    'AND (TITLE_ABS:"glioblastoma" OR TITLE_ABS:"glioma") '
    'AND TITLE_ABS:"peptide" '
    'AND (TITLE_ABS:"Angiopep" OR TITLE_ABS:"iRGD" OR TITLE_ABS:"transferrin receptor" '
    'OR TITLE_ABS:"TfR" OR TITLE_ABS:"LRP1" OR TITLE_ABS:"integrin" '
    'OR TITLE_ABS:"targeting peptide" OR TITLE_ABS:"BBB-penetrating") '
    'AND OPEN_ACCESS:y AND NOT PUB_TYPE:"Review"'
)

DEFAULT_OUTPUT = Path("data/processed/pilot_pmc_texts.json")

_METHODS_PATTERN = re.compile(
    r"\b(methods?|materials?|experimental|synthesis|assays?|protocols?|cell culture|animals?)\b",
    re.IGNORECASE,
)
_RESULTS_PATTERN = re.compile(
    r"\b(results?|findings?|characterization|permeability|uptake|transport|biodistribution|efficacy|toxicity|hemolysis)\b",
    re.IGNORECASE,
)


def _clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _extract_node_text(node: etree._Element) -> str:
    return _clean_whitespace(" ".join(node.itertext()))


def search_europe_pmc(
    query: str = DEFAULT_QUERY,
    page_size: int = 25,
    timeout: int = 30,
    session: requests.Session | None = None,
) -> list[dict[str, Any]]:
    """Query Europe PMC search endpoint and return article metadata records with PMCIDs."""
    client = session or requests.Session()
    response = client.get(
        EUROPE_PMC_SEARCH_URL,
        params={
            "query": query,
            "format": "json",
            "resultType": "core",
            "pageSize": page_size,
        },
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    results = payload.get("resultList", {}).get("result", [])
    return [item for item in results if item.get("pmcid")]


def fetch_fulltext_xml(
    pmcid: str,
    timeout: int = 30,
    session: requests.Session | None = None,
) -> str:
    """Download JATS full-text XML for a given PMCID."""
    client = session or requests.Session()
    url = EUROPE_PMC_FULLTEXT_TEMPLATE.format(pmcid=pmcid)
    response = client.get(url, timeout=timeout)
    response.raise_for_status()
    return response.text


def _classify_section(sec_type: str, title: str) -> str | None:
    combined_type = sec_type.lower()
    if "method" in combined_type or "material" in combined_type:
        return "methods"
    if "result" in combined_type:
        return "results"
    if _METHODS_PATTERN.search(title):
        return "methods"
    if _RESULTS_PATTERN.search(title):
        return "results"
    return None


def _extract_table_snippets(root: etree._Element) -> list[dict[str, Any]]:
    snippets: list[dict[str, Any]] = []
    for table_wrap in root.xpath(".//table-wrap"):
        label = _clean_whitespace(" ".join(table_wrap.xpath("./label//text()")))
        caption = _clean_whitespace(" ".join(table_wrap.xpath("./caption//text()")))
        rows: list[list[str]] = []
        for tr in table_wrap.xpath(".//table//tr"):
            cells = [_extract_node_text(cell) for cell in tr.xpath("./th|./td")]
            if any(cells):
                rows.append(cells)
        table_text = "\n".join(" | ".join(row) for row in rows)
        if label or caption or table_text:
            snippets.append(
                {
                    "label": label,
                    "caption": caption,
                    "row_count": len(rows),
                    "text": table_text,
                }
            )
    return snippets


def parse_fulltext_xml(xml_text: str) -> dict[str, Any]:
    """Parse JATS full-text XML into cleaned Methods/Results text and table snippets."""
    parser = etree.XMLParser(recover=True, remove_comments=True)
    root = etree.fromstring(xml_text.encode("utf-8"), parser=parser)

    abstract_nodes = root.xpath(".//article-meta//abstract")
    abstract = _clean_whitespace(
        " ".join(_extract_node_text(node) for node in abstract_nodes)
    )

    methods_sections: list[dict[str, str]] = []
    results_sections: list[dict[str, str]] = []
    other_sections: list[dict[str, str]] = []

    top_sections = root.xpath(".//body/sec")
    if not top_sections:
        top_sections = root.xpath(".//body//sec")

    for sec in top_sections:
        sec_type = sec.get("sec-type", "")
        title_nodes = sec.xpath("./title")
        title = _extract_node_text(title_nodes[0]) if title_nodes else ""

        # Collect paragraph text excluding embedded table-wrap elements to avoid duplication.
        paragraphs: list[str] = []
        for p in sec.xpath(".//p[not(ancestor::table-wrap)]"):
            text = _extract_node_text(p)
            if text:
                paragraphs.append(text)
        body_text = "\n".join(paragraphs)
        if not body_text:
            continue

        entry = {"title": title, "sec_type": sec_type, "text": body_text}
        bucket = _classify_section(sec_type, title)
        if bucket == "methods":
            methods_sections.append(entry)
        elif bucket == "results":
            results_sections.append(entry)
        else:
            other_sections.append(entry)

    methods_text = "\n\n".join(
        f"{s['title']}\n{s['text']}".strip() for s in methods_sections
    )
    results_text = "\n\n".join(
        f"{s['title']}\n{s['text']}".strip() for s in results_sections
    )

    # Fallback when JATS section headers do not distinguish Methods/Results explicitly.
    if not methods_text and not results_text and other_sections:
        results_text = "\n\n".join(
            f"{s['title']}\n{s['text']}".strip() for s in other_sections
        )

    tables = _extract_table_snippets(root)
    return {
        "abstract": abstract,
        "methods_text": methods_text,
        "results_text": results_text,
        "tables": tables,
    }


def fetch_pilot_articles(
    limit: int = 5,
    query: str = DEFAULT_QUERY,
    output_path: Path = DEFAULT_OUTPUT,
    timeout: int = 30,
) -> dict[str, Any]:
    """Search Europe PMC, fetch full-text XML for pilot PMCIDs, and save cleaned JSON."""
    session = requests.Session()
    candidates = search_europe_pmc(
        query=query,
        page_size=max(25, limit * 5),
        timeout=timeout,
        session=session,
    )

    articles: list[dict[str, Any]] = []
    seen_pmcids: set[str] = set()

    for meta in candidates:
        if len(articles) >= limit:
            break
        pmcid = str(meta.get("pmcid", "")).strip().upper()
        if not pmcid or pmcid in seen_pmcids:
            continue
        seen_pmcids.add(pmcid)

        try:
            xml_text = fetch_fulltext_xml(pmcid, timeout=timeout, session=session)
            parsed = parse_fulltext_xml(xml_text)
        except (requests.RequestException, etree.XMLSyntaxError):
            continue

        if not (parsed["methods_text"] or parsed["results_text"]):
            continue

        articles.append(
            {
                "pmcid": pmcid,
                "pmid": meta.get("pmid"),
                "doi": meta.get("doi"),
                "title": _clean_whitespace(str(meta.get("title", ""))),
                "pub_year": meta.get("pubYear"),
                "journal": meta.get("journalTitle"),
                "abstract": parsed["abstract"],
                "methods_text": parsed["methods_text"],
                "results_text": parsed["results_text"],
                "tables": parsed["tables"],
            }
        )

    result_payload = {
        "source": "Europe PMC",
        "query": query,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "article_count": len(articles),
        "articles": articles,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return result_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch open-access BBB/GBM peptide articles from Europe PMC."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of pilot PMCIDs to fetch (default: 5).",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=DEFAULT_QUERY,
        help="Europe PMC search query string.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output JSON path (default: data/processed/pilot_pmc_texts.json).",
    )
    args = parser.parse_args()

    payload = fetch_pilot_articles(
        limit=args.limit,
        query=args.query,
        output_path=args.output,
    )
    print(
        f"Saved {payload['article_count']} Europe PMC articles to {args.output}"
    )


if __name__ == "__main__":
    main()
