"""Provider-agnostic structured literature extraction and dry-run token budgeting."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
from typing import Any

from pydantic import ValidationError
import requests

from src.schemas.peptide_record import (
    ASSAY_MODELS,
    CANONICAL_RECEPTORS,
    PaperExtractionResult,
    PeptideRecord,
)

DEFAULT_INPUT_PATH = Path("data/processed/pilot_pmc_texts.json")
DEFAULT_ANTHROPIC_MODEL = "claude-3-5-sonnet-latest"
DEFAULT_GOOGLE_MODEL = "gemini-2.5-flash"

ANTHROPIC_MESSAGES_URL = "https://api.anthropic.com/v1/messages"
GOOGLE_GENERATE_URL_TEMPLATE = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)

_REQUIRED_RECORD_FIELDS: tuple[str, ...] = (
    "sequence",
    "n_term_mod",
    "c_term_mod",
    "target_receptor",
    "assay_model",
    "bbb_permeability_metric",
    "hemolysis_or_cytotoxicity",
    "is_positive_bbb",
    "pmcid",
    "evidence_quote",
)

_PEPTIDE_CANDIDATE_RE = re.compile(r"\b[ACDEFGHIKLMNPQRSTVWY]{7,15}\b")


def estimate_token_count(text: str) -> int:
    """Estimate BPE-equivalent token count empirically for scientific text and JSON."""
    if not text:
        return 0
    char_estimate = math.ceil(len(text) / 4.0)
    subword_units = len(re.findall(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]", text))
    unit_estimate = math.ceil(subword_units * 1.15)
    return max(char_estimate, unit_estimate)


def build_system_instruction() -> str:
    """Construct the schema-constrained system instruction for literature extraction."""
    schema_json = json.dumps(PaperExtractionResult.model_json_schema(), indent=2)
    receptors = ", ".join(CANONICAL_RECEPTORS)
    assays = ", ".join(ASSAY_MODELS)
    return (
        "Extract experimentally evaluated blood-brain barrier (BBB) penetrating or "
        "glioblastoma (GBM) targeting peptides from the supplied open-access article text.\n"
        "Rules:\n"
        "1. Include only linear peptides of 7 to 15 standard L-amino acids (ACDEFGHIKLMNPQRSTVWY).\n"
        "2. Record N-terminal and C-terminal modifications when explicitly stated.\n"
        f"3. Normalize receptor names when applicable ({receptors}).\n"
        f"4. Restrict assay_model to one of: {assays}.\n"
        "5. Capture quantitative BBB permeability metrics and hemolysis/cytotoxicity values.\n"
        "6. Ground every record with a verbatim evidence_quote and the article PMCID.\n"
        "7. Return strictly valid JSON conforming to the schema below with no extra keys.\n\n"
        f"JSON Schema:\n{schema_json}"
    )


def format_article_payload(article: dict[str, Any]) -> str:
    """Format cleaned article sections and table snippets into an extraction input payload."""
    tables = article.get("tables") or []
    table_blocks: list[str] = []
    for idx, tbl in enumerate(tables, start=1):
        label = tbl.get("label") or f"Table {idx}"
        caption = tbl.get("caption") or ""
        text = tbl.get("text") or ""
        table_blocks.append(f"{label}: {caption}\n{text}".strip())

    parts = [
        f"PMCID: {article.get('pmcid', '')}",
        f"Title: {article.get('title', '')}",
        f"Abstract:\n{article.get('abstract', '')}",
        f"Methods:\n{article.get('methods_text', '')}",
        f"Results:\n{article.get('results_text', '')}",
    ]
    if table_blocks:
        parts.append("Tables:\n" + "\n\n".join(table_blocks))
    return "\n\n".join(part for part in parts if part.strip())


def build_extraction_request(article: dict[str, Any]) -> dict[str, str]:
    """Build complete system instruction and article input text for a single paper."""
    return {
        "pmcid": str(article.get("pmcid", "")).strip().upper(),
        "system_instruction": build_system_instruction(),
        "article_text": format_article_payload(article),
    }


def validate_request_against_schema(request_bundle: dict[str, str]) -> dict[str, Any]:
    """Validate extraction instructions and round-trip JSON compatibility with Pydantic v2."""
    schema = PaperExtractionResult.model_json_schema()
    defs = schema.get("$defs") or {}
    record_props = (defs.get("PeptideRecord") or {}).get("properties") or {}
    missing_fields = [
        field for field in _REQUIRED_RECORD_FIELDS if field not in record_props
    ]
    if missing_fields:
        raise ValueError(f"Schema missing required fields: {missing_fields}")

    system_text = request_bundle["system_instruction"]
    for field in _REQUIRED_RECORD_FIELDS:
        if f'"{field}"' not in system_text:
            raise ValueError(f"Instruction schema block missing field {field!r}")

    pmcid = request_bundle["pmcid"]
    probe_record = PeptideRecord(
        sequence="HAIYPRH",
        n_term_mod="Ac",
        c_term_mod="NH2",
        target_receptor="TfR1",
        assay_model="transwell",
        bbb_permeability_metric="Papp = 1.4e-5 cm/s",
        hemolysis_or_cytotoxicity="<5% hemolysis at 100 uM",
        is_positive_bbb=True,
        pmcid=pmcid,
        evidence_quote=(
            "Validation probe excerpt confirming transport across the in vitro model."
        ),
    )
    probe_result = PaperExtractionResult(pmcid=pmcid, records=[probe_record])
    serialized = probe_result.model_dump_json()
    rehydrated = PaperExtractionResult.model_validate_json(serialized)

    # Confirm invalid sequence length is rejected by the schema.
    invalid_rejected = False
    try:
        PeptideRecord(
            sequence="SHORT",
            assay_model="transwell",
            is_positive_bbb=True,
            pmcid=pmcid,
            evidence_quote="Short sequence rejection check.",
        )
    except ValidationError:
        invalid_rejected = True

    return {
        "pmcid": pmcid,
        "schema_valid": rehydrated == probe_result and invalid_rejected,
        "probe_output_tokens": estimate_token_count(serialized),
        "single_record_tokens": estimate_token_count(probe_record.model_dump_json()),
    }


def _estimate_expected_output_tokens(
    article: dict[str, Any],
    validation_info: dict[str, Any],
) -> tuple[int, int]:
    """Estimate expected structured output JSON tokens for an article."""
    combined = " ".join(
        [
            str(article.get("abstract") or ""),
            str(article.get("methods_text") or ""),
            str(article.get("results_text") or ""),
            " ".join(str(t.get("text") or "") for t in (article.get("tables") or [])),
        ]
    )
    candidate_seqs = set(_PEPTIDE_CANDIDATE_RE.findall(combined))
    # Cap empirical per-paper record count between 1 and 8 for budgeting.
    estimated_records = max(1, min(8, len(candidate_seqs) or 2))
    envelope_overhead = 24
    per_record_tokens = int(validation_info["single_record_tokens"])
    return estimated_records, envelope_overhead + estimated_records * per_record_tokens


def detect_provider(preferred: str | None = None) -> tuple[str, str]:
    """Resolve active API provider and credential from environment variables."""
    if preferred:
        choice = preferred.strip().lower()
        if choice == "anthropic":
            key = os.getenv("ANTHROPIC_API_KEY", "").strip()
            if not key:
                raise EnvironmentError("ANTHROPIC_API_KEY is not set.")
            return "anthropic", key
        if choice == "gemini":
            key = os.getenv("GEMINI_API_KEY", "").strip()
            if not key:
                raise EnvironmentError("GEMINI_API_KEY is not set.")
            return "gemini", key
        raise ValueError(f"Unsupported provider: {preferred!r}")

    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if anthropic_key:
        return "anthropic", anthropic_key

    google_key = os.getenv("GEMINI_API_KEY", "").strip()
    if google_key:
        return "gemini", google_key

    raise EnvironmentError(
        "No API credentials found. Set ANTHROPIC_API_KEY or GEMINI_API_KEY, "
        "or pass --dry-run for offline validation and token budgeting."
    )


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def extract_from_article_live(
    article: dict[str, Any],
    provider: str | None = None,
    model: str | None = None,
    timeout: int = 90,
) -> PaperExtractionResult:
    """Call the configured API provider and validate the JSON response with Pydantic."""
    active_provider, api_key = detect_provider(preferred=provider)
    bundle = build_extraction_request(article)

    if active_provider == "anthropic":
        chosen_model = model or DEFAULT_ANTHROPIC_MODEL
        response = requests.post(
            ANTHROPIC_MESSAGES_URL,
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": chosen_model,
                "max_tokens": 2048,
                "temperature": 0.0,
                "system": bundle["system_instruction"],
                "messages": [{"role": "user", "content": bundle["article_text"]}],
            },
            timeout=timeout,
        )
        response.raise_for_status()
        blocks = response.json().get("content") or []
        raw_text = "".join(
            block.get("text", "") for block in blocks if block.get("type") == "text"
        )
    else:
        chosen_model = model or DEFAULT_GOOGLE_MODEL
        url = GOOGLE_GENERATE_URL_TEMPLATE.format(model=chosen_model)
        response = requests.post(
            url,
            params={"key": api_key},
            headers={"content-type": "application/json"},
            json={
                "systemInstruction": {
                    "parts": [{"text": bundle["system_instruction"]}]
                },
                "contents": [
                    {"role": "user", "parts": [{"text": bundle["article_text"]}]}
                ],
                "generationConfig": {
                    "temperature": 0.0,
                    "responseMimeType": "application/json",
                },
            },
            timeout=timeout,
        )
        response.raise_for_status()
        candidates = response.json().get("candidates") or []
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        raw_text = "".join(part.get("text", "") for part in parts)

    return PaperExtractionResult.model_validate_json(_strip_json_fences(raw_text))


def run_dry_run(articles: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate extraction requests against Pydantic schemas and budget token usage."""
    per_paper: list[dict[str, Any]] = []
    all_valid = True

    for article in articles:
        bundle = build_extraction_request(article)
        validation = validate_request_against_schema(bundle)
        all_valid = all_valid and bool(validation["schema_valid"])

        system_tokens = estimate_token_count(bundle["system_instruction"])
        article_tokens = estimate_token_count(bundle["article_text"])
        total_input_tokens = system_tokens + article_tokens
        est_records, est_output_tokens = _estimate_expected_output_tokens(
            article, validation
        )

        per_paper.append(
            {
                "pmcid": bundle["pmcid"],
                "schema_valid": validation["schema_valid"],
                "system_tokens": system_tokens,
                "article_tokens": article_tokens,
                "input_tokens": total_input_tokens,
                "estimated_records": est_records,
                "output_tokens": est_output_tokens,
            }
        )

    paper_count = len(per_paper)
    total_input = sum(item["input_tokens"] for item in per_paper)
    total_output = sum(item["output_tokens"] for item in per_paper)
    avg_input = round(total_input / paper_count, 1) if paper_count else 0.0
    avg_output = round(total_output / paper_count, 1) if paper_count else 0.0

    return {
        "mode": "dry_run",
        "papers_evaluated": paper_count,
        "all_schemas_valid": all_valid,
        "avg_input_tokens_per_paper": avg_input,
        "avg_output_tokens_per_paper": avg_output,
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "per_paper": per_paper,
    }


def load_pilot_articles(input_path: Path = DEFAULT_INPUT_PATH) -> list[dict[str, Any]]:
    """Load pilot article text records produced by fetch_europe_pmc.py."""
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "articles" in payload:
        return list(payload["articles"])
    if isinstance(payload, list):
        return payload
    raise ValueError(f"Unrecognized article payload structure in {input_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run structured peptide extraction or offline dry-run token budgeting."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Path to pilot PMC JSON file (default: data/processed/pilot_pmc_texts.json).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save extraction or dry-run report JSON.",
    )
    parser.add_argument(
        "--provider",
        type=str,
        choices=["anthropic", "gemini"],
        default=None,
        help="Explicit API provider selection for live extraction.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model identifier override for live extraction.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate schema payloads and compute token estimates without API calls.",
    )
    args = parser.parse_args()

    articles = load_pilot_articles(args.input)

    if args.dry_run:
        report = run_dry_run(articles)
        print(json.dumps(report, indent=2))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return

    extracted = [
        extract_from_article_live(
            article,
            provider=args.provider,
            model=args.model,
        ).model_dump()
        for article in articles
    ]
    out_payload = {"paper_count": len(extracted), "results": extracted}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(json.dumps(out_payload, indent=2))


if __name__ == "__main__":
    main()
