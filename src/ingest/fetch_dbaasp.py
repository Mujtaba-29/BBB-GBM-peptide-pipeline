"""Ingest short linear peptides with toxicity measurements from the DBAASP REST API."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import requests

from src.schemas.peptide_record import STANDARD_AMINO_ACIDS

DBAASP_PEPTIDES_URL = "https://dbaasp.org/peptides"
DBAASP_PEPTIDE_CARD_TEMPLATE = "https://dbaasp.org/peptides/{peptide_id}"
DEFAULT_OUTPUT = Path("data/processed/pilot_dbaasp.json")


def is_standard_linear_sequence(sequence: str | None) -> bool:
    """Return True if sequence contains 7-15 uppercase standard L-amino acid symbols."""
    if not sequence or not isinstance(sequence, str):
        return False
    seq = sequence.strip()
    if not (7 <= len(seq) <= 15):
        return False
    # DBAASP encodes D-amino acids using lowercase letters; require strict uppercase L-AA.
    return all(ch in STANDARD_AMINO_ACIDS for ch in seq)


def extract_toxicity_measurements(card: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize hemolytic and cytotoxicity records from a DBAASP peptide card."""
    raw_items = card.get("hemoliticCytotoxicActivities") or []
    measurements: list[dict[str, Any]] = []
    for item in raw_items:
        target_cell = (item.get("targetCell") or {}).get("name")
        unit = (item.get("unit") or {}).get("name")
        lysis_group = (item.get("activityMeasureForLysisGroup") or {}).get("name")
        measurements.append(
            {
                "target_cell": target_cell,
                "activity_measure": item.get("activityMeasureForLysisValue"),
                "lysis_group": lysis_group,
                "concentration": item.get("concentration"),
                "activity_numeric": item.get("activity"),
                "unit": unit,
                "note": item.get("note") or None,
            }
        )
    return measurements


def parse_dbaasp_card(card: dict[str, Any]) -> dict[str, Any] | None:
    """Validate and convert a DBAASP peptide card into a clean negative control record."""
    sequence = card.get("sequence")
    if not is_standard_linear_sequence(sequence):
        return None
    if card.get("intrachainBonds") or card.get("interchainBonds"):
        return None
    if card.get("unusualAminoAcids"):
        return None

    measurements = extract_toxicity_measurements(card)
    if not measurements:
        return None

    n_term = (card.get("nTerminus") or {}).get("name")
    c_term = (card.get("cTerminus") or {}).get("name")

    return {
        "dbaasp_id": card.get("dbaaspId"),
        "numeric_id": card.get("id"),
        "name": card.get("name"),
        "sequence": str(sequence).strip(),
        "length": len(str(sequence).strip()),
        "n_term_mod": n_term,
        "c_term_mod": c_term,
        "is_positive_bbb": False,
        "control_role": "negative_toxicity_control",
        "hemolytic_cytotoxic_activities": measurements,
    }


def _fetch_single_card(
    peptide_id: int,
    timeout: int,
) -> dict[str, Any] | None:
    """Download and parse a single DBAASP peptide card."""
    card_url = DBAASP_PEPTIDE_CARD_TEMPLATE.format(peptide_id=peptide_id)
    try:
        card_resp = requests.get(
            card_url,
            headers={"Accept": "application/json"},
            timeout=timeout,
        )
        card_resp.raise_for_status()
        card = card_resp.json()
    except requests.RequestException:
        return None
    return parse_dbaasp_card(card)


def fetch_dbaasp_pilot(
    limit: int = 50,
    output_path: Path = DEFAULT_OUTPUT,
    timeout: int = 30,
    page_size: int = 100,
    max_workers: int = 6,
) -> dict[str, Any]:
    """Fetch a pilot batch of short linear peptides with toxicity assays from DBAASP."""
    session = requests.Session()
    headers = {"Accept": "application/json"}

    records: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    offset = 0
    max_pages = 20

    for _ in range(max_pages):
        if len(records) >= limit:
            break
        response = session.get(
            DBAASP_PEPTIDES_URL,
            params={
                "sequenceLength.value": "7-15",
                "complexity.value": "monomer",
                "hemolyticAndCytotoxicActivitie.value": "true",
                "limit": page_size,
                "offset": offset,
            },
            headers=headers,
            timeout=timeout,
        )
        response.raise_for_status()
        batch = response.json().get("data") or []
        if not batch:
            break

        candidate_ids: list[int] = []
        for summary in batch:
            pid = summary.get("id")
            if pid is None or pid in seen_ids:
                continue
            seen_ids.add(pid)
            if is_standard_linear_sequence(summary.get("sequence")):
                candidate_ids.append(int(pid))

        needed = limit - len(records)
        # Fetch slightly more candidates than remaining slots to account for cyclic filters.
        slice_size = min(len(candidate_ids), max(needed + 15, int(needed * 1.4)))
        batch_ids = candidate_ids[:slice_size]

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            parsed_cards = list(
                pool.map(lambda pid: _fetch_single_card(pid, timeout), batch_ids)
            )

        for parsed in parsed_cards:
            if parsed is not None:
                records.append(parsed)
                if len(records) >= limit:
                    break

        # If this page still had unchecked candidates and we need more, fetch the remainder.
        if len(records) < limit and slice_size < len(candidate_ids):
            rem_ids = candidate_ids[slice_size:]
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                rem_cards = list(
                    pool.map(lambda pid: _fetch_single_card(pid, timeout), rem_ids)
                )
            for parsed in rem_cards:
                if parsed is not None:
                    records.append(parsed)
                    if len(records) >= limit:
                        break

        offset += page_size

    payload = {
        "source": "DBAASP",
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "record_count": len(records),
        "records": records,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch short linear peptides with toxicity data from DBAASP."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Number of DBAASP records to fetch (default: 50).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output JSON path (default: data/processed/pilot_dbaasp.json).",
    )
    args = parser.parse_args()

    payload = fetch_dbaasp_pilot(limit=args.limit, output_path=args.output)
    print(f"Saved {payload['record_count']} DBAASP toxicity records to {args.output}")


if __name__ == "__main__":
    main()
