"""Fetch representative human BBB and GBM receptor structures from RCSB PDB."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import requests

RCSB_ENTRY_URL = "https://data.rcsb.org/rest/v1/core/entry/{pdb_id}"
RCSB_PDB_FILE_URL = "https://files.rcsb.org/download/{pdb_id}.pdb"
DEFAULT_OUTPUT_DIR = Path("data/processed/receptors")

REPRESENTATIVE_RECEPTORS: tuple[dict[str, str], ...] = (
    {
        "pdb_id": "1CX8",
        "receptor": "TfR1",
        "description": "Human transferrin receptor 1 ectodomain",
    },
    {
        "pdb_id": "1L5G",
        "receptor": "avb3",
        "description": "Human integrin alpha-V beta-3 extracellular segment with RGD ligand",
    },
)


def parse_entry_metadata(
    entry_json: dict[str, Any],
    receptor_label: str,
    description: str,
) -> dict[str, Any]:
    """Extract key structural metadata fields from an RCSB PDB entry response."""
    info = entry_json.get("rcsb_entry_info") or {}
    exptl = entry_json.get("exptl") or []
    accession = entry_json.get("rcsb_accession_info") or {}
    resolution_list = info.get("resolution_combined") or []
    return {
        "pdb_id": entry_json.get("rcsb_id"),
        "receptor": receptor_label,
        "description": description,
        "title": (entry_json.get("struct") or {}).get("title"),
        "experimental_method": exptl[0].get("method") if exptl else None,
        "resolution_angstrom": resolution_list[0] if resolution_list else None,
        "polymer_entity_count": info.get("polymer_entity_count"),
        "deposited_atom_count": info.get("deposited_atom_count"),
        "deposit_date": accession.get("deposit_date"),
        "release_date": accession.get("initial_release_date"),
    }


def fetch_receptors(
    receptors: tuple[dict[str, str], ...] = REPRESENTATIVE_RECEPTORS,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    timeout: int = 60,
) -> dict[str, Any]:
    """Download RCSB PDB metadata and coordinate files for representative receptors."""
    output_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    downloaded: list[dict[str, Any]] = []

    for spec in receptors:
        pdb_id = spec["pdb_id"].upper()
        meta_resp = session.get(
            RCSB_ENTRY_URL.format(pdb_id=pdb_id),
            timeout=timeout,
        )
        meta_resp.raise_for_status()
        entry_json = meta_resp.json()

        pdb_resp = session.get(
            RCSB_PDB_FILE_URL.format(pdb_id=pdb_id),
            timeout=timeout,
        )
        pdb_resp.raise_for_status()

        pdb_path = output_dir / f"{pdb_id}.pdb"
        pdb_path.write_bytes(pdb_resp.content)

        meta_path = output_dir / f"{pdb_id}_metadata.json"
        meta_path.write_text(
            json.dumps(entry_json, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        summary = parse_entry_metadata(
            entry_json,
            receptor_label=spec["receptor"],
            description=spec["description"],
        )
        summary["pdb_file"] = pdb_path.as_posix()
        summary["metadata_file"] = meta_path.as_posix()
        summary["pdb_size_bytes"] = pdb_path.stat().st_size
        downloaded.append(summary)

    manifest = {
        "source": "RCSB PDB",
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "receptor_count": len(downloaded),
        "receptors": downloaded,
    }
    manifest_path = output_dir / "receptors_metadata.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch human BBB/GBM receptor metadata and PDB structures from RCSB."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory (default: data/processed/receptors).",
    )
    args = parser.parse_args()

    manifest = fetch_receptors(output_dir=args.output_dir)
    print(
        f"Saved {manifest['receptor_count']} receptor structures to {args.output_dir}"
    )


if __name__ == "__main__":
    main()
