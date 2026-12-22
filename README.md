# BBB-GBM Peptide Curation Pipeline

Reproducible Python pipeline for curating open-access blood-brain barrier (BBB) penetrating and glioblastoma (GBM) targeting peptide data (linear 7-15 amino acid standard L-peptides), assembling negative toxicity controls and human receptor structures, running leakage-free sequence-identity clustering, and estimating structured extraction token budgets.

## Folder Structure

```text
.
├── README.md
├── .gitignore
├── requirements.txt
├── src/
│   ├── schemas/
│   │   └── peptide_record.py        # Pydantic v2 literature record models
│   ├── ingest/
│   │   ├── fetch_europe_pmc.py      # Europe PMC open-access search and JATS XML parser
│   │   ├── fetch_dbaasp.py          # DBAASP short linear peptide toxicity control fetcher
│   │   └── fetch_pdb_receptors.py   # RCSB PDB receptor structure and metadata fetcher
│   ├── preprocess/
│   │   └── clean_and_cluster.py     # Sequence normalization, benchmarks, identity clustering
│   └── extract/
│       └── llm_extractor.py         # Provider-agnostic structured extraction and dry-run budgeting
└── tests/
    └── test_pipeline_smoke.py       # End-to-end smoke test suite
```

## Installation

Create a Python 3.11 virtual environment and install dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Quickstart

Run ingestion scripts to populate pilot datasets under `data/processed/`:

```powershell
python -m src.ingest.fetch_europe_pmc
python -m src.ingest.fetch_dbaasp
python -m src.ingest.fetch_pdb_receptors
```

Run sequence normalization, benchmark separation (Angiopep-2 and iRGD), and leakage-free sequence-identity clustering (45% identity threshold, CD-HIT when installed with Biopython pairwise alignment fallback):

```powershell
python -m src.preprocess.clean_and_cluster
```

Run offline schema validation and empirical token budgeting (no API keys or network calls required):

```powershell
python -m src.extract.llm_extractor --dry-run
```

Run the test suite:

```powershell
pytest tests/test_pipeline_smoke.py
```

## Data Sources

- **Europe PMC REST API** (`https://www.ebi.ac.uk/europepmc/webservices/rest/`): Open-access (`OPEN_ACCESS:y`) BBB and GBM peptide research articles and JATS `fullTextXML` sections/tables.
- **DBAASP REST API** (`https://dbaasp.org/peptides`): Linear monomer peptides (7-15 standard L-amino acids) with experimental hemolytic or cytotoxicity assays used as negative toxicity controls.
- **RCSB PDB** (`https://data.rcsb.org`, `https://files.rcsb.org`): Representative human receptor structures (`1CX8` TfR1 ectodomain, `1L5G` integrin avb3 extracellular segment).
- **Local B3Pdb exports** (optional): Place local `b3pdb.*` files (`.csv`, `.tsv`, `.json`, `.fasta`, `.xlsx`) under `data/raw/` (git-ignored) to include them automatically during preprocessing.
