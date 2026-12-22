"""End-to-end smoke tests for schemas, ingestion, clustering, and dry-run budgeting."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
from pydantic import ValidationError
import pytest

from src.extract.llm_extractor import (
    detect_provider,
    load_pilot_articles,
    run_dry_run,
)
from src.ingest.fetch_dbaasp import (
    is_standard_linear_sequence,
    parse_dbaasp_card,
)
from src.ingest.fetch_europe_pmc import parse_fulltext_xml
from src.ingest.fetch_pdb_receptors import parse_entry_metadata
from src.preprocess.clean_and_cluster import (
    assign_cluster_splits,
    build_benchmark_table,
    clean_peptide_dataframe,
    cluster_sequences,
    load_local_b3pdb,
    normalize_sequence,
    pairwise_sequence_identity,
    run_preprocessing_pipeline,
)
from src.schemas.peptide_record import (
    PaperExtractionResult,
    PeptideRecord,
    STANDARD_AMINO_ACIDS,
)


def test_peptide_record_validation() -> None:
    record = PeptideRecord(
        sequence="haiyprh",
        n_term_mod="Ac",
        c_term_mod="NH2",
        target_receptor="TfR1",
        assay_model="transwell",
        bbb_permeability_metric="Papp = 2.1e-5 cm/s",
        hemolysis_or_cytotoxicity="HC50 > 200 uM",
        is_positive_bbb=True,
        pmcid="pmc1234567",
        evidence_quote="HAIYPRH crossed the hCMEC/D3 transwell monolayer efficiently.",
    )
    assert record.sequence == "HAIYPRH"
    assert record.pmcid == "PMC1234567"

    bundle = PaperExtractionResult(pmcid="PMC1234567", records=[record])
    roundtrip = PaperExtractionResult.model_validate_json(bundle.model_dump_json())
    assert roundtrip == bundle

    # Reject lengths outside 7-15 aa
    with pytest.raises(ValidationError):
        PeptideRecord(
            sequence="ACDEFG",
            assay_model="transwell",
            is_positive_bbb=True,
            pmcid="PMC1234567",
            evidence_quote="Too short peptide sequence validation check.",
        )
    with pytest.raises(ValidationError):
        PeptideRecord(
            sequence="TFFYGGSRGKRNNFKTEEY",
            assay_model="transwell",
            is_positive_bbb=True,
            pmcid="PMC1234567",
            evidence_quote="Angiopep-2 exceeds 15 residues and belongs in benchmarks.",
        )

    # Reject non-standard residues and unsupported assay models
    with pytest.raises(ValidationError):
        PeptideRecord(
            sequence="HAIYPRX",
            assay_model="transwell",
            is_positive_bbb=True,
            pmcid="PMC1234567",
            evidence_quote="Contains ambiguous residue X.",
        )
    with pytest.raises(ValidationError):
        PeptideRecord(
            sequence="HAIYPRH",
            assay_model="computational_only",  # type: ignore[arg-type]
            is_positive_bbb=True,
            pmcid="PMC1234567",
            evidence_quote="Unsupported assay model check.",
        )


def test_europe_pmc_xml_parser_and_pilot_file() -> None:
    sample_xml = """
    <article>
      <front><article-meta>
        <abstract><p>Short TfR1 peptide HAIYPRH crosses the BBB.</p></abstract>
      </article-meta></front>
      <body>
        <sec sec-type="methods">
          <title>Materials and Methods</title>
          <p>Permeability was measured using an in vitro hCMEC/D3 transwell model.</p>
        </sec>
        <sec sec-type="results">
          <title>Results</title>
          <p>HAIYPRH showed 3.4-fold higher transport than scrambled control.</p>
          <table-wrap>
            <label>Table 1</label>
            <caption><p>Peptide transport parameters</p></caption>
            <table>
              <tr><th>Peptide</th><th>Sequence</th><th>Papp (cm/s)</th></tr>
              <tr><td>T7</td><td>HAIYPRH</td><td>2.1e-5</td></tr>
            </table>
          </table-wrap>
        </sec>
      </body>
    </article>
    """
    parsed = parse_fulltext_xml(sample_xml)
    assert "HAIYPRH" in parsed["abstract"]
    assert "transwell" in parsed["methods_text"]
    assert "3.4-fold" in parsed["results_text"]
    assert len(parsed["tables"]) == 1
    assert "HAIYPRH" in parsed["tables"][0]["text"]

    pilot_path = REPO_ROOT / "data/processed/pilot_pmc_texts.json"
    assert pilot_path.exists(), "Run src.ingest.fetch_europe_pmc first."
    payload = json.loads(pilot_path.read_text(encoding="utf-8"))
    assert payload["article_count"] == 5
    assert len(payload["articles"]) == 5
    for article in payload["articles"]:
        assert article["pmcid"].startswith("PMC")
        assert article["methods_text"] or article["results_text"]


def test_dbaasp_parser_and_pilot_file() -> None:
    assert is_standard_linear_sequence("ALWKTLLKKVLKA")
    assert not is_standard_linear_sequence("SwFkTkSk")
    assert not is_standard_linear_sequence("ACDEFG")
    assert not is_standard_linear_sequence("ACDEFGHIKLMNPQRS")

    cyclic_card = {
        "id": 999,
        "dbaaspId": "DBAASP_999",
        "sequence": "CRGDKGPDC",
        "intrachainBonds": [{"type": "Disulfide"}],
        "hemoliticCytotoxicActivities": [{"activity": 50.0}],
    }
    assert parse_dbaasp_card(cyclic_card) is None

    pilot_path = REPO_ROOT / "data/processed/pilot_dbaasp.json"
    assert pilot_path.exists(), "Run src.ingest.fetch_dbaasp first."
    payload = json.loads(pilot_path.read_text(encoding="utf-8"))
    assert payload["record_count"] == 50
    for rec in payload["records"]:
        seq = rec["sequence"]
        assert 7 <= len(seq) <= 15
        assert set(seq).issubset(STANDARD_AMINO_ACIDS)
        assert len(rec["hemolytic_cytotoxic_activities"]) >= 1


def test_pdb_receptors_parser_and_files() -> None:
    sample_entry = {
        "rcsb_id": "1CX8",
        "struct": {"title": "Human transferrin receptor"},
        "exptl": [{"method": "X-RAY DIFFRACTION"}],
        "rcsb_entry_info": {
            "resolution_combined": [3.2],
            "polymer_entity_count": 1,
            "deposited_atom_count": 10000,
        },
        "rcsb_accession_info": {
            "deposit_date": "1999-08-30T00:00:00Z",
            "initial_release_date": "1999-10-12T00:00:00Z",
        },
    }
    meta = parse_entry_metadata(sample_entry, "TfR1", "Test structure")
    assert meta["pdb_id"] == "1CX8"
    assert meta["resolution_angstrom"] == 3.2

    receptors_dir = REPO_ROOT / "data/processed/receptors"
    manifest_path = receptors_dir / "receptors_metadata.json"
    assert manifest_path.exists(), "Run src.ingest.fetch_pdb_receptors first."
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["receptor_count"] >= 2
    for entry in manifest["receptors"]:
        pdb_file = REPO_ROOT / entry["pdb_file"]
        assert pdb_file.exists()
        assert pdb_file.stat().st_size > 10_000
        assert "ATOM  " in pdb_file.read_text(encoding="utf-8", errors="ignore")[:50000]


def test_normalization_benchmarks_b3pdb_and_leakage_free_clustering(
    tmp_path: Path,
) -> None:
    assert normalize_sequence("  haiyprh ") == "HAIYPRH"
    assert normalize_sequence("SHORT") is None
    assert normalize_sequence("TFFYGGSRGKRNNFKTEEY") is None
    assert normalize_sequence("HAIYPRX") is None

    benchmarks = build_benchmark_table()
    assert set(benchmarks["name"]) == {"Angiopep-2", "iRGD"}
    seq_by_name = dict(zip(benchmarks["name"], benchmarks["sequence"]))
    assert seq_by_name["Angiopep-2"] == "TFFYGGSRGKRNNFKTEEY"
    assert seq_by_name["iRGD"] == "CRGDKGPDC"

    # Absent b3pdb directory returns empty frame cleanly
    assert load_local_b3pdb(tmp_path / "missing_raw").empty

    # Synthetic b3pdb CSV loader works when present
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    pd.DataFrame(
        {
            "Sequence": ["haiyprh", "HAIYPRH", "CRGDKGPDC", "BADSEQ1", "THRPPMWSPVWP"],
            "label": [1, 1, 1, 0, 1],
        }
    ).to_csv(raw_dir / "b3pdb.csv", index=False)
    loaded_b3 = load_local_b3pdb(raw_dir)
    assert len(loaded_b3) == 5

    cleaned = clean_peptide_dataframe(loaded_b3)
    # CRGDKGPDC excluded as benchmark, duplicate HAIYPRH deduplicated, BADSEQ1 dropped
    assert set(cleaned["sequence"]) == {"HAIYPRH", "THRPPMWSPVWP"}

    # Leakage-free sequence-identity clustering at 0.45 threshold
    test_seqs = [
        "HAIYPRH",
        "HAIYPRK",
        "ALWKTLLKKVLKA",
        "ALWKTLLKKVLKAA",
        "THRPPMWSPVWP",
        "GGGGGGGG",
        "WWWWWWWW",
    ]
    threshold = 0.45
    cluster_map, backend = cluster_sequences(
        test_seqs,
        identity_threshold=threshold,
        prefer_cdhit=False,
    )
    assert backend == "biopython"
    assert cluster_map["HAIYPRH"] == cluster_map["HAIYPRK"]
    assert cluster_map["ALWKTLLKKVLKA"] == cluster_map["ALWKTLLKKVLKAA"]
    assert cluster_map["HAIYPRH"] != cluster_map["WWWWWWWW"]

    # Verify zero cross-cluster pairs exceed identity threshold
    for i, seq_a in enumerate(test_seqs):
        for seq_b in test_seqs[i + 1 :]:
            if cluster_map[seq_a] != cluster_map[seq_b]:
                assert pairwise_sequence_identity(seq_a, seq_b) < threshold

    df_clustered = pd.DataFrame(
        {"sequence": test_seqs, "cluster_id": [cluster_map[s] for s in test_seqs]}
    )
    splits = assign_cluster_splits(df_clustered, train_frac=0.7)
    train_clusters = set(df_clustered.loc[splits == "train", "cluster_id"])
    test_clusters = set(df_clustered.loc[splits == "test", "cluster_id"])
    assert train_clusters.isdisjoint(test_clusters)

    # End-to-end preprocessing run on real pilot DBAASP data
    out_csv = tmp_path / "curated.csv"
    bench_csv = tmp_path / "benchmarks.csv"
    summary = run_preprocessing_pipeline(
        raw_dir=raw_dir,
        dbaasp_path=REPO_ROOT / "data/processed/pilot_dbaasp.json",
        output_path=out_csv,
        benchmark_path=bench_csv,
        identity_threshold=0.45,
    )
    assert summary["cleaned_count"] >= 40
    assert summary["cluster_count"] >= 1
    assert out_csv.exists()
    assert bench_csv.exists()


def test_extractor_provider_detection_and_dry_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(EnvironmentError):
        detect_provider()

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    assert detect_provider() == ("anthropic", "test-anthropic-key")

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-google-key")
    assert detect_provider() == ("gemini", "test-google-key")

    # Dry-run executes cleanly with no API keys set
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    articles = load_pilot_articles(REPO_ROOT / "data/processed/pilot_pmc_texts.json")
    report = run_dry_run(articles)
    assert report["mode"] == "dry_run"
    assert report["papers_evaluated"] == 5
    assert report["all_schemas_valid"] is True
    assert report["avg_input_tokens_per_paper"] > 0
    assert report["avg_output_tokens_per_paper"] > 0

    # Verify CLI --dry-run runs cleanly in a clean environment without API keys
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"ANTHROPIC_API_KEY", "GEMINI_API_KEY"}
    }
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.extract.llm_extractor",
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )
    cli_report = json.loads(proc.stdout)
    assert cli_report["all_schemas_valid"] is True
    assert cli_report["papers_evaluated"] == 5
