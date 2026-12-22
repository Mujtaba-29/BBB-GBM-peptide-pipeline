"""Sequence normalization, benchmark separation, and identity-based clustering."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Iterable

from Bio import SeqIO
from Bio.Align import PairwiseAligner
import pandas as pd
import peptides

from src.schemas.peptide_record import STANDARD_AMINO_ACIDS

BENCHMARK_PEPTIDES: tuple[dict[str, object], ...] = (
    {
        "name": "Angiopep-2",
        "sequence": "TFFYGGSRGKRNNFKTEEY",
        "length": 19,
        "target_receptor": "LRP1",
        "topology": "linear",
        "is_positive_bbb": True,
        "role": "benchmark",
    },
    {
        "name": "iRGD",
        "sequence": "CRGDKGPDC",
        "length": 9,
        "target_receptor": "avb3",
        "topology": "cyclic_disulfide",
        "is_positive_bbb": True,
        "role": "benchmark",
    },
)

DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_DBAASP_PATH = Path("data/processed/pilot_dbaasp.json")
DEFAULT_OUTPUT_PATH = Path("data/processed/curated_peptides_clustered.csv")
DEFAULT_BENCHMARK_PATH = Path("data/processed/benchmark_peptides.csv")

_SEQUENCE_COLUMN_CANDIDATES = (
    "sequence",
    "seq",
    "peptide_sequence",
    "peptide",
    "aa_sequence",
    "amino_acid_sequence",
)


def normalize_sequence(
    raw_sequence: str | None,
    min_len: int = 7,
    max_len: int = 15,
) -> str | None:
    """Normalize a peptide sequence to uppercase and filter by length and standard residues."""
    if not raw_sequence or not isinstance(raw_sequence, str):
        return None
    cleaned = "".join(raw_sequence.split()).upper()
    if not (min_len <= len(cleaned) <= max_len):
        return None
    if not set(cleaned).issubset(STANDARD_AMINO_ACIDS):
        return None
    return cleaned


def compute_basic_descriptors(sequence: str) -> dict[str, float]:
    """Compute basic physicochemical descriptors for a standard peptide sequence."""
    pep = peptides.Peptide(sequence)
    return {
        "length": float(len(sequence)),
        "molecular_weight": round(float(pep.molecular_weight()), 3),
        "net_charge_ph74": round(float(pep.charge(pH=7.4)), 3),
        "isoelectric_point": round(float(pep.isoelectric_point()), 3),
        "hydrophobicity_kd": round(float(pep.hydrophobicity(scale="KyteDoolittle")), 3),
    }


def build_benchmark_table() -> pd.DataFrame:
    """Return a separate benchmark reference table for Angiopep-2 and iRGD."""
    rows: list[dict[str, object]] = []
    for entry in BENCHMARK_PEPTIDES:
        row = dict(entry)
        desc = compute_basic_descriptors(str(entry["sequence"]))
        row["molecular_weight"] = desc["molecular_weight"]
        row["net_charge_ph74"] = desc["net_charge_ph74"]
        row["hydrophobicity_kd"] = desc["hydrophobicity_kd"]
        rows.append(row)
    return pd.DataFrame(rows)


def clean_peptide_dataframe(
    df: pd.DataFrame,
    sequence_col: str = "sequence",
    min_len: int = 7,
    max_len: int = 15,
    exclude_benchmarks: bool = True,
) -> pd.DataFrame:
    """Filter to valid 7-15 aa standard L-peptides, deduplicate, and add descriptors."""
    if df.empty:
        return pd.DataFrame(
            columns=[
                "sequence",
                "length",
                "molecular_weight",
                "net_charge_ph74",
                "isoelectric_point",
                "hydrophobicity_kd",
            ]
        )

    if sequence_col not in df.columns:
        raise ValueError(f"Expected sequence column {sequence_col!r} in dataframe.")

    cleaned = df.copy()
    cleaned["sequence"] = cleaned[sequence_col].apply(
        lambda val: normalize_sequence(
            str(val) if pd.notna(val) else None,
            min_len=min_len,
            max_len=max_len,
        )
    )
    cleaned = cleaned.dropna(subset=["sequence"])

    if exclude_benchmarks:
        benchmark_seqs = {str(item["sequence"]).upper() for item in BENCHMARK_PEPTIDES}
        cleaned = cleaned[~cleaned["sequence"].isin(benchmark_seqs)]

    cleaned = cleaned.drop_duplicates(subset=["sequence"], keep="first").reset_index(
        drop=True
    )

    if cleaned.empty:
        return cleaned

    desc_df = pd.DataFrame(
        [compute_basic_descriptors(seq) for seq in cleaned["sequence"]]
    )
    for col in desc_df.columns:
        cleaned[col] = desc_df[col]
    cleaned["length"] = cleaned["length"].astype(int)
    return cleaned


def _detect_sequence_column(columns: Iterable[str]) -> str | None:
    lower_map = {str(c).strip().lower(): str(c) for c in columns}
    for candidate in _SEQUENCE_COLUMN_CANDIDATES:
        if candidate in lower_map:
            return lower_map[candidate]
    return None


def load_local_b3pdb(raw_dir: Path = DEFAULT_RAW_DIR) -> pd.DataFrame:
    """Load local data/raw/b3pdb.* files if present; return empty DataFrame otherwise."""
    if not raw_dir.exists():
        return pd.DataFrame(columns=["sequence", "source", "source_file"])

    matches = sorted(
        path
        for path in raw_dir.iterdir()
        if path.is_file() and path.stem.lower() == "b3pdb"
    )
    if not matches:
        return pd.DataFrame(columns=["sequence", "source", "source_file"])

    frames: list[pd.DataFrame] = []
    for file_path in matches:
        suffix = file_path.suffix.lower()
        if suffix in {".fa", ".fasta", ".faa"}:
            records = [
                {
                    "record_id": rec.id,
                    "sequence": str(rec.seq),
                    "source": "B3Pdb",
                    "source_file": file_path.name,
                }
                for rec in SeqIO.parse(str(file_path), "fasta")
            ]
            if records:
                frames.append(pd.DataFrame(records))
            continue

        if suffix == ".csv":
            frame = pd.read_csv(file_path)
        elif suffix in {".tsv", ".txt"}:
            frame = pd.read_csv(file_path, sep="\t")
        elif suffix == ".json":
            raw_obj = json.loads(file_path.read_text(encoding="utf-8"))
            if isinstance(raw_obj, dict) and "records" in raw_obj:
                frame = pd.DataFrame(raw_obj["records"])
            elif isinstance(raw_obj, list):
                frame = pd.DataFrame(raw_obj)
            else:
                continue
        elif suffix in {".xlsx", ".xls"}:
            frame = pd.read_excel(file_path)
        else:
            continue

        seq_col = _detect_sequence_column(frame.columns)
        if seq_col is None:
            continue

        normalized_frame = frame.rename(columns={seq_col: "sequence"}).copy()
        normalized_frame["source"] = "B3Pdb"
        normalized_frame["source_file"] = file_path.name
        frames.append(normalized_frame)

    if not frames:
        return pd.DataFrame(columns=["sequence", "source", "source_file"])
    return pd.concat(frames, ignore_index=True)


def load_pilot_dbaasp(dbaasp_path: Path = DEFAULT_DBAASP_PATH) -> pd.DataFrame:
    """Load DBAASP pilot toxicity controls JSON into a DataFrame."""
    if not dbaasp_path.exists():
        return pd.DataFrame(columns=["sequence", "source", "is_positive_bbb"])
    payload = json.loads(dbaasp_path.read_text(encoding="utf-8"))
    records = payload.get("records") or []
    rows = [
        {
            "record_id": rec.get("dbaasp_id"),
            "sequence": rec.get("sequence"),
            "n_term_mod": rec.get("n_term_mod"),
            "c_term_mod": rec.get("c_term_mod"),
            "is_positive_bbb": False,
            "source": "DBAASP",
            "toxicity_assay_count": len(rec.get("hemolytic_cytotoxic_activities") or []),
        }
        for rec in records
    ]
    return pd.DataFrame(rows)


def _make_aligner() -> PairwiseAligner:
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 1.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -2.0
    aligner.extend_gap_score = -0.5
    return aligner


def pairwise_sequence_identity(
    seq_a: str,
    seq_b: str,
    aligner: PairwiseAligner | None = None,
) -> float:
    """Compute Needleman-Wunsch global pairwise sequence identity over alignment length."""
    if not seq_a or not seq_b:
        return 0.0
    if seq_a == seq_b:
        return 1.0

    engine = aligner or _make_aligner()
    alignment = engine.align(seq_a, seq_b)[0]
    aligned_a, aligned_b = alignment[0], alignment[1]
    aln_len = len(aligned_a)
    if aln_len == 0:
        return 0.0
    identical = sum(
        1 for a, b in zip(aligned_a, aligned_b) if a == b and a != "-"
    )
    return identical / aln_len


def _cluster_with_cdhit(
    sequences: list[str],
    identity_threshold: float,
    cdhit_executable: str,
) -> dict[str, int] | None:
    """Run CD-HIT clustering when installed; return sequence-to-cluster map or None on failure."""
    word_size = 2 if identity_threshold < 0.5 else 3
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        fasta_in = tmp / "input.fasta"
        fasta_out = tmp / "clustered.fasta"
        clstr_out = tmp / "clustered.fasta.clstr"

        fasta_lines = [
            f">seq_{idx}\n{seq}\n" for idx, seq in enumerate(sequences)
        ]
        fasta_in.write_text("".join(fasta_lines), encoding="utf-8")

        cmd = [
            cdhit_executable,
            "-i",
            str(fasta_in),
            "-o",
            str(fasta_out),
            "-c",
            f"{identity_threshold:.2f}",
            "-n",
            str(word_size),
            "-l",
            "5",
            "-d",
            "0",
        ]
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0 or not clstr_out.exists():
            return None

        idx_to_cluster: dict[int, int] = {}
        current_cluster = -1
        for line in clstr_out.read_text(encoding="utf-8").splitlines():
            if line.startswith(">Cluster"):
                current_cluster = int(line.split()[1])
            elif ">seq_" in line:
                token = line.split(">seq_", 1)[1].split("...", 1)[0]
                idx_to_cluster[int(token)] = current_cluster

        if len(idx_to_cluster) != len(sequences):
            return None
        return {sequences[idx]: cid for idx, cid in idx_to_cluster.items()}


def _cluster_with_biopython(
    sequences: list[str],
    identity_threshold: float,
) -> dict[str, int]:
    """Single-linkage connected-component clustering using Biopython pairwise alignment.

    Connected-component grouping guarantees that no two sequences assigned to different
    clusters share pairwise sequence identity >= identity_threshold.
    """
    n = len(sequences)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    aligner = _make_aligner()
    for i in range(n):
        for j in range(i + 1, n):
            if find(i) == find(j):
                continue
            ident = pairwise_sequence_identity(sequences[i], sequences[j], aligner)
            if ident >= identity_threshold:
                union(i, j)

    root_to_cluster: dict[int, int] = {}
    seq_to_cluster: dict[str, int] = {}
    next_id = 0
    for idx, seq in enumerate(sequences):
        root = find(idx)
        if root not in root_to_cluster:
            root_to_cluster[root] = next_id
            next_id += 1
        seq_to_cluster[seq] = root_to_cluster[root]
    return seq_to_cluster


def cluster_sequences(
    sequences: list[str],
    identity_threshold: float = 0.45,
    prefer_cdhit: bool = True,
) -> tuple[dict[str, int], str]:
    """Cluster unique sequences at the specified identity threshold (default 0.45).

    Returns a tuple of (sequence_to_cluster_id, backend_name).
    """
    if not (0.0 < identity_threshold <= 1.0):
        raise ValueError("identity_threshold must be in (0.0, 1.0].")

    unique_seqs = list(dict.fromkeys(sequences))
    if not unique_seqs:
        return {}, "empty"

    if prefer_cdhit:
        cdhit_bin = shutil.which("cd-hit")
        if cdhit_bin:
            mapping = _cluster_with_cdhit(unique_seqs, identity_threshold, cdhit_bin)
            if mapping is not None:
                return mapping, "cd-hit"

    return _cluster_with_biopython(unique_seqs, identity_threshold), "biopython"


def assign_cluster_splits(
    df: pd.DataFrame,
    cluster_col: str = "cluster_id",
    train_frac: float = 0.8,
) -> pd.Series:
    """Assign entire sequence clusters deterministically to train or test without leakage."""
    if df.empty:
        return pd.Series(dtype=str)

    cluster_sizes: dict[int, int] = defaultdict(int)
    for cid in df[cluster_col]:
        cluster_sizes[int(cid)] += 1

    ordered_clusters = sorted(
        cluster_sizes.keys(),
        key=lambda cid: (-cluster_sizes[cid], cid),
    )
    target_train = int(round(len(df) * train_frac))
    train_clusters: set[int] = set()
    train_count = 0

    for cid in ordered_clusters:
        if train_count < target_train or not train_clusters:
            train_clusters.add(cid)
            train_count += cluster_sizes[cid]

    return df[cluster_col].map(
        lambda cid: "train" if int(cid) in train_clusters else "test"
    )


def run_preprocessing_pipeline(
    raw_dir: Path = DEFAULT_RAW_DIR,
    dbaasp_path: Path = DEFAULT_DBAASP_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
    identity_threshold: float = 0.45,
) -> dict[str, object]:
    """Normalize, combine, cluster, and export curated peptides and benchmark table."""
    frames: list[pd.DataFrame] = []

    b3pdb_df = load_local_b3pdb(raw_dir)
    if not b3pdb_df.empty:
        frames.append(b3pdb_df)

    dbaasp_df = load_pilot_dbaasp(dbaasp_path)
    if not dbaasp_df.empty:
        frames.append(dbaasp_df)

    combined = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=["sequence"])
    )
    cleaned = clean_peptide_dataframe(combined)

    cluster_map, backend = cluster_sequences(
        cleaned["sequence"].tolist(),
        identity_threshold=identity_threshold,
    )
    if not cleaned.empty:
        cleaned["cluster_id"] = cleaned["sequence"].map(cluster_map)
        cleaned["split"] = assign_cluster_splits(cleaned, cluster_col="cluster_id")
    else:
        cleaned["cluster_id"] = pd.Series(dtype=int)
        cleaned["split"] = pd.Series(dtype=str)

    benchmarks = build_benchmark_table()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output_path, index=False)

    benchmark_path.parent.mkdir(parents=True, exist_ok=True)
    benchmarks.to_csv(benchmark_path, index=False)

    return {
        "cleaned_count": len(cleaned),
        "cluster_count": int(cleaned["cluster_id"].nunique()) if not cleaned.empty else 0,
        "clustering_backend": backend,
        "identity_threshold": identity_threshold,
        "b3pdb_rows_loaded": len(b3pdb_df),
        "dbaasp_rows_loaded": len(dbaasp_df),
        "benchmark_count": len(benchmarks),
        "output_path": str(output_path),
        "benchmark_path": str(benchmark_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Normalize peptide sequences and perform sequence-identity clustering."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directory containing optional local b3pdb.* files (default: data/raw).",
    )
    parser.add_argument(
        "--dbaasp-path",
        type=Path,
        default=DEFAULT_DBAASP_PATH,
        help="Path to DBAASP pilot JSON (default: data/processed/pilot_dbaasp.json).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output CSV for clustered peptides.",
    )
    parser.add_argument(
        "--benchmark-output",
        type=Path,
        default=DEFAULT_BENCHMARK_PATH,
        help="Output CSV for external benchmark peptides.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.45,
        help="Sequence identity clustering threshold in [0.40, 0.50] (default: 0.45).",
    )
    args = parser.parse_args()

    summary = run_preprocessing_pipeline(
        raw_dir=args.raw_dir,
        dbaasp_path=args.dbaasp_path,
        output_path=args.output,
        benchmark_path=args.benchmark_output,
        identity_threshold=args.threshold,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
