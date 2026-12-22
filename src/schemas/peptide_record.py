"""Pydantic v2 data models for BBB-penetrating and GBM-targeting peptide records."""

from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

STANDARD_AMINO_ACIDS: frozenset[str] = frozenset("ACDEFGHIKLMNPQRSTVWY")

CANONICAL_RECEPTORS: tuple[str, ...] = (
    "TfR1",
    "LRP1",
    "avb3",
    "EGFRvIII",
    "IL13Ra2",
    "nAChR",
    "GLUT1",
    "LDLR",
    "INSR",
)

AssayModel = Literal[
    "transwell",
    "microfluidic_bbb_on_chip",
    "in_vivo",
    "in_vitro_cell",
]

ASSAY_MODELS: tuple[str, ...] = (
    "transwell",
    "microfluidic_bbb_on_chip",
    "in_vivo",
    "in_vitro_cell",
)

_PMCID_RE = re.compile(r"^PMC\d+$")


class PeptideRecord(BaseModel):
    """Structured representation of a single peptide literature measurement."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    sequence: str = Field(
        ...,
        min_length=7,
        max_length=15,
        description="Linear peptide sequence composed of 7 to 15 standard L-amino acids.",
    )
    n_term_mod: Optional[str] = Field(
        default=None,
        description="N-terminal chemical modification (for example, Ac, FITC, Biotin, PEG).",
    )
    c_term_mod: Optional[str] = Field(
        default=None,
        description="C-terminal chemical modification (for example, NH2, COOH, Cys linker).",
    )
    target_receptor: Optional[str] = Field(
        default=None,
        description="Target receptor (for example, TfR1, LRP1, avb3, EGFRvIII, IL13Ra2).",
    )
    assay_model: AssayModel = Field(
        ...,
        description="Experimental BBB or GBM transport/targeting assay model.",
    )
    bbb_permeability_metric: Optional[str] = Field(
        default=None,
        description="Quantitative permeability or transport readout (for example, Papp, Pe, %ID/g).",
    )
    hemolysis_or_cytotoxicity: Optional[str] = Field(
        default=None,
        description="Reported hemolysis or cytotoxicity measurement (for example, HC50, IC50, % viability).",
    )
    is_positive_bbb: bool = Field(
        ...,
        description="True if the source reports positive BBB penetration or GBM-directed transport.",
    )
    pmcid: str = Field(
        ...,
        description="PubMed Central identifier formatted as PMC followed by digits.",
    )
    evidence_quote: str = Field(
        ...,
        min_length=10,
        description="Verbatim supporting text span from the source publication.",
    )

    @field_validator("sequence")
    @classmethod
    def validate_sequence(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not (7 <= len(cleaned) <= 15):
            raise ValueError(
                f"Peptide sequence length must be between 7 and 15 amino acids; got {len(cleaned)}."
            )
        invalid = sorted(set(cleaned) - STANDARD_AMINO_ACIDS)
        if invalid:
            raise ValueError(
                f"Peptide sequence contains non-standard amino acid characters: {invalid}"
            )
        return cleaned

    @field_validator("pmcid")
    @classmethod
    def validate_pmcid(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not _PMCID_RE.match(normalized):
            raise ValueError(f"pmcid must match '^PMC\\d+$'; got {value!r}")
        return normalized

    @field_validator(
        "n_term_mod",
        "c_term_mod",
        "target_receptor",
        "bbb_permeability_metric",
        "hemolysis_or_cytotoxicity",
        mode="before",
    )
    @classmethod
    def empty_string_to_none(cls, value: Optional[str]) -> Optional[str]:
        if isinstance(value, str) and not value.strip():
            return None
        return value


class PaperExtractionResult(BaseModel):
    """Collection of peptide records extracted from a single open-access paper."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    pmcid: str = Field(
        ...,
        description="PubMed Central identifier for the processed article.",
    )
    records: list[PeptideRecord] = Field(
        default_factory=list,
        description="Extracted peptide records grounded in the article text.",
    )

    @field_validator("pmcid")
    @classmethod
    def validate_pmcid(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not _PMCID_RE.match(normalized):
            raise ValueError(f"pmcid must match '^PMC\\d+$'; got {value!r}")
        return normalized
