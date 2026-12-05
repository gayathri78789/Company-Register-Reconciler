"""Data models and configuration for the company entity reconciler."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class ColumnMapping:
    """Detected or configured column names for a company register CSV."""

    record_id: str
    name: str
    alt_name: str | None = None
    reg_number: str | None = None
    address: str | None = None
    city: str | None = None
    state: str | None = None
    postcode: str | None = None
    country: str | None = None
    date: str | None = None
    company_type: str | None = None
    domain: str | None = None


@dataclass(slots=True)
class NormalizedRecord:
    """Compact normalized representation of a company record."""

    idx: int
    record_id: str
    raw_name: str
    core_name: str
    sorted_core_name: str
    full_name_norm: str
    legal_form: str
    acronym: str
    tokens: tuple[str, ...]
    token_set: frozenset[str]
    token_idf_sum: float
    trigrams: frozenset[str]
    modifiers: frozenset[str]
    reg_number: str
    reg_number_stripped: str
    address_norm: str
    addr_tokens: frozenset[str]
    street_num: str
    postcode: str
    postcode_prefix: str
    city: str
    state: str
    country: str
    date_ymd: tuple[int, int, int] | None
    date_alt_ymd: tuple[int, int, int] | None
    year: int | None


@dataclass(slots=True)
class MatchPair:
    """Resolved matching pair between register A and register B."""

    id_a: str
    id_b: str
    score: float
    reason: str = ""


@dataclass(slots=True)
class ReconcileConfig:
    """Tunable hyperparameters for blocking, scoring, and matching."""

    threshold: float = 0.78
    prefilter_threshold: float = 0.48
    matching_mode: str = "one_to_one"  # "one_to_one" or "many_to_many"
    max_block_size: int = 60
    max_rare_tokens_per_record: int = 2
    max_candidates_per_record: int = 80
    use_rapidfuzz: bool = True
    strict_reg_conflict: bool = True
    allow_exact_reg_override: bool = True


@dataclass(slots=True)
class ReconcileStats:
    """Runtime and pipeline diagnostics."""

    records_a: int = 0
    records_b: int = 0
    total_candidates: int = 0
    prefilter_survivors: int = 0
    pairs_above_threshold: int = 0
    final_matches: int = 0
    load_seconds: float = 0.0
    index_seconds: float = 0.0
    match_seconds: float = 0.0
    total_seconds: float = 0.0
    used_rapidfuzz: bool = False
    schema_a: dict[str, str | None] = field(default_factory=dict)
    schema_b: dict[str, str | None] = field(default_factory=dict)


@dataclass(slots=True)
class EvaluationResult:
    """Evaluation metrics against sample_key.csv."""

    mode: str
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int
    precision: float
    recall: float
    f1: float
    ground_truth_positives: int
    evaluated_predictions: int
    total_predictions: int
    sample_fp_examples: list[tuple[str, str, float]] = field(default_factory=list)
    sample_fn_examples: list[tuple[str, str]] = field(default_factory=list)
