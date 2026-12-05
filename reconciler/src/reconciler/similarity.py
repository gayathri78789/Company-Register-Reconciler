"""Multi-field similarity scoring with RapidFuzz acceleration and pure-Python fallback."""

from __future__ import annotations

from difflib import SequenceMatcher

from .models import NormalizedRecord, ReconcileConfig
from .normalizer import (
    DIRECTIONAL_MODIFIERS,
    ORDINAL_NUMERIC_MODIFIERS,
    REGION_MODIFIERS,
    SOFT_ENTITY_MODIFIERS,
)

try:
    from rapidfuzz import fuzz as _rf_fuzz
    from rapidfuzz.distance import JaroWinkler as _rf_jw

    HAS_RAPIDFUZZ = True
except ImportError:
    _rf_fuzz = None
    _rf_jw = None
    HAS_RAPIDFUZZ = False


def jaro_winkler(s1: str, s2: str) -> float:
    """Compute Jaro-Winkler similarity in [0.0, 1.0]."""
    if s1 == s2:
        return 1.0
    len1, len2 = len(s1), len(s2)
    if len1 == 0 or len2 == 0:
        return 0.0

    match_distance = max(len1, len2) // 2 - 1
    if match_distance < 0:
        match_distance = 0

    s1_matches = [False] * len1
    s2_matches = [False] * len2
    matches = 0
    transpositions = 0

    for i in range(len1):
        start = max(0, i - match_distance)
        end = min(i + match_distance + 1, len2)
        for j in range(start, end):
            if s2_matches[j] or s1[i] != s2[j]:
                continue
            s1_matches[i] = True
            s2_matches[j] = True
            matches += 1
            break

    if matches == 0:
        return 0.0

    k = 0
    for i in range(len1):
        if not s1_matches[i]:
            continue
        while not s2_matches[k]:
            k += 1
        if s1[i] != s2[k]:
            transpositions += 1
        k += 1

    jaro = (
        matches / len1 + matches / len2 + (matches - transpositions / 2.0) / matches
    ) / 3.0

    prefix = 0
    for c1, c2 in zip(s1[:4], s2[:4]):
        if c1 == c2:
            prefix += 1
        else:
            break

    return jaro + 0.1 * prefix * (1.0 - jaro)


def trigram_dice(g1: frozenset[str], g2: frozenset[str]) -> float:
    """Dice coefficient over precomputed character 3-gram sets."""
    if not g1 or not g2:
        return 0.0
    inter = len(g1 & g2)
    if inter == 0:
        return 0.0
    return (2.0 * inter) / (len(g1) + len(g2))


def weighted_token_jaccard_fast(
    rec_a: NormalizedRecord,
    rec_b: NormalizedRecord,
    idf: dict[str, float],
) -> float:
    """O(|intersection|) IDF-weighted Jaccard overlap using cached token_idf_sum."""
    t1, t2 = rec_a.token_set, rec_b.token_set
    if not t1 or not t2:
        return 0.0
    inter = t1 & t2
    if not inter:
        return 0.0
    w_inter = sum(idf.get(tok, 1.0) for tok in inter)
    sum_a = rec_a.token_idf_sum or sum(idf.get(tok, 1.0) for tok in t1)
    sum_b = rec_b.token_idf_sum or sum(idf.get(tok, 1.0) for tok in t2)
    w_union = sum_a + sum_b - w_inter
    return w_inter / w_union if w_union > 0.0 else 0.0


def _edit_distance_le_one(a: str, b: str) -> bool:
    """Return True if strings a and b have Levenshtein distance <= 1."""
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if a == b:
        return True
    if la == lb:
        diffs = 0
        for ca, cb in zip(a, b):
            if ca != cb:
                diffs += 1
                if diffs > 1:
                    return False
        return diffs == 1
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = j = 0
    found_diff = False
    while i < la and j < lb:
        if a[i] != b[j]:
            if found_diff:
                return False
            found_diff = True
            j += 1
        else:
            i += 1
            j += 1
    return True


def _string_sims(
    rec_a: NormalizedRecord,
    rec_b: NormalizedRecord,
    use_rapidfuzz: bool,
) -> tuple[float, float, float]:
    """Compute (direct_ratio, token_sort_ratio, jaro_winkler_sim) in [0.0, 1.0]."""
    s1, s2 = rec_a.core_name, rec_b.core_name
    if not s1 or not s2:
        return 0.0, 0.0, 0.0
    if s1 == s2:
        return 1.0, 1.0, 1.0

    sorted1, sorted2 = rec_a.sorted_core_name, rec_b.sorted_core_name

    if use_rapidfuzz and HAS_RAPIDFUZZ:
        direct = _rf_fuzz.ratio(s1, s2) / 100.0
        tsort = 1.0 if sorted1 == sorted2 else _rf_fuzz.ratio(sorted1, sorted2) / 100.0
        jw = _rf_jw.similarity(s1, s2)
        return direct, tsort, jw

    if sorted1 == sorted2:
        direct = SequenceMatcher(None, s1, s2).ratio()
        return direct, 1.0, jaro_winkler(s1, s2)

    direct = SequenceMatcher(None, s1, s2).ratio()
    tsort = SequenceMatcher(None, sorted1, sorted2).ratio()
    # Skip expensive pure-Python JW when sequence similarity is already extreme
    if direct >= 0.92 or tsort >= 0.92:
        jw = max(direct, tsort)
    elif max(direct, tsort) < 0.45:
        jw = max(direct, tsort)
    else:
        jw = jaro_winkler(s1, s2)
    return direct, tsort, jw


def fast_prefilter_score(
    rec_a: NormalizedRecord,
    rec_b: NormalizedRecord,
    idf: dict[str, float],
    strict_reg_conflict: bool = True,
) -> float:
    """
    Ultra-fast Stage-1 filter using only precomputed sets and exact checks.
    Returns a score in [0.0, 1.0]; candidates below prefilter_threshold are skipped.
    """
    if rec_a.reg_number and rec_b.reg_number:
        if (
            rec_a.reg_number == rec_b.reg_number
            or rec_a.reg_number_stripped == rec_b.reg_number_stripped
        ):
            return 1.0
        if strict_reg_conflict and not _edit_distance_le_one(
            rec_a.reg_number_stripped, rec_b.reg_number_stripped
        ):
            return 0.0

    if rec_a.core_name and rec_a.core_name == rec_b.core_name:
        return 1.0

    if rec_a.acronym and rec_b.core_name == rec_a.acronym:
        return 0.85
    if rec_b.acronym and rec_a.core_name == rec_b.acronym:
        return 0.85

    tri = trigram_dice(rec_a.trigrams, rec_b.trigrams)
    if tri < 0.28:
        # Only let low-trigram pairs through if exact postcode + street_num match
        if not (
            rec_a.postcode
            and rec_a.postcode == rec_b.postcode
            and rec_a.street_num
            and rec_a.street_num == rec_b.street_num
            and rec_a.core_name[:3] == rec_b.core_name[:3]
        ):
            return tri

    tok = weighted_token_jaccard_fast(rec_a, rec_b, idf)
    # Allow high-trigram single-token typos (where token overlap is 0) to pass Stage 1
    score = max(0.85 * tri, 0.55 * tri + 0.45 * tok)

    if rec_a.postcode and rec_b.postcode and rec_a.postcode == rec_b.postcode:
        score += 0.10

    return min(score, 1.0)


def _modifier_penalty(mod_a: frozenset[str], mod_b: frozenset[str]) -> float:
    """Penalize conflicting directional, ordinal/numeric, region, or entity-type modifiers."""
    if mod_a == mod_b:
        return 0.0
    diff_a = mod_a - mod_b
    diff_b = mod_b - mod_a
    penalty = 0.0

    dir_a = diff_a & DIRECTIONAL_MODIFIERS
    dir_b = diff_b & DIRECTIONAL_MODIFIERS
    if dir_a and dir_b:
        penalty += 0.25
    elif dir_a or dir_b:
        penalty += 0.11

    ord_a = diff_a & ORDINAL_NUMERIC_MODIFIERS
    ord_b = diff_b & ORDINAL_NUMERIC_MODIFIERS
    if ord_a and ord_b:
        penalty += 0.26
    elif ord_a or ord_b:
        penalty += 0.12

    reg_a = diff_a & REGION_MODIFIERS
    reg_b = diff_b & REGION_MODIFIERS
    if reg_a and reg_b:
        penalty += 0.20
    elif reg_a or reg_b:
        penalty += 0.08

    soft_a = diff_a & SOFT_ENTITY_MODIFIERS
    soft_b = diff_b & SOFT_ENTITY_MODIFIERS
    if soft_a and soft_b:
        penalty += 0.10

    return min(penalty, 0.45)


def _address_similarity(
    rec_a: NormalizedRecord,
    rec_b: NormalizedRecord,
    use_rapidfuzz: bool,
) -> tuple[float | None, float]:
    """
    Compute address similarity in [0.0, 1.0] if both records carry address data,
    plus a conflict penalty for mismatched country/state.
    """
    has_a = bool(rec_a.addr_tokens or rec_a.postcode or rec_a.city or rec_a.country)
    has_b = bool(rec_b.addr_tokens or rec_b.postcode or rec_b.city or rec_b.country)
    if not (has_a and has_b):
        return None, 0.0

    conflict = 0.0
    if rec_a.country and rec_b.country and rec_a.country != rec_b.country:
        conflict += 0.14
    elif rec_a.state and rec_b.state and rec_a.state != rec_b.state:
        conflict += 0.08

    weighted_sum = 0.0
    weight_total = 0.0

    if rec_a.postcode and rec_b.postcode:
        if rec_a.postcode == rec_b.postcode:
            pc_sim = 1.0
        elif rec_a.postcode_prefix and rec_a.postcode_prefix == rec_b.postcode_prefix:
            pc_sim = 0.72
        else:
            pc_sim = 0.0
        weighted_sum += 0.35 * pc_sim
        weight_total += 0.35

    if rec_a.street_num and rec_b.street_num:
        num_sim = 1.0 if rec_a.street_num == rec_b.street_num else 0.0
        weighted_sum += 0.20 * num_sim
        weight_total += 0.20

    if rec_a.addr_tokens and rec_b.addr_tokens:
        inter = len(rec_a.addr_tokens & rec_b.addr_tokens)
        union = len(rec_a.addr_tokens) + len(rec_b.addr_tokens) - inter
        tok_sim = inter / union if union else 0.0
        weighted_sum += 0.30 * tok_sim
        weight_total += 0.30

    if rec_a.city and rec_b.city:
        if rec_a.city == rec_b.city:
            city_sim = 1.0
        elif use_rapidfuzz and HAS_RAPIDFUZZ:
            city_sim = _rf_fuzz.ratio(rec_a.city, rec_b.city) / 100.0
        else:
            city_sim = SequenceMatcher(None, rec_a.city, rec_b.city).ratio()
        weighted_sum += 0.15 * city_sim
        weight_total += 0.15

    if weight_total == 0.0:
        if rec_a.country and rec_b.country:
            return (1.0 if rec_a.country == rec_b.country else 0.0), conflict
        return None, conflict

    return weighted_sum / weight_total, conflict


def _date_similarity(rec_a: NormalizedRecord, rec_b: NormalizedRecord) -> tuple[float | None, float]:
    """Compute date similarity in [0.0, 1.0] and mismatch penalty if years diverge widely."""
    if rec_a.year is None or rec_b.year is None:
        return None, 0.0

    if rec_a.date_ymd and rec_b.date_ymd:
        if rec_a.date_ymd == rec_b.date_ymd:
            return 1.0, 0.0
        if rec_a.date_alt_ymd and rec_a.date_alt_ymd == rec_b.date_ymd:
            return 1.0, 0.0
        if rec_b.date_alt_ymd and rec_a.date_ymd == rec_b.date_alt_ymd:
            return 1.0, 0.0
        if rec_a.date_alt_ymd and rec_b.date_alt_ymd and rec_a.date_alt_ymd == rec_b.date_alt_ymd:
            return 1.0, 0.0

        ya, ma, da = rec_a.date_ymd
        yb, mb, db = rec_b.date_ymd
        if ya == yb and ma == mb and abs(da - db) <= 3:
            return 0.85, 0.0

    year_diff = abs(rec_a.year - rec_b.year)
    if year_diff == 0:
        return 0.70, 0.0
    if year_diff == 1:
        return 0.45, 0.0
    if year_diff == 2:
        return 0.20, 0.03
    return 0.0, 0.10


def score_pair(
    rec_a: NormalizedRecord,
    rec_b: NormalizedRecord,
    idf: dict[str, float],
    config: ReconcileConfig,
) -> tuple[float, str]:
    """
    Compute detailed multi-field similarity score in [0.0, 1.0] and match reason.
    """
    use_rf = config.use_rapidfuzz and HAS_RAPIDFUZZ

    # 1. Registration number check
    reg_sim: float | None = None
    reg_conflict_penalty = 0.0
    if rec_a.reg_number and rec_b.reg_number:
        if (
            rec_a.reg_number == rec_b.reg_number
            or rec_a.reg_number_stripped == rec_b.reg_number_stripped
        ):
            reg_sim = 1.0
        elif _edit_distance_le_one(rec_a.reg_number_stripped, rec_b.reg_number_stripped):
            reg_sim = 0.70
        else:
            reg_sim = 0.0
            reg_conflict_penalty = 0.35 if config.strict_reg_conflict else 0.20

    # 2. Distinguishing modifier penalty early exit
    mod_penalty = _modifier_penalty(rec_a.modifiers, rec_b.modifiers)

    # 3. Company name similarity
    is_acronym_match = False
    if rec_a.core_name and rec_a.core_name == rec_b.core_name:
        name_sim = 1.0
    elif (
        (rec_a.acronym and rec_b.core_name == rec_a.acronym)
        or (rec_b.acronym and rec_a.core_name == rec_b.acronym)
    ):
        name_sim = 0.84
        is_acronym_match = True
    else:
        tok_sim = weighted_token_jaccard_fast(rec_a, rec_b, idf)
        tri_sim = trigram_dice(rec_a.trigrams, rec_b.trigrams)

        # Fast-reject before running SequenceMatcher / Jaro-Winkler
        if max(tri_sim, 0.50 * tok_sim + 0.50 * tri_sim) < 0.42 and reg_sim != 1.0:
            return 0.0, "fast_name_floor"

        direct, tsort, jw = _string_sims(rec_a, rec_b, use_rf)
        name_sim = 0.25 * direct + 0.25 * tsort + 0.15 * jw + 0.25 * tok_sim + 0.10 * tri_sim

    if rec_a.legal_form and rec_b.legal_form:
        if rec_a.legal_form == rec_b.legal_form:
            name_sim = min(1.0, name_sim + 0.015)
        else:
            name_sim = max(0.0, name_sim - 0.015)

    if reg_sim == 1.0 and config.allow_exact_reg_override and (name_sim >= 0.35 or is_acronym_match):
        if mod_penalty < 0.20:
            return round(min(1.0, 0.90 + 0.10 * name_sim), 6), "exact_reg_number"

    if name_sim < 0.55:
        return max(0.0, name_sim - mod_penalty - reg_conflict_penalty), "low_name_floor"

    # 4. Address & Date similarity
    addr_sim, geo_conflict = _address_similarity(rec_a, rec_b, use_rf)
    date_sim, date_conflict = _date_similarity(rec_a, rec_b)

    weighted_sum = 0.60 * name_sim
    weight_total = 0.60

    if reg_sim is not None:
        weighted_sum += 0.30 * reg_sim
        weight_total += 0.30
    if addr_sim is not None:
        weighted_sum += 0.26 * addr_sim
        weight_total += 0.26
    if date_sim is not None:
        weighted_sum += 0.14 * date_sim
        weight_total += 0.14

    base_score = weighted_sum / weight_total

    if is_acronym_match and addr_sim is None and date_sim is None and reg_sim is None:
        base_score = min(base_score, 0.72)

    final_score = base_score - mod_penalty - reg_conflict_penalty - geo_conflict - date_conflict
    final_score = max(0.0, min(1.0, final_score))

    reason = "multi_field"
    if rec_a.core_name == rec_b.core_name:
        reason = "exact_core_name"
    elif is_acronym_match:
        reason = "acronym_match"

    return round(final_score, 6), reason
