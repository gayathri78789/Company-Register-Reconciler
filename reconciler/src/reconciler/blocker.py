"""Multi-pass inverted-index blocking for sub-quadratic candidate generation."""

from __future__ import annotations

import math
from collections import Counter, defaultdict

from .models import NormalizedRecord, ReconcileConfig


def _consonant_skeleton(token: str) -> str:
    """Return consonant skeleton preserving first character for typo-resilient blocking."""
    if not token:
        return ""
    vowels = {"a", "e", "i", "o", "u"}
    out = [token[0]]
    for ch in token[1:]:
        if ch not in vowels and ch != out[-1]:
            out.append(ch)
    return "".join(out)


def compute_token_idf(
    records_a: list[NormalizedRecord],
    records_b: list[NormalizedRecord],
) -> dict[str, float]:
    """Compute smoothed IDF weights across both company registers and cache per-record IDF sums."""
    df: Counter[str] = Counter()
    for rec in records_a:
        df.update(rec.token_set)
    for rec in records_b:
        df.update(rec.token_set)

    total_docs = max(1, len(records_a) + len(records_b))
    idf: dict[str, float] = {}
    for tok, freq in df.items():
        idf[tok] = math.log((total_docs + 1.0) / (freq + 1.0)) + 1.0

    for rec in records_a:
        rec.token_idf_sum = sum(idf.get(t, 1.0) for t in rec.token_set)
    for rec in records_b:
        rec.token_idf_sum = sum(idf.get(t, 1.0) for t in rec.token_set)

    return idf


class RegisterIndex:
    """Multi-index blocker built over Register B records."""

    def __init__(
        self,
        records_b: list[NormalizedRecord],
        idf: dict[str, float],
        config: ReconcileConfig,
    ) -> None:
        self.config = config
        self.idf = idf

        self.reg_index: dict[str, list[int]] = defaultdict(list)
        self.core_name_index: dict[str, list[int]] = defaultdict(list)
        self.token_index: dict[str, list[int]] = defaultdict(list)
        self.skeleton_index: dict[str, list[int]] = defaultdict(list)
        self.acronym_index: dict[str, list[int]] = defaultdict(list)
        self.postcode_prefix_index: dict[tuple[str, str], list[int]] = defaultdict(list)

        self._build(records_b)

    def _build(self, records_b: list[NormalizedRecord]) -> None:
        max_block = self.config.max_block_size
        max_rare = self.config.max_rare_tokens_per_record
        idf = self.idf

        for rec in records_b:
            idx = rec.idx

            if rec.reg_number_stripped:
                self.reg_index[rec.reg_number_stripped].append(idx)

            if rec.core_name:
                self.core_name_index[rec.core_name].append(idx)

            if rec.acronym and len(rec.acronym) >= 2:
                self.acronym_index[rec.acronym].append(idx)
            elif len(rec.tokens) == 1 and 2 <= len(rec.tokens[0]) <= 8:
                self.acronym_index[rec.tokens[0]].append(idx)

            if rec.tokens:
                sorted_toks = sorted(
                    rec.token_set,
                    key=lambda t: (-idf.get(t, 1.0), -len(t), t),
                )
                for tok in sorted_toks[:max_rare]:
                    if len(tok) >= 2:
                        self.token_index[tok].append(idx)

                # Longest distinctive token typo-resilient keys
                longest_tok = max(rec.tokens, key=lambda t: (idf.get(t, 1.0), len(t)))
                if len(longest_tok) >= 5:
                    skel = _consonant_skeleton(longest_tok)
                    if len(skel) >= 3:
                        self.skeleton_index[f"sk:{skel[:6]}:{len(longest_tok) // 2}"].append(idx)
                    self.skeleton_index[f"p3:{longest_tok[:3]}:{longest_tok[-2:]}"].append(idx)
                elif len(longest_tok) >= 3:
                    self.skeleton_index[f"p3:{longest_tok}"].append(idx)

            if rec.postcode_prefix and len(rec.core_name) >= 3:
                self.postcode_prefix_index[(rec.postcode_prefix, rec.core_name[:3])].append(idx)

        # Prune oversized blocks in noisy indexes to guarantee O(N) runtime
        for index in (
            self.token_index,
            self.skeleton_index,
            self.acronym_index,
            self.postcode_prefix_index,
        ):
            oversized = [k for k, v in index.items() if len(v) > max_block]
            for k in oversized:
                del index[k]

    def candidates_for(self, rec_a: NormalizedRecord) -> set[int]:
        """Generate deduplicated Register B candidate indices for a Register A record."""
        cands: set[int] = set()
        max_cands = self.config.max_candidates_per_record
        idf = self.idf

        if rec_a.reg_number_stripped:
            matches = self.reg_index.get(rec_a.reg_number_stripped)
            if matches:
                cands.update(matches)

        if rec_a.core_name:
            matches = self.core_name_index.get(rec_a.core_name)
            if matches:
                cands.update(matches)
                # Fast-exit when exact reg_number and exact core_name already overlap
                if rec_a.reg_number_stripped and any(m in cands for m in matches):
                    if len(cands) <= 5 and len(matches) == 1:
                        return cands

        if rec_a.acronym and len(rec_a.acronym) >= 2:
            matches = self.acronym_index.get(rec_a.acronym)
            if matches:
                cands.update(matches)
        elif len(rec_a.tokens) == 1 and 2 <= len(rec_a.tokens[0]) <= 8:
            matches = self.acronym_index.get(rec_a.tokens[0])
            if matches:
                cands.update(matches)

        if rec_a.token_set:
            sorted_toks = sorted(
                rec_a.token_set,
                key=lambda t: (-idf.get(t, 1.0), -len(t), t),
            )
            for tok in sorted_toks[: self.config.max_rare_tokens_per_record]:
                bucket = self.token_index.get(tok)
                if bucket:
                    cands.update(bucket)
                    if len(cands) >= max_cands:
                        return cands

            longest_tok = max(rec_a.tokens, key=lambda t: (idf.get(t, 1.0), len(t)))
            if len(longest_tok) >= 5:
                skel = _consonant_skeleton(longest_tok)
                if len(skel) >= 3:
                    bucket = self.skeleton_index.get(f"sk:{skel[:6]}:{len(longest_tok) // 2}")
                    if bucket:
                        cands.update(bucket)
                bucket = self.skeleton_index.get(f"p3:{longest_tok[:3]}:{longest_tok[-2:]}")
                if bucket:
                    cands.update(bucket)
            elif len(longest_tok) >= 3:
                bucket = self.skeleton_index.get(f"p3:{longest_tok}")
                if bucket:
                    cands.update(bucket)

        if rec_a.postcode_prefix and len(rec_a.core_name) >= 3:
            bucket = self.postcode_prefix_index.get((rec_a.postcode_prefix, rec_a.core_name[:3]))
            if bucket:
                cands.update(bucket)

        return cands
