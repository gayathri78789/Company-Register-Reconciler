"""Core entity-resolution pipeline orchestrating normalization, blocking, scoring, and output."""

from __future__ import annotations

import csv
import time
from dataclasses import asdict
from pathlib import Path

from .blocker import RegisterIndex, compute_token_idf
from .models import MatchPair, NormalizedRecord, ReconcileConfig, ReconcileStats
from .schema import read_and_normalize_csv
from .similarity import HAS_RAPIDFUZZ, fast_prefilter_score, score_pair


class Reconciler:
    """Single-core deterministic company entity reconciler."""

    def __init__(self, config: ReconcileConfig | None = None) -> None:
        self.config = config or ReconcileConfig()

    def match_records(
        self,
        records_a: list[NormalizedRecord],
        records_b: list[NormalizedRecord],
        stats: ReconcileStats | None = None,
    ) -> tuple[list[MatchPair], ReconcileStats]:
        """Run blocking, multi-field scoring, and deterministic match resolution."""
        run_stats = stats or ReconcileStats()
        run_stats.records_a = len(records_a)
        run_stats.records_b = len(records_b)
        run_stats.used_rapidfuzz = bool(self.config.use_rapidfuzz and HAS_RAPIDFUZZ)

        t_index_start = time.perf_counter()
        idf = compute_token_idf(records_a, records_b)
        index_b = RegisterIndex(records_b, idf, self.config)
        run_stats.index_seconds = round(time.perf_counter() - t_index_start, 4)

        t_match_start = time.perf_counter()
        best_by_pair: dict[tuple[str, str], MatchPair] = {}
        threshold = self.config.threshold
        prefilter = self.config.prefilter_threshold
        strict_reg = self.config.strict_reg_conflict

        total_cands = 0
        survivors = 0

        for rec_a in records_a:
            cand_indices = index_b.candidates_for(rec_a)
            total_cands += len(cand_indices)
            for idx_b in cand_indices:
                rec_b = records_b[idx_b]
                if (
                    fast_prefilter_score(rec_a, rec_b, idf, strict_reg_conflict=strict_reg)
                    < prefilter
                ):
                    continue
                survivors += 1
                score, reason = score_pair(rec_a, rec_b, idf, self.config)
                if score >= threshold:
                    pair_key = (rec_a.record_id, rec_b.record_id)
                    existing = best_by_pair.get(pair_key)
                    if existing is None or score > existing.score:
                        best_by_pair[pair_key] = MatchPair(
                            id_a=rec_a.record_id,
                            id_b=rec_b.record_id,
                            score=score,
                            reason=reason,
                        )

        run_stats.total_candidates = total_cands
        run_stats.prefilter_survivors = survivors
        run_stats.pairs_above_threshold = len(best_by_pair)

        raw_matches = list(best_by_pair.values())
        if self.config.matching_mode == "one_to_one":
            final_matches = self._resolve_one_to_one(raw_matches)
        elif self.config.matching_mode == "many_to_many":
            final_matches = sorted(raw_matches, key=lambda m: (m.id_a, m.id_b))
        else:
            raise ValueError(f"Unsupported matching_mode: {self.config.matching_mode}")

        run_stats.final_matches = len(final_matches)
        run_stats.match_seconds = round(time.perf_counter() - t_match_start, 4)
        return final_matches, run_stats

    @staticmethod
    def _resolve_one_to_one(candidates: list[MatchPair]) -> list[MatchPair]:
        """Greedily select mutually disjoint (id_a, id_b) pairs in deterministic priority order."""
        ordered = sorted(candidates, key=lambda m: (-m.score, m.id_a, m.id_b))
        used_a: set[str] = set()
        used_b: set[str] = set()
        selected: list[MatchPair] = []
        for match in ordered:
            if match.id_a in used_a or match.id_b in used_b:
                continue
            used_a.add(match.id_a)
            used_b.add(match.id_b)
            selected.append(match)
        selected.sort(key=lambda m: (m.id_a, m.id_b))
        return selected


def write_matches_csv(matches: list[MatchPair], output_path: str | Path) -> Path:
    """
    Write matches to a 2-column headerless CSV file with deterministic ordering.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    seen: set[tuple[str, str]] = set()
    ordered = sorted(matches, key=lambda m: (m.id_a, m.id_b))

    with out.open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        for match in ordered:
            id_a = match.id_a.strip()
            id_b = match.id_b.strip()
            if not id_a or not id_b:
                raise ValueError(f"Invalid empty ID in match pair: {match}")
            key = (id_a, id_b)
            if key in seen:
                continue
            seen.add(key)
            writer.writerow([id_a, id_b])

    return out


def reconcile_files(
    register_a_path: str | Path,
    register_b_path: str | Path,
    output_path: str | Path,
    config: ReconcileConfig | None = None,
    overrides_a: dict[str, str] | None = None,
    overrides_b: dict[str, str] | None = None,
) -> tuple[list[MatchPair], ReconcileStats]:
    """Load two register CSVs, reconcile matching companies, and write matches.csv."""
    t_start = time.perf_counter()
    stats = ReconcileStats()

    t_load = time.perf_counter()
    map_a, records_a = read_and_normalize_csv(register_a_path, overrides=overrides_a)
    map_b, records_b = read_and_normalize_csv(register_b_path, overrides=overrides_b)
    stats.schema_a = asdict(map_a)
    stats.schema_b = asdict(map_b)
    stats.load_seconds = round(time.perf_counter() - t_load, 4)

    reconciler = Reconciler(config=config)
    matches, stats = reconciler.match_records(records_a, records_b, stats=stats)

    write_matches_csv(matches, output_path)
    stats.total_seconds = round(time.perf_counter() - t_start, 4)
    return matches, stats
