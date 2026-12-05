"""Synthetic 50k x 50k single-core benchmark and accuracy stress-test."""

from __future__ import annotations

import csv
import random
import tempfile
from dataclasses import asdict
from pathlib import Path

from .evaluator import evaluate_predictions
from .matcher import reconcile_files
from .models import ReconcileConfig

_PREFIXES = [
    "Apex", "Vertex", "Horizon", "Summit", "Beacon", "Pinnacle", "Vanguard",
    "Meridian", "Cascade", "Atlas", "Cobalt", "Crescent", "Keystone", "Solstice",
    "Stratos", "Orion", "Nova", "Aegis", "Vector", "Harbor", "Cedar", "Granite",
    "Silver", "Emerald", "Polaris", "Zenith", "Catalyst", "Helios", "Nexus", "Bridge",
]
_NOUNS = [
    "Technologies", "Systems", "Solutions", "Industries", "Associates", "Enterprises",
    "Manufacturing", "Logistics", "Consulting", "Investments", "Engineering",
    "Communications", "Distribution", "Financial", "Healthcare", "Analytics",
    "Robotics", "Biosciences", "Properties", "Developments", "Services", "Partners",
]
_ABBREV_SYNONYMS = {
    "Technologies": ["Tech", "Techs", "Technologies"],
    "Systems": ["Sys", "Systems"],
    "Solutions": ["Solns", "Solutions"],
    "Industries": ["Ind", "Industries"],
    "Associates": ["Assoc", "Associates"],
    "Enterprises": ["Ent", "Enterprises"],
    "Manufacturing": ["Mfg", "Manufacturing"],
    "Engineering": ["Eng", "Engr", "Engineering"],
    "Communications": ["Comm", "Comms", "Communications"],
    "Distribution": ["Dist", "Distribution"],
    "Financial": ["Fin", "Financial"],
    "Consulting": ["Consult", "Consulting"],
    "Investments": ["Inv", "Investments"],
    "International": ["Intl", "International"],
    "Services": ["Svcs", "Services"],
}
_LEGAL_A = ["Inc.", "LLC", "Ltd.", "Corp.", "PLC", "Co., Ltd."]
_LEGAL_B = ["Incorporated", "L.L.C.", "Limited", "Corporation", "Public Limited Company", "Company Limited"]
_CITIES = [
    ("Austin", "TX", "78701", "USA"),
    ("Chicago", "IL", "60601", "United States"),
    ("Boston", "MA", "02108", "US"),
    ("Seattle", "WA", "98101", "United States of America"),
    ("Denver", "CO", "80202", "USA"),
    ("Atlanta", "GA", "30303", "US"),
    ("London", "LN", "EC2N 2DB", "UK"),
    ("Manchester", "GM", "M1 1AE", "United Kingdom"),
]
_STREETS = ["Main", "Oak", "Market", "Elm", "Cedar", "Pine", "Maple", "Washington", "Broadway"]
_ST_TYPES_A = ["Street", "Avenue", "Road", "Boulevard", "Drive"]
_ST_TYPES_B = ["St.", "Ave", "Rd.", "Blvd", "Dr"]


def _mutate_name_for_b(rng: random.Random, base_words: list[str], legal_idx: int) -> str:
    words = list(base_words)
    # Apply abbreviation replacement
    for idx, word in enumerate(words):
        if word in _ABBREV_SYNONYMS and rng.random() < 0.65:
            words[idx] = rng.choice(_ABBREV_SYNONYMS[word])

    # Occasional leading "The"
    if rng.random() < 0.15:
        words = ["The"] + words

    # Occasional "&" instead of "and"
    joined = " ".join(words)
    if rng.random() < 0.15 and len(words) >= 2:
        joined = f"{words[0]} & {' '.join(words[1:])}"

    # Occasional 1-char typo in long word
    if rng.random() < 0.12 and len(joined) >= 10:
        pos = rng.randint(2, len(joined) - 3)
        if joined[pos].isalpha():
            joined = joined[:pos] + joined[pos + 1 :]

    suffix = _LEGAL_B[legal_idx] if rng.random() < 0.75 else _LEGAL_A[legal_idx]
    return f"{joined} {suffix}"


def _format_date_b(rng: random.Random, y: int, m: int, d: int) -> str:
    choice = rng.randint(0, 4)
    if choice == 0:
        return f"{y:04d}-{m:02d}-{d:02d}"
    if choice == 1:
        return f"{d:02d}/{m:02d}/{y:04d}"
    if choice == 2:
        return f"{m:02d}/{d:02d}/{y:04d}"
    if choice == 3:
        months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        return f"{d:02d}-{months[m - 1]}-{y:04d}"
    return f"{y:04d}-{m:02d}-{d:02d}T00:00:00Z"


def run_synthetic_benchmark(
    num_records_a: int = 50000,
    num_records_b: int = 50000,
    num_true_matches: int = 12000,
    seed: int = 42,
    threshold: float = 0.78,
) -> dict[str, object]:
    """Generate synthetic 50k x 50k company registers and measure runtime + F1 on 1 CPU core."""
    rng = random.Random(seed)

    with tempfile.TemporaryDirectory(prefix="reconciler_bench_") as tmpdir:
        tmp = Path(tmpdir)
        reg_a_path = tmp / "register_a.csv"
        reg_b_path = tmp / "register_b.csv"
        key_path = tmp / "sample_key.csv"
        out_path = tmp / "matches.csv"

        rows_a: list[list[str]] = []
        rows_b: list[list[str]] = []
        true_pairs: list[tuple[str, str]] = []

        # 1. Create matching company pairs + occasional hard directional/ordinal decoy
        for i in range(num_true_matches):
            p1 = _PREFIXES[i % len(_PREFIXES)]
            p2 = _PREFIXES[(i * 7 + 3) % len(_PREFIXES)]
            noun = _NOUNS[(i * 11 + 5) % len(_NOUNS)]
            tag = f"M{i:05d}"
            base_words = [p1, p2, tag, noun]
            legal_idx = i % len(_LEGAL_A)

            name_a = f"{' '.join(base_words)} {_LEGAL_A[legal_idx]}"
            name_b = _mutate_name_for_b(rng, base_words, legal_idx)

            city, state, pc, country = _CITIES[i % len(_CITIES)]
            st_num = str(100 + (i % 8900))
            st_name = _STREETS[i % len(_STREETS)]
            st_idx = i % len(_ST_TYPES_A)
            addr_a = f"{st_num} {st_name} {_ST_TYPES_A[st_idx]}, Suite {10 + (i % 90)}"
            addr_b = (
                f"{st_num} {st_name} {_ST_TYPES_B[st_idx]} Ste {10 + (i % 90)}"
                if rng.random() > 0.15
                else ""
            )

            y = 1990 + (i % 34)
            m = 1 + (i % 12)
            d = 1 + (i % 28)
            date_a = f"{y:04d}-{m:02d}-{d:02d}"
            date_b = _format_date_b(rng, y, m, d) if rng.random() > 0.20 else ""

            reg_no = f"REG-{100000 + i}"
            reg_a = reg_no if rng.random() > 0.30 else ""
            reg_b = reg_no.replace("-", "") if (reg_a and rng.random() > 0.25) else ""

            id_a = f"A{i + 1:06d}"
            id_b = f"B{i + 1:06d}"

            rows_a.append([id_a, name_a, reg_a, addr_a, city, state, pc, country, date_a])
            rows_b.append([
                id_b,
                name_b,
                reg_b,
                addr_b,
                city if addr_b else "",
                state if addr_b else "",
                pc if addr_b else "",
                country,
                date_b,
            ])
            true_pairs.append((id_a, id_b))

        # 2. Fill remaining Register A records (including similar-but-different decoys)
        for i in range(num_true_matches, num_records_a):
            p1 = _PREFIXES[i % len(_PREFIXES)]
            p2 = _PREFIXES[(i * 13 + 1) % len(_PREFIXES)]
            noun = _NOUNS[(i * 5 + 2) % len(_NOUNS)]
            id_a = f"A{i + 1:06d}"
            city, state, pc, country = _CITIES[i % len(_CITIES)]
            if i < num_true_matches + 1000:
                # Hard decoy sharing prefix with match record (i - num_true_matches) but North vs South
                base_idx = i - num_true_matches
                name_a = f"{_PREFIXES[base_idx % len(_PREFIXES)]} {_PREFIXES[(base_idx * 7 + 3) % len(_PREFIXES)]} M{base_idx:05d} North {_NOUNS[(base_idx * 11 + 5) % len(_NOUNS)]} Inc."
                reg_a = f"REG-{900000 + i}"
            else:
                name_a = f"{p1} {p2} UA{i:05d} {noun} {_LEGAL_A[i % len(_LEGAL_A)]}"
                reg_a = f"REGA-{i:06d}" if rng.random() > 0.4 else ""
            rows_a.append([
                id_a,
                name_a,
                reg_a,
                f"{200 + (i % 900)} {_STREETS[i % len(_STREETS)]} Street",
                city,
                state,
                pc,
                country,
                f"{1995 + (i % 28):04d}-05-14",
            ])

        # 3. Fill remaining Register B records (including similar-but-different decoys)
        for i in range(num_true_matches, num_records_b):
            p1 = _PREFIXES[(i * 3 + 2) % len(_PREFIXES)]
            p2 = _PREFIXES[(i * 17 + 7) % len(_PREFIXES)]
            noun = _NOUNS[(i * 9 + 4) % len(_NOUNS)]
            id_b = f"B{i + 1:06d}"
            city, state, pc, country = _CITIES[i % len(_CITIES)]
            if i < num_true_matches + 1000:
                base_idx = i - num_true_matches
                name_b = f"{_PREFIXES[base_idx % len(_PREFIXES)]} {_PREFIXES[(base_idx * 7 + 3) % len(_PREFIXES)]} M{base_idx:05d} South {_NOUNS[(base_idx * 11 + 5) % len(_NOUNS)]} Limited"
                reg_b = f"REG-{950000 + i}"
            else:
                name_b = f"{p1} {p2} UB{i:05d} {noun} {_LEGAL_B[i % len(_LEGAL_B)]}"
                reg_b = f"REGB-{i:06d}" if rng.random() > 0.4 else ""
            rows_b.append([
                id_b,
                name_b,
                reg_b,
                f"{200 + (i % 900)} {_STREETS[i % len(_STREETS)]} Ave",
                city,
                state,
                pc,
                country,
                f"14/05/{1995 + (i % 28):04d}",
            ])

        rng.shuffle(rows_a)
        rng.shuffle(rows_b)

        header = ["record_id", "company_name", "registration_number", "address", "city", "state", "postcode", "country", "incorporation_date"]
        with reg_a_path.open("w", encoding="utf-8", newline="\n") as fa:
            w = csv.writer(fa, lineterminator="\n")
            w.writerow(header)
            w.writerows(rows_a)
        with reg_b_path.open("w", encoding="utf-8", newline="\n") as fb:
            w = csv.writer(fb, lineterminator="\n")
            w.writerow(header)
            w.writerows(rows_b)
        with key_path.open("w", encoding="utf-8", newline="\n") as fk:
            w = csv.writer(fk, lineterminator="\n")
            w.writerows(true_pairs)

        config = ReconcileConfig(threshold=threshold)
        matches, stats = reconcile_files(reg_a_path, reg_b_path, out_path, config=config)
        pred_set = {(m.id_a, m.id_b) for m in matches}
        score_map = {(m.id_a, m.id_b): m.score for m in matches}
        eval_res = evaluate_predictions(pred_set, key_path, score_lookup=score_map)

        return {
            "synthetic_dataset": {
                "records_a": num_records_a,
                "records_b": num_records_b,
                "ground_truth_matches": num_true_matches,
                "seed": seed,
            },
            "performance": asdict(stats),
            "evaluation": {
                "true_positives": eval_res.true_positives,
                "false_positives": eval_res.false_positives,
                "false_negatives": eval_res.false_negatives,
                "precision": eval_res.precision,
                "recall": eval_res.recall,
                "f1": eval_res.f1,
            },
        }
