# Problem A: The Reconciler — Setup & Usage Guide

Offline, deterministic, single-core entity-resolution system for reconciling two company registers (`register_a.csv` and `register_b.csv`) into a two-column headerless `matches.csv`.

## Requirements

- **OS:** Clean Linux (also verified on Windows Python 3.13)
- **Python:** 3.10+ (`python3`)
- **Runtime Dependencies:** **None required** (pure Python standard library works completely offline).
- **Optional Acceleration:** `rapidfuzz` (installed via `requirements.txt` if an offline wheelhouse or local cache is available; automatically detected at runtime).

## Project Layout

```text
reconciler/
├── run.sh                         # Single-core Linux execution entrypoint
├── requirements.txt               # Optional RapidFuzz acceleration
├── pyproject.toml                 # Package metadata
├── claims.json                    # Structured methodology & verified status/metrics
├── SETUP.md                       # This guide
├── src/reconciler/
│   ├── __init__.py
│   ├── __main__.py
│   ├── models.py                  # Compact slotted data models & config
│   ├── schema.py                  # Encoding/delimiter/header auto-detection & CSV reader
│   ├── normalizer.py              # Company name, legal form, address, date & ID normalizers
│   ├── blocker.py                 # Multi-pass frequency-capped inverted indexes
│   ├── similarity.py              # Two-stage prefilter + multi-field similarity & guardrails
│   ├── matcher.py                 # Pipeline orchestration & deterministic 1-to-1 output writer
│   ├── evaluator.py               # Precision/Recall/F1 evaluation against sample_key.csv
│   ├── benchmark.py               # Offline 50k x 50k synthetic benchmark generator
│   └── cli.py                     # CLI (`reconcile`, `evaluate`, `benchmark`)
├── tests/
│   └── test_reconciler.py         # Automated unit & integration tests
└── reports/
    ├── synthetic_benchmark.json   # Measured 50k x 50k single-core benchmark output
    └── evaluation_and_performance.md
```

## Quick Start on Clean Linux

1. Place `register_a.csv`, `register_b.csv` (and optionally `sample_key.csv`) into the `reconciler/` directory (or your working directory).
2. Make `run.sh` executable if needed:
   ```bash
   chmod +x run.sh
   ```
3. Run reconciliation on a single CPU core:
   ```bash
   ./run.sh
   ```
   Or pass explicit paths:
   ```bash
   ./run.sh /path/to/register_a.csv /path/to/register_b.csv /path/to/matches.csv
   ```
   `run.sh` pins single-threaded execution (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, plus `taskset -c 0` when available) and writes `matches.csv` with:
   - Exactly **2 columns** (`id_a,id_b`)
   - **No header row**
   - **No duplicate pairs**
   - **Deterministic sorting** and LF (`\n`) line endings

## Optional: Install RapidFuzz Offline

If you have `rapidfuzz` wheels locally:
```bash
python3 -m pip install --no-index --find-links=/path/to/wheels -r requirements.txt
```
If `rapidfuzz` is not installed, the reconciler automatically uses its pure-Python fallback (`SequenceMatcher` + `jaro_winkler` + precomputed trigram Dice + IDF-weighted token Jaccard), which completes a 50,000 x 50,000 dataset in ~34 seconds on one core.

## Evaluate Against `sample_key.csv`

```bash
PYTHONPATH=src python3 -m reconciler evaluate \
  --matches matches.csv \
  --sample-key sample_key.csv \
  --report-json reports/sample_evaluation.json
```

Supports both:
- **2-column `sample_key.csv`** (`id_a,id_b` ground-truth matches)
- **3-column `sample_key.csv`** (`id_a,id_b,label` with explicit positives/negatives)

## Run Automated Tests & Synthetic 50k x 50k Benchmark

```bash
python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m reconciler benchmark --report-json reports/synthetic_benchmark.json
```
