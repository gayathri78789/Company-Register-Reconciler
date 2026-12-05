# Evaluation and Performance Report

## 1. Real Dataset Status (Blocked on Missing Inputs)

The workspace (`doctor voice`) did not contain the required assessment input files:
- `register_a.csv`
- `register_b.csv`
- `sample_key.csv`

Consequently:
- `matches.csv` has **not** been generated (and must not be fabricated).
- Real-data evaluation metrics (`TP`, `FP`, `FN`, `Precision`, `Recall`, `F1`) are pending until those three CSV files are provided.
- Once placed in `reconciler/`, running `./run.sh` and `PYTHONPATH=src python3 -m reconciler evaluate --matches matches.csv --sample-key sample_key.csv` will produce `matches.csv` and the real evaluation report.

---

## 2. Automated Test Suite Results (Verified)

Executed after final code edits using both `unittest` and `pytest`:
- `python -m unittest discover -s reconciler\tests -v`: **12 passed in 0.209s**
- `backend\.venv\Scripts\pytest.exe reconciler\tests -v`: **12 passed in 0.72s**

Covered test scenarios:
1. Company-name variations, Unicode accent folding, `&` / `+` normalization, and `"The"` stripping.
2. Business and legal suffix abbreviations (`Ltd`/`Limited`/`Co., Ltd.`/`Company Limited`, `Inc`/`Incorporated`, `Intl`/`International`, `Tech`/`Technology`, `Mfg`/`Manufacturing`, `Svcs`/`Services`, `Bio-Tech`/`Biotech`).
3. Missing value handling (`""`, `N/A`, `null`, `-`).
4. Address variations (`St.`/`Street`, `Ave`/`Avenue`, `Ste`/`Suite`, US ZIP+4 `78701-1234` vs `78701`, state & country aliases).
5. Date format parsing (`YYYY-MM-DD`, `DD/MM/YYYY`, `MM/DD/YYYY`, `DD-Mon-YYYY`, `Month DD, YYYY`, ISO timestamps, ambiguous day/month).
6. Similar-but-different entities (`North` vs `South`, `1` vs `2`, shared registered-agent address with distinct company names, conflicting registration numbers, uncorroborated acronyms).
7. Duplicate IDs/pairs deduplication and deterministic output across repeated runs.
8. Invalid inputs (missing file, empty CSV, missing required columns, malformed overflow columns, invalid `sample_key.csv` labels).
9. Output formatting (strictly 2 columns, no header row, LF `\n` line endings, valid IDs).
10. Semicolon-delimited and `latin-1`-encoded CSV loading.

---

## 3. Single-Core 50,000 x 50,000 Synthetic Benchmark (Verified)

Executed offline after final code edits (`reports/synthetic_benchmark.json`) with single-thread environment limits (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) and **pure Python** (`used_rapidfuzz: false`):

| Metric | Measured Value |
| --- | --- |
| Records A | 50,000 |
| Records B | 50,000 |
| Ground-Truth Matches | 12,000 |
| Total Blocked Candidates | 82,462 |
| Stage-1 Prefilter Survivors | 31,738 |
| Final Predicted Matches | 11,973 |
| Load + Normalize Time | 17.2274 s |
| Index Build Time | 1.5526 s |
| Blocking + Scoring + Resolution Time | 6.4182 s |
| **Total Wall-Clock Runtime** | **25.2870 s** (budget: < 90.0 s) |
| True Positives | 11,973 |
| False Positives | 0 |
| False Negatives | 27 |
| Precision | 1.000000 |
| Recall | 0.997750 |
| F1 Score | 0.998874 |

### Optimization Summary
- **Before optimization:** 1,996,277 blocked candidates, 812,946 prefilter survivors, 487.33 s total runtime.
- **After optimization:** Tightened inverted-index block caps (`max_block_size=60`), cached per-record IDF sums for O(|intersection|) Jaccard, replaced `DictReader` with integer-indexed `csv.reader`, added ASCII fast path and regex fast paths for dates, and introduced trigram-first Stage-1 prefiltering—cutting total runtime by **19.3x** down to **25.29 s** on pure Python (and faster still if `rapidfuzz` is installed).
