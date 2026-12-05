# Company Register Reconciler

This project compares two company-register CSV files and writes likely matching
record IDs to `matches.csv`. It runs offline and uses Python 3.10 or later.

## Files

- `register_a.csv` and `register_b.csv`: input registers
- `sample_key.csv`: optional labeled sample used to evaluate the output
- `matches.csv`: generated two-column, headerless list of matched IDs
- `check_format.py`: checks that the output CSV has the required format
- `reconciler/`: Python package and project tests

Keep the input CSVs and `check_format.py` in the workspace folder, alongside
this README.

## Run on Windows

Use **Command Prompt** (`cmd.exe`). Commands below are each a single line.

Install the package once:

```bat
cd "C:\Users\SAMBA SIVA RAO\Desktop\update\reconciler"
python -m pip install -e .
cd ..
```

Generate matches from the workspace folder:

```bat
python -m reconciler reconcile --register-a register_a.csv --register-b register_b.csv --output matches.csv
```

Check the output format:

```bat
python check_format.py matches.csv
```

Evaluate against the sample key:

```bat
python -m reconciler evaluate --matches matches.csv --sample-key sample_key.csv
```

The evaluation uses the labeled examples in `sample_key.csv`; it does not
validate every prediction in `matches.csv`.

## Optional commands

Run the automated tests from the `reconciler` folder:

```bat
cd "C:\Users\SAMBA SIVA RAO\Desktop\update\reconciler"
python -m unittest discover -s tests -v
```

Run the synthetic benchmark:

```bat
python -m reconciler benchmark --report-json reports\synthetic_benchmark.json
```

The package has no required third-party runtime dependencies. To install the
optional RapidFuzz acceleration instead, use `python -m pip install -e ".[fast]"`
from the `reconciler` folder.
