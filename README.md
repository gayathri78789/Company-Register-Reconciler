# Company Register Reconciler

A Python-based **Company Entity Resolution System** that identifies duplicate companies across two different CSV files, even when company names are written differently.

The system uses data cleaning, text normalization, and fuzzy matching techniques to identify potential matches and generate a structured output file.

## 🚀 Project Overview

Company records are often stored in different databases with inconsistent names, abbreviations, and formatting.

For example:

| Register A | Register B |
|---|---|
| Reliance Industries Ltd | RELIANCE INDUSTRIES LIMITED |
| Infosys Limited | INFOSYS LTD |
| Tata Consultancy Services | TATA CONSULTANCY SERVICES LTD |

The Company Register Reconciler identifies records that belong to the same company, even when their details are not exactly identical.

## ✨ Key Features

- Processes two company register CSV files.
- Cleans and standardizes company names.
- Handles spelling variations and abbreviations.
- Uses fuzzy string matching to identify similar records.
- Generates matching record IDs.
- Works completely offline.
- Supports performance benchmarking and evaluation.
- Optimized for processing large datasets.

## 🛠️ Technologies Used

- **Python 3.10+** – Core programming language.
- **Pandas** – CSV processing and data manipulation.
- **RapidFuzz** – Fast fuzzy string matching (optional acceleration).
- **Regex** – Text cleaning and normalization.
- **Scikit-learn** – Optional similarity techniques.

## 📂 Project Structure

```text
Company-Register-Reconciler/
│
├── register_a.csv
├── register_b.csv
├── sample_key.csv
├── matches.csv
├── check_format.py
├── README.md
│
└── reconciler/
    ├── reconciler/
    ├── tests/
    └── setup.py
```

## ⚙️ Installation

**1. Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

**2. Navigate to the project folder**

```bash
cd Company-Register-Reconciler
```

**3. Install the package**

```bash
cd reconciler
python -m pip install -e .
cd ..
```

For optional RapidFuzz acceleration:

```bash
python -m pip install -e ".[fast]"
```

## ▶️ How to Run

**Step 1: Generate matching records**

```bash
python -m reconciler reconcile --register-a register_a.csv --register-b register_b.csv --output matches.csv
```

**Step 2: Validate the output format**

```bash
python check_format.py matches.csv
```

**Step 3: Evaluate matching results**

```bash
python -m reconciler evaluate --matches matches.csv --sample-key sample_key.csv
```

**Step 4: Run automated tests**

```bash
cd reconciler
python -m unittest discover -s tests -v
```

## 📊 Expected Output

The system generates a file named `matches.csv`.

Example:

```csv
101,205
102,209
103,215
```

Each row represents a pair of matching company record IDs from the two registers.

## ⚡ Performance Requirements

| Requirement | Target |
|---|---|
| Input records | 50,000 per file |
| Execution time | Under 90 seconds |
| CPU usage | Single core |
| Internet connection | Not required |
| Evaluation metrics | Precision, Recall, F1 Score |

## 🎯 Real-World Applications

- Banking and financial data management.
- Duplicate company identification.
- Government company registration databases.
- Fraud detection systems.
- Business intelligence and data integration.

## 🧠 Skills Demonstrated

- Python Programming
- Data Cleaning and Preprocessing
- Entity Resolution
- Fuzzy String Matching
- CSV Data Processing
- Algorithm Optimization
- Performance Testing
- Data Engineering Concepts

## 📌 Project Goal

To develop an efficient and accurate company-matching system that identifies duplicate business records across different databases while maintaining high performance and matching accuracy.

---

**Project:** Company Register Reconciler  
**Category:** Python | Data Engineering | Entity Resolution  
**Execution:** Offline
