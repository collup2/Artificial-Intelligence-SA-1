# Rule-Based AI for Car Acceptability

**CPU5006 Artificial Intelligence — Assessment S1: Rule-Based AI Scientific Research**

This repository contains a reproducible comparison of two hand-built rule-based classifiers on the UCI **Car Evaluation** dataset. It includes the Python implementation, saved experiment outputs, tests, and the final assessed paper.

The study asks a practical question: when an expert decision is genuinely non-compensatory, is an **ordered decision list** better than a **weighted scoring system** at reproducing it? Both models use readable if-then rules, but they combine evidence in fundamentally different ways.

---

## Headline results

| Model | Hold-out accuracy | Macro F1 | Weighted F1 | 5-fold CV accuracy |
|---|---:|---:|---:|---:|
| Algorithm 1 — Hierarchical Decision List (HDL) | 0.951 | 0.966 | 0.952 | 0.954 ± 0.013 |
| Algorithm 2 — Weighted Scoring Expert System (WSES) | 0.922 | 0.880 | 0.923 | 0.917 ± 0.012 |

The hold-out set contains 346 cars (20% of 1,728), stratified by class with `random_state=42`. McNemar's test on the paired predictions gives a statistic of 1.84 and a p-value of 0.175, so the 2.9 percentage-point accuracy gap is **not statistically significant** at the 0.05 level.

Algorithm 1 makes fewer total errors, but all 17 of its errors are unacceptable cars predicted acceptable. Algorithm 2 makes 27 errors, including 12 false accepts, 7 false rejects and 8 errors between the two positive classes. The error sets are complementary: no car is misclassified by both.

---

## Repository layout

```text
.
├── data/
│   ├── car.data                  # canonical UCI file (1,728 rows, no header)
│   └── car_sample.csv            # 20-row stratified sample for inspection
├── outputs/
│   ├── figures/                  # Figures 1–7 used in the paper (300 dpi PNG)
│   ├── tables/                   # Tables 1–9 used in the paper (CSV)
│   ├── metrics_summary.csv
│   ├── predictions.csv           # hold-out predictions and Algorithm 2 scores
│   ├── results.json              # authoritative experiment results
│   └── run_log.txt
├── paper/
│   ├── content.py                # paper prose, citations and reference list
│   └── build_paper.py            # optional python-docx paper builder
├── src/
│   ├── algorithms.py             # HDL and WSES rule bases and scoring logic
│   ├── config.py                 # paths, constants, thresholds and palette
│   ├── data_loader.py            # download, parsing and domain validation
│   ├── evaluation.py             # metrics, hold-out, CV and McNemar
│   ├── main.py                   # end-to-end experiment runner
│   └── visualisation.py          # all paper figures and diagrams
├── tests/
│   └── test_algorithms.py        # unit and regression tests
├── CPU5006_RuleBased_AI_Research_Paper.docx
├── CPU5006_RuleBased_AI_Research_Paper.pdf
├── EXPLANATION.md                # beginner-friendly walkthrough
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Quick start

Requires **Python 3.10 or newer**.

```powershell
# 1. Install dependencies
python -m pip install -r requirements.txt

# 2. Run the full experiment
python -m src.main

# 3. Run the tests
python -m unittest discover -s tests -v
```

The experiment is deterministic: the stratified 80/20 split, the five-fold splitter and the threshold grid search all use `random_state=42`. Re-running `python -m src.main` should reproduce the same metrics, tables and figures.

If `data/car.data` is missing, `src/data_loader.py` downloads it automatically from the UCI Machine Learning Repository. If the machine is offline, place the canonical `car.data` file in `data/` manually. The loader validates the 1,728-row shape, the six input columns and every categorical domain value before the experiment runs.

---

## Final paper

The final assessed paper is included in both formats:

- `CPU5006_RuleBased_AI_Research_Paper.docx` — editable Word version
- `CPU5006_RuleBased_AI_Research_Paper.pdf` — fixed PDF copy

The Word document is the final manually edited, two-column version. The scripts in `paper/` are retained as the original generator, but the final document has been edited after generation and is **not** rebuilt from `paper/content.py`. Do not run the builder unless you intend to replace the final paper with an earlier generated draft.

The paper uses A4 pages, Times New Roman 12 pt body text, 1.5 line spacing, page numbers and Harvard references. It contains 9 tables and 7 figures.

---

## Tests

The test suite uses the standard-library `unittest` module plus the project dependencies. It covers:

- the nine Algorithm 1 rules and first-match behaviour;
- the fifteen Algorithm 2 rules, scores and threshold mapping;
- the non-compensatory safety veto;
- price-pair and comfort definitions;
- dataset shape, class counts and domain validation;
- metric calculations on a small controlled example;
- McNemar's test against a hand-computed example;
- a regression check that the published hold-out accuracy is reproducible.

Run:

```powershell
python -m unittest discover -s tests -v
```

---

## Reproducibility notes

- **Dataset:** UCI Car Evaluation, 1,728 records, six categorical inputs, four ordered classes.
- **Split:** stratified 80/20, `random_state=42`, 1,382 training / 346 test.
- **Cross-validation:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- **Threshold search:** `unacc/acc` in 0–30, `acc/good` in 40–70, `good/vgood` in 75–100; ties broken by macro F1 and then distance from the expert defaults.
- **Environment used for the reported run:** Python 3.14.0, pandas 3.1.1, numpy 2.3.5, scikit-learn 1.9.1, matplotlib 3.11.2, python-docx 1.2.0.

The dataset is licensed under CC BY 4.0. The canonical citation is:

> Bohanec, M. (1988) *Car Evaluation* [Dataset]. UCI Machine Learning Repository. doi:10.24432/C5JP48.

---

## AI assistance disclosure

Generative AI was used for drafting and editing assistance. The rule design, experiment configuration, interpretation, error analysis and final checks were reviewed by the author, who remains responsible for the work.

---

## Before uploading

1. Check that the repository visibility matches what you need for submission.
2. Add the public repository link to page 1 of the final Word document if required.
3. Export a fresh PDF only after any final edits.
4. Run the test suite one last time.
5. Confirm the paper's word count, tables and figures still match the brief.
