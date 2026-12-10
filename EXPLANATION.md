# A Beginner's Guide to the Project

This guide explains the whole project in plain English: what the dataset contains, how the two rule-based algorithms work, how they were tested, what the results mean, and how the code and paper fit together. It assumes no previous machine-learning experience, but it does assume that you can read a little Python.

If you only want to run the project, start with the [Quick start in the README](README.md#quick-start). If you want to understand it, read on.

---

## 1. The project in one paragraph

A car is described by six features: buying price, maintenance cost, number of doors, passenger capacity, boot size and safety. The task is to sort each car into one of four ordered classes: **unacceptable**, **acceptable**, **good** or **very good**. Instead of training a black-box model, this project builds two small **rule-based** classifiers by hand. The first checks rules in a strict order and stops at the first match. The second gives each matching rule a positive or negative number of points and then converts the total score into a class. Both are evaluated on the same 346 held-out cars and with five-fold cross-validation, and the results are written into an academic paper.

The short answer is that the **ordered decision list wins on accuracy and macro F1**, but the comparison is more interesting than a single number: the two systems make *completely different* mistakes.

---

## 2. The dataset

The data come from the **UCI Machine Learning Repository**. The file is called `car.data` and contains **1,728 rows** and **six input columns**. There is no header row in the original file, so the loader supplies the column names.

| Column | Meaning | Possible values |
|---|---|---|
| `buying` | Buying price | `vhigh`, `high`, `med`, `low` |
| `maint` | Maintenance cost | `vhigh`, `high`, `med`, `low` |
| `doors` | Number of doors | `2`, `3`, `4`, `5more` |
| `persons` | Passenger capacity | `2`, `4`, `more` |
| `lug_boot` | Boot size | `small`, `med`, `big` |
| `safety` | Estimated safety | `low`, `med`, `high` |
| `class` | Target label | `unacc`, `acc`, `good`, `vgood` |

### Why the classes are unbalanced

The four classes are not equally common:

| Class | Count | Percentage |
|---|---:|---:|
| Unacceptable (`unacc`) | 1,210 | 70.0% |
| Acceptable (`acc`) | 384 | 22.2% |
| Good (`good`) | 69 | 4.0% |
| Very good (`vgood`) | 65 | 3.8% |

A lazy classifier that predicts "unacceptable" for every car would be right 70% of the time. That sounds impressive but is useless, because it never identifies an acceptable or better car. This is why the project reports **macro F1** as well as accuracy: macro F1 gives each of the four classes equal weight, so the two rare classes matter as much as the two common ones.

### Why the data are unusual

The 1,728 rows are a **complete factorial design**: every combination of the attribute values appears exactly once. The dataset was not collected from a showroom or a survey. It was generated from a hierarchical expert model called **DEX** (Bohanec and Rajkovič, 1988). That matters for interpretation:

- there is no noise, no missing data and no unknown category;
- the labels encode a clean, deterministic expert model;
- the task is therefore a good test of whether a rule-based system can **recover the structure of expert reasoning**, not whether it can cope with messy real-world data.

The paper is explicit about this limitation.

---

## 3. What "rule-based AI" means

A rule-based system stores knowledge as conditions and conclusions:

```text
IF safety is low
THEN the car is unacceptable
```

The attraction is transparency. You can read the rule, check it against domain knowledge, and explain a decision to a customer or regulator. The weakness is that someone has to write the rules, and the rule base can become brittle or inconsistent as it grows (Witten et al., 2017).

This project compares two ways of organising the same kind of knowledge:

1. **Ordered rules** — priority matters; the first match wins.
2. **Weighted rules** — every matching rule contributes points; the total decides.

They sound similar, but they behave very differently when attributes conflict.

---

## 4. Algorithm 1: the hierarchical decision list

### The analogy

Imagine a nightclub with a strict doorman. He checks a list in order:

1. Is the person under 18? If yes, refuse — no discussion.
2. Is the person on the banned list? If yes, refuse.
3. Is the person a member? If yes, let them into the VIP area.
4. Otherwise, let them into the main room.

The order is the policy. A person who is under 18 cannot compensate by wearing an expensive suit. That is **non-compensatory** reasoning.

Algorithm 1 works in exactly this way. It has nine rules (R1–R9), checked from top to bottom. The first rule whose condition is true decides the class.

### The nine rules

| Rule | Condition (simplified) | Class |
|---|---|---|
| R1 | Safety is low | `unacc` |
| R2 | Only two seats | `unacc` |
| R3 | Two doors, small boot and more than four passengers | `unacc` |
| R4 | Very high buying price and high/very high maintenance | `unacc` |
| R5 | High buying price and very high maintenance | `unacc` |
| R6 | High safety, low-cost price pair and high comfort | `vgood` |
| R7 | High safety and an affordable price pair | `good` |
| R8 | Medium safety, affordable price pair and high comfort | `good` |
| R9 | Anything else | `acc` |

Three definitions make the table easier to read:

- **Affordable price pair**: `{low/low, low/med, med/low}`. The first word is buying price and the second is maintenance.
- **Low-cost price pair**: the three affordable pairs plus `{low/high, med/med}`.
- **High comfort**: a big boot, *or* a medium boot with at least four doors, *or* a medium boot with three doors and capacity for more than four people.

### Why the order matters

R1–R5 are **vetoes**. If any of them fires, the car is unacceptable even if it has every luxury feature. This is the key design choice. A low price cannot buy a car out of a safety failure. R6–R8 are promotions for genuinely good profiles; R9 is the safe default.

### Worked example 1: a very good car

```text
buying   = med
maint    = med
doors    = 4
persons  = 4
lug_boot = big
safety   = high
```

R1 does not fire (safety is high). R2 does not fire (four seats). R3 does not fire. R4 and R5 do not fire. R6 checks: safety is high, `med/med` is in the low-cost set, and a big boot is high comfort — all true. The car is **very good**, and the explanation is simply "R6 fired".

### Worked example 2: a veto

```text
buying   = low
maint    = low
doors    = 4
persons  = 4
lug_boot = big
safety   = low
```

This car is cheap, spacious and has a big boot. A compensatory model might be tempted to call it good. Algorithm 1 never gets that far: R1 fires first, so the car is **unacceptable**. That is the intended behaviour.

### Worked example 3: the default

```text
buying   = med
maint    = high
doors    = 4
persons  = 4
lug_boot = big
safety   = med
```

No veto fires. R6 needs high safety; R7 needs high safety; R8 needs an affordable price pair, and `med/high` is not affordable. R9 therefore returns **acceptable**.

### Strengths and weaknesses

**Strengths**

- Very easy to explain: "the first matching rule is the reason".
- Encodes non-negotiable constraints naturally.
- Few parameters; no training required.
- The rule trace can be shown to a domain expert.

**Weaknesses**

- The order is a strong claim about priority and may be contested.
- Adding a rule can require reordering the list.
- A single unusual rule can dominate many cases.
- It cannot trade a small safety loss for a large price gain, even when that might be reasonable.

---

## 5. Algorithm 2: the weighted scoring expert system

### The analogy

Now imagine a competition judge with a scorecard. Each criterion adds or subtracts points:

- low safety: −100
- high safety: +30
- big boot: +15
- two doors: −5

At the end, the judge compares the total with three cut-offs. There is no "first rule wins"; every rule contributes. This is **compensatory** reasoning: a strong attribute can make up for a weak one.

### The fifteen rules

| Rule | Condition (simplified) | Weight |
|---|---|---:|
| S1 | Safety is low | −100 |
| S2 | Only two seats | −100 |
| S3 | Safety is high | +30 |
| S4 | Safety is medium | +5 |
| S5 | Price pair is low-cost | +15 |
| S6 | Price pair is neither low-cost nor mid-cost | −15 |
| S7 | Big boot | +15 |
| S8 | Medium boot | +5 |
| S9 | Small boot | −5 |
| S10 | Four or more doors | +5 |
| S11 | Two doors | −5 |
| S12 | More than four seats | +5 |
| S13 | High safety + low cost + high comfort | +40 |
| S14 | High safety + affordable + not high comfort | +25 |
| S15 | Medium safety + affordable + high comfort | +20 |

S13–S15 are **interaction rules**. They capture combinations that a simple sum of individual features would miss. For example, S13 gives a large bonus only when safety, price and comfort are all strong at the same time.

The theoretical score range is **−225 to +110**. Most real cars fall between about −200 and +110.

### From score to class

The score is compared with three thresholds:

```text
score >= 85   -> vgood
score >= 55   -> good
score >= 15   -> acc
otherwise     -> unacc
```

The default thresholds are `(15, 55, 85)`. They were also re-estimated by a grid search on the training data, and the search returned the same values for the hold-out run. In cross-validation the middle threshold occasionally moved to 56, which shows that the boundary is stable but not sacred.

### Worked example: the same very good car

```text
buying = med, maint = med, doors = 4, persons = 4, lug_boot = big, safety = high
```

| Rule | Points |
|---|---:|
| S3 high safety | +30 |
| S5 low-cost price pair (`med/med`) | +15 |
| S7 big boot | +15 |
| S10 four doors | +5 |
| S13 high safety + low cost + high comfort | +40 |
| **Total** | **+105** |

105 is at least 85, so the car is **very good**. The two algorithms agree here, but for different reasons: Algorithm 1 cites R6; Algorithm 2 cites a sum of five pieces of evidence.

### Worked example: the safety veto

The cheap but unsafe car scores:

```text
S1 low safety        -100
S5 low-cost pair      +15
S7 big boot           +15
S10 four doors         +5
                      ----
total                 -65
```

−65 is below 15, so the car is **unacceptable**. The weighted system reaches the same answer as Algorithm 1, but only because the safety penalty is large enough to outweigh the positives. If the penalty were smaller, the car could be classified as acceptable. That is the essential difference between a veto and a weight.

### Worked example: the default car

```text
buying = med, maint = high, doors = 4, persons = 4, lug_boot = big, safety = med
```

```text
S4 medium safety       +5
S7 big boot           +15
S10 four doors         +5
                      ----
total                  +25
```

25 is at least 15 and below 55, so the car is **acceptable**.

### Strengths and weaknesses

**Strengths**

- Modular: a new consideration can be added as a new weighted rule.
- Tunable: moving a threshold changes the trade-off between false accepts and false rejects.
- The score exposes the strength of evidence, not just the label.
- Easy to implement and fast to run.

**Weaknesses**

- Compensatory: a high price can offset a safety concern if the weights allow it.
- The final decision is a weighted sum, which is less intuitive than a rule trace.
- Weights are hand-set and may encode the designer's biases.
- A single score can hide *why* two cars with different profiles received the same total.

---

## 6. How the algorithms were tested

### Hold-out test

The 1,728 cars were split into:

- **1,382 training cars** (80%) — used to calibrate Algorithm 2's thresholds;
- **346 test cars** (20%) — never used for tuning, only for the final comparison.

The split is **stratified**, which means each class is represented in the same proportion in both parts. This is important because `good` and `vgood` are rare. The random seed is 42, so the split is reproducible.

### Five-fold cross-validation

A single split can be lucky or unlucky. Five-fold cross-validation divides the data into five equal parts. Each part takes a turn as the validation set while the other four are used for training, and the results are averaged. Algorithm 2's thresholds are re-calibrated inside each training fold, so the validation fold is never used for tuning. This gives a second, more robust estimate.

### The metrics

Suppose we are evaluating the `good` class.

- **True positive (TP):** a good car correctly called good.
- **False positive (FP):** a non-good car wrongly called good.
- **False negative (FN):** a good car wrongly called something else.
- **True negative (TN):** a non-good car correctly called something else.

Then:

```text
accuracy  = (TP + TN) / all cars
precision = TP / (TP + FP)
recall    = TP / (TP + FN)
F1        = 2 × precision × recall / (precision + recall)
```

- **Accuracy** is the overall proportion correct. It is easy to understand but misleading when classes are unbalanced.
- **Precision** answers: "when the model says good, how often is it right?"
- **Recall** answers: "of all the good cars, how many did the model find?"
- **F1** balances precision and recall in a single number.
- **Macro F1** averages the four class-level F1 scores equally. It rewards a model that handles the rare classes.
- **Weighted F1** averages the class-level F1 scores in proportion to class size. It is dominated by `unacc`.
- **Cohen's kappa** measures agreement after correcting for chance.
- **MCC** (Matthews correlation coefficient) is a balanced measure that works well with imbalanced classes.

### The confusion matrix

A confusion matrix is a table with **actual classes as rows** and **predicted classes as columns**. The diagonal contains correct predictions; every off-diagonal cell is a mistake. For example, if row `unacc` and column `acc` contains 17, then 17 truly unacceptable cars were predicted acceptable.

This matters because not all mistakes are equal. Predicting an unsafe car as acceptable is a **false accept**; predicting an acceptable car as unacceptable is a **false reject**. In a safety-critical setting, the first is usually worse.

### McNemar's test

McNemar's test compares two classifiers on the *same* test cases. It looks only at the cases where they disagree:

|  | Algorithm 2 correct | Algorithm 2 wrong |
|---|---:|---:|
| **Algorithm 1 correct** | both correct | A1 only correct |
| **Algorithm 1 wrong** | A2 only correct | both wrong |

If Algorithm 1 is better, the "A1 only correct" cell should be much larger than the "A2 only correct" cell. The test converts that difference into a chi-square statistic and a p-value. A p-value below 0.05 is conventionally called statistically significant.

---

## 7. The results in plain English

### Overall performance

| Model | Accuracy | Macro F1 | Weighted F1 | Kappa | MCC |
|---|---:|---:|---:|---:|---:|
| Algorithm 1 (HDL) | 0.951 | 0.966 | 0.952 | 0.898 | 0.903 |
| Algorithm 2 (WSES) | 0.922 | 0.880 | 0.923 | 0.833 | 0.833 |

Algorithm 1 is ahead by **2.9 percentage points** in accuracy and **8.6 points** in macro F1. The weighted F1 gap is only 2.9 points because weighted F1 is dominated by the 242 unacceptable cars, which both models handle well. The majority-class baseline is 70.0%, so both models are learning real structure.

### What the confusion matrices show

**Algorithm 1**

```text
actual \ predicted   unacc   acc   good   vgood
unacc                  225    17      0       0
acc                      0    77      0       0
good                     0     0     14       0
vgood                    0     0      0      13
```

Every acceptable, good and very good car is classified correctly. The only 17 errors are unacceptable cars predicted acceptable. That is a **7.0% false-accept rate** within the unacceptable class, and it is the costlier direction of error.

**Algorithm 2**

```text
actual \ predicted   unacc   acc   good   vgood
unacc                  230    12      0       0
acc                      7    65      5       0
good                     0     3     11       0
vgood                    0     0      0      13
```

Algorithm 2 makes 27 errors: 12 false accepts, 7 false rejects, 5 acceptable cars called good, and 3 good cars called acceptable. It has a lower false-accept count (12 versus 17), but it pays for that with errors in both directions and a much weaker `good` class (F1 = 0.733).

### The errors are complementary

No car is misclassified by both algorithms. Algorithm 1 is right on 27 cars where Algorithm 2 is wrong, and Algorithm 2 is right on 17 cars where Algorithm 1 is wrong. The two rule bases are capturing different parts of the decision boundary.

This is why the **post-hoc conservative gate** is interesting. If Algorithm 1 accepts a car and Algorithm 2 rejects it, the gate follows Algorithm 2. On this test set it raises accuracy to 98.0%: it fixes all 17 of Algorithm 1's false accepts but turns 7 acceptable cars into false rejects. The gate was invented after seeing the results, so it is reported as an exploratory observation, not as a validated model. A proper hybrid would need to be specified in advance and tested on fresh data.

### Cross-validation and significance

| Model | Mean CV accuracy | SD | Mean CV macro F1 | SD |
|---|---:|---:|---:|---:|
| Algorithm 1 | 0.954 | 0.013 | 0.968 | 0.008 |
| Algorithm 2 | 0.917 | 0.012 | 0.886 | 0.030 |

The ranking is the same as in the hold-out test, which is reassuring. Algorithm 2's macro F1 is much more variable across folds, because a fold with very few `good` cases can move its F1 substantially.

McNemar's test gives a statistic of **1.84** and a p-value of **0.175**. At the 0.05 level, the difference is **not statistically significant**. In plain English: the decision list is ahead on this test set, but the evidence is not strong enough to claim that it would always beat the weighted system on new data from the same distribution. Only 44 cases are discordant, so the test is underpowered for small differences.

### Why does the ordered list win?

The labels were produced by a hierarchical, non-compensatory expert model. Algorithm 1 mirrors that structure: safety and capacity are vetoes, affordability uses explicit price pairs, and comfort enters only after the hard constraints. Algorithm 2 represents the same knowledge as a sum of evidence. The interactions recover some conditional structure, but a weighted sum cannot fully represent a lexicographic priority order. When attributes are genuinely non-negotiable, **rule order is part of the model**, not a cosmetic detail.

That does not mean Algorithm 1 is always better. Algorithm 2 is more modular, easier to tune, and makes fewer false accepts. If the cost of accepting a bad car is very high, its error profile may be preferable even though its accuracy is lower. The right choice depends on the decision context, not on a single leaderboard.

---

## 8. The code, file by file

### `src/config.py`

Central settings: paths, class order, random seed, test size, default thresholds and the threshold grid. If you want to change the experiment, start here.

Key values:

```python
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
A2_DEFAULT_THRESHOLDS = (15, 55, 85)
```

### `src/data_loader.py`

- `download_dataset()` fetches `car.data` from UCI if it is missing and writes it atomically.
- `load_dataset()` reads the headerless CSV, attaches column names, lowercases values and validates the shape and domains.
- `_validate_frame()` rejects the wrong number of rows, missing values or unknown categories.
- `dataset_summary()` produces the counts and percentages used in the paper.
- `save_stratified_sample()` writes a 20-row sample with five cars per class.

### `src/algorithms.py`

This is the heart of the project.

- `price_pair()` turns the `buying` and `maint` columns into tuples such as `("low", "med")`.
- `comfort_high()` and `soft_comfort()` encode the comfort definitions.
- `HierarchicalDecisionList` builds the nine rules, predicts one row at a time and returns an explanation with `explain()`.
- `WeightedScoringExpertSystem` builds the fifteen rules, computes scores with `score()`, maps scores to labels with `predict_from_scores()` and calibrates thresholds with `calibrate_thresholds()`.
- `rules_for_table()` on both classes produces the CSV rule tables used by the paper.

The rule order in `_build_rules()` is the model. If you move R7 above R1, you have changed the policy, not just the code.

### `src/evaluation.py`

- `compute_metrics()` calculates accuracy, macro and weighted precision/recall/F1, kappa, MCC, per-class metrics and the confusion matrix.
- `holdout_experiment()` performs the stratified 80/20 split, calibrates Algorithm 2 on the training part and evaluates both models on the test part.
- `cross_validation_experiment()` runs five stratified folds and re-calibrates Algorithm 2 inside each training fold.
- `mcnemar_test()` implements the continuity-corrected test and an exact binomial p-value for small discordant counts.
- The `save_*()` functions write JSON, CSV and prediction files.

### `src/visualisation.py`

Seven functions generate the seven paper figures:

1. class distribution;
2. system architecture;
3. Algorithm 1 flowchart;
4. Algorithm 2 score distribution;
5. hold-out performance bars;
6. per-class F1 bars;
7. confusion matrices.

All figures are saved at 300 dpi so they remain sharp in print.

### `src/main.py`

The orchestrator. It:

1. ensures the output folders exist;
2. loads and validates the data;
3. runs the hold-out experiment;
4. runs cross-validation;
5. saves `results.json`, `predictions.csv`, `metrics_summary.csv` and the nine CSV tables;
6. draws the seven figures;
7. prints a summary and writes `run_log.txt`.

Run it from the project root:

```powershell
python -m src.main
```

### `paper/content.py`

The original paper prose, citations and reference list used by the auto-generated draft. Numbers such as accuracy and F1 are inserted from `results.json` when that draft is built. The final Word document was edited separately, so this file is retained for transparency rather than as the source of the final text.

### `paper/build_paper.py`

Builds an auto-generated Word draft with `python-docx`:

- A4 page size, 2.54 cm margins;
- Times New Roman 12 pt body, 1.5 line spacing;
- 16 pt first-level headings, 14 pt second-level headings;
- numbered table and figure captions;
- page numbers in the footer;
- a Harvard reference list;
- a word-count line at the top.

Run:

```powershell
python paper/build_paper.py
```

The output is `CPU5006_RuleBased_AI_Research_Paper.docx`.

**Note:** running this script will replace the final Word document with an earlier generated version. The submitted paper is manually edited and should not be rebuilt from `content.py`.

### `tests/test_algorithms.py`

The tests check the rule inventory, first-match behaviour, safety veto, scores, thresholds, comfort definitions, dataset summary, metrics and McNemar's test. They also contain a regression check for the published hold-out accuracy.

---

## 9. Running the project step by step

From the project root:

```powershell
# Create and activate a virtual environment (optional but recommended)
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install dependencies
python -m pip install -r requirements.txt

# Run the experiment
python -m src.main

# Optional: rebuild the auto-generated draft (this overwrites the final Word file)
# python paper/build_paper.py

# Run the tests
python -m unittest discover -s tests -v
```

If PowerShell blocks the activation script, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

or simply use the system Python and `python -m pip install --user -r requirements.txt`.

### What to look at afterwards

- `outputs/results.json` — every number in the paper.
- `outputs/figures/` — the seven figures.
- `outputs/tables/` — the nine tables as CSV.
- `outputs/run_log.txt` — the timestamped run record.
- `CPU5006_RuleBased_AI_Research_Paper.docx` — the final assessment paper.
- `CPU5006_RuleBased_AI_Research_Paper.pdf` — a PDF copy.

If you change a rule, a weight or a threshold, re-run `python -m src.main`. The outputs will update, but the final Word document will not update automatically; it was edited by hand after generation.

---

## 10. How the paper is structured

The paper follows the required structure and contains no abstract or front cover.

| Section | What it does |
|---|---|
| **1. Introduction** | Sets up the problem of opacity in automated decisions, introduces the dataset and the two architectures, and states three research questions. |
| **2. Literature Review** | Traces production systems and expert systems (MYCIN), rule learning (C4.5, CN2, RIPPER), multi-attribute decision modelling (DEX), the Car Evaluation benchmark and the interpretability literature. Ends with the research gap. |
| **3. Methodology** | Describes the dataset, the software architecture, both rule bases, the evaluation protocol and the AI-assistance disclosure. |
| **4. Results and Discussion** | Reports overall metrics, class-level metrics, confusion matrices, cross-validation, McNemar's test, the discussion and the limitations. |
| **5. Conclusion** | Answers the research questions, states the conditional recommendation and outlines future work. |
| **References** | Harvard-style list of the sources cited in the text. |

### Tables and figures

| Item | Content |
|---|---|
| Table 1 | Dataset attributes and values |
| Table 2 | Class distribution |
| Table 3 | Algorithm 1 rules |
| Table 4 | Algorithm 2 rules and weights |
| Table 5 | Hold-out headline metrics |
| Table 6 | Per-class precision, recall and F1 |
| Table 7 | Confusion matrices |
| Table 8 | Five-fold cross-validation |
| Table 9 | McNemar contingency table |
| Figure 1 | Class distribution |
| Figure 2 | System architecture |
| Figure 3 | Algorithm 1 flowchart |
| Figure 4 | Algorithm 2 score distribution |
| Figure 5 | Hold-out accuracy, macro F1 and weighted F1 |
| Figure 6 | Per-class F1 |
| Figure 7 | Confusion matrices |

The final paper is formatted in Times New Roman 12 pt with 1.5 line spacing, 16 pt first-level headings, 14 pt second-level headings and professional margins. It is a 15-page, two-column document with 9 tables and 7 figures. The title block records **2,991 words**, within the brief's 2,000–3,000 word range.

---

## 11. Glossary

| Term | Meaning |
|---|---|
| **Classification** | Assigning an input to one of a fixed set of labels. |
| **Feature** | An input variable, such as `safety` or `buying`. |
| **Target / label** | The value to predict, here the car's acceptability class. |
| **Rule** | An if-then statement mapping a condition to a conclusion or a weight. |
| **Decision list** | An ordered set of rules where the first match wins. |
| **Weighted scoring** | A model that adds or subtracts points for matching rules and compares the total with thresholds. |
| **Non-compensatory** | A weakness on one attribute cannot be offset by strength on another. |
| **Compensatory** | Strengths and weaknesses can trade off against each other. |
| **Hold-out set** | Data kept aside and used only for the final evaluation. |
| **Cross-validation** | Repeatedly splitting the data into training and validation parts to estimate performance more robustly. |
| **Stratified** | Preserving the class proportions in every split. |
| **Confusion matrix** | A table of actual versus predicted classes. |
| **Precision** | Of the cars predicted as a class, the proportion that truly belong to it. |
| **Recall** | Of the cars that truly belong to a class, the proportion the model found. |
| **F1** | The harmonic mean of precision and recall. |
| **Macro average** | Average the per-class metric equally, regardless of class size. |
| **Weighted average** | Average the per-class metric in proportion to class size. |
| **McNemar's test** | A paired test for whether two classifiers differ, based on the cases where they disagree. |
| **p-value** | The probability of seeing a result at least this extreme if there were no real difference. |

---

## 12. Frequently asked questions

### Why not just use a random forest or a neural network?

The brief asks for **rule-based** algorithms, and the research question is about the *architecture* of rule-based reasoning. A black-box model might score highly, but it would not answer whether ordered rules or weighted evidence better reproduce a hierarchical expert decision. The literature review mentions tree ensembles as a performance benchmark, but they are not the subject of the comparison.

### Why is accuracy not enough?

Because 70% of the cars are unacceptable. A model that predicts `unacc` for everything would be 70% accurate and completely useless. Macro F1, per-class recall and the confusion matrix show what is happening in the rare classes.

### Why does Algorithm 1 make only one kind of error?

Its rules are strict. Once a car passes the vetoes, the promotions are generous enough that acceptable, good and very good cars are all classified correctly on this test set. The only way it fails is by being too permissive at the unacceptable/acceptable boundary. That is a direct consequence of the rule order.

### Is the difference between the two algorithms statistically significant?

No. McNemar's test gives p = 0.175. The decision list is ahead on this test set and in cross-validation, but the evidence is not strong enough to claim a definitive advantage. The paper says this explicitly.

### Why is the hybrid not presented as the winner?

Because it was designed after looking at the test errors. That makes it a **post-hoc** result, and post-hoc results tend to look better than they will on new data. A fair test would define the hybrid in advance, tune it on training data only, and evaluate it on a fresh hold-out set. The paper reports it as an exploratory observation and a direction for future work.

### Why does the paper have no abstract or front cover?

The assessment brief explicitly says not to include them. The paper starts with the title block and the Introduction.

### How do I add the repository link?

The final Word document was edited separately from the generator. Add the public repository URL directly to the title block in `CPU5006_RuleBased_AI_Research_Paper.docx`, then export a new PDF. Only update `paper/content.py` if you also intend to rebuild the auto-generated draft.

### Can I change the rules or weights?

Yes. The code is modular and the tests will help you catch accidental breakage. Change `src/algorithms.py`, re-run `python -m src.main`, then rebuild the paper. Be aware that the prose, tables and figures all update from the results, so the paper will stay consistent with the new experiment. You should also re-check the discussion, because a different rule set may change the interpretation.

---

## 13. Before you submit: a short checklist

- [ ] Add the public repository link to page 1 of the Word document if required.
- [ ] Do not run `python paper/build_paper.py`; it would replace the final edited paper with the earlier generated draft.
- [ ] Check that any submission links on page 1 are correct and clickable.
- [ ] Add your student name/number only if your module requires it (the brief asks for no front cover).
- [ ] Re-run `python -m unittest discover -s tests -v` and make sure all tests pass.
- [ ] Open the `.docx` and check the tables, figures and page breaks in Word.
- [ ] Export to PDF only after the final edits.
- [ ] Confirm the body word count is still between 2,000 and 3,000.
- [ ] Read the AI-assistance disclosure and make sure it matches what you actually did.
- [ ] Submit the Word or PDF file through the correct assessment link.
