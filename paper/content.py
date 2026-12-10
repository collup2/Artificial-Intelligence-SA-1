"""
Text for the CPU5006 paper.

Written in UK English with Harvard citations. Figures and tables are inserted
by build_paper.py, and the numbers are filled in from the experiment output.

AI assistance was used to help draft and edit the prose; the author reviewed
the argument, rules and results.
"""

from __future__ import annotations

from types import SimpleNamespace

# Set the final public repository URL here before submission. It also appears
# at the top of the generated paper.
REPOSITORY_URL = "https://github.com/your-username/car-rule-based-ai"


def _c(ctx: dict) -> SimpleNamespace:
    return SimpleNamespace(**ctx)


# ---------------------------------------------------------------------------
# Front matter
# ---------------------------------------------------------------------------
def title() -> str:
    return (
        "Ordered Rules versus Weighted Evidence: A Comparative Study of Two "
        "Rule-Based AI Systems for Car Acceptability Evaluation"
    )


def subtitle() -> str:
    return "CPU5006 Artificial Intelligence — Assessment S1: Rule-Based AI Scientific Research"


def repository_line() -> str:
    return f"Code repository: {REPOSITORY_URL}"


# ---------------------------------------------------------------------------
# 1. Introduction
# ---------------------------------------------------------------------------
def introduction(ctx: dict) -> list[str]:
    return [
        (
            "Automated decision support is routine, but machine learning raises "
            "concerns about opacity and accountability (Rudin, 2019). Rule-based "
            "artificial intelligence (AI) instead uses explicit if-then rules "
            "that can be inspected case by case (Buchanan and Shortliffe, 1984). "
            "The question is which rule architecture best captures expert "
            "judgement without sacrificing transparency."
        ),
        (
            "Car acceptability is a canonical multi-attribute decision problem. "
            "The Car Evaluation dataset describes each car by buying price, "
            "maintenance cost, doors, passenger capacity, boot size and safety, "
            "and assigns one of four ordered classes from unacceptable to very "
            "good (Bohanec, 1988). The labels come from a hierarchical DEX model "
            "that combines price and technical characteristics through "
            "intermediate concepts (Bohanec and Rajkovič, 1988). Its 1,728-case "
            "factorial design tests whether rules can recover non-compensatory "
            "expert reasoning rather than merely fit correlations (Zupan et al., "
            "1997)."
        ),
        (
            "This paper compares two architectures. Algorithm 1 is an ordered "
            "decision list: rules are evaluated in priority order and the first "
            "match assigns the class. It is deliberately non-compensatory, so a "
            "safety or capacity veto cannot be offset by a low price. Algorithm "
            "2 is a weighted scoring expert system: independent rules add or "
            "subtract evidence and three calibrated thresholds map the score to "
            "a class. It compares overall and class-level performance (RQ1), "
            "error structure and false-accept cost (RQ2), and transparency and "
            "maintainability (RQ3)."
        ),
        (
            "It contributes a reproducible implementation, hold-out and "
            "cross-validated comparison, asymmetric error analysis, and a "
            "reflection on how design choices shape interpretability."
        ),
    ]


# ---------------------------------------------------------------------------
# 2. Literature Review
# ---------------------------------------------------------------------------
def literature_review(ctx: dict) -> list[str]:
    return [
        (
            "Rule-based AI grew out of production systems, which chain "
            "condition-action rules against a working memory (Davis, Buchanan "
            "and Shortliffe, 1977). MYCIN showed that rules could support "
            "clinical reasoning and explain conclusions (Shortliffe, 1976; "
            "Buchanan and Shortliffe, 1984). Its strengths are transparency; its "
            "weaknesses are knowledge acquisition, brittleness and maintenance "
            "cost (Witten et al., 2017)."
        ),
        (
            "Decision-tree induction partitions data into readable tests "
            "(Quinlan, 1986; Breiman et al., 1984), and C4.5 added pruning and "
            "handled missing values (Quinlan, 1993). CN2 and RIPPER learn rules, "
            "remove the examples they cover and repeat (Clark and Niblett, 1989; "
            "Cohen, 1995). The result may be an ordered list, where the first "
            "match wins, or an unordered set that votes or weights rules; lists "
            "encode priority and exceptions, whereas sets are modular but can "
            "conflict (Fürnkranz, Gamberger and Lavrač, 2012)."
        ),
        (
            "DEX decomposes a decision into a hierarchy and defines each "
            "higher-level concept by a utility function over its children "
            "(Bohanec and Rajkovič, 1990; Bohanec and Zupan, 2004), so "
            "aggregation can be inspected level by level. Weighted scoring is "
            "simpler but compensatory: rules contribute weights and the total "
            "determines the decision."
        ),
        (
            "The Car Evaluation dataset was introduced to demonstrate DEX and is "
            "now a standard benchmark (Bohanec, 1988; Zupan et al., 1997). Zupan "
            "et al. (1997) showed that it contains intermediate concepts rather "
            "than an arbitrary mapping. Recent work combines trees with "
            "rule-proposal frameworks (Gomathi et al., 2024); tree ensembles are "
            "a strong baseline (Breiman, 2001) and exceed 96% accuracy here, but "
            "their logic is distributed and hard to audit."
        ),
        (
            "Most studies report aggregate accuracy and neglect error structure, "
            "even though false acceptance and false rejection differ in "
            "consequence, and few compare architectures directly. "
            "Interpretability is multi-dimensional (Gacto, Alcalá and "
            "Herrera, 2011; Rudin, 2019), and evaluation should combine accuracy "
            "with precision, recall, F1 and confusion matrices (Sokolova and "
            "Lapalme, 2009; Chicco and Jurman, 2020). This study examines how "
            "each architecture is wrong, not only how often."
        ),
    ]


# ---------------------------------------------------------------------------
# 3. Methodology
# ---------------------------------------------------------------------------
def methodology_dataset(ctx: dict) -> list[str]:
    return [
        (
            "The study uses the Car Evaluation dataset from the UCI repository "
            "(Bohanec, 1988). It contains 1,728 records and six categorical "
            "attributes: buying "
            "price, maintenance cost, doors, passenger capacity, boot size and "
            "safety (Table 1). The target is a four-level ordinal class, and the "
            "records form a complete factorial design with no missing values or "
            "duplicates. The classes are imbalanced: 1,210 (70.0%) "
            "are unacceptable, 384 (22.2%) acceptable, 69 (4.0%) good and 65 "
            "(3.8%) very good (Table 2; Figure 1)."
        ),
        (
            "Categorical values were retained because both algorithms reason over "
            "symbolic levels. The data were split into a stratified training set "
            "of 1,382 records (80%) and a hold-out set of 346 (20%), with random "
            "seed 42, so rare classes appear in both partitions. Five-fold "
            "stratified cross-validation on the full dataset provided a second "
            "estimate (Kohavi, 1995), and Algorithm 2 thresholds were calibrated "
            "inside each training fold only."
        ),
    ]


def methodology_architecture(ctx: dict) -> list[str]:
    return [
        (
            "The implementation is a modular Python pipeline (Figure 2). A "
            "loader validates the file, algorithm modules implement the rule "
            "bases, an evaluation module computes metrics and McNemar's test, "
            "and a visualisation module produces figures. Outputs are saved as "
            "JSON, CSV and 300 dpi PNG files, so every result can be regenerated. "
            "AI assistance helped draft and debug the code and edit the prose; "
            "the author reviewed the rules, experiments and interpretation."
        ),
    ]


def methodology_algorithm1(ctx: dict) -> list[str]:
    return [
        (
            "Algorithm 1 is a hierarchical decision list with nine ordered rules "
            "(Table 3). Rules are evaluated from top to bottom and the first "
            "match assigns the class. Safety and capacity are non-negotiable, "
            "comfort comes next, and price preferences apply only after those "
            "constraints are met. The first five rules veto low safety, two "
            "seats, two doors with a small boot and more than four seats, and "
            "extreme purchase or maintenance costs."
        ),
        (
            "R6 assigns very good when safety is high, the price pair is among "
            "the five low-cost combinations and comfort is high; comfort means a "
            "big boot, or a medium boot with at least four doors (or three doors "
            "and more than four seats). R7 assigns good to high-safety cars with "
            "an affordable price pair even without high comfort, and R8 to "
            "medium-safety cars when affordability and high comfort coincide. R9 "
            "is the default acceptable class, and Figure 3 traces whether a car "
            "was vetoed, promoted or defaulted."
        ),
    ]


def methodology_algorithm2(ctx: dict) -> list[str]:
    return [
        (
            "Algorithm 2 is a weighted scoring expert system with fifteen "
            "independent rules (Table 4). Each rule adds an integer weight to an "
            "evidence score when its condition is true. Negative weights "
            "penalise, positive weights support, and S13 to S15 encode "
            "interactions that a purely additive model would miss; S13, for "
            "example, rewards high safety, low cost and high comfort together. "
            "Scores range from −225 to +110."
        ),
        (
            "Three thresholds map the score to a class: 15 for "
            "unacceptable/acceptable, 55 for acceptable/good and 85 for "
            "good/very good. A grid search over 0–30, 40–70 and 75–100 on the "
            "training partition maximised accuracy, breaking ties by macro F1 "
            "and proximity to these defaults; it recovered the same values. "
            "Unlike Algorithm 1, the rules are unordered and compensatory: a "
            "strong attribute can offset a weak one, and the thresholds trade "
            "false accepts against false rejects. The boundary is a weighted "
            "sum, not a priority structure."
        ),
    ]


def methodology_evaluation(ctx: dict) -> list[str]:
    return [
        (
            "Both algorithms were evaluated with accuracy, macro-averaged "
            "precision, recall and F1, weighted F1, Cohen's kappa and the "
            "Matthews correlation coefficient (MCC). Macro averaging weights "
            "each class equally, which matters because the rare classes are "
            "under 8% of the data; weighted F1 reflects a randomly selected car. "
            "Kappa and MCC correct for chance agreement (Sokolova and Lapalme, "
            "2009; Chicco and Jurman, 2020)."
        ),
        (
            "The hold-out comparison is primary; cross-validation provides a "
            "second estimate and standard deviation. McNemar's test was applied "
            "to the paired hold-out predictions, using the continuity-corrected "
            "chi-square statistic and a 0.05 level (McNemar, 1947; Dietterich, "
            "1998). Error analysis recorded the direction of every "
            "misclassification and the activated rules."
        ),
    ]


# ---------------------------------------------------------------------------
# 4. Results and Discussion
# ---------------------------------------------------------------------------
def results_overall(ctx: dict) -> list[str]:
    c = _c(ctx)
    return [
        (
            f"Table 5 and Figure 5 summarise hold-out performance. Algorithm 1 "
            f"achieved {c.a1_acc} accuracy, {c.a1_f1} macro F1 and {c.a1_wf1} "
            f"weighted F1; Algorithm 2 achieved {c.a2_acc}, {c.a2_f1} and "
            f"{c.a2_wf1}. The decision list therefore gained {c.acc_gap} "
            f"percentage points in accuracy and {c.f1_gap} in macro F1. The "
            f"weighted F1 gap was smaller because that metric is dominated by "
            f"the unacceptable class, which both systems classify well. Both "
            f"exceed the {c.baseline}% majority-class baseline."
        ),
        (
            f"Macro F1 is more informative here: it weights the rare good and "
            f"very good classes equally with the frequent ones, penalising "
            f"systems that ignore rare classes. Algorithm "
            f"1's {c.a1_f1} shows that it classifies all four levels well, "
            f"whereas Algorithm 2's {c.a2_f1} shows that its errors concentrate "
            f"in the rarer classes. Architecture, not merely rule count, is "
            f"consequential."
        ),
    ]


def results_class(ctx: dict) -> list[str]:
    c = _c(ctx)
    return [
        (
            f"Table 6 and Figure 6 report class-level performance, and Table 7 "
            f"and Figure 7 give confusion matrices. Algorithm 1 classified every "
            f"acceptable, good and very good car correctly, with 100% recall for "
            f"those classes and 100% precision for good and very good. Its only "
            f"errors were 17 unacceptable cars predicted acceptable, giving "
            f"{c.a1_unacc_recall} unacceptable-class recall and 100% precision."
        ),
        (
            f"Algorithm 2 made 27 errors across four cells: 12 unacceptable "
            f"cars predicted acceptable, 7 acceptable cars unacceptable, 5 "
            f"acceptable good and 3 good acceptable. Its unacceptable recall was "
            f"{c.a2_unacc_recall}, acceptable recall {c.a2_acc_recall}, good F1 "
            f"{c.a2_good_f1} and very good F1 {c.a2_vgood_f1}. It thus made fewer "
            f"false accepts but added seven false rejects and eight "
            f"positive-class errors. Algorithm 1 concentrates errors in the "
            f"false-accept direction; Algorithm 2 spreads them but loses "
            f"rare-class precision."
        ),
        (
            f"The errors were completely complementary: no case was "
            f"misclassified by both. Algorithm 1 was correct on "
            f"{c.a1_only_correct} cases where Algorithm 2 was wrong, and "
            f"Algorithm 2 on {c.a2_only_correct} where Algorithm 1 was wrong, so "
            f"the rule bases capture different parts of the boundary. A "
            f"conservative gate that deferred to Algorithm 2 whenever Algorithm "
            f"1 accepted a car it rejected raised accuracy to {c.hybrid_acc}, "
            f"eliminating false accepts but creating seven false rejects; it was "
            f"exploratory only."
        ),
        (
            "Figure 4 shows why: acceptable and unacceptable scores overlap "
            "between 0 and 35, and the good class spans 50–75, so the 55 "
            "threshold falls inside both distributions; a single score hides how "
            "that total was reached."
        ),
    ]


def results_robustness(ctx: dict) -> list[str]:
    c = _c(ctx)
    return [
        (
            f"Table 8 reports five-fold cross-validation. Algorithm 1 averaged "
            f"{c.cv1_acc} accuracy and {c.cv1_f1} macro F1 (SD {c.cv1_acc_sd} "
            f"and {c.cv1_f1_sd}); Algorithm 2 averaged {c.cv2_acc} and "
            f"{c.cv2_f1} (SD {c.cv2_acc_sd} and {c.cv2_f1_sd}). The ranking "
            f"matches the hold-out result, so the split was not unusually "
            f"favourable. Algorithm 2's macro F1 varies more across folds, "
            f"reflecting its sensitivity to the few good and very good cases in "
            f"each training partition."
        ),
        (
            f"McNemar's test gave a statistic of {c.mcnemar_stat} and p = "
            f"{c.mcnemar_p} (44 discordant pairs; Table 9). The {c.acc_gap}-point "
            f"advantage is therefore not significant at 0.05 and cannot be "
            f"treated as definitive from one 346-case split. Cross-validation "
            f"reproduces the ranking, but the study is underpowered; a larger "
            f"hold-out set or repeated splits would test the advantage more "
            f"firmly."
        ),
    ]


def results_discussion(ctx: dict) -> list[str]:
    return [
        (
            "Why does the ordered list win? The labels come from a hierarchical, "
            "non-compensatory model, and the list mirrors it: safety and "
            "capacity are vetoes, affordability uses price pairs, and comfort "
            "enters only after them. The weighted system sums evidence; its "
            "interactions recover some conditional structure, but the score does "
            "not encode the full lexicographic ordering. When attributes are "
            "non-negotiable, rule order models the decision."
        ),
        (
            "The error analysis complicates the ranking. Algorithm 1 has higher "
            "accuracy but more false accepts (17 versus 12). If accepting an "
            "unacceptable car is costly, Algorithm 2's lower false-accept rate "
            "may matter more than its higher error count; if rejecting an "
            "acceptable car is costly, Algorithm 1's perfect acceptable-class "
            "recall is preferable. Cost-sensitive calibration would be needed before "
            "deployment."
        ),
        (
            "Interpretability is nuanced. Algorithm 1 has fewer rules, a shorter "
            "path and a natural explanation: the first satisfied rule is the "
            "reason. Algorithm 2 requires explaining a score, weights and "
            "thresholds; its rules are simple, but aggregation is less intuitive. "
            "It is more modular: a new consideration is a weighted rule, whereas "
            "inserting one into a list may require reordering. Transparency is "
            "multi-dimensional and audience-dependent (Gacto, "
            "Alcalá and Herrera, 2011; Rudin, 2019)."
        ),
        (
            "Both systems exceed 90% accuracy with rule bases an expert can read "
            "in minutes, showing that rule-based AI can be accurate without being "
            "opaque. Architecture also encodes a value judgement: weighted "
            "models permit compensation, ordered lists forbid it."
        ),
    ]


def results_limitations(ctx: dict) -> list[str]:
    return [
        (
            "The dataset is a factorial design generated from an expert model, "
            "not real transactions, so it has no noise or out-of-distribution "
            "cases; it suits rule recovery but limits claims about real-world "
            "generalisation. The rule bases were designed with knowledge of the "
            "DEX structure and exploratory analysis, introducing researcher "
            "degrees of freedom. The hold-out set contains only 14 good and 13 "
            "very good cars, so class-level estimates have wide intervals. "
            "McNemar's test was not significant and used one split, and no "
            "expert baseline or learned-classifier comparison was included."
        ),
    ]


# ---------------------------------------------------------------------------
# 5. Conclusion
# ---------------------------------------------------------------------------
def conclusion(ctx: dict) -> list[str]:
    c = _c(ctx)
    return [
        (
            f"This study compared two rule-based architectures. The decision "
            f"list achieved {c.a1_acc} hold-out "
            f"accuracy and {c.a1_f1} macro F1; the weighted scoring system "
            f"achieved {c.a2_acc} and {c.a2_f1}. Cross-validation reproduced the "
            f"ranking ({c.cv1_acc} versus {c.cv2_acc}), although McNemar's test "
            f"did not reach significance. The list was better overall, but its "
            f"errors concentrated in false accepts of unacceptable cars. The "
            f"weighted system made fewer false accepts but more false rejects "
            f"and rare-class errors, suggesting a conservative hybrid is "
            f"promising."
        ),
        (
            "The answer is conditional. Ordered, non-compensatory rules best "
            "reproduce a hierarchical expert model when attributes are "
            "non-negotiable. Weighted scoring is modular and tunable, and suits "
            "contexts where false accepts are costly. Neither architecture "
            "dominates, so context rather than "
            "accuracy alone should guide the choice."
        ),
        (
            "Future work should quantify the false-accept/false-reject trade-off "
            "through cost-sensitive calibration and a Pareto frontier; test a "
            "principled hybrid without post-hoc overfitting; repeat the "
            "comparison on noisier data; and ask domain experts whether the list "
            "trace or weighted score is more useful."
        ),
    ]


# ---------------------------------------------------------------------------
# References
# ---------------------------------------------------------------------------
def references() -> list[str]:
    return [
        "Bohanec, M. (1988) Car Evaluation [Dataset]. UCI Machine Learning Repository. Available at: https://doi.org/10.24432/C5JP48 (Accessed: 5 December 2026).",
        "Bohanec, M. and Rajkovič, V. (1988) 'Knowledge acquisition and explanation for multi-attribute decision making', in Proceedings of the 8th International Workshop on Expert Systems and their Applications. Avignon, France, pp. 59–78.",
        "Bohanec, M. and Rajkovič, V. (1990) 'DEX: An expert system shell for decision support', Sistemica, 1(1), pp. 145–157.",
        "Bohanec, M. and Zupan, B. (2004) 'A function-decomposition method for development of hierarchical multi-attribute decision models', Decision Support Systems, 36(3), pp. 215–233.",
        "Breiman, L. (2001) 'Random forests', Machine Learning, 45(1), pp. 5–32.",
        "Breiman, L., Friedman, J.H., Olshen, R.A. and Stone, C.J. (1984) Classification and Regression Trees. Belmont, CA: Wadsworth.",
        "Buchanan, B.G. and Shortliffe, E.H. (eds.) (1984) Rule-Based Expert Systems: The MYCIN Experiments of the Stanford Heuristic Programming Project. Reading, MA: Addison-Wesley.",
        "Chicco, D. and Jurman, G. (2020) 'The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation', BMC Genomics, 21, 6.",
        "Clark, P. and Niblett, T. (1989) 'The CN2 induction algorithm', Machine Learning, 3(4), pp. 261–283.",
        "Cohen, W.W. (1995) 'Fast effective rule induction', in Proceedings of the 12th International Conference on Machine Learning. Tahoe City, CA: Morgan Kaufmann, pp. 115–123.",
        "Davis, R., Buchanan, B.G. and Shortliffe, E.H. (1977) 'Production rules as a representation for a knowledge-based consultation program', Artificial Intelligence, 8(1), pp. 15–45.",
        "Dietterich, T.G. (1998) 'Approximate statistical tests for comparing supervised classification learning algorithms', Neural Computation, 10(7), pp. 1895–1923.",
        "Fürnkranz, J., Gamberger, D. and Lavrač, N. (2012) Foundations of Rule Learning. Berlin: Springer.",
        "Gacto, M.J., Alcalá, R. and Herrera, F. (2011) 'Interpretability of linguistic fuzzy rule-based systems: An overview of interpretability measures', Information Sciences, 181(20), pp. 4340–4360.",
        "Gomathi, B., Manimegalai, R., Santhanam, S. and Biswas, A. (2024) 'Machine learning-driven classification for enhanced rule proposal framework', Computer Systems Science and Engineering, 48(6), pp. 1749–1765. doi:10.32604/csse.2024.056659.",
        "Kohavi, R. (1995) 'A study of cross-validation and bootstrap for accuracy estimation and model selection', in Proceedings of the 14th International Joint Conference on Artificial Intelligence. Montreal: Morgan Kaufmann, pp. 1137–1143.",
        "McNemar, Q. (1947) 'Note on the sampling error of the difference between correlated proportions or percentages', Psychometrika, 12(2), pp. 153–157.",
        "Quinlan, J.R. (1986) 'Induction of decision trees', Machine Learning, 1(1), pp. 81–106.",
        "Quinlan, J.R. (1993) C4.5: Programs for Machine Learning. San Mateo, CA: Morgan Kaufmann.",
        "Rudin, C. (2019) 'Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead', Nature Machine Intelligence, 1(5), pp. 206–215.",
        "Shortliffe, E.H. (1976) Computer-Based Medical Consultations: MYCIN. New York: Elsevier.",
        "Sokolova, M. and Lapalme, G. (2009) 'A systematic analysis of performance measures for classification tasks', Information Processing & Management, 45(4), pp. 427–437.",
        "Witten, I.H., Frank, E., Hall, M.A. and Pal, C.J. (2017) Data Mining: Practical Machine Learning Tools and Techniques. 4th edn. Cambridge, MA: Morgan Kaufmann.",
        "Zupan, B., Bohanec, M., Bratko, I. and Demšar, J. (1997) 'Machine learning by function decomposition', in Proceedings of the 14th International Conference on Machine Learning. Nashville, TN: Morgan Kaufmann, pp. 421–429.",
    ]
