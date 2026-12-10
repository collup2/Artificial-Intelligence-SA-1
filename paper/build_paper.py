"""
Build the Word version of the paper.

Run after ``python -m src.main``:
    python paper/build_paper.py

Reads the saved results, CSV tables and figures, then writes a formatted A4
document with captions, page numbers and Harvard references. The numbers in
the prose come from results.json, so the paper and the experiment stay in sync.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor
from docx.opc.constants import RELATIONSHIP_TYPE as RT

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from paper import content  # noqa: E402  (path setup must happen first)

OUTPUT_DIR = PROJECT_ROOT / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"
RESULTS_PATH = OUTPUT_DIR / "results.json"
PREDICTIONS_PATH = OUTPUT_DIR / "predictions.csv"
PAPER_PATH = PROJECT_ROOT / "CPU5006_RuleBased_AI_Research_Paper.docx"

FONT = "Times New Roman"
INK = RGBColor(0x1A, 0x1A, 0x1A)
ACCENT = RGBColor(0x1F, 0x38, 0x64)
HEADER_FILL = "1F3864"
ALT_FILL = "EEF2F8"
BORDER = "A6A6A6"
CAPTION_COUNTERS = {"Table": 0, "Figure": 0}


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def _set_run_font(run, size: float = 12, bold=None, italic=None, colour=None):
    run.font.name = FONT
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if colour is not None:
        run.font.color.rgb = colour
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attribute in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attribute), FONT)


def _shade(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:color"), "auto")
    shading.set(qn("w:fill"), fill)
    tc_pr.append(shading)


def _cell_margins(table, top=40, bottom=40, left=70, right=70) -> None:
    tbl_pr = table._tbl.tblPr
    margins = OxmlElement("w:tblCellMar")
    for edge, value in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:w"), str(value))
        element.set(qn("w:type"), "dxa")
        margins.append(element)
    tbl_pr.append(margins)


def _table_borders(table, colour: str = BORDER) -> None:
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "4")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), colour)
        borders.append(element)
    tbl_pr.append(borders)


def _repeat_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    tr_pr.append(header)


def _no_split(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    tr_pr.append(cant_split)


def _set_cell_text(cell, text: str, size: float, bold=False, colour=None,
                   alignment=WD_ALIGN_PARAGRAPH.CENTER) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.alignment = alignment
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.line_spacing = 1.0
    run = paragraph.add_run(str(text))
    _set_run_font(run, size=size, bold=bold, colour=colour)


def _set_col_widths(table, widths) -> None:
    for row in table.rows:
        for cell, width in zip(row.cells, widths):
            cell.width = Inches(width)


def _add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    _set_run_font(run, size=9, colour=RGBColor(0x59, 0x59, 0x59))
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = "PAGE"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instruction)
    run._r.append(end)


def _add_hyperlink(paragraph, url: str, text: str) -> None:
    part = paragraph.part
    relationship = part.relate_to(url, RT.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), relationship)
    new_run = OxmlElement("w:r")
    r_pr = OxmlElement("w:rPr")
    r_fonts = OxmlElement("w:rFonts")
    for attribute in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        r_fonts.set(qn(attribute), FONT)
    r_pr.append(r_fonts)
    colour = OxmlElement("w:color")
    colour.set(qn("w:val"), "1F4E79")
    r_pr.append(colour)
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    r_pr.append(underline)
    size = OxmlElement("w:sz")
    size.set(qn("w:val"), "20")
    r_pr.append(size)
    new_run.append(r_pr)
    text_element = OxmlElement("w:t")
    text_element.text = text
    new_run.append(text_element)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)


# ---------------------------------------------------------------------------
# Column layout
# ---------------------------------------------------------------------------
_COLUMN_COUNT = 1


def _set_columns(section, count: int) -> None:
    """Set newspaper-style columns on a section."""
    cols = section._sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        section._sectPr.append(cols)
    cols.set(qn("w:num"), str(count))
    cols.set(qn("w:space"), "340")  # 0.6 cm gutter
    cols.set(qn("w:equalWidth"), "1")


def _ensure_columns(document: Document, count: int) -> None:
    """Open a continuous section when the column layout changes."""
    global _COLUMN_COUNT
    if _COLUMN_COUNT == count:
        return
    section = document.add_section(WD_SECTION.CONTINUOUS)
    _set_columns(section, count)
    _COLUMN_COUNT = count


# ---------------------------------------------------------------------------
# Document setup
# ---------------------------------------------------------------------------
def configure_document() -> Document:
    document = Document()
    section = document.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(2.54)
    section.right_margin = Cm(2.54)
    section.header_distance = Cm(1.25)
    section.footer_distance = Cm(1.25)
    _set_columns(section, 1)

    normal = document.styles["Normal"]
    normal.font.name = FONT
    normal.font.size = Pt(12)
    normal.font.color.rgb = INK
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.space_before = Pt(0)
    r_pr = normal.element.get_or_add_rPr()
    r_fonts = r_pr.find(qn("w:rFonts"))
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    for attribute in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        r_fonts.set(qn(attribute), FONT)

    for style_name, size in (("Heading 1", 16), ("Heading 2", 14)):
        style = document.styles[style_name]
        style.font.name = FONT
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = ACCENT
        style.paragraph_format.space_before = Pt(14)
        style.paragraph_format.space_after = Pt(6)
        style.paragraph_format.line_spacing = 1.15
        style.paragraph_format.keep_with_next = True

    footer = section.footer
    footer_paragraph = footer.paragraphs[0]
    _add_page_number(footer_paragraph)
    return document


def add_title_block(document: Document, word_count: int) -> None:
    kicker = document.add_paragraph()
    kicker.alignment = WD_ALIGN_PARAGRAPH.CENTER
    kicker.paragraph_format.space_after = Pt(4)
    run = kicker.add_run("CPU5006 ARTIFICIAL INTELLIGENCE  ·  ASSESSMENT S1")
    _set_run_font(run, size=9.5, bold=True, colour=RGBColor(0x59, 0x59, 0x59))

    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_before = Pt(2)
    title.paragraph_format.space_after = Pt(6)
    title.paragraph_format.line_spacing = 1.15
    run = title.add_run(content.title())
    _set_run_font(run, size=16, bold=True, colour=ACCENT)

    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_after = Pt(10)
    run = subtitle.add_run(content.subtitle())
    _set_run_font(run, size=10.5, italic=True, colour=RGBColor(0x40, 0x40, 0x40))

    repo = document.add_paragraph()
    repo.alignment = WD_ALIGN_PARAGRAPH.CENTER
    repo.paragraph_format.space_after = Pt(2)
    run = repo.add_run("Code repository: ")
    _set_run_font(run, size=9.5, bold=True)
    _add_hyperlink(repo, content.REPOSITORY_URL, content.REPOSITORY_URL)

    count = document.add_paragraph()
    count.alignment = WD_ALIGN_PARAGRAPH.CENTER
    count.paragraph_format.space_after = Pt(12)
    run = count.add_run(
        f"Word count: {word_count:,} (Introduction to Conclusion; "
        "excludes references)"
    )
    _set_run_font(run, size=9, italic=True, colour=RGBColor(0x59, 0x59, 0x59))
    _bottom_rule(count)


def _bottom_rule(paragraph) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    borders = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "8")
    bottom.set(qn("w:space"), "6")
    bottom.set(qn("w:color"), "1F3864")
    borders.append(bottom)
    p_pr.append(borders)


def add_heading(document: Document, text: str, level: int = 1,
                page_break: bool = False) -> None:
    _ensure_columns(document, 2)
    paragraph = document.add_heading(level=level)
    run = paragraph.add_run(text)
    size = 16 if level == 1 else 14
    _set_run_font(run, size=size, bold=True, colour=ACCENT)
    paragraph.paragraph_format.keep_with_next = True
    if page_break:
        paragraph.paragraph_format.page_break_before = True


def add_body(document: Document, text: str) -> None:
    _ensure_columns(document, 2)
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    paragraph.paragraph_format.line_spacing = 1.5
    paragraph.paragraph_format.space_after = Pt(6)
    run = paragraph.add_run(text)
    _set_run_font(run, size=12)


def add_caption(document: Document, label: str, text: str, above: bool = False) -> None:
    CAPTION_COUNTERS[label] += 1
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(4 if above else 3)
    paragraph.paragraph_format.space_after = Pt(8)
    paragraph.paragraph_format.line_spacing = 1.0
    if above:
        paragraph.paragraph_format.keep_with_next = True
    run = paragraph.add_run(f"{label} {CAPTION_COUNTERS[label]}. ")
    _set_run_font(run, size=10, bold=True, colour=ACCENT)
    run = paragraph.add_run(text)
    _set_run_font(run, size=10, italic=False, colour=RGBColor(0x33, 0x33, 0x33))


def add_figure(document: Document, filename: str, caption: str, width: float) -> None:
    _ensure_columns(document, 1)
    path = FIGURE_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing figure: {path}")
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(8)
    paragraph.paragraph_format.space_after = Pt(2)
    paragraph.paragraph_format.keep_with_next = True
    paragraph.add_run().add_picture(str(path), width=Inches(width))
    add_caption(document, "Figure", caption, above=False)


def add_table(document: Document, headers, rows, widths, caption: str,
              font_size: float = 8.8, align_first_left: bool = True,
              header_rows: int = 1, page_break: bool = False) -> None:
    _ensure_columns(document, 1)
    add_caption(document, "Table", caption, above=True)
    if page_break:
        document.paragraphs[-1].paragraph_format.page_break_before = True
    table = document.add_table(rows=header_rows + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.style = "Table Grid"
    _table_borders(table)
    _cell_margins(table)
    _set_col_widths(table, widths)

    for row_index, values in enumerate([headers] + list(rows)):
        row = table.rows[row_index]
        _no_split(row)
        if row_index < header_rows:
            _repeat_header(row)
        header = row_index < header_rows
        for column_index, value in enumerate(values):
            cell = row.cells[column_index]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            alignment = WD_ALIGN_PARAGRAPH.CENTER
            if align_first_left and column_index == 0:
                alignment = WD_ALIGN_PARAGRAPH.LEFT
            _set_cell_text(
                cell,
                value,
                font_size,
                bold=header,
                colour=RGBColor(0xFF, 0xFF, 0xFF) if header else INK,
                alignment=alignment,
            )
            if row_index < header_rows + len(rows) - 1:
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.keep_with_next = True
            if header:
                _shade(cell, HEADER_FILL)
            elif row_index % 2 == 0:
                _shade(cell, ALT_FILL)

    spacer = document.add_paragraph()
    spacer.paragraph_format.space_after = Pt(2)
    spacer.paragraph_format.line_spacing = 1.0
    spacer.add_run("").font.size = Pt(2)


def add_references(document: Document, entries) -> None:
    add_heading(document, "References", 1)
    for entry in entries:
        paragraph = document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.left_indent = Inches(0.3)
        paragraph.paragraph_format.first_line_indent = Inches(-0.3)
        paragraph.paragraph_format.line_spacing = 1.0
        paragraph.paragraph_format.space_after = Pt(3)
        run = paragraph.add_run(entry)
        _set_run_font(run, size=10.2)


# ---------------------------------------------------------------------------
# Data and context
# ---------------------------------------------------------------------------
def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_csv_rows(filename: str) -> list[dict[str, str]]:
    import csv

    with (TABLE_DIR / filename).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def make_context(results: dict) -> dict:
    holdout = results["holdout"]
    a1 = holdout["metrics"]["Algorithm 1 (HDL)"]
    a2 = holdout["metrics"]["Algorithm 2 (WSES)"]
    cv = results["cross_validation"]
    cv1 = cv["algorithm_1_summary"]
    cv2 = cv["algorithm_2_summary"]

    a1_unacc = a1["per_class"]["unacc"]
    a2_unacc = a2["per_class"]["unacc"]
    a2_acc = a2["per_class"]["acc"]
    a2_good = a2["per_class"]["good"]
    a2_vgood = a2["per_class"]["vgood"]

    # Exploratory conservative gate reported in the discussion: when Algorithm 1
    # accepts a car and Algorithm 2 rejects it, defer to Algorithm 2.
    import csv

    with PREDICTIONS_PATH.open(encoding="utf-8", newline="") as handle:
        predictions = list(csv.DictReader(handle))
    hybrid_correct = 0
    for row in predictions:
        prediction = row["pred_algorithm_1"]
        if prediction == "acc" and row["pred_algorithm_2"] == "unacc":
            prediction = "unacc"
        hybrid_correct += int(prediction == row["class"])

    def pct(value: float, digits: int = 1) -> str:
        return f"{value * 100:.{digits}f}%"

    return {
        "a1_acc": pct(a1["accuracy"]),
        "a2_acc": pct(a2["accuracy"]),
        "a1_f1": f"{a1['f1_macro']:.3f}",
        "a2_f1": f"{a2['f1_macro']:.3f}",
        "a1_wf1": f"{a1['f1_weighted']:.3f}",
        "a2_wf1": f"{a2['f1_weighted']:.3f}",
        "a1_kappa": f"{a1['cohen_kappa']:.3f}",
        "a2_kappa": f"{a2['cohen_kappa']:.3f}",
        "a1_mcc": f"{a1['mcc']:.3f}",
        "a2_mcc": f"{a2['mcc']:.3f}",
        "acc_gap": f"{(a1['accuracy'] - a2['accuracy']) * 100:.1f}",
        "f1_gap": f"{(a1['f1_macro'] - a2['f1_macro']) * 100:.1f}",
        "wf1_gap": f"{(a1['f1_weighted'] - a2['f1_weighted']) * 100:.1f}",
        "baseline": f"{results['dataset_summary']['class_percentages']['unacc']:.1f}",
        "a1_unacc_recall": pct(a1_unacc["recall"]),
        "a1_false_accept_pct": pct(1 - a1_unacc["recall"]),
        "a2_unacc_recall": pct(a2_unacc["recall"]),
        "a2_acc_recall": pct(a2_acc["recall"]),
        "a2_good_f1": f"{a2_good['f1']:.3f}",
        "a2_vgood_f1": f"{a2_vgood['f1']:.3f}",
        "a1_only_correct": holdout["mcnemar"]["a_correct_b_wrong"],
        "a2_only_correct": holdout["mcnemar"]["a_wrong_b_correct"],
        "hybrid_acc": pct(hybrid_correct / len(predictions)),
        "cv1_acc": pct(cv1["accuracy"]["mean"]),
        "cv1_acc_sd": f"{cv1['accuracy']['std'] * 100:.1f}",
        "cv1_f1": pct(cv1["f1_macro"]["mean"]),
        "cv1_f1_sd": f"{cv1['f1_macro']['std'] * 100:.1f}",
        "cv2_acc": pct(cv2["accuracy"]["mean"]),
        "cv2_acc_sd": f"{cv2['accuracy']['std'] * 100:.1f}",
        "cv2_f1": pct(cv2["f1_macro"]["mean"]),
        "cv2_f1_sd": f"{cv2['f1_macro']['std'] * 100:.1f}",
        "mcnemar_stat": f"{holdout['mcnemar']['statistic']:.2f}",
        "mcnemar_p": f"{holdout['mcnemar']['p_value']:.3f}",
    }


# ---------------------------------------------------------------------------
# Table builders
# ---------------------------------------------------------------------------
def table_1_attributes() -> tuple[list, list, list, str]:
    rows = read_csv_rows("table1_dataset_attributes.csv")
    labels = {
        "buying": "Buying price",
        "maint": "Maintenance",
        "doors": "Doors",
        "persons": "Persons",
        "lug_boot": "Luggage boot",
        "safety": "Safety",
        "class": "Class",
    }
    values = [
        [
            labels.get(row["attribute"], row["attribute"]),
            row["role"].replace("input feature", "Input").replace("target", "Target"),
            row["values"],
        ]
        for row in rows
    ]
    return (
        ["Attribute", "Role", "Values"],
        values,
        [1.05, 0.7, 4.45],
        "Dataset attributes and admissible values.",
    )


def table_2_distribution() -> tuple[list, list, list, str]:
    rows = read_csv_rows("table2_class_distribution.csv")
    values = [
        [row["class"], f"{int(row['count']):,}", f"{float(row['percentage']):.1f}%"]
        for row in rows
    ]
    return (
        ["Class", "Count", "Percentage"],
        values,
        [1.3, 1.2, 1.3],
        "Class distribution (n = 1,728).",
    )


def table_3_algorithm1() -> tuple[list, list, list, str]:
    rows = read_csv_rows("table3_algorithm1_rules.csv")
    values = [[row["rule_id"], row["condition"], row["conclusion"]] for row in rows]
    return (
        ["Rule", "Condition", "Class"],
        values,
        [0.55, 4.3, 0.9],
        "Algorithm 1 ordered rules; the first match wins. LOW_COST_PAIRS = "
        "{low/low, low/med, med/low, low/high, med/med}; AFFORDABLE_PAIRS = "
        "{low/low, low/med, med/low}; MID_COST_PAIRS = other non-extreme pairs; "
        "comfort is defined in Section 3.3.",
    )


def table_4_algorithm2() -> tuple[list, list, list, str]:
    rows = read_csv_rows("table4_algorithm2_rules.csv")
    values = [[row["rule_id"], row["condition"], row["weight"]] for row in rows]
    return (
        ["Rule", "Condition", "Weight"],
        values,
        [0.55, 4.3, 0.9],
        "Algorithm 2 weighted rules. Constants are defined in Table 3.",
    )


def table_5_holdout() -> tuple[list, list, list, str]:
    rows = read_csv_rows("table5_holdout_metrics.csv")
    values = [
        [
            row["algorithm"],
            f"{float(row['accuracy']):.3f}",
            f"{float(row['precision_macro']):.3f}",
            f"{float(row['recall_macro']):.3f}",
            f"{float(row['f1_macro']):.3f}",
            f"{float(row['f1_weighted']):.3f}",
            f"{float(row['cohen_kappa']):.3f}",
            f"{float(row['mcc']):.3f}",
        ]
        for row in rows
    ]
    return (
        ["Algorithm", "Accuracy", "Precision", "Recall", "Macro F1",
         "Weighted F1", "Kappa", "MCC"],
        values,
        [1.5, 0.68, 0.72, 0.62, 0.68, 0.8, 0.55, 0.55],
        "Hold-out performance (precision and recall are macro-averaged).",
    )


def table_6_per_class() -> tuple[list, list, list, str]:
    rows = read_csv_rows("table6_per_class_metrics.csv")
    values = [
        [
            row["algorithm"].replace(" (HDL)", "").replace(" (WSES)", ""),
            row["class"],
            f"{float(row['precision']):.3f}",
            f"{float(row['recall']):.3f}",
            f"{float(row['f1']):.3f}",
        ]
        for row in rows
    ]
    return (
        ["Algorithm", "Class", "Precision", "Recall", "F1"],
        values,
        [1.35, 0.95, 1.0, 0.9, 0.8],
        "Class-level precision, recall and F1.",
    )


def table_7_confusion() -> tuple[list, list, list, str]:
    rows = read_csv_rows("table7_confusion_matrices.csv")
    values = []
    for algorithm in ("Algorithm 1 (HDL)", "Algorithm 2 (WSES)"):
        subset = [row for row in rows if row["algorithm"] == algorithm]
        for actual in ("unacc", "acc", "good", "vgood"):
            cells = [row for row in subset if row["actual"] == actual]
            counts = {row["predicted"]: row["count"] for row in cells}
            total = sum(int(counts[label]) for label in ("unacc", "acc", "good", "vgood"))
            values.append(
                [algorithm.replace(" (HDL)", "").replace(" (WSES)", ""), actual]
                + [counts[label] for label in ("unacc", "acc", "good", "vgood")]
            )
    return (
        ["Algorithm", "Actual", "unacc", "acc", "good", "vgood"],
        values,
        [1.0, 0.85, 0.8, 0.8, 0.8, 0.8],
        "Confusion matrices (rows = actual, columns = predicted).",
    )


def table_8_cross_validation() -> tuple[list, list, list, str]:
    rows = read_csv_rows("table8_cross_validation.csv")
    values = []
    for row in rows:
        values.append(
            [
                row["fold"],
                f"{float(row['algorithm_1_accuracy']):.3f}",
                f"{float(row['algorithm_1_f1_macro']):.3f}",
                f"{float(row['algorithm_2_accuracy']):.3f}",
                f"{float(row['algorithm_2_f1_macro']):.3f}",
            ]
        )

    import statistics

    def summarise(key: str) -> tuple[float, float]:
        series = [float(row[key]) for row in rows]
        return statistics.mean(series), statistics.stdev(series)

    means = [summarise(key)[0] for key in (
        "algorithm_1_accuracy", "algorithm_1_f1_macro",
        "algorithm_2_accuracy", "algorithm_2_f1_macro",
    )]
    sds = [summarise(key)[1] for key in (
        "algorithm_1_accuracy", "algorithm_1_f1_macro",
        "algorithm_2_accuracy", "algorithm_2_f1_macro",
    )]
    values.append(["Mean"] + [f"{value:.3f}" for value in means])
    values.append(["SD"] + [f"{value:.3f}" for value in sds])
    return (
        ["Fold", "A1 Acc", "A1 F1", "A2 Acc", "A2 F1"],
        values,
        [0.7, 1.0, 0.9, 1.0, 0.9],
        "Five-fold stratified cross-validation; thresholds were re-calibrated "
        "within each training fold.",
    )


def table_9_mcnemar() -> tuple[list, list, list, str]:
    rows = read_csv_rows("table9_mcnemar.csv")
    counts = {row["outcome"]: int(row["count"]) for row in rows}
    values = [
        ["Algorithm 2 correct", counts["Both correct"],
         counts["Algorithm 1 wrong, Algorithm 2 correct"],
         counts["Both correct"] + counts["Algorithm 1 wrong, Algorithm 2 correct"]],
        ["Algorithm 2 wrong", counts["Algorithm 1 correct, Algorithm 2 wrong"],
         counts["Both wrong"],
         counts["Algorithm 1 correct, Algorithm 2 wrong"] + counts["Both wrong"]],
    ]
    values.append(
        [
            "Total",
            counts["Both correct"] + counts["Algorithm 1 correct, Algorithm 2 wrong"],
            counts["Algorithm 1 wrong, Algorithm 2 correct"] + counts["Both wrong"],
            sum(counts.values()),
        ]
    )
    return (
        ["", "Algorithm 1 correct", "Algorithm 1 wrong", "Total"],
        values,
        [1.5, 1.5, 1.5, 1.2],
        "McNemar contingency table.",
    )


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def count_intro_to_references(document: Document) -> int:
    """Count every word Word sees between the Introduction and References."""
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    started = False
    total = 0
    for child in document.element.body.iterchildren():
        if child.tag == qn("w:p"):
            paragraph = Paragraph(child, document)
            text = paragraph.text.strip()
            if text.startswith("1. Introduction"):
                started = True
            if started and text == "References":
                break
            if started:
                total += len(text.split())
        elif child.tag == qn("w:tbl") and started:
            table = Table(child, document)
            for row in table.rows:
                for cell in row.cells:
                    total += len(cell.text.split())
    return total


def build() -> Path:
    global _COLUMN_COUNT
    CAPTION_COUNTERS["Table"] = 0
    CAPTION_COUNTERS["Figure"] = 0
    _COLUMN_COUNT = 1
    results = load_json(RESULTS_PATH)
    context = make_context(results)

    # Word count: body prose only (headings, tables, captions and references
    # are excluded, as is conventional for a taught assessment).
    sections = [
        content.introduction(context),
        content.literature_review(context),
        content.methodology_dataset(context),
        content.methodology_architecture(context),
        content.methodology_algorithm1(context),
        content.methodology_algorithm2(context),
        content.methodology_evaluation(context),
        content.results_overall(context),
        content.results_class(context),
        content.results_robustness(context),
        content.results_discussion(context),
        content.results_limitations(context),
        content.conclusion(context),
    ]
    word_count = sum(len(paragraph.split()) for section in sections for paragraph in section)

    document = configure_document()
    add_title_block(document, word_count)

    # 1. Introduction -------------------------------------------------------
    add_heading(document, "1. Introduction", 1)
    for paragraph in content.introduction(context):
        add_body(document, paragraph)

    # 2. Literature Review --------------------------------------------------
    add_heading(document, "2. Literature Review", 1)
    for paragraph in content.literature_review(context):
        add_body(document, paragraph)

    # 3. Methodology --------------------------------------------------------
    add_heading(document, "3. Methodology", 1)
    add_heading(document, "3.1 Dataset", 2)
    for paragraph in content.methodology_dataset(context):
        add_body(document, paragraph)
    add_table(document, *table_1_attributes(), font_size=9.2)
    add_table(document, *table_2_distribution(), font_size=9.2)
    add_figure(document, "fig1_class_distribution.png",
               "Class distribution (n = 1,728).",
               width=4.9)

    add_heading(document, "3.2 System architecture and implementation", 2)
    for paragraph in content.methodology_architecture(context):
        add_body(document, paragraph)
    add_figure(document, "fig2_system_architecture.png",
               "Experimental pipeline.",
               width=6.2)

    add_heading(document, "3.3 Algorithm 1: hierarchical decision list", 2)
    algorithm1_paragraphs = content.methodology_algorithm1(context)
    add_body(document, algorithm1_paragraphs[0])
    add_table(document, *table_3_algorithm1(), font_size=9.0)
    add_body(document, algorithm1_paragraphs[1])
    add_figure(document, "fig3_decision_flowchart.png",
               "Algorithm 1 decision flowchart.",
               width=4.9)

    add_heading(document, "3.4 Algorithm 2: weighted scoring expert system", 2)
    for paragraph in content.methodology_algorithm2(context):
        add_body(document, paragraph)
    add_table(document, *table_4_algorithm2(), font_size=8.8)
    add_figure(document, "fig4_score_distribution.png",
               "Algorithm 2 score distribution with calibrated thresholds.",
               width=5.7)

    add_heading(document, "3.5 Evaluation protocol", 2)
    for paragraph in content.methodology_evaluation(context):
        add_body(document, paragraph)

    # 4. Results and Discussion --------------------------------------------
    add_heading(document, "4. Results and Discussion", 1)
    add_heading(document, "4.1 Overall performance", 2)
    for paragraph in content.results_overall(context):
        add_body(document, paragraph)
    add_table(document, *table_5_holdout(), font_size=8.6)
    add_figure(document, "fig5_accuracy_comparison.png",
               "Hold-out performance comparison.",
               width=5.5)

    add_heading(document, "4.2 Class-level performance and error structure", 2)
    for paragraph in content.results_class(context):
        add_body(document, paragraph)
    add_figure(document, "fig6_per_class_f1.png",
               "Class-level F1 on the hold-out set.",
               width=5.2)
    add_table(document, *table_6_per_class(), font_size=8.8)
    add_table(document, *table_7_confusion(), font_size=8.8)
    add_figure(document, "fig7_confusion_matrices.png",
               "Confusion matrices on the hold-out set.",
               width=5.9)

    add_heading(document, "4.3 Robustness and statistical significance", 2)
    for paragraph in content.results_robustness(context):
        add_body(document, paragraph)
    add_table(document, *table_8_cross_validation(), font_size=8.6)
    add_table(document, *table_9_mcnemar(), font_size=9.0)

    add_heading(document, "4.4 Discussion", 2)
    for paragraph in content.results_discussion(context):
        add_body(document, paragraph)

    add_heading(document, "4.5 Limitations", 2)
    for paragraph in content.results_limitations(context):
        add_body(document, paragraph)

    # 5. Conclusion ---------------------------------------------------------
    add_heading(document, "5. Conclusion", 1)
    for paragraph in content.conclusion(context):
        add_body(document, paragraph)

    # References ------------------------------------------------------------
    document.add_page_break()
    add_references(document, content.references())

    inclusive_count = count_intro_to_references(document)
    count_paragraph = next(
        paragraph for paragraph in document.paragraphs
        if paragraph.text.startswith("Word count:")
    )
    count_paragraph.runs[0].text = (
        f"Word count: {inclusive_count:,} (Introduction to Conclusion; "
        "excludes references)"
    )

    properties = document.core_properties
    properties.title = content.title()
    properties.subject = "CPU5006 Artificial Intelligence - Rule-Based AI Scientific Research"
    properties.author = "CPU5006 Student"
    properties.keywords = "rule-based AI; decision list; weighted scoring; Car Evaluation; interpretability"
    properties.comments = (
        "AI assistance is noted in the methodology. "
        "Replace the GitHub placeholder with the final public repository URL."
    )

    document.save(PAPER_PATH)
    print(f"Paper saved to {PAPER_PATH}")
    print(f"Body prose word count: {word_count:,}")
    print(f"Word count (Introduction to Conclusion, excluding references): {inclusive_count:,}")
    return PAPER_PATH


if __name__ == "__main__":
    build()
