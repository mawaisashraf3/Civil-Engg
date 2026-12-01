"""Read Word table values and check the manuscript's reported harmonic means."""

from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

from .metrics import harmonic_audit

NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}


def read_tables(path):
    with ZipFile(path) as doc:
        doc_xml = ElementTree.fromstring(doc.read("word/document.xml"))
    tables = []
    caption = ""
    for block in doc_xml.find("w:body", NS):
        if block.tag.endswith("}p"):
            text = "".join(node.text or "" for node in block.findall(".//w:t", NS))
            if text.strip().startswith("Table "):
                caption = text
        elif block.tag.endswith("}tbl"):
            rows = []
            for row in block.findall("w:tr", NS):
                rows.append(
                    [
                        "".join(node.text or "" for node in cell.findall(".//w:t", NS)).strip()
                        for cell in row.findall("w:tc", NS)
                    ]
                )
            tables.append((caption, rows))
    return tables


def value(text):
    return Decimal(text.rstrip("% ").strip())


def calculated_overlap(precision, recall, accuracy):
    """Infer binary overlaps if the three metrics came from one confusion matrix."""
    p, r, acc = (float(item) / 100 for item in (precision, recall, accuracy))
    if min(p, r) <= 0 or (p == r == 1) or acc == 1:
        return None
    errors = 1 - acc
    tp = errors / (1 / p + 1 / r - 2)
    tn = acc - tp
    if tn < 0:
        return {"feasible_confusion": False}
    foreground = tp / (tp + errors)
    background = tn / (tn + errors)
    return {
        "feasible_confusion": True,
        "foreground_iou_percent": round(100 * foreground, 4),
        "binary_miou_percent": round(50 * (foreground + background), 4),
    }


def audit_docx(path):
    tables, ablations = [], []
    for caption, rows in read_tables(Path(path)):
        rows = [row for row in rows if any(row)]
        if not rows:
            continue
        head = [s.casefold() for s in rows[0]]
        if head[0].startswith("config"):
            settings = defaultdict(list)
            for row in rows[1:]:
                if len(row) >= 4:
                    settings[tuple(row[1:4])].append(row[0])
            ablations.append(
                {
                    "caption": caption,
                    "duplicates": [items for items in settings.values() if len(items) > 1],
                }
            )
            continue
        columns = []
        names = [column.split()[0] if column else "" for column in head]
        for aliases in ({"precision", "p"}, {"recall", "r"}, {"f1", "f1-score"}):
            match = next((i for i, name in enumerate(names) if name in aliases), None)
            if match is None:
                break
            columns.append(match)
        if len(columns) != 3:
            continue
        results = []
        for row in rows[1:]:
            try:
                p, r, f = (value(row[index]) for index in columns)
            except (InvalidOperation, IndexError):
                continue
            decimals = min(max(0, -item.as_tuple().exponent) for item in (p, r, f))
            result = harmonic_audit(float(p), float(r), float(f), decimals)
            if "iou" in names and ("acc" in names or "accuracy" in names):
                acc_key = "acc" if "acc" in names else "accuracy"
                acc = value(row[names.index(acc_key)])
                result["reported_iou_percent"] = float(value(row[names.index("iou")]))
                result["reported_accuracy_percent"] = float(acc)
                result["overlap_if_one_binary_confusion_matrix"] = calculated_overlap(p, r, acc)
            results.append(
                {
                    "method": row[0],
                    "precision": float(p),
                    "recall": float(r),
                    "reported_f1": float(f),
                    **result,
                }
            )
        maxima = {}
        for index, name in enumerate(head[1:], 1):
            try:
                values = [value(row[index]) for row in rows[1:]]
            except (InvalidOperation, IndexError):
                continue
            if values:
                best = max(values)
                maxima[name] = {
                    "value": float(best),
                    "methods": [
                        row[0] for row, candidate in zip(rows[1:], values) if candidate == best
                    ],
                }
        tables.append({"caption": caption, "rows": results, "column_maxima": maxima})
    if not tables:
        raise ValueError("No precision/recall/F1 tables were found")
    return {
        "metric_comparison_tables": tables,
        "ablations": ablations,
        "checked_rows": sum(len(table["rows"]) for table in tables),
        "incompatible_rows": sum(
            not row["compatible_after_rounding"] for table in tables for row in table["rows"]
        ),
    }
