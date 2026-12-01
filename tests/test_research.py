import json
from zipfile import ZipFile

import pytest

from rmldnet.config import load_config
from rmldnet.datasets import read_splits
from rmldnet.datasets.convert import convert
from rmldnet.evaluation.external import score_external
from rmldnet.evaluation.manuscript import NS, audit_docx
from rmldnet.evaluation.simulation import evaluate_simulation


def test_manuscript_headers_and_duplicate_ablation(tmp_path):
    def table(rows):
        return (
            "<w:tbl>"
            + "".join(
                "<w:tr>"
                + "".join(f"<w:tc><w:p><w:r><w:t>{cell}</w:t></w:r></w:p></w:tc>" for cell in row)
                + "</w:tr>"
                for row in rows
            )
            + "</w:tbl>"
        )

    tables = table(
        [
            ["Method", "P (%)", "R (%)", "F1 (%)", "IoU (%)", "Acc (%)"],
            ["Test detector", "95.8", "96.2", "92.5", "90.6", "97.3"],
            ["", ""],
        ]
    )
    tables += table(
        [["Config", "FPN", "Kalman", "Defog"], ["A", "1", "0", "0"], ["B", "1", "0", "0"]]
    )
    path = tmp_path / "test.docx"
    with ZipFile(path, "w") as word:
        word.writestr(
            "word/document.xml",
            f'<w:document xmlns:w="{NS["w"]}"><w:body>{tables}</w:body></w:document>',
        )
    audit = audit_docx(path)
    assert audit["incompatible_rows"] == 1
    assert audit["ablations"][0]["duplicates"] == [["A", "B"]]


def test_external_scoring_and_conversion(fixture_path, tmp_path):
    config = load_config(fixture_path)
    output = tmp_path / "converted.jsonl"
    result = convert(config.data, "train", output, require_source=True)
    assert result["images"] == 4
    images = read_splits(config.data)["test"]
    path = tmp_path / "external.jsonl"
    lines = [
        json.dumps(
            {
                "image": record.image,
                "lanes": [[[x / 95, y / 63] for x, y in lane] for lane in record.lanes],
            }
        )
        for record in images
    ]
    path.write_text("\n".join(lines), encoding="utf8")
    report = score_external(path, config.data, "test", "perfect fixture predictor", "manual")
    assert report["instances"]["f1"] == 1
    path.write_text(lines[0], encoding="utf8")
    with pytest.raises(ValueError, match="coverage mismatch"):
        score_external(path, config.data, "test", "perfect fixture predictor", "manual")


def test_known_motion_and_dropout():
    result = evaluate_simulation()
    assert result["dropped_detections"] > 0
    assert result["kalman"]["continuity"] > result["frame_only"]["continuity"]
    assert (
        result["kalman"]["mean_normalized_motion_error"]
        < result["frame_only"]["mean_normalized_motion_error"]
    )
