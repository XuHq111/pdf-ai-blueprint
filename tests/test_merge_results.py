import json
import os
from PIL import Image

from src.merge_results import _parse_rows, merge_results


def test_parse_rows_table():
    raw = "C1\tC2\tC3\n收音机\t大屏\tGPS天线"
    rows = _parse_rows(raw)
    assert isinstance(rows, list)
    assert isinstance(rows[0], list)
    assert rows == [["C1", "C2", "C3"], ["收音机", "大屏", "GPS天线"]]


def test_parse_rows_plain_text():
    raw = "选装关系列表\n注：Y表示选择"
    rows = _parse_rows(raw)
    assert isinstance(rows, list)
    assert isinstance(rows[0], str)
    assert rows == ["选装关系列表", "注：Y表示选择"]


def test_parse_rows_empty():
    assert _parse_rows("") == []
    assert _parse_rows("\n\n") == []


def test_merge_results_table(tmp_path):
    img = Image.new("RGB", (10, 10))
    regions = [
        {"type": "table", "bbox": [100, 200, 800, 600], "image": img},
    ]
    texts = ["C1\tC2\n收音机\tN"]

    result = merge_results(regions, texts, str(tmp_path), page=0)

    assert result["page"] == 0
    assert len(result["areas"]) == 1
    assert result["areas"][0]["type"] == "table"
    assert result["areas"][0]["content"]["rows"] == [["C1", "C2"], ["收音机", "N"]]

    # Verify file written
    result_path = os.path.join(str(tmp_path), "result.json")
    assert os.path.isfile(result_path)
    with open(result_path, "r", encoding="utf-8") as f:
        saved = json.load(f)
    assert saved == result


def test_merge_results_mixed(tmp_path):
    img = Image.new("RGB", (10, 10))
    regions = [
        {"type": "text_region", "bbox": [50, 50, 300, 100], "image": img},
        {"type": "table", "bbox": [100, 200, 800, 600], "image": img},
    ]
    texts = ["选装关系列表\n注：Y表示选择", "C1\tC2\n收音机\tN"]

    result = merge_results(regions, texts, str(tmp_path))

    assert len(result["areas"]) == 2
    assert result["areas"][0]["type"] == "text_region"
    assert isinstance(result["areas"][0]["content"]["rows"][0], str)
    assert result["areas"][1]["type"] == "table"
    assert isinstance(result["areas"][1]["content"]["rows"][0], list)
