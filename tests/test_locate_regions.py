import json
import pytest
from unittest import mock
from PIL import Image

from src.locate_regions import downsample, _clean_json, _parse_regions, locate_regions


def test_downsample_small_image_no_change():
    img = Image.new("RGB", (100, 100))
    result, scale = downsample(img, max_pixels=4_000_000)
    assert result.size == (100, 100)
    assert scale == 1.0


def test_downsample_large_image():
    img = Image.new("RGB", (4000, 2000))  # 8MP
    result, scale = downsample(img, max_pixels=4_000_000)
    w, h = result.size
    assert w * h <= 4_000_000
    assert scale < 1.0
    # 保持宽高比
    assert abs(w / h - 2.0) < 0.05


def test_clean_json_no_markdown():
    assert _clean_json('[{"type": "table"}]') == '[{"type": "table"}]'


def test_clean_json_with_markdown():
    raw = '```json\n[{"type": "table"}]\n```'
    assert _clean_json(raw) == '[{"type": "table"}]'


def test_parse_regions_valid():
    content = json.dumps([
        {"type": "table", "bbox": [0.1, 0.2, 0.8, 0.6]},
        {"type": "text_region", "bbox": [0.05, 0.05, 0.3, 0.1]},
    ])
    regions = _parse_regions(content)
    assert len(regions) == 2
    assert regions[0]["type"] == "table"
    assert regions[0]["bbox"] == [0.1, 0.2, 0.8, 0.6]


def test_parse_regions_skips_invalid():
    content = json.dumps([
        {"type": "table", "bbox": [0.1, 0.2, 0.8, 0.6]},
        {"no_type": True},
        {"type": "text", "bbox": [0, 0]},  # 只有3个值
    ])
    regions = _parse_regions(content)
    assert len(regions) == 1


def test_parse_regions_invalid_json_raises():
    with pytest.raises(ValueError, match="无法解析为JSON"):
        _parse_regions("not valid json at all")


def test_parse_regions_dict_wrapped():
    content = json.dumps({"areas": [{"type": "table", "bbox": [0.1, 0.2, 0.8, 0.6]}]})
    regions = _parse_regions(content)
    assert len(regions) == 1
    assert regions[0]["type"] == "table"


@mock.patch("src.locate_regions._call_locate_api")
def test_locate_regions_integration(mock_api, tmp_path):
    mock_api.return_value = json.dumps([
        {"type": "table", "bbox": [0.1, 0.2, 0.8, 0.6]},
    ])
    img = Image.new("RGB", (1000, 1000))
    regions = locate_regions(img, str(tmp_path))
    assert len(regions) == 1
    assert regions[0]["type"] == "table"
    import os
    assert os.path.isfile(os.path.join(str(tmp_path), "page_0_downsampled.png"))


@mock.patch("src.locate_regions._call_locate_api")
def test_locate_regions_empty_result(mock_api, tmp_path):
    mock_api.return_value = json.dumps([])
    img = Image.new("RGB", (1000, 1000))
    regions = locate_regions(img, str(tmp_path))
    assert regions == []
