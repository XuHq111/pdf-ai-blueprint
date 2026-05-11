import os
from PIL import Image

from src.crop_images import crop_images


def test_crop_images_basic(tmp_path):
    img = Image.new("RGB", (1000, 1000), color="white")
    regions = [
        {"type": "table", "bbox": [0.1, 0.1, 0.5, 0.5]},
        {"type": "text_region", "bbox": [0.05, 0.05, 0.3, 0.1]},
    ]
    results = crop_images(img, regions, str(tmp_path), padding=0)

    assert len(results) == 2
    assert results[0]["type"] == "table"
    assert results[0]["bbox"] == [100, 100, 500, 500]
    assert results[0]["image"].size == (400, 400)

    assert results[1]["type"] == "text_region"
    assert results[1]["bbox"] == [50, 50, 300, 100]

    # 验证文件保存
    assert os.path.isfile(os.path.join(str(tmp_path), "crop_000_table.png"))
    assert os.path.isfile(os.path.join(str(tmp_path), "crop_001_text_region.png"))


def test_crop_images_with_padding(tmp_path):
    img = Image.new("RGB", (1000, 1000))
    regions = [{"type": "text_region", "bbox": [0.1, 0.1, 0.2, 0.2]}]
    results = crop_images(img, regions, str(tmp_path), padding=20)

    # 原bbox: (100,100)-(200,200), padding后: (80,80)-(220,220)
    assert results[0]["bbox"] == [100, 100, 200, 200]
    assert results[0]["image"].size == (140, 140)


def test_crop_images_padding_clamped_to_bounds(tmp_path):
    img = Image.new("RGB", (100, 100))
    regions = [{"type": "connector", "bbox": [0.0, 0.0, 0.2, 0.2]}]
    results = crop_images(img, regions, str(tmp_path), padding=20)
    # padding不应超出图片边界
    assert results[0]["image"].size[0] <= 100
    assert results[0]["image"].size[1] <= 100
