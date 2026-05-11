import os
import json
from unittest import mock

from src.pdf_to_image import pdf_to_image
from src.locate_regions import locate_regions
from src.crop_images import crop_images
from src.recognize_text import recognize_text
from src.merge_results import merge_results


@mock.patch("src.locate_regions._call_locate_api")
@mock.patch("src.recognize_text._call_recognize_api")
def test_full_pipeline(mock_recognize, mock_locate, tmp_path):
    """端到端管道测试（mock API调用）"""
    # 准备测试PDF
    import fitz
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((50, 50), "电阻 R1 10K", fontsize=12)
    page.insert_text((50, 100), "电容 C2 100uF", fontsize=12)
    pdf_path = os.path.join(str(tmp_path), "test.pdf")
    doc.save(pdf_path)
    doc.close()

    # Mock API返回
    mock_locate.return_value = json.dumps([
        {"type": "text_region", "bbox": [0.05, 0.04, 0.5, 0.15]},
    ])
    mock_recognize.return_value = "电阻 R1 10K\n电容 C2 100uF"

    # 执行管道
    full_img = pdf_to_image(pdf_path, str(tmp_path), page=0, dpi=72)
    regions = locate_regions(full_img, str(tmp_path))
    crops = crop_images(full_img, regions, str(tmp_path))
    texts = [recognize_text(c["image"]) for c in crops]
    result = merge_results(crops, texts, str(tmp_path), page=0)

    # 验证
    assert result["page"] == 0
    assert len(result["areas"]) == 1
    assert result["areas"][0]["type"] == "text_region"
    assert "电阻 R1 10K" in result["areas"][0]["content"]["rows"]

    # 验证中间产物
    assert os.path.isfile(os.path.join(str(tmp_path), "page_0_full.png"))
    assert os.path.isfile(os.path.join(str(tmp_path), "page_0_downsampled.png"))
    assert os.path.isfile(os.path.join(str(tmp_path), "result.json"))


@mock.patch("src.locate_regions._call_locate_api")
@mock.patch("src.recognize_text._call_recognize_api")
def test_full_pipeline_with_table(mock_recognize, mock_locate, tmp_path):
    """端到端测试：含表格"""
    import fitz
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), "表格", fontsize=12)
    pdf_path = os.path.join(str(tmp_path), "test_table.pdf")
    doc.save(pdf_path)
    doc.close()

    mock_locate.return_value = json.dumps([
        {"type": "table", "bbox": [0.05, 0.05, 0.5, 0.3]},
    ])
    mock_recognize.return_value = "元件\t型号\t数量\n电阻\t10K\t5"

    full_img = pdf_to_image(pdf_path, str(tmp_path), page=0, dpi=72)
    regions = locate_regions(full_img, str(tmp_path))
    crops = crop_images(full_img, regions, str(tmp_path))
    texts = [recognize_text(c["image"]) for c in crops]
    result = merge_results(crops, texts, str(tmp_path))

    rows = result["areas"][0]["content"]["rows"]
    assert isinstance(rows[0], list)
    assert len(rows) == 2
    assert rows[0] == ["元件", "型号", "数量"]
