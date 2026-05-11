import os
import tempfile
import pytest
from PIL import Image

from src.pdf_to_image import pdf_to_image


@pytest.fixture
def sample_pdf():
    """用PyMuPDF生成一个简单测试PDF"""
    import fitz
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)  # A4
    page.insert_text((50, 50), "Test PDF", fontsize=12)
    f = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    f.close()  # Windows下必须先关闭文件句柄，否则doc.save()无法写入
    doc.save(f.name)
    doc.close()
    yield f.name
    os.unlink(f.name)


def test_pdf_to_image_returns_rgb_image(sample_pdf, tmp_path):
    img = pdf_to_image(sample_pdf, str(tmp_path), page=0, dpi=72)
    assert isinstance(img, Image.Image)
    assert img.mode == "RGB"


def test_pdf_to_image_saves_file(sample_pdf, tmp_path):
    pdf_to_image(sample_pdf, str(tmp_path), page=0, dpi=72)
    assert os.path.isfile(os.path.join(str(tmp_path), "page_0_full.png"))


def test_pdf_to_image_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        pdf_to_image("nonexistent.pdf", str(tmp_path))


def test_pdf_to_image_page_out_of_range(sample_pdf, tmp_path):
    with pytest.raises(ValueError):
        pdf_to_image(sample_pdf, str(tmp_path), page=999)


def test_pdf_to_image_negative_page(sample_pdf, tmp_path):
    with pytest.raises(ValueError):
        pdf_to_image(sample_pdf, str(tmp_path), page=-1)


def test_pdf_to_image_invalid_dpi(sample_pdf, tmp_path):
    with pytest.raises(ValueError):
        pdf_to_image(sample_pdf, str(tmp_path), dpi=0)


def test_pdf_to_image_negative_dpi(sample_pdf, tmp_path):
    with pytest.raises(ValueError):
        pdf_to_image(sample_pdf, str(tmp_path), dpi=-300)
