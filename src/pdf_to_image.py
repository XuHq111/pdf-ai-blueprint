import os
import logging

import fitz  # PyMuPDF
from PIL import Image

from .config import DEFAULT_DPI

logger = logging.getLogger(__name__)


def pdf_to_image(pdf_path: str, output_dir: str, page: int = 0, dpi: int = DEFAULT_DPI):
    """将PDF单页渲染为高清PNG，返回PIL.Image对象，同时保存到output_dir。

    Args:
        pdf_path: PDF文件路径
        output_dir: 输出目录
        page: 页码（0-based），默认0
        dpi: 渲染分辨率，默认300

    Returns:
        PIL.Image.Image: RGB模式的高清渲染图

    Raises:
        FileNotFoundError: PDF文件不存在
        ValueError: 页码超出范围或DPI无效
    """
    if dpi <= 0:
        raise ValueError(f"DPI必须为正数，当前值为{dpi}")

    if not os.path.isfile(pdf_path):
        raise FileNotFoundError(f"PDF文件不存在: {pdf_path}")

    os.makedirs(output_dir, exist_ok=True)

    doc = fitz.open(pdf_path)
    try:
        if page < 0 or page >= len(doc):
            raise ValueError(f"页码 {page} 超出范围（共{len(doc)}页）")

        page_obj = doc[page]
        matrix = fitz.Matrix(dpi / 72, dpi / 72)
        pix = page_obj.get_pixmap(matrix=matrix)
    finally:
        doc.close()

    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

    output_path = os.path.join(output_dir, f"page_{page}_full.png")
    img.save(output_path, "PNG")
    logger.info("PDF第%d页渲染完成: %dx%d -> %s", page, pix.width, pix.height, output_path)

    return img
