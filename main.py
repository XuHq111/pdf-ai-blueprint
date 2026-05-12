#!/usr/bin/env python3
"""PDF工程图文字识别系统 CLI入口"""

import sys
import argparse
import logging
import os
import re
import glob
import traceback

from src.config import (
    DEFAULT_DPI, DEFAULT_PAGE, DEFAULT_OUTPUT_DIR, GRID_MIN_AREA_RATIO, setup_logging,
)
from src.pdf_to_image import pdf_to_image
from src.segment_regions import segment_regions
from src.crop_images import crop_images
from src.recognize_text import recognize_text
from src.merge_results import merge_results

logger = logging.getLogger(__name__)


def _has_chinese(text: str) -> bool:
    """判断文本是否包含中文字符"""
    return bool(re.search(r'[一-鿿]', text))


def _filter_small_no_chinese(crops: list[dict], texts: list[str]) -> tuple[list[dict], list[str]]:
    """过滤小区域且不包含中文的碎片。"""
    if not crops or GRID_MIN_AREA_RATIO <= 0:
        return crops, texts

    max_area = max((c["bbox"][2] - c["bbox"][0]) * (c["bbox"][3] - c["bbox"][1]) for c in crops)
    min_rel_area = max_area * GRID_MIN_AREA_RATIO

    filtered_crops = []
    filtered_texts = []
    dropped = 0
    for crop, text in zip(crops, texts):
        area = (crop["bbox"][2] - crop["bbox"][0]) * (crop["bbox"][3] - crop["bbox"][1])
        if area < min_rel_area and not _has_chinese(text):
            logger.info("丢弃区域[%d]: 小区域(%dpx < %.0f)且无中文", dropped, area, min_rel_area)
            dropped += 1
            continue
        filtered_crops.append(crop)
        filtered_texts.append(text)

    if dropped:
        logger.info("中文感知过滤: 丢弃 %d 个区域", dropped)
    return filtered_crops, filtered_texts


def process_pdf(pdf_path: str, output_dir: str, dpi: int, page: int) -> int:
    """处理单个PDF，返回识别的区域数（失败返回 -1）"""
    try:
        logger.info("=" * 50)
        logger.info("开始处理: %s (第%d页, %d DPI)", pdf_path, page, dpi)

        # Step 1: PDF → 高清图
        logger.info("--- Step 1/5: PDF转高清图 ---")
        full_img = pdf_to_image(pdf_path, output_dir, page=page, dpi=dpi)

        # Step 2: 网格分割
        logger.info("--- Step 2/5: 网格分割 ---")
        regions = segment_regions(full_img, output_dir)
        if not regions:
            logger.warning("未检测到任何有效区域，输出空结果")
            merge_results([], [], output_dir, page=page)
            return 0
        logger.info("分割出 %d 个区域", len(regions))

        # Step 3: 切割小图
        logger.info("--- Step 3/5: 切割图片 ---")
        crops = crop_images(full_img, regions, output_dir)

        # Step 4: 识别文字
        logger.info("--- Step 4/5: 识别文字 ---")
        texts = []
        for i, crop in enumerate(crops):
            logger.info("识别区域[%d/%d] ...", i + 1, len(crops))
            text = recognize_text(crop["image"])
            texts.append(text)

        # 后处理：过滤小区域且不含中文的碎片
        crops, texts = _filter_small_no_chinese(crops, texts)

        # Step 5: 汇总输出
        logger.info("--- Step 5/5: 汇总输出 ---")
        result = merge_results(crops, texts, output_dir, page=page)

        logger.info("处理完成！共识别 %d 个区域，结果见 %s/result.json", len(result["areas"]), output_dir)
        return len(result["areas"])

    except Exception as e:
        logger.error("处理失败: %s", e)
        logger.debug(traceback.format_exc())
        return -1


def main():
    parser = argparse.ArgumentParser(
        description="PDF工程图文字识别系统 - 从PDF图纸中提取元器件名称和文字信息",
    )
    parser.add_argument("input", help="输入PDF文件路径（单文件模式）或目录路径（--batch 模式）")
    parser.add_argument(
        "--page", type=int, default=DEFAULT_PAGE,
        help=f"要处理的页码（0-based），默认{DEFAULT_PAGE}",
    )
    parser.add_argument(
        "--dpi", type=int, default=DEFAULT_DPI,
        help=f"渲染分辨率，默认{DEFAULT_DPI}",
    )
    parser.add_argument(
        "--output-dir", default=DEFAULT_OUTPUT_DIR,
        help=f"输出根目录，默认{DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--batch", action="store_true",
        help="批量模式：input 为目录路径，处理目录下所有PDF",
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="启用DEBUG级别日志",
    )

    args = parser.parse_args()
    setup_logging(level=logging.DEBUG if args.debug else logging.INFO)

    if args.batch:
        # 批量模式
        pdf_dir = args.input
        if not os.path.isdir(pdf_dir):
            logger.error("批量模式需要传入目录路径: %s", pdf_dir)
            sys.exit(1)

        pdf_files = sorted(glob.glob(os.path.join(pdf_dir, "*.pdf")))
        if not pdf_files:
            logger.error("目录中没有PDF文件: %s", pdf_dir)
            sys.exit(1)

        logger.info("批量处理 %d 个PDF文件", len(pdf_files))
        success_count = 0
        fail_count = 0

        for pdf_path in pdf_files:
            # 每个PDF输出到独立子目录
            basename = os.path.splitext(os.path.basename(pdf_path))[0]
            pdf_output_dir = os.path.join(args.output_dir, basename)
            os.makedirs(pdf_output_dir, exist_ok=True)

            result = process_pdf(pdf_path, pdf_output_dir, dpi=args.dpi, page=args.page)
            if result >= 0:
                success_count += 1
            else:
                fail_count += 1

        logger.info("=" * 50)
        logger.info("批量处理完成: 成功 %d, 失败 %d, 总计 %d", success_count, fail_count, len(pdf_files))
        sys.exit(0 if fail_count == 0 else 1)

    else:
        # 单文件模式
        result = process_pdf(args.input, args.output_dir, dpi=args.dpi, page=args.page)
        if result < 0:
            sys.exit(1)


if __name__ == "__main__":
    main()
