#!/usr/bin/env python3
"""PDF工程图文字识别系统 CLI入口"""

import sys
import argparse
import logging

from src.config import (
    DEFAULT_DPI, DEFAULT_PAGE, DEFAULT_OUTPUT_DIR, setup_logging,
)
from src.pdf_to_image import pdf_to_image
from src.segment_regions import segment_regions
from src.crop_images import crop_images
from src.recognize_text import recognize_text
from src.merge_results import merge_results

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="PDF工程图文字识别系统 - 从PDF图纸中提取元器件名称和文字信息",
    )
    parser.add_argument("input", help="输入PDF文件路径")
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
        help=f"输出目录，默认{DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="启用DEBUG级别日志",
    )

    args = parser.parse_args()

    setup_logging(level=logging.DEBUG if args.debug else logging.INFO)

    try:
        logger.info("=" * 50)
        logger.info("开始处理: %s (第%d页, %d DPI)", args.input, args.page, args.dpi)

        # Step 1: PDF → 高清图
        logger.info("--- Step 1/5: PDF转高清图 ---")
        full_img = pdf_to_image(args.input, args.output_dir, page=args.page, dpi=args.dpi)

        # Step 2: 网格分割
        logger.info("--- Step 2/5: 网格分割 ---")
        regions = segment_regions(full_img, args.output_dir)
        if not regions:
            logger.warning("未检测到任何有效区域，输出空结果")
            merge_results([], [], args.output_dir, page=args.page)
            return 0
        logger.info("分割出 %d 个区域", len(regions))

        # Step 3: 切割小图
        logger.info("--- Step 3/5: 切割图片 ---")
        crops = crop_images(full_img, regions, args.output_dir)

        # Step 4: 识别文字
        logger.info("--- Step 4/5: 识别文字 ---")
        texts = []
        for i, crop in enumerate(crops):
            logger.info("识别区域[%d/%d] %s ...", i + 1, len(crops), crop["type"])
            text = recognize_text(crop["image"])
            texts.append(text)

        # Step 5: 汇总输出
        logger.info("--- Step 5/5: 汇总输出 ---")
        result = merge_results(crops, texts, args.output_dir, page=args.page)

        logger.info("=" * 50)
        logger.info(
            "处理完成！共识别 %d 个区域，结果见 %s/result.json",
            len(result["areas"]), args.output_dir,
        )

    except FileNotFoundError as e:
        logger.error("文件错误: %s", e)
        sys.exit(1)
    except ValueError as e:
        logger.error("参数错误: %s", e)
        sys.exit(1)
    except RuntimeError as e:
        logger.error("运行错误: %s", e)
        sys.exit(1)
    except Exception as e:
        logger.exception("未预期的错误: %s", e)
        sys.exit(1)

    return 0


if __name__ == "__main__":
    main()
