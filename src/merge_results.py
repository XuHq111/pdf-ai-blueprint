import os
import json
import logging

logger = logging.getLogger(__name__)


def _parse_rows(raw_text: str) -> list:
    """根据是否含\t判断表格/文本，返回对应的rows结构。

    - 含\t → 二维数组 [[cell, cell], ...]
    - 不含\t → 一维数组 [line1, line2, ...]
    """
    lines = raw_text.strip().split("\n")
    lines = [l for l in lines if l.strip() != ""]  # 跳过纯空行

    if not lines:
        return []

    has_tabs = any("\t" in line for line in lines)

    if has_tabs:
        rows = []
        for line in lines:
            cells = line.split("\t")
            cells = [c.strip() for c in cells]
            rows.append(cells)
        return rows
    else:
        return lines


def merge_results(
    regions: list[dict],
    texts: list[str],
    output_dir: str,
    page: int = 0,
) -> dict:
    """汇总定位和识别结果为统一JSON结构并保存。

    Args:
        regions: crop_images返回的区域列表，含 type / bbox（绝对像素）/ image
        texts: recognize_text返回的识别文本列表
        output_dir: 输出目录
        page: 页码，默认0

    Returns:
        dict: 最终JSON结构 {"page": 0, "areas": [...]}
    """
    os.makedirs(output_dir, exist_ok=True)

    areas = []
    for region, text in zip(regions, texts):
        rows = _parse_rows(text)
        areas.append({
            "type": region["type"],
            "bbox": region["bbox"],
            "content": {"rows": rows},
        })

    result = {"page": page, "areas": areas}

    output_path = os.path.join(output_dir, "result.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    logger.info("结果已保存: %s (%d个区域)", output_path, len(areas))

    for area in areas:
        logger.info(
            "[%s] bbox=%s rows=%d",
            area["type"], area["bbox"], len(area["content"]["rows"]),
        )

    return result
