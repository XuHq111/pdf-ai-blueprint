import os
import logging

from PIL import Image

from .config import CROP_PADDING

logger = logging.getLogger(__name__)


def crop_images(
    image: Image.Image,
    regions: list[dict],
    output_dir: str,
    padding: int = CROP_PADDING,
) -> list[dict]:
    """根据归一化坐标裁剪原图，保存小图并返回带绝对坐标的结果。

    Args:
        image: 原始高清PIL.Image
        regions: locate_regions返回的归一化坐标列表
        output_dir: 输出目录
        padding: 裁剪外扩像素数，默认20

    Returns:
        List[dict]: [{"type": "table", "bbox": [x1,y1,x2,y2], "image": PIL.Image}, ...]
                    其中bbox已转为原图绝对像素坐标
    """
    os.makedirs(output_dir, exist_ok=True)
    orig_w, orig_h = image.size
    results = []

    for i, region in enumerate(regions):
        x1, y1, x2, y2 = region["bbox"]

        # 归一化 → 绝对像素
        x1_abs = int(x1 * orig_w)
        y1_abs = int(y1 * orig_h)
        x2_abs = int(x2 * orig_w)
        y2_abs = int(y2 * orig_h)

        # 外扩padding，限制在图片边界内
        x1_crop = max(0, x1_abs - padding)
        y1_crop = max(0, y1_abs - padding)
        x2_crop = min(orig_w, x2_abs + padding)
        y2_crop = min(orig_h, y2_abs + padding)

        cropped = image.crop((x1_crop, y1_crop, x2_crop, y2_crop))

        # 保存小图
        region_type = region["type"]
        filename = f"crop_{i:03d}_{region_type}.png"
        filepath = os.path.join(output_dir, filename)
        cropped.save(filepath, "PNG")

        logger.info(
            "裁剪区域[%d] %s: bbox_norm=%s -> abs(%d,%d,%d,%d) +%dpx padding -> %s",
            i, region_type, region["bbox"],
            x1_abs, y1_abs, x2_abs, y2_abs, padding, filename,
        )

        results.append({
            "type": region_type,
            "bbox": [x1_abs, y1_abs, x2_abs, y2_abs],
            "image": cropped,
        })

    return results
