import os
import re
import json
import math
import logging

import dashscope
from PIL import Image

from .config import (
    MODEL_NAME, MAX_PIXELS,
    SYSTEM_PROMPT_LOCATE, USER_PROMPT_LOCATE,
)
from .api_utils import retry, pil_to_base64

logger = logging.getLogger(__name__)


def downsample(img: Image.Image, max_pixels: int = MAX_PIXELS):
    """等比降采样至不超过max_pixels像素，返回(降采样图, 缩放因子)"""
    w, h = img.size
    if w * h <= max_pixels:
        return img.copy(), 1.0
    scale = math.sqrt(max_pixels / (w * h))
    new_w, new_h = int(w * scale), int(h * scale)
    logger.info("降采样: %dx%d -> %dx%d (scale=%.4f)", w, h, new_w, new_h, scale)
    return img.resize((new_w, new_h), Image.LANCZOS), scale


@retry()
def _call_locate_api(image_base64: str):
    """调用大模型定位API（JSON mode）"""
    response = dashscope.MultiModalConversation.call(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_LOCATE},
            {"role": "user", "content": [
                {"image": image_base64},
                {"text": USER_PROMPT_LOCATE},
            ]},
        ],
        response_format={"type": "json_object"},
    )
    if response.status_code != 200:
        raise RuntimeError(
            f"定位API返回错误 status={response.status_code}: {response.message}"
        )
    return response.output.choices[0].message.content


def _clean_json(text: str) -> str:
    """去除Markdown代码块包裹，提取纯JSON"""
    text = text.strip()
    # 去除 ```json ... ``` 包裹
    m = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    return text


def _parse_regions(content: str) -> list[dict]:
    """解析API返回的JSON为区域列表，校验格式"""
    regions = json.loads(content)
    if not isinstance(regions, list):
        # 有时模型可能返回 {"areas": [...]} 或其他包裹
        if isinstance(regions, dict):
            for v in regions.values():
                if isinstance(v, list):
                    regions = v
                    break
    validated = []
    for r in regions:
        if not isinstance(r, dict):
            continue
        if "type" not in r or "bbox" not in r:
            continue
        bbox = r["bbox"]
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        validated.append({"type": r["type"], "bbox": [float(x) for x in bbox]})
    return validated


def locate_regions(image: Image.Image, output_dir: str) -> list[dict]:
    """定位图片中的文字区域，返回归一化坐标列表。

    Args:
        image: 原始高清PIL.Image
        output_dir: 输出目录（降采样图保存于此）

    Returns:
        List[dict]: [{"type": "table", "bbox": [x1,y1,x2,y2]}, ...]
                    坐标为归一化值 0~1
    """
    os.makedirs(output_dir, exist_ok=True)

    # 降采样
    downsampled, _scale = downsample(image)
    output_path = os.path.join(output_dir, "page_0_downsampled.png")
    downsampled.save(output_path, "PNG")
    logger.info("降采样图已保存: %s", output_path)

    # API调用
    image_b64 = pil_to_base64(downsampled)
    raw_content = _call_locate_api(image_b64)
    logger.debug("定位API原始返回: %s", raw_content[:500])

    cleaned = _clean_json(raw_content)
    regions = _parse_regions(cleaned)
    logger.info("定位完成，识别到%d个区域", len(regions))
    return regions
