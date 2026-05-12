import os
import re
import json
import math
import logging

from PIL import Image

from .config import (
    MODEL_NAME, MAX_PIXELS, get_client,
    SYSTEM_PROMPT_LOCATE, USER_PROMPT_LOCATE,
)
from .api_utils import retry, pil_to_data_url

logger = logging.getLogger(__name__)


def downsample(img: Image.Image, max_pixels: int = MAX_PIXELS) -> tuple[Image.Image, float]:
    """等比降采样至不超过max_pixels像素，返回(降采样图, 缩放因子)"""
    w, h = img.size
    if w * h <= max_pixels:
        return img.copy(), 1.0
    scale = math.sqrt(max_pixels / (w * h))
    new_w, new_h = int(w * scale), int(h * scale)
    logger.info("降采样: %dx%d -> %dx%d (scale=%.4f)", w, h, new_w, new_h, scale)
    return img.resize((new_w, new_h), Image.LANCZOS), scale


@retry()
def _call_locate_api(image_data_url: str) -> str:
    """调用大模型定位API（stream=True, JSON mode）"""
    client = get_client()
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_LOCATE},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": image_data_url}},
                {"type": "text", "text": USER_PROMPT_LOCATE},
            ]},
        ],
        modalities=["text"],
        stream=True,
        response_format={"type": "json_object"},
    )
    # 收集流式输出
    chunks = []
    for chunk in response:
        if chunk.choices:
            delta = chunk.choices[0].delta
            if delta.content:
                chunks.append(delta.content)
    return "".join(chunks)


def _clean_json(text: str) -> str:
    """去除Markdown代码块包裹，提取纯JSON"""
    text = text.strip()
    m = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    return text


def _parse_regions(content: str, ref_width: int = 0, ref_height: int = 0) -> list[dict]:
    """解析API返回的JSON为区域列表，校验格式并归一化坐标。

    Args:
        content: API返回的JSON字符串
        ref_width: 降采样图宽度（用于像素坐标→归一化的转换）
        ref_height: 降采样图高度
    """
    try:
        regions = json.loads(content)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"定位API返回内容无法解析为JSON: {e}\n原始内容(前200字符): {content[:200]}"
        ) from e

    if not isinstance(regions, list):
        if isinstance(regions, dict):
            for v in regions.values():
                if isinstance(v, list):
                    regions = v
                    break

    validated = []
    for i, r in enumerate(regions):
        if not isinstance(r, dict):
            logger.warning("跳过区域[%d]: 不是有效的字典类型", i)
            continue
        if "type" not in r or "bbox" not in r:
            logger.warning("跳过区域[%d]: 缺少type或bbox字段", i)
            continue
        bbox = r["bbox"]
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            logger.warning("跳过区域[%d]: bbox格式无效 (需要4个值，实际%d个)", i, len(bbox) if isinstance(bbox, (list, tuple)) else 0)
            continue
        coords = [float(x) for x in bbox]

        # 自动检测：如果坐标值明显>1.0，说明模型返回的是像素坐标，需要归一化
        if ref_width > 0 and ref_height > 0:
            if any(abs(c) > 2.0 for c in coords):
                coords = [
                    coords[0] / ref_width,
                    coords[1] / ref_height,
                    coords[2] / ref_width,
                    coords[3] / ref_height,
                ]
                logger.debug("区域[%d]: 像素坐标→归一化 [%.3f,%.3f,%.3f,%.3f]", i, *coords)

        # 校验归一化坐标范围（容差±0.05）
        for c in coords:
            if c < -0.05 or c > 1.05:
                logger.warning("区域[%d] bbox坐标%.4f超出预期范围[0,1]", i, c)
        validated.append({"type": r["type"], "bbox": coords})

    return validated


def locate_regions(image: Image.Image, output_dir: str) -> list[dict]:
    """定位图片中的文字区域，返回归一化坐标列表。"""
    os.makedirs(output_dir, exist_ok=True)

    downsampled, _scale = downsample(image)
    ds_w, ds_h = downsampled.size
    output_path = os.path.join(output_dir, "page_0_downsampled.png")
    downsampled.save(output_path, "PNG")
    logger.info("降采样图已保存: %s (%dx%d)", output_path, ds_w, ds_h)

    image_data_url = pil_to_data_url(downsampled)
    raw_content = _call_locate_api(image_data_url)
    logger.debug("定位API原始返回: %s", raw_content[:500])

    cleaned = _clean_json(raw_content)
    regions = _parse_regions(cleaned, ref_width=ds_w, ref_height=ds_h)

    if not regions:
        logger.warning("定位完成但未识别到任何文字区域，请检查输入图纸或模型返回")
    else:
        logger.info("定位完成，识别到%d个区域", len(regions))
    return regions
