# PDF Agent MVP 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建PDF工程图文字识别MVP的完整管道：PDF → 高清图 → 定位 → 切割 → 识别 → JSON输出

**Architecture:** 5模块管道式架构，`main.py` 只做编排。每个模块独立文件，通过 `PIL.Image` 和 `dict` 传递数据。API调用通过 DashScope `MultiModalConversation.call()`。

**Tech Stack:** Python 3.10+, PyMuPDF, Pillow, numpy, dashscope SDK, argparse, logging, json, pytest

---

### Task 1: 项目基础设施 — config.py + requirements.txt

**Files:**
- Create: `src/__init__.py`
- Create: `src/config.py`
- Create: `requirements.txt`

- [ ] **Step 1: 创建 `src/__init__.py`（空文件）**

- [ ] **Step 2: 创建 `requirements.txt`**

```text
PyMuPDF>=1.23.0
Pillow>=10.0.0
numpy>=1.24.0
dashscope>=1.17.0
```

- [ ] **Step 3: 创建 `src/config.py`**

```python
import os
import logging

MODEL_NAME = "qwen3.5-omni-plus"
MAX_PIXELS = 4_000_000
CROP_PADDING = 20
DEFAULT_DPI = 300
DEFAULT_PAGE = 0
DEFAULT_OUTPUT_DIR = "./out"
RETRY_COUNT = 3
RETRY_BASE_DELAY = 1  # seconds, exponential backoff: 1, 2, 4

SYSTEM_PROMPT_LOCATE = (
    "你是一个专业的工程图纸分析助手。你的任务是识别PDF工程线束图中的文字区域，"
    "并输出其边界框坐标。输出必须是一个严格的JSON数组，每个元素包含：\n"
    '- "type": 区域类型，可取 "table"（表格）、"block_diagram"（框图）、'
    '"text_region"（纯文本段落）、"connector"（插接器或端子区域）\n'
    '- "bbox": 归一化坐标 [x_min, y_min, x_max, y_max]，取值范围 0~1，'
    "基于输入图像尺寸\n\n"
    "不要输出任何其他文字。不要遗漏任何包含文字或数字的区域。"
    "如果某区域只有线条或空白，不要标注。"
)

USER_PROMPT_LOCATE = (
    "请分析这张工程线束图，找出所有包含文字、数字、符号的区域"
    "（包括表格单元格、框图标签、连接器编号等）。忽略纯电路连线。"
    "输出格式：JSON 数组，每个元素包含 \"type\" 和 \"bbox\"（归一化坐标）。例如：\n"
    '[{"type": "table", "bbox": [0.1,0.2,0.8,0.6]}, ...]'
)

SYSTEM_PROMPT_RECOGNIZE = (
    "你是一个高精度文字识别助手。你的任务是从输入图片中提取所有可见文本，"
    "并按视觉阅读顺序（从上到下、从左到右）输出。\n\n"
    "输出规则：\n"
    "1. 如果图片是普通文本、段落或框图，每行文字直接换行输出，不要添加额外格式。\n"
    '2. 如果图片是表格，请以"制表符（\\t）"分隔同一行的各个单元格，每行末尾换行。\n'
    "3. 不要输出任何解释、描述、坐标或标记。\n"
    "4. 如果图片中没有文字，输出空行。\n"
    "5. 保持原始文字顺序，不要重新排序或合并。\n"
    "6. 识别中英文、数字、特殊符号（如 -、/、*等）。"
)

USER_PROMPT_RECOGNIZE = (
    "请输出图片中的所有文字。如果图片是表格，使用制表符分隔单元格；"
    "如果是普通文字，每行直接换行。不要输出任何额外信息。"
)

def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
```

- [ ] **Step 4: 验证 config 可导入**

```bash
python -c "from src.config import MODEL_NAME; print(MODEL_NAME)"
```
Expected: `qwen3.5-omni-plus`

- [ ] **Step 5: Commit**

```bash
git add src/__init__.py src/config.py requirements.txt
git commit -m "feat: add project config, dependencies, and prompt constants"
```

---

### Task 2: pdf_to_image 模块

**Files:**
- Create: `src/pdf_to_image.py`
- Create: `tests/test_pdf_to_image.py`

- [ ] **Step 1: 创建 `src/pdf_to_image.py`**

```python
import os
import logging

import fitz  # PyMuPDF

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
        ValueError: 页码超出范围
        RuntimeError: PDF损坏或无法渲染
    """
    from PIL import Image

    if not os.path.isfile(pdf_path):
        raise FileNotFoundError(f"PDF文件不存在: {pdf_path}")

    os.makedirs(output_dir, exist_ok=True)

    doc = fitz.open(pdf_path)
    if page < 0 or page >= len(doc):
        doc.close()
        raise ValueError(f"页码 {page} 超出范围（共{len(doc)}页）")

    page_obj = doc[page]
    matrix = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page_obj.get_pixmap(matrix=matrix)
    doc.close()

    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

    output_path = os.path.join(output_dir, f"page_{page}_full.png")
    img.save(output_path, "PNG")
    logger.info("PDF第%d页渲染完成: %dx%d -> %s", page, pix.width, pix.height, output_path)

    return img
```

- [ ] **Step 2: 创建 `tests/test_pdf_to_image.py`**

```python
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
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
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
```

- [ ] **Step 3: 运行测试验证**

```bash
python -m pytest tests/test_pdf_to_image.py -v
```
Expected: 4 tests pass

- [ ] **Step 4: Commit**

```bash
git add src/pdf_to_image.py tests/test_pdf_to_image.py
git commit -m "feat: add pdf_to_image module with PyMuPDF rendering"
```

---

### Task 3: API 重试工具函数

**Files:**
- Create: `src/api_utils.py`
- Create: `tests/test_api_utils.py`

- [ ] **Step 1: 创建 `src/api_utils.py`**

```python
import time
import logging
import base64
from io import BytesIO
from functools import wraps

from PIL import Image

from .config import RETRY_COUNT, RETRY_BASE_DELAY

logger = logging.getLogger(__name__)


def retry(max_retries: int = RETRY_COUNT, base_delay: float = RETRY_BASE_DELAY):
    """API调用重试装饰器，指数退避：delay * 2^attempt"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_error = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_error = e
                    if attempt < max_retries:
                        delay = base_delay * (2 ** attempt)
                        logger.warning(
                            "API调用失败 (第%d/%d次): %s，%d秒后重试",
                            attempt + 1, max_retries, e, delay,
                        )
                        time.sleep(delay)
            logger.error("API调用重试%d次后仍失败: %s", max_retries, last_error)
            raise last_error
        return wrapper
    return decorator


def pil_to_base64(img: Image.Image, format: str = "PNG") -> str:
    """将PIL.Image编码为base64字符串"""
    buf = BytesIO()
    img.save(buf, format=format)
    return base64.b64encode(buf.getvalue()).decode("utf-8")
```

- [ ] **Step 2: 创建 `tests/test_api_utils.py`**

```python
import pytest
from PIL import Image

from src.api_utils import retry, pil_to_base64


def test_retry_success_first_try():
    call_count = [0]

    @retry(max_retries=2, base_delay=0.01)
    def fake_api():
        call_count[0] += 1
        return "success"

    result = fake_api()
    assert result == "success"
    assert call_count[0] == 1


def test_retry_success_after_failures():
    call_count = [0]

    @retry(max_retries=2, base_delay=0.01)
    def fake_api():
        call_count[0] += 1
        if call_count[0] < 3:
            raise ValueError("temporary error")
        return "success"

    result = fake_api()
    assert result == "success"
    assert call_count[0] == 3


def test_retry_exhausted():
    @retry(max_retries=2, base_delay=0.01)
    def fake_api():
        raise RuntimeError("persistent error")

    with pytest.raises(RuntimeError, match="persistent error"):
        fake_api()


def test_pil_to_base64():
    img = Image.new("RGB", (10, 10), color="red")
    b64 = pil_to_base64(img)
    assert isinstance(b64, str)
    assert len(b64) > 0
```

- [ ] **Step 3: 运行测试验证**

```bash
python -m pytest tests/test_api_utils.py -v
```
Expected: 4 tests pass

- [ ] **Step 4: Commit**

```bash
git add src/api_utils.py tests/test_api_utils.py
git commit -m "feat: add API retry decorator and image-to-base64 helper"
```

---

### Task 4: locate_regions 模块

**Files:**
- Create: `src/locate_regions.py`
- Create: `tests/test_locate_regions.py`

- [ ] **Step 1: 创建 `src/locate_regions.py`**

```python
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
```

- [ ] **Step 2: 创建 `tests/test_locate_regions.py`**

```python
import json
import pytest
from unittest import mock
from PIL import Image

from src.locate_regions import downsample, _clean_json, _parse_regions, locate_regions


def test_downsample_small_image_no_change():
    img = Image.new("RGB", (100, 100))
    result, scale = downsample(img, max_pixels=4_000_000)
    assert result.size == (100, 100)
    assert scale == 1.0


def test_downsample_large_image():
    img = Image.new("RGB", (4000, 2000))  # 8MP
    result, scale = downsample(img, max_pixels=4_000_000)
    w, h = result.size
    assert w * h <= 4_000_000
    assert scale < 1.0
    # 保持宽高比
    assert abs(w / h - 2.0) < 0.05


def test_clean_json_no_markdown():
    assert _clean_json('[{"type": "table"}]') == '[{"type": "table"}]'


def test_clean_json_with_markdown():
    raw = '```json\n[{"type": "table"}]\n```'
    assert _clean_json(raw) == '[{"type": "table"}]'


def test_parse_regions_valid():
    content = json.dumps([
        {"type": "table", "bbox": [0.1, 0.2, 0.8, 0.6]},
        {"type": "text_region", "bbox": [0.05, 0.05, 0.3, 0.1]},
    ])
    regions = _parse_regions(content)
    assert len(regions) == 2
    assert regions[0]["type"] == "table"
    assert regions[0]["bbox"] == [0.1, 0.2, 0.8, 0.6]


def test_parse_regions_skips_invalid():
    content = json.dumps([
        {"type": "table", "bbox": [0.1, 0.2, 0.8, 0.6]},
        {"no_type": True},
        {"type": "text", "bbox": [0, 0]},  # 只有3个值
    ])
    regions = _parse_regions(content)
    assert len(regions) == 1


@mock.patch("src.locate_regions._call_locate_api")
def test_locate_regions_integration(mock_api, tmp_path):
    mock_api.return_value = json.dumps([
        {"type": "table", "bbox": [0.1, 0.2, 0.8, 0.6]},
    ])
    img = Image.new("RGB", (1000, 1000))
    regions = locate_regions(img, str(tmp_path))
    assert len(regions) == 1
    assert regions[0]["type"] == "table"
    # 验证降采样图已保存
    import os
    assert os.path.isfile(os.path.join(str(tmp_path), "page_0_downsampled.png"))
```

- [ ] **Step 3: 运行测试验证**

```bash
python -m pytest tests/test_locate_regions.py -v
```
Expected: 7 tests pass

- [ ] **Step 4: Commit**

```bash
git add src/locate_regions.py tests/test_locate_regions.py
git commit -m "feat: add locate_regions module with downsampling and API call"
```

---

### Task 5: crop_images 模块

**Files:**
- Create: `src/crop_images.py`
- Create: `tests/test_crop_images.py`

- [ ] **Step 1: 创建 `src/crop_images.py`**

```python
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
```

- [ ] **Step 2: 创建 `tests/test_crop_images.py`**

```python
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
```

- [ ] **Step 3: 运行测试验证**

```bash
python -m pytest tests/test_crop_images.py -v
```
Expected: 3 tests pass

- [ ] **Step 4: Commit**

```bash
git add src/crop_images.py tests/test_crop_images.py
git commit -m "feat: add crop_images module with coordinate mapping"
```

---

### Task 6: recognize_text 模块

**Files:**
- Create: `src/recognize_text.py`
- Create: `tests/test_recognize_text.py`

- [ ] **Step 1: 创建 `src/recognize_text.py`**

```python
import logging

import dashscope
from PIL import Image

from .config import MODEL_NAME, SYSTEM_PROMPT_RECOGNIZE, USER_PROMPT_RECOGNIZE
from .api_utils import retry, pil_to_base64

logger = logging.getLogger(__name__)


@retry()
def _call_recognize_api(image_base64: str) -> str:
    """调用大模型识别API（纯文本模式，temperature=0）"""
    response = dashscope.MultiModalConversation.call(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_RECOGNIZE},
            {"role": "user", "content": [
                {"image": image_base64},
                {"text": USER_PROMPT_RECOGNIZE},
            ]},
        ],
        temperature=0.0,
    )
    if response.status_code != 200:
        raise RuntimeError(
            f"识别API返回错误 status={response.status_code}: {response.message}"
        )
    content = response.output.choices[0].message.content
    return content


def recognize_text(image: Image.Image) -> str:
    """识别图片中的文字。

    Args:
        image: 裁剪后的小图（PIL.Image）

    Returns:
        str: 模型原始输出文本，表格以\\t分隔单元格，普通文本每行换行
    """
    image_b64 = pil_to_base64(image)
    content = _call_recognize_api(image_b64)
    logger.debug("识别API返回 (%d chars): %s", len(content), content[:200])
    return content
```

- [ ] **Step 2: 创建 `tests/test_recognize_text.py`**

```python
from unittest import mock
from PIL import Image

from src.recognize_text import recognize_text


@mock.patch("src.recognize_text._call_recognize_api")
def test_recognize_text_table(mock_api):
    mock_api.return_value = "C1\tC2\tC3\n收音机\t大屏\tGPS天线"
    img = Image.new("RGB", (500, 100))
    result = recognize_text(img)
    assert "\t" in result
    assert "C1" in result


@mock.patch("src.recognize_text._call_recognize_api")
def test_recognize_text_plain(mock_api):
    mock_api.return_value = "选装关系列表\n注：Y表示选择"
    img = Image.new("RGB", (300, 200))
    result = recognize_text(img)
    assert "\t" not in result
    assert "选装关系列表" in result


@mock.patch("src.recognize_text._call_recognize_api")
def test_recognize_text_empty(mock_api):
    mock_api.return_value = ""
    img = Image.new("RGB", (100, 100))
    result = recognize_text(img)
    assert result == ""
```

- [ ] **Step 3: 运行测试验证**

```bash
python -m pytest tests/test_recognize_text.py -v
```
Expected: 3 tests pass

- [ ] **Step 4: Commit**

```bash
git add src/recognize_text.py tests/test_recognize_text.py
git commit -m "feat: add recognize_text module with tab-separated table support"
```

---

### Task 7: merge_results 模块

**Files:**
- Create: `src/merge_results.py`
- Create: `tests/test_merge_results.py`

- [ ] **Step 1: 创建 `src/merge_results.py`**

```python
import os
import json
import logging

logger = logging.getLogger(__name__)


def _parse_rows(raw_text: str) -> list:
    """根据是否含\\t判断表格/文本，返回对应的rows结构。

    - 含\\t → 二维数组 [[cell, cell], ...]
    - 不含\\t → 一维数组 [line1, line2, ...]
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
            # 去除首尾空白但保留空字符串标记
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

    # 控制台打印摘要
    for area in areas:
        logger.info(
            "[%s] bbox=%s rows=%d",
            area["type"], area["bbox"], len(area["content"]["rows"]),
        )

    return result
```

- [ ] **Step 2: 创建 `tests/test_merge_results.py`**

```python
import json
import os
from PIL import Image

from src.merge_results import _parse_rows, merge_results


def test_parse_rows_table():
    raw = "C1\tC2\tC3\n收音机\t大屏\tGPS天线"
    rows = _parse_rows(raw)
    assert isinstance(rows, list)
    assert isinstance(rows[0], list)
    assert rows == [["C1", "C2", "C3"], ["收音机", "大屏", "GPS天线"]]


def test_parse_rows_plain_text():
    raw = "选装关系列表\n注：Y表示选择"
    rows = _parse_rows(raw)
    assert isinstance(rows, list)
    assert isinstance(rows[0], str)
    assert rows == ["选装关系列表", "注：Y表示选择"]


def test_parse_rows_empty():
    assert _parse_rows("") == []
    assert _parse_rows("\n\n") == []


def test_merge_results_table(tmp_path):
    img = Image.new("RGB", (10, 10))
    regions = [
        {"type": "table", "bbox": [100, 200, 800, 600], "image": img},
    ]
    texts = ["C1\tC2\n收音机\tN"]

    result = merge_results(regions, texts, str(tmp_path), page=0)

    assert result["page"] == 0
    assert len(result["areas"]) == 1
    assert result["areas"][0]["type"] == "table"
    assert result["areas"][0]["content"]["rows"] == [["C1", "C2"], ["收音机", "N"]]

    # 验证文件写入
    result_path = os.path.join(str(tmp_path), "result.json")
    assert os.path.isfile(result_path)
    with open(result_path, "r", encoding="utf-8") as f:
        saved = json.load(f)
    assert saved == result


def test_merge_results_mixed(tmp_path):
    img = Image.new("RGB", (10, 10))
    regions = [
        {"type": "text_region", "bbox": [50, 50, 300, 100], "image": img},
        {"type": "table", "bbox": [100, 200, 800, 600], "image": img},
    ]
    texts = ["选装关系列表\n注：Y表示选择", "C1\tC2\n收-音-机\tN"]

    result = merge_results(regions, texts, str(tmp_path))

    assert len(result["areas"]) == 2
    assert result["areas"][0]["type"] == "text_region"
    assert isinstance(result["areas"][0]["content"]["rows"][0], str)
    assert result["areas"][1]["type"] == "table"
    assert isinstance(result["areas"][1]["content"]["rows"][0], list)
```

- [ ] **Step 3: 运行测试验证**

```bash
python -m pytest tests/test_merge_results.py -v
```
Expected: 5 tests pass

- [ ] **Step 4: Commit**

```bash
git add src/merge_results.py tests/test_merge_results.py
git commit -m "feat: add merge_results module with tab-based table detection"
```

---

### Task 8: main.py CLI 入口 + 管道编排

**Files:**
- Create: `main.py`

- [ ] **Step 1: 创建 `main.py`**

```python
#!/usr/bin/env python3
"""PDF工程图文字识别系统 CLI入口"""

import sys
import argparse
import logging

from src.config import (
    DEFAULT_DPI, DEFAULT_PAGE, DEFAULT_OUTPUT_DIR, setup_logging,
)
from src.pdf_to_image import pdf_to_image
from src.locate_regions import locate_regions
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

        # Step 2: 全局定位
        logger.info("--- Step 2/5: 全局定位 ---")
        regions = locate_regions(full_img, args.output_dir)
        if not regions:
            logger.warning("未检测到任何文字区域，输出空结果")
            merge_results([], [], args.output_dir, page=args.page)
            return 0
        logger.info("检测到 %d 个文字区域", len(regions))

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
```

- [ ] **Step 2: 验证 CLI 帮助输出**

```bash
python main.py --help
```
Expected: 显示完整的参数说明信息

- [ ] **Step 3: Commit**

```bash
git add main.py
git commit -m "feat: add main.py CLI entry with full pipeline orchestration"
```

---

### Task 9: 集成测试

**Files:**
- Create: `tests/test_integration.py`

- [ ] **Step 1: 创建 `tests/test_integration.py`**

```python
import os
import json
import tempfile
from unittest import mock

from PIL import Image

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
```

- [ ] **Step 2: 运行集成测试**

```bash
python -m pytest tests/test_integration.py -v
```
Expected: 2 tests pass

- [ ] **Step 3: Commit**

```bash
git add tests/test_integration.py
git commit -m "test: add end-to-end pipeline integration tests"
```

---

### Task 10: 创建 README.md

**Files:**
- Create: `README.md`

- [ ] **Step 1: 创建 `README.md`**

```markdown
# PDF Agent - PDF工程图文字识别系统

基于AI Agent的PDF工程图文字识别系统MVP，从PDF工程图纸（线束图、电路原理图等）中自动提取元器件名称、端子号、表格内容。

## 环境要求

- Python 3.10+
- DashScope API Key（阿里云灵积平台）

## 安装

```bash
pip install -r requirements.txt
```

## 配置

设置环境变量：

```bash
export DASHSCOPE_API_KEY="your-api-key"
```

## 使用

```bash
python main.py input.pdf --page 0 --dpi 300 --output-dir ./out
```

### 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `input.pdf` | 必填 | — | 输入PDF文件路径 |
| `--page` | int | 0 | 要处理的页码（0-based） |
| `--dpi` | int | 300 | PDF渲染DPI |
| `--output-dir` | str | `./out` | 输出目录 |
| `--debug` | flag | — | 启用DEBUG级别日志 |

### 输出

```
out/
├── result.json              # 最终识别结果
├── page_0_full.png          # 原始高清渲染图
├── page_0_downsampled.png   # 降采样图
└── crop_000_*.png           # 切割小图
```

`result.json` 结构：

```json
{
  "page": 0,
  "areas": [
    {
      "type": "table",
      "bbox": [100, 200, 800, 600],
      "content": {
        "rows": [["C1", "C2"], ["收音机", "N"]]
      }
    }
  ]
}
```

## 运行测试

```bash
python -m pytest tests/ -v
```
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: add README with install and usage instructions"
```

---

### Task 11: 最终验证

- [ ] **Step 1: 运行全部测试**

```bash
python -m pytest tests/ -v
```
Expected: 所有测试通过

- [ ] **Step 2: 运行全部测试并检查覆盖率（可选）**

```bash
python -m pytest tests/ -v --tb=short
```
Expected: 无失败

- [ ] **Step 3: Commit（如有遗漏文件）**

```bash
git status
git add -A
git commit -m "chore: finalize MVP implementation"
```
