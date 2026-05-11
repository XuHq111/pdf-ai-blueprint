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
    try:
        if not response.output.choices:
            raise RuntimeError("识别API返回空的choices列表")
        return response.output.choices[0].message.content
    except AttributeError as e:
        raise RuntimeError(f"识别API返回了非预期的响应结构: {e}") from e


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
