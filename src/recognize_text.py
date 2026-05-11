import logging

from PIL import Image

from .config import MODEL_NAME, SYSTEM_PROMPT_RECOGNIZE, USER_PROMPT_RECOGNIZE, get_client
from .api_utils import retry, pil_to_data_url

logger = logging.getLogger(__name__)


@retry()
def _call_recognize_api(image_data_url: str) -> str:
    """调用大模型识别API（纯文本模式，temperature=0）"""
    client = get_client()
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_RECOGNIZE},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": image_data_url}},
                {"type": "text", "text": USER_PROMPT_RECOGNIZE},
            ]},
        ],
        modalities=["text"],
        temperature=0.0,
        stream=True,
    )
    # 收集流式输出
    chunks = []
    for chunk in response:
        if chunk.choices:
            delta = chunk.choices[0].delta
            if delta.content:
                chunks.append(delta.content)
    return "".join(chunks)


def recognize_text(image: Image.Image) -> str:
    """识别图片中的文字。

    Args:
        image: 裁剪后的小图（PIL.Image）

    Returns:
        str: 模型原始输出文本，表格以\t分隔单元格，普通文本每行换行
    """
    image_data_url = pil_to_data_url(image)
    content = _call_recognize_api(image_data_url)
    logger.debug("识别API返回 (%d chars): %s", len(content), content[:200])
    return content
