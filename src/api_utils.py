import time
import random
import logging
import base64
from io import BytesIO
from functools import wraps

from PIL import Image

from .config import RETRY_COUNT, RETRY_BASE_DELAY

logger = logging.getLogger(__name__)

# 默认可重试异常：网络错误、超时、API服务端错误
DEFAULT_RETRYABLE = (ConnectionError, TimeoutError, RuntimeError)


def retry(
    max_retries: int = RETRY_COUNT,
    base_delay: float = RETRY_BASE_DELAY,
    retryable_exceptions: tuple = DEFAULT_RETRYABLE,
):
    """API调用重试装饰器，指数退避+随机抖动。

    仅重试 retryable_exceptions 中指定的异常类型，其他异常直接抛出。
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_error = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except retryable_exceptions as e:
                    last_error = e
                    if attempt < max_retries:
                        # 指数退避 + 随机抖动（避免惊群效应）
                        delay = base_delay * (2 ** attempt) + random.uniform(0, 1)
                        logger.warning(
                            "API调用失败 (第%d/%d次): %s，%.1f秒后重试",
                            attempt + 1, max_retries, e, delay,
                        )
                        time.sleep(delay)
            logger.error("API调用重试%d次后仍失败: %s", max_retries, last_error)
            raise last_error
        return wrapper
    return decorator


def pil_to_data_url(img: Image.Image, image_format: str = "PNG") -> str:
    """将PIL.Image编码为 data URL（OpenAI视觉API格式）"""
    buf = BytesIO()
    img.save(buf, format=image_format)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    mime = "image/png" if image_format.upper() == "PNG" else f"image/{image_format.lower()}"
    return f"data:{mime};base64,{b64}"
