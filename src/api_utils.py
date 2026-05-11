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
