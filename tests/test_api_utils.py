import pytest
from PIL import Image

from src.api_utils import retry, pil_to_data_url, DEFAULT_RETRYABLE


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
            raise ConnectionError("temporary network error")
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


def test_non_retryable_exception_not_caught():
    """非重试异常（如ValueError）应直接抛出，不重试"""
    call_count = [0]

    @retry(max_retries=2, base_delay=0.01)
    def fake_api():
        call_count[0] += 1
        raise ValueError("programming error")

    with pytest.raises(ValueError, match="programming error"):
        fake_api()
    assert call_count[0] == 1  # 没有重试


def test_retry_max_retries_zero():
    """max_retries=0 表示仅尝试一次，不重试"""
    call_count = [0]

    @retry(max_retries=0, base_delay=0.01)
    def fake_api():
        call_count[0] += 1
        raise RuntimeError("only once")

    with pytest.raises(RuntimeError):
        fake_api()
    assert call_count[0] == 1


def test_retry_passes_arguments():
    @retry(max_retries=1, base_delay=0.01)
    def add(a, b):
        return a + b

    assert add(3, 4) == 7


def test_pil_to_data_url():
    img = Image.new("RGB", (10, 10), color="red")
    url = pil_to_data_url(img)
    assert isinstance(url, str)
    assert url.startswith("data:image/png;base64,")


def test_pil_to_data_url_jpeg_format():
    img = Image.new("RGB", (10, 10))
    url = pil_to_data_url(img, image_format="JPEG")
    assert isinstance(url, str)
    assert url.startswith("data:image/jpeg;base64,")
