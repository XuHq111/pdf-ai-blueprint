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
